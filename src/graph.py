"""Phase 5, Layer 3: provider-provider graph, communities and suspected rings.

Run:  python -m src.graph --dataset original|injected [--sample]
Writes (suffix = dataset and _sample):
  graph_features_*.parquet   one row per provider (label-free)
  graph_edges_*.parquet      s, t, shared patients, shared physicians, strength,
                             expected shared patients, surprise, ring_link
  communities_*.parquet      regional groups, used for context and colours only
  rings_*.parquet            suspected rings, built from surprising links only
  subgraph_*.json            at most 400 nodes for the UI

Labels are never read here. The one label-based feature, fraud_neighbour_ratio,
is a function that src.models calls with training labels only.
"""
import argparse
import json
import sys
import time

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import poisson

from config import settings as cfg

MIN_SHARED = 2          # edge needs this many shared patients (or a shared physician)
TOP_COMMUNITIES = 15    # exported to the UI
# A link is suspicious if sharing that many patients has a chance below 10^-5 given where
# each provider's patients live, and is at least 2x the expected number.
# Chosen with scripts/ring_benchmark.py; many settings tied.
MIN_SURPRISE, MIN_LIFT = 5.0, 2.0
RING_SIZE = (3, 30)     # a "ring" is a small group; bigger ones are referral regions
MAX_NODES = 400

GRAPH_FEATURES = ["degree", "weighted_degree", "pagerank", "community_size",
                  "ring_score", "shared_patient_ratio"]  # community id is only a name
NEIGHBOUR_FEATURE = "fraud_neighbour_ratio"


def load_edges(con) -> pd.DataFrame:
    """Provider pairs. strength = share of patients in common + share of physicians.

    Raw counts make big hospitals look linked just because they are big.
    """
    con.execute("CREATE OR REPLACE TEMP TABLE pb AS SELECT DISTINCT Provider, BeneID AS x FROM claims")
    con.execute("CREATE OR REPLACE TEMP TABLE pm AS SELECT DISTINCT Provider, AttendingPhysician AS x "
                "FROM claims WHERE AttendingPhysician IS NOT NULL")
    for name, src, least in (("ep", "pb", MIN_SHARED), ("em", "pm", 1)):
        con.execute(f"""CREATE OR REPLACE TEMP TABLE {name} AS
            WITH n AS (SELECT Provider, count(*) AS k FROM {src} GROUP BY 1),
            e AS (SELECT a.Provider AS s, b.Provider AS t, count(*) AS w
                  FROM {src} a JOIN {src} b ON a.x = b.x AND a.Provider < b.Provider
                  GROUP BY 1, 2 HAVING count(*) >= {least})
            SELECT s, t, w, w / (p.k + q.k - w) AS jac FROM e
            JOIN n p ON p.Provider = s JOIN n q ON q.Provider = t""")
    # Expected shared patients if both providers drew patients at random within each county.
    con.execute("""CREATE OR REPLACE TEMP TABLE ex AS
        WITH home AS (SELECT BeneID AS x, State || '-' || County AS a FROM beneficiaries
                      WHERE BeneID IN (SELECT x FROM pb)),
        c AS (SELECT Provider, a, count(*) AS k FROM pb JOIN home USING (x) GROUP BY 1, 2),
        pop AS (SELECT a, count(*) AS n FROM home GROUP BY 1)
        SELECT s, t, sum(p.k * q.k / n) AS mu FROM ep
        JOIN c p ON p.Provider = s JOIN c q ON q.Provider = t AND q.a = p.a
        JOIN pop ON pop.a = p.a GROUP BY 1, 2""")
    e = con.execute("""SELECT s, t, coalesce(ep.w, 0)::INT AS shared_patients,
            coalesce(em.w, 0)::INT AS shared_physicians,
            coalesce(ep.jac, 0) + coalesce(em.jac, 0) AS strength, coalesce(ex.mu, 0) AS expected
        FROM ep FULL JOIN em USING (s, t) LEFT JOIN ex USING (s, t) ORDER BY s, t""").df()
    w, mu = e["shared_patients"].to_numpy(), np.maximum(e["expected"].to_numpy(), 1e-3)
    surprise = np.minimum(-poisson.logsf(w - 1, mu) / np.log(10), 300)
    e["surprise"] = np.where(w > 0, surprise, 0.0)
    e["ring_link"] = (e["surprise"] >= MIN_SURPRISE) & (w >= MIN_LIFT * mu)
    return e


def build_graph(providers, edges) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(providers)
    G.add_edges_from((r.s, r.t, {"w": r.shared_patients, "strength": r.strength})
                     for r in edges.itertuples())
    return G


def find_communities(G) -> tuple:
    """Regional groups: Louvain on all links. Context only, never a ring flag."""
    parts = nx.community.louvain_communities(G, weight="strength", seed=cfg.SEED)
    rows, member_of = [], {}
    for cid, members in enumerate(sorted(parts, key=lambda m: (-len(m), min(m)))):
        member_of.update(dict.fromkeys(members, cid))
        H = G.subgraph(members)
        ws = [d["w"] for _, _, d in H.edges(data=True)]
        density = nx.density(H) if len(members) > 1 else 0.0
        mean_w = float(np.mean(ws)) if ws else 0.0
        rows.append((cid, len(members), density, mean_w, density * mean_w))
    com = pd.DataFrame(rows, columns=["community", "size", "density", "mean_shared", "score"])
    # Pairs have density 1 by definition, so only groups of 3+ are ranked.
    ranked = com[com["size"] >= 3].sort_values("score", ascending=False)
    com["rank"] = pd.Series(range(1, len(ranked) + 1), index=ranked.index)
    return com, member_of


def find_rings(edges) -> tuple:
    """Suspected rings: Louvain on the surprising links only, groups of 3 to 30.
    ring_score = density x mean shared patients per link."""
    G, rows, ring_of = nx.Graph(), [], {}
    for r in edges[edges["ring_link"]].itertuples():
        G.add_edge(r.s, r.t, w=r.shared_patients, strength=r.strength)
    parts = nx.community.louvain_communities(G, weight="strength", seed=cfg.SEED) if len(G) else []
    for members in sorted(parts, key=lambda m: (-len(m), min(m))):
        H = G.subgraph(members)
        mean_w = float(np.mean([d["w"] for _, _, d in H.edges(data=True)])) if H.size() else 0.0
        if RING_SIZE[0] <= len(members) <= RING_SIZE[1] and mean_w >= MIN_SHARED:
            ring_of.update(dict.fromkeys(members, len(rows)))
            rows.append((len(rows), len(members), nx.density(H), mean_w, nx.density(H) * mean_w))
    return pd.DataFrame(rows, columns=["ring", "size", "density", "mean_shared", "ring_score"]
                        ).astype({"ring": int, "size": int, "density": float, "mean_shared": float,
                                  "ring_score": float}), ring_of


def node_features(con, G, com, member_of, rings, ring_of) -> pd.DataFrame:
    shared = con.execute("""SELECT Provider, avg((n > 1)::INT) AS shared_patient_ratio
        FROM pb JOIN (SELECT x, count(*) AS n FROM pb GROUP BY 1) USING (x) GROUP BY 1""").df()
    pr, deg, wdeg = nx.pagerank(G, weight="w"), dict(G.degree), dict(G.degree(weight="w"))
    df = pd.DataFrame({"Provider": sorted(G.nodes)})
    df["degree"] = df["Provider"].map(deg)
    df["weighted_degree"] = df["Provider"].map(wdeg)
    df["pagerank"] = df["Provider"].map(pr)
    df["community"] = df["Provider"].map(member_of)
    c = com.set_index("community")
    df["community_size"] = df["community"].map(c["size"])
    df["ring"] = df["Provider"].map(ring_of).fillna(-1).astype(int)  # -1 = in no ring
    df["ring_score"] = df["ring"].map(rings.set_index("ring")["ring_score"]).fillna(0.0).astype(float)
    df["suspected_ring"] = df["ring"] >= 0
    return df.merge(shared, on="Provider", how="left")


def fraud_neighbour_ratio(edges, providers, y, known) -> np.ndarray:
    """Strength-weighted share of fraud among neighbours whose label is `known`.

    A provider is never its own neighbour. NaN if it has no known neighbour.
    """
    pos = pd.Series(np.arange(len(providers)), index=list(providers))
    s, t = edges["s"].map(pos).to_numpy(), edges["t"].map(pos).to_numpy()
    src, dst = np.r_[s, t], np.r_[t, s]
    w = np.r_[edges["strength"], edges["strength"]] * known[src]
    den = np.bincount(dst, weights=w, minlength=len(pos))
    num = np.bincount(dst, weights=w * (y[src] * known[src]), minlength=len(pos))
    return np.divide(num, den, out=np.full(len(pos), np.nan), where=den > 0)


def subgraph(G, edges, feats, com) -> dict:
    """Suspected rings, the demo ring and the top regional groups, capped at MAX_NODES."""
    ids = com[com["rank"] <= TOP_COMMUNITIES].sort_values("rank")["community"].tolist()
    ids = sorted(ids, key=lambda c: com.loc[com.community == c, "size"].iat[0])
    demo = feats["Provider"].str.startswith("PRV_RING_")
    others = feats[feats["suspected_ring"] & ~demo].sort_values("ring_score", ascending=False)
    keep = (feats[demo]["Provider"].tolist() + others["Provider"].tolist())[:MAX_NODES]
    for i, c in enumerate(ids):  # smallest first; big groups share what is left
        quota = (MAX_NODES - len(keep)) // (len(ids) - i)
        members = feats[(feats["community"] == c) & ~feats["Provider"].isin(keep)]
        keep += members.nlargest(quota, "weighted_degree")["Provider"].tolist()
    chosen = feats[feats["Provider"].isin(keep)]
    inside = edges[edges["s"].isin(keep) & edges["t"].isin(keep)]
    return {"nodes": [{"id": r.Provider, "community": int(r.community),
                       "suspected_ring": bool(r.suspected_ring)} for r in chosen.itertuples()],
            "edges": [{"from": r.s, "to": r.t, "weight": int(r.shared_patients),
                       "physicians": int(r.shared_physicians)} for r in inside.itertuples()]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["original", "injected"], default="original")
    ap.add_argument("--sample", action="store_true")
    args = ap.parse_args()
    start = time.time()
    path = cfg.db_path(args.dataset, args.sample)
    if not path.exists():
        sys.exit(f"ERROR: {path} not found. Run src.ingest (and src.inject) first.")
    con = cfg.connect(path, read_only=True)
    providers = [r[0] for r in con.execute("SELECT Provider FROM labels ORDER BY 1").fetchall()]
    edges = load_edges(con)
    G = build_graph(providers, edges)
    com, member_of = find_communities(G)
    rings, ring_of = find_rings(edges)
    feats = node_features(con, G, com, member_of, rings, ring_of)
    con.close()
    sub = subgraph(G, edges, feats, com)
    if len(sub["nodes"]) > MAX_NODES or len(feats) != len(providers):
        sys.exit("ERROR: subgraph too big or providers missing.")

    out = lambda n: cfg.output_path(n, args.dataset, args.sample)
    feats.to_parquet(out("graph_features.parquet"), index=False)
    edges.to_parquet(out("graph_edges.parquet"), index=False)
    com.to_parquet(out("communities.parquet"), index=False)
    rings.to_parquet(out("rings.parquet"), index=False)
    out("subgraph.json").write_text(json.dumps(sub), encoding="utf-8")

    print(f"== Graph: {args.dataset}{' (sample)' if args.sample else ''} == "
          f"{len(providers):,} providers, {len(edges):,} edges, "
          f"{edges['ring_link'].sum():,} surprising links, {len(rings)} suspected rings")
    if len(rings):
        print(rings.round(2).to_string(index=False))
    demo = feats[feats["Provider"].str.startswith("PRV_RING_")]
    for r, n in demo["ring"].value_counts().items():
        print(f"  demo ring: {n} of 4 members in "
              + (f"suspected ring {r} (size {rings.loc[r, 'size']})" if r >= 0 else "no suspected ring"))
    print(f"  UI subgraph: {len(sub['nodes'])} nodes, {len(sub['edges'])} edges")
    print(f"Done in {time.time() - start:.1f}s\n")


if __name__ == "__main__":
    main()
