"""Phase 6: write the JSON files the website reads (CLAUDE.md Section 7).

Run:  python -m src.export_frontend [--sample]   (after src.fusion on both datasets)
The site shows the INJECTED run. ablation.json, results.json and the S4 score come from
ORIGINAL data.
"""
import argparse
import json
import math
import shutil
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from config import settings as cfg
from src.features import MIN_PEERS
from src.models import LABELS
from src.rules import RULES

OUT = cfg.ROOT / "frontend" / "data"
TOP_PROVIDERS, SAMPLE_CLAIMS, MAX_NEIGHBOURS = 500, 5, 12
PEER_VIEW = ["n_claims", "n_benes", "claims_per_bene", "total_reimb", "ip_mean_reimb",
             "op_mean_reimb", "ip_mean_los", "mean_diag_codes", "n_attending",
             "pct_chronic4", "mean_age"]
SCHEMES = [
    ("S1", "Billing for deceased patients", "Rules", "Claim starts after the patient's date of death"),
    ("S2", "Duplicate / overlapping claims", "Rules", "Same claim billed twice, or one patient in two hospitals at once"),
    ("S3", "Impossible physician activity", "Rules", "One physician billing at too many providers on one day"),
    ("S4", "Abnormal billing / upcoding", "ML", "Provider billing far above its peers"),
    ("S5", "Collusion rings", "Graph", "Small groups sharing far more patients than location explains"),
]


def clean(v):
    """Make a value valid JSON: numpy types to Python, NaN to null."""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float):
        return None if math.isnan(v) or math.isinf(v) else round(v, 4)
    return v


def badges(r) -> list:
    """Badges from the other lanes; they never change the risk score."""
    out = ["rule"] if r["rule_violation"] else []
    return out + (["ring"] if r["suspected_ring"] else []) + (["unusual"] if r["unusual"] else [])


def write(folder, name, obj) -> None:
    (folder / name).write_text(json.dumps(clean(obj), ensure_ascii=False, allow_nan=False,
                                          separators=(",", ":")), encoding="utf-8")


def detection(con, risk, hits_path, sample, metrics) -> list:
    """Per-scheme detection on planted cases; S4 has none, so it uses the labelled test set."""
    truth = cfg.OUTPUTS / f"injected_ground_truth{'_sample' if sample else ''}.csv"
    rows = {s: (f, n) for s, f, n in con.execute(f"""
        SELECT g.scheme, count(h.id), count(*)
        FROM read_csv('{truth.as_posix()}', header=true, all_varchar=true) g
        LEFT JOIN (SELECT DISTINCT scheme, ClaimID AS id
                   FROM read_parquet('{hits_path.as_posix()}')) h
          ON h.scheme = g.scheme AND h.id = g.claim_or_provider_id
        WHERE g.scheme IN ('S1', 'S2', 'S3') GROUP BY 1""").fetchall()}
    planted = {r[0] for r in con.execute(
        f"SELECT claim_or_provider_id FROM read_csv('{truth.as_posix()}', header=true, "
        "all_varchar=true) WHERE scheme = 'S5'").fetchall()}
    ring = set(risk.loc[risk["suspected_ring"], "Provider"])
    rows["S5"] = (len(planted & ring), len(planted))
    out = [{"scheme": s, "found": f, "planted": n, "rate": f / n,
            "basis": "planted cases (injected data)"} for s, (f, n) in rows.items()]
    best = next(m for m in metrics["models"] if m["model"] == "xgb c_billing_rules_graph")
    n = metrics["n_test_fraud"]
    out.append({"scheme": "S4", "found": round(best["recall"] * n), "planted": n,
                "rate": best["recall"], "basis": "model recall on held-out labelled fraud "
                "(original data); no S4 cases were planted"})
    return sorted(out, key=lambda r: r["scheme"])


def honest_results(risk, feats, metrics) -> dict:
    """Original data only: our ranking against simply ranking by money paid."""
    df = feats.sort_values("Provider", ignore_index=True)  # same order and split as src.models
    y, money = df["label"].to_numpy(), df["total_reimb"].to_numpy()
    _, test = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=cfg.SEED)
    model = next(m for m in metrics["models"] if m["model"] == "xgb c_billing_rules_graph")
    low = risk[risk["tier"] == "Low"]
    lane = lambda c: {"providers": risk[c].sum(), "labelled_fraud": risk.loc[risk[c], "label"].sum()}
    bench = cfg.OUTPUTS / "ring_benchmark.json"
    rings = json.loads(bench.read_text(encoding="utf-8")).get("test") if bench.exists() else None
    return {
        "test_pr_auc": {"model": model["pr_auc"], "money_only": average_precision_score(y[test], money[test]),
                        "random": metrics["base_rate"]},
        "all_pr_auc": {"model": average_precision_score(risk["label"], risk["risk"]),
                       "money_only": average_precision_score(y, money)},
        "top100": {"model": risk["label"].head(100).sum(),
                   "money_only": y[np.argsort(-money, kind="stable")[:100]].sum()},
        "tiers": [{"tier": t, "providers": len(g), "labelled_fraud": g["label"].sum()}
                  for t in ("High", "Medium", "Low") for g in [risk[risk["tier"] == t]]],
        "bands": [{"band": f"{a}-{b}", "providers": len(g), "average_risk": g["risk"].mean(),
                   "labelled_fraud": g["label"].sum()}
                  for a, b in ((0, 10), (10, 40), (40, 70), (70, 90), (90, 100))
                  for g in [risk[(risk["risk"] >= a) & (risk["risk"] < b)]] if len(g)],
        "labelled_fraud": y.sum(), "low_fraud": low["label"].sum(),
        "lanes": {c: lane(c) for c in ("rule_violation", "suspected_ring", "unusual")},
        "ring_benchmark": rings and {k: {"found": rings[k]["found"], "total": rings[k]["total"]}
                                     for k in ("current", "new")}}


def ring_lane(risk, edges, rings) -> list:
    """Rings, tightest first; members sorted by average overlap with the rest of the ring."""
    out = []
    for r in rings.sort_values("ring_score", ascending=False).itertuples():
        members = risk.loc[risk["ring"] == r.ring, "Provider"].tolist()
        e = edges[edges["s"].isin(members) & edges["t"].isin(members) & edges["ring_link"]]
        rows = []
        for p in members:
            mine = e[(e["s"] == p) | (e["t"] == p)]
            rows.append({"id": p, "overlap": mine["strength"].sum() / max(1, len(members) - 1),
                         "shared_patients": mine["shared_patients"].mean(), "links": len(mine)})
        out.append({"ring": r.ring, "size": r.size, "score": r.ring_score, "mean_shared": r.mean_shared,
                    "members": sorted(rows, key=lambda m: -m["overlap"])})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", action="store_true")
    args = ap.parse_args()
    start = time.time()
    inj = lambda n: cfg.output_path(n, "injected", args.sample)
    metrics_path = cfg.output_path("metrics.json", "original", args.sample)
    need = [inj(n) for n in ("risk.parquet", "reason_codes.json", "reasons.json", "features.parquet",
                             "rule_hits.parquet", "graph_edges.parquet", "communities.parquet",
                             "subgraph.json", "rings.parquet")]
    need += [metrics_path] + [cfg.output_path(n, "original", args.sample)
                              for n in ("risk.parquet", "features.parquet")]
    missing = [p.name for p in need if not p.exists()]
    if missing:
        sys.exit(f"ERROR: missing {missing}. Run the earlier stages on both datasets first.")
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))
    risk = pd.read_parquet(inj("risk.parquet"))
    feats = pd.read_parquet(inj("features.parquet")).set_index("Provider")
    codes, shap_all, sub = load(inj("reason_codes.json")), load(inj("reasons.json")), load(inj("subgraph.json"))
    edges, com = pd.read_parquet(inj("graph_edges.parquet")), pd.read_parquet(inj("communities.parquet")).set_index("community")
    metrics = load(metrics_path)
    original = lambda n: pd.read_parquet(cfg.output_path(n, "original", args.sample))
    con = cfg.connect(cfg.db_path("injected", args.sample), read_only=True)
    risk["total_reimb"] = risk["Provider"].map(feats["total_reimb"])
    info = risk.set_index("Provider")

    # Build in a side folder, then swap, so a failed export never leaves half a site.
    tmp = OUT.with_name("data_building")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "providers").mkdir(parents=True)

    det = detection(con, risk, inj("rule_hits.parquet"), args.sample, metrics)
    high = risk[risk["tier"] == "High"]
    per_scheme = {s[0]: sum(s[0] in codes[p]["schemes"] for p in risk["Provider"]) for s in SCHEMES}
    write(tmp, "summary.json", {
        "sample": args.sample, "dataset": "injected",
        "providers_scanned": len(risk),
        "claims_scanned": con.execute("SELECT count(*) FROM claims").fetchall()[0][0],
        "tiers": {t: int((risk["tier"] == t).sum()) for t in ("High", "Medium", "Low")},
        "lanes": {c: int(risk[c].sum()) for c in ("rule_violation", "suspected_ring", "unusual")},
        "dollars_at_risk": high["total_reimb"].sum(),
        "dollars_at_risk_note": "total reimbursed to High-tier providers; not proven losses",
        "scheme_provider_counts": per_scheme, "detection": det})
    write(tmp, "schemes.json", [{"id": i, "name": n, "layer": l, "description": d,
                                 "rules": [{"id": r.id, "name": r.name, "severity": r.severity,
                                            "description": r.description}
                                           for r in RULES if r.scheme == i]}
                                for i, n, l, d in SCHEMES])
    write(tmp, "ablation.json", metrics)
    write(tmp, "results.json", honest_results(original("risk.parquet"), original("features.parquet"), metrics))
    write(tmp, "rings.json", ring_lane(risk, edges, pd.read_parquet(inj("rings.parquet"))))
    write(tmp, "providers.json", [{
        "id": r.Provider, "risk": r.risk, "tier": r.tier, "status": r.status,
        "top_reason": codes[r.Provider]["top_reason"], "schemes": codes[r.Provider]["schemes"],
        "rule_hits": int(r.total_hits), "high_hits": int(r.high_hits), "community": int(r.community),
        "badges": badges(r._asdict()), "ring": int(r.ring),
        "violations": "; ".join(x["text"] for x in codes[r.Provider]["rules"] if x["severity"] == "high")}
        for r in risk.itertuples()])
    write(tmp, "network.json", {
        "nodes": [{"id": n["id"], "community": n["community"], "risk": info.at[n["id"], "risk"],
                   "flagged": bool(info.at[n["id"], "tier"] == "High" or n["suspected_ring"]),
                   "suspected_ring": n["suspected_ring"], "label": n["id"]} for n in sub["nodes"]],
        "edges": sub["edges"]})

    # Provider pages: top 500 by risk plus everyone in the other two lanes.
    chosen = risk["Provider"].head(TOP_PROVIDERS).tolist()
    seen = set(chosen)
    lanes = risk[risk["rule_violation"] | risk["suspected_ring"] | risk["Provider"].str.startswith("PRV_RING_")]
    chosen += [p for p in lanes["Provider"] if p not in seen]
    con.register("chosen", pd.DataFrame({"Provider": chosen}))
    claims = con.execute(f"""SELECT h.Provider, rule_id, ClaimID, h.detail, c.claim_type,
            c.BeneID, c.ClaimStartDt::VARCHAR AS start, c.InscClaimAmtReimbursed AS amount
        FROM read_parquet('{inj('rule_hits.parquet').as_posix()}') h
        JOIN chosen USING (Provider) JOIN claims c USING (ClaimID)
        QUALIFY row_number() OVER (PARTITION BY h.Provider, rule_id ORDER BY ClaimID)
            <= {SAMPLE_CLAIMS}""").df()
    con.close()
    by_hit = {k: g for k, g in claims.groupby(["Provider", "rule_id"])}
    state_med = feats.groupby("state")[PEER_VIEW].median()
    state_n = feats.groupby("state")[PEER_VIEW].count()
    all_med = feats[PEER_VIEW].median()
    both = pd.concat([edges, edges.rename(columns={"s": "t", "t": "s"})])
    both = both.sort_values(["shared_patients", "strength"], ascending=False)
    near = {p: g.head(MAX_NEIGHBOURS) for p, g in both[both["s"].isin(chosen)].groupby("s")}

    for p in chosen:
        r, f = info.loc[p], feats.loc[p]
        peers = [{"feature": c, "label": LABELS[c], "value": f[c],
                  "peer_median": state_med.at[f["state"], c]
                  if state_n.at[f["state"], c] >= MIN_PEERS else all_med[c]} for c in PEER_VIEW]
        g = near.get(p, edges.head(0))
        names = set(g["t"]) | {p}
        links = edges[edges["s"].isin(names) & edges["t"].isin(names)]
        c = com.loc[r["community"]]
        write(tmp / "providers", f"{p}.json", {
            "id": p, "risk": r["risk"], "tier": r["tier"], "status": r["status"], "state": f["state"],
            "badges": badges(r), "anomaly_pct": r["anomaly_pct"],
            "total_reimb": r["total_reimb"], "n_claims": r["n_claims"],
            "reasons": {k: codes[p][k] for k in ("rules", "ml", "graph")},
            "schemes": codes[p]["schemes"], "peers": peers, "shap": shap_all[p]["shap"],
            "rule_hits": [{"rule_id": x.id, "name": x.name, "severity": x.severity, "scheme": x.scheme,
                           "count": int(r[f"{x.id}_hits"]),
                           "claims": by_hit[(p, x.id)].drop(columns=["Provider", "rule_id"]).to_dict("records")}
                          for x in RULES if (p, x.id) in by_hit],
            "graph": {"community": r["community"], "community_size": c["size"],
                      "ring_score": r["ring_score"], "degree": r["degree"],
                      "shared_patient_ratio": r["shared_patient_ratio"],
                      "suspected_ring": r["suspected_ring"]},
            "neighbours": [{"id": n.t, "shared_patients": n.shared_patients,
                            "shared_physicians": n.shared_physicians, "risk": info.at[n.t, "risk"],
                            "tier": info.at[n.t, "tier"]} for n in g.itertuples()],
            "neighbour_edges": [{"from": e.s, "to": e.t, "weight": e.shared_patients}
                                for e in links.itertuples()]})

    shutil.rmtree(OUT, ignore_errors=True)
    tmp.replace(OUT)
    files = list(OUT.rglob("*.json"))
    print(f"Export: {len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB, "
          f"{len(chosen)} provider pages -> frontend/data in {time.time() - start:.1f}s")
    for d in det:
        print(f"  {d['scheme']}: {d['found']}/{d['planted']}  ({d['basis']})")


if __name__ == "__main__":
    main()
