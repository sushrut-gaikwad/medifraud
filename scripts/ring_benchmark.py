"""Graph experiment, steps 1-3: can a better graph find harder rings?

Run:  python scripts/ring_benchmark.py            tune on the tuning worlds only
      python scripts/ring_benchmark.py --final    also score the chosen setting on unseen worlds
The winner is now in src/graph.py; "current" below means the older Phase 5 method.
Reads data/fraud.duckdb. Rings are planted in memory; nothing in data/ or frontend/ is
changed except data/outputs/ring_benchmark.json.

Step 1  A "world" is the original data plus 20 planted rings of mixed difficulty.
Step 2  A link's surprise = -log10 of the chance of sharing that many patients, given how
        many patients each provider has in each area.
Step 3  Groups are built from the surprising links only.
Fair comparison: each method's threshold is set on the ORIGINAL data so that at most 5
groups are suspected there. Labels are never read.
"""
import argparse
import itertools
import json
import sys
import time
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import poisson

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import settings as cfg
from src.graph import MIN_SHARED, RING_SIZE

TUNE_SEEDS, TEST_SEEDS = (101, 102, 103), (201, 202, 203)
MAX_FALSE_GROUPS = 5
# difficulty: (how many per world, members, ring patients, chance a member bills a ring
# patient, ordinary patients per ring patient, shared physicians)
DIFFICULTY = {
    "easy": (5, (3, 5), (40, 60), (0.80, 0.95), (0.0, 0.3), (1, 2)),
    "medium": (7, (4, 8), (25, 45), (0.50, 0.75), (0.5, 2.0), (0, 2)),
    "hard": (8, (4, 12), (12, 30), (0.35, 0.60), (2.0, 5.0), (0, 1)),
}


def load() -> dict:
    """Provider-patient and provider-physician pairs plus where patients live."""
    con = cfg.connect(cfg.db_path("original"), read_only=True)
    d = {
        "pb": con.execute("SELECT DISTINCT Provider, BeneID AS x FROM claims").df(),
        "pm": con.execute("SELECT DISTINCT Provider, AttendingPhysician AS x FROM claims "
                          "WHERE AttendingPhysician IS NOT NULL").df(),
        "home": con.execute("SELECT BeneID AS x, State AS state, State || '-' || County AS county "
                            "FROM beneficiaries WHERE BeneID IN (SELECT BeneID FROM claims)").df(),
    }
    con.close()
    return d


def plant(base: dict, seed: int) -> tuple:
    """Add 20 rings. Half use new providers, half corrupt ordinary existing ones."""
    rng = np.random.default_rng(seed)
    home = base["home"]
    by_state = {s: g["x"].to_numpy() for s, g in home.groupby("state") if len(g) >= 1500}
    by_county = {s: {c: g["x"].to_numpy() for c, g in h.groupby("county")}
                 for s, h in home[home["state"].isin(by_state)].groupby("state")}
    size = base["pb"].groupby("Provider").size()
    main_state = (base["pb"].merge(home, on="x").groupby("Provider")["state"]
                  .agg(lambda s: s.mode().iat[0]))
    ordinary = size[size.between(20, 150)].index
    pool = {s: [p for p in g.index if p in set(ordinary)]
            for s, g in main_state.groupby(main_state) if s in by_state}
    new_pb, new_pm, rings, used = [], [], [], set()
    n = 0
    for level, (count, members, patients, chance, cover, docs) in DIFFICULTY.items():
        for i in range(count):
            state = rng.choice(sorted(by_state))
            k = int(rng.integers(members[0], members[1] + 1))
            existing = i % 2 == 1
            if existing:
                options = [p for p in pool[state] if p not in used]
                provs = list(rng.choice(options, k, replace=False))
                used.update(provs)
            else:
                provs = [f"NEW{seed}_{n}_{j}" for j in range(k)]
            # Every other ring pair is local: patients from the state's few biggest counties.
            people = by_state[state]
            if (i // 2) % 2 == 0:
                top = sorted(by_county[state].values(), key=len, reverse=True)[:3]
                people = np.concatenate(top)
            n_pat = min(int(rng.integers(patients[0], patients[1] + 1)), len(people))
            pats = rng.choice(people, n_pat, replace=False)
            p_join = rng.uniform(*chance)
            for p in provs:
                mine = pats[rng.random(n_pat) < p_join]
                new_pb += [(p, b) for b in mine]
                if not existing:  # existing providers already have ordinary patients
                    m = int(len(mine) * rng.uniform(*cover))
                    new_pb += [(p, b) for b in rng.choice(by_state[state], m, replace=False)]
                    new_pm.append((p, f"DOC{p}"))
            for d in range(int(rng.integers(docs[0], docs[1] + 1))):
                new_pm += [(p, f"RDOC{seed}_{n}_{d}") for p in provs]
            rings.append({"level": level, "kind": "existing" if existing else "new",
                          "members": set(provs)})
            n += 1
    add = lambda old, new: pd.concat([old, pd.DataFrame(new, columns=["Provider", "x"])]
                                     ).drop_duplicates(ignore_index=True)
    return {"pb": add(base["pb"], new_pb), "pm": add(base["pm"], new_pm), "home": home}, rings


def links(d: dict) -> pd.DataFrame:
    """Every provider pair with shared patients or physicians, with all link measures."""
    import duckdb
    con = duckdb.connect(config={"memory_limit": cfg.DUCKDB_MEMORY, "threads": cfg.DUCKDB_THREADS})
    for name, df in d.items():
        con.register(name, df)
    for out, src, least in (("ep", "pb", MIN_SHARED), ("em", "pm", 1)):
        con.execute(f"""CREATE TABLE {out} AS
            WITH n AS (SELECT Provider, count(*) AS k FROM {src} GROUP BY 1),
            e AS (SELECT a.Provider AS s, b.Provider AS t, count(*) AS w
                  FROM {src} a JOIN {src} b ON a.x = b.x AND a.Provider < b.Provider
                  GROUP BY 1, 2 HAVING count(*) >= {least})
            SELECT s, t, w, w / (p.k + q.k - w) AS jac FROM e
            JOIN n p ON p.Provider = s JOIN n q ON q.Provider = t""")
    for area in ("state", "county"):
        # Expected shared patients if both providers drew patients at random in each area.
        con.execute(f"""CREATE TABLE exp_{area} AS
            WITH c AS (SELECT Provider, {area} AS a, count(*) AS k
                       FROM pb JOIN home USING (x) GROUP BY 1, 2),
            pop AS (SELECT {area} AS a, count(*) AS n FROM home GROUP BY 1)
            SELECT s, t, sum(p.k * q.k / n) AS mu FROM ep
            JOIN c p ON p.Provider = s JOIN c q ON q.Provider = t AND q.a = p.a
            JOIN pop ON pop.a = p.a GROUP BY 1, 2""")
    e = con.execute("""SELECT s, t, coalesce(ep.w, 0)::INT AS w,
            coalesce(ep.jac, 0) AS jac, coalesce(em.jac, 0) AS doc,
            coalesce(exp_state.mu, 0) AS mu_state, coalesce(exp_county.mu, 0) AS mu_county
        FROM ep FULL JOIN em USING (s, t) LEFT JOIN exp_state USING (s, t)
        LEFT JOIN exp_county USING (s, t) ORDER BY s, t""").df()
    con.close()
    for area in ("state", "county"):
        mu = np.maximum(e[f"mu_{area}"].to_numpy(), 1e-3)
        s = -poisson.logsf(e["w"].to_numpy() - 1, mu) / np.log(10)
        e[f"surprise_{area}"] = np.where(e["w"] > 0, np.minimum(s, 300), 0)
        e[f"lift_{area}"] = np.where(e["w"] > 0, e["w"] / mu, 0)
    return e


def groups(e: pd.DataFrame, weight, resolution: float, score: str) -> list:
    """Louvain groups of ring size with their score, best first."""
    G = nx.Graph()
    G.add_weighted_edges_from(zip(e["s"], e["t"], weight))
    index = {}
    for s, t, w, j in zip(e["s"], e["t"], e["w"], e["jac"]):
        index[(s, t)] = (w, j)
    out = []
    for m in nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=cfg.SEED):
        if not RING_SIZE[0] <= len(m) <= RING_SIZE[1]:
            continue
        ms = [index[tuple(sorted(p))] for p in G.subgraph(m).edges]
        mean_w = np.mean([x[0] for x in ms])
        if mean_w < MIN_SHARED:
            continue
        density = 2 * len(ms) / (len(m) * (len(m) - 1))
        value = mean_w if score == "shared" else np.mean([x[1] for x in ms])
        out.append((density * value, frozenset(m)))
    return sorted(out, key=lambda x: -x[0])


def find(e, setting) -> list:
    if setting["method"] == "current":
        return groups(e, e["jac"] + e["doc"], 1.0, "shared")
    a = setting["area"]
    k = e[(e[f"surprise_{a}"] >= setting["min_surprise"]) & (e[f"lift_{a}"] >= setting["min_lift"])]
    if setting["weight"] == "share":
        w = k["jac"] + k["doc"]
    else:
        w = np.log1p(k[f"surprise_{a}"])
    return groups(k, w, setting["resolution"], setting["score"])


def evaluate(setting, original, worlds) -> dict:
    """Threshold from the original data, then count rings found in each world."""
    base = find(original, setting)
    cut = base[MAX_FALSE_GROUPS][0] if len(base) > MAX_FALSE_GROUPS else 0.0
    found, total, false, sizes = Counter(), Counter(), [], []
    for e, rings in worlds:
        flagged = [g for s, g in find(e, setting) if s > cut]
        hit = set()
        for r in rings:
            key = (r["level"], r["kind"])
            best = max(flagged, default=frozenset(),
                       key=lambda g: len(g & r["members"]) / len(g | r["members"]))
            ok = len(best & r["members"]) / max(1, len(best | r["members"])) >= 0.5
            total[key] += 1
            found[key] += ok
            if ok:
                hit.add(best)
        sizes.append(len(flagged))
        false.append(len(flagged) - len(hit))
    part = lambda f: [sum(v for k, v in c.items() if f(k)) for c in (found, total)]
    return {"found": sum(found.values()), "total": sum(total.values()),
            **{lv: part(lambda k: k[0] == lv) for lv in DIFFICULTY},
            **{kd: part(lambda k: k[1] == kd) for kd in ("new", "existing")},
            "false_per_world": round(float(np.mean(false)), 1),
            "flagged_per_world": round(float(np.mean(sizes)), 1),
            "original_groups": sum(s > cut for s, _ in base), "cut": round(float(cut), 3)}


def show(name, r) -> None:
    f = lambda k: f"{r[k][0]}/{r[k][1]}"
    print(f"  {name:34s} {r['found']:>3}/{r['total']}  easy {f('easy')}  medium {f('medium')}  hard {f('hard')}"
          f"  new {f('new')}  existing {f('existing')}  false/world {r['false_per_world']}"
          f"  original {r['original_groups']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="score the chosen setting on unseen worlds")
    args = ap.parse_args()
    start = time.time()
    base = load()
    original = links(base)
    make = lambda seeds: [(links(w), r) for w, r in (plant(base, s) for s in seeds)]
    worlds = make(TUNE_SEEDS)
    print(f"{len(original):,} original links; {len(worlds)} tuning worlds ({time.time() - start:.0f}s)")

    current = {"method": "current"}
    grid = [{"method": "new", "area": a, "min_surprise": s, "min_lift": l, "weight": w,
             "resolution": r, "score": sc}
            for a, s, l, w, r, sc in itertools.product(
                ("state", "county"), (5, 8, 12), (2, 5), ("share", "surprise"), (1.0, 4.0),
                ("shared", "share"))]
    results = [(evaluate(s, original, worlds), s) for s in grid]
    results.sort(key=lambda x: (-x[0]["found"], x[0]["false_per_world"]))
    cur = evaluate(current, original, worlds)
    print(f"\nTuning worlds ({len(grid)} settings tried, {time.time() - start:.0f}s)")
    show("old method (Phase 5)", cur)
    for r, s in results[:5]:
        show("/".join(str(v) for v in list(s.values())[1:]), r)
    best = results[0][1]
    out = {"tune": {"current": cur, "new": results[0][0]}, "setting": best, "settings_tried": len(grid)}
    e = original
    kept = ((e[f"surprise_{best['area']}"] >= best["min_surprise"])
            & (e[f"lift_{best['area']}"] >= best["min_lift"])).sum()
    print(f"  links kept on original data: {kept:,} of {len(e):,}")

    if args.final:
        unseen = make(TEST_SEEDS)
        out["test"] = {"current": evaluate(current, original, unseen), "new": evaluate(best, original, unseen)}
        print("\nUnseen worlds (scored once)")
        show("old method (Phase 5)", out["test"]["current"])
        show("new method", out["test"]["new"])
    cfg.OUTPUTS.mkdir(parents=True, exist_ok=True)
    (cfg.OUTPUTS / "ring_benchmark.json").write_text(json.dumps(out, indent=2, default=int), encoding="utf-8")
    print(f"\nDone in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
