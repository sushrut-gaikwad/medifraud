"""Phase 4: one row of features per provider, computed in DuckDB SQL.

Run:  python -m src.features --dataset original|injected [--sample]   (after src.rules)
Writes data/outputs/features_<dataset>[_sample].parquet
Labels are NOT used here; the parquet carries the label column only for the models.
"""
import argparse
import sys
import time

from config import settings as cfg
from src.rules import PHYSICIAN_DAYS, RULES

# Peer ratio = provider value / median of providers in the same State.
PEER_COLS = ["n_claims", "n_benes", "claims_per_bene", "total_reimb", "ip_mean_reimb",
             "op_mean_reimb", "ip_total_reimb", "op_total_reimb", "ip_mean_los",
             "n_attending"]
MIN_PEERS = 10  # smaller State groups use the overall median

RULE_FEATURES = (["total_hits", "total_rate"]
                 + [f"{r.id}_{k}" for r in RULES for k in ("hits", "rate")]
                 + ["multi_provider_md_share", "max_providers_per_md_day"])
BILLING_FEATURES = [
    "n_claims", "n_ip_claims", "n_op_claims", "n_benes", "claims_per_bene", "total_reimb",
    "ip_mean_reimb", "ip_median_reimb", "ip_max_reimb", "ip_total_reimb",
    "op_mean_reimb", "op_median_reimb", "op_max_reimb", "op_total_reimb",
    "ip_mean_los", "mean_diag_codes", "mean_proc_codes", "n_attending",
    "pct_chronic4", "mean_age"] + [f"peer_{c}" for c in PEER_COLS]


def build(con, rule_providers_parquet) -> None:
    """Create temp table `features`."""
    chronic = [r[0] for r in con.execute("DESCRIBE beneficiaries").fetchall()
               if r[0].startswith("ChronicCond_")]
    n_chronic = " + ".join(f'coalesce(("{c}" = 1)::INT, 0)' for c in chronic)
    codes = lambda stem, n: " + ".join(f"({stem}_{i} IS NOT NULL)::INT" for i in range(1, n + 1))
    per_type = ", ".join(
        f"{fn}(InscClaimAmtReimbursed) FILTER (claim_type = '{t.upper()}') AS {t}_{name}_reimb"
        for t in ("ip", "op")
        for name, fn in (("mean", "avg"), ("median", "median"), ("max", "max"), ("total", "sum")))

    con.execute(f"""CREATE OR REPLACE TEMP TABLE billing AS
        SELECT Provider, count(*) AS n_claims,
            count(*) FILTER (claim_type = 'IP') AS n_ip_claims,
            count(*) FILTER (claim_type = 'OP') AS n_op_claims,
            count(DISTINCT BeneID) AS n_benes,
            count(*) / count(DISTINCT BeneID) AS claims_per_bene,
            sum(InscClaimAmtReimbursed) AS total_reimb, {per_type},
            avg(DischargeDt - AdmissionDt) AS ip_mean_los,
            avg({codes('ClmDiagnosisCode', 10)}) AS mean_diag_codes,
            avg({codes('ClmProcedureCode', 6)}) AS mean_proc_codes,
            count(DISTINCT AttendingPhysician) AS n_attending
        FROM claims GROUP BY 1""")
    # One row per provider-patient pair, so frequent patients do not count twice.
    con.execute(f"""CREATE OR REPLACE TEMP TABLE patients AS
        SELECT Provider, avg((chronic >= 4)::INT) AS pct_chronic4,
            avg((first_dt - DOB) / 365.25) AS mean_age, mode(State ORDER BY State) AS state
        FROM (SELECT Provider, BeneID, min(ClaimStartDt) AS first_dt
              FROM claims GROUP BY 1, 2)
        JOIN (SELECT BeneID, DOB, State, {n_chronic} AS chronic FROM beneficiaries)
          USING (BeneID) GROUP BY 1""")
    # Soft signal behind R004: physicians seen at 2+ providers on the same day.
    con.execute(f"""CREATE OR REPLACE TEMP TABLE soft AS
        SELECT Provider, avg((coalesce(n, 0) >= 2)::INT) AS multi_provider_md_share,
            max(coalesce(n, 0)) AS max_providers_per_md_day
        FROM claims LEFT JOIN ({PHYSICIAN_DAYS}) USING (AttendingPhysician, ClaimStartDt)
        GROUP BY 1""")
    # Providers have no State of their own: use the most common State of their patients.
    con.execute("CREATE OR REPLACE TEMP TABLE base AS SELECT * FROM billing JOIN patients "
                "USING (Provider) JOIN soft USING (Provider)")
    med = ", ".join(f"median({c}) AS m_{c}, count({c}) AS k_{c}" for c in PEER_COLS)
    allm = ", ".join(f"median({c}) AS a_{c}" for c in PEER_COLS)
    ratios = ", ".join(
        f"base.{c} / coalesce(CASE WHEN k_{c} >= {MIN_PEERS} THEN nullif(m_{c}, 0) END, "
        f"nullif(a_{c}, 0)) AS peer_{c}" for c in PEER_COLS)
    con.execute(f"""CREATE OR REPLACE TEMP TABLE features AS
        SELECT base.*, {ratios}, r.* EXCLUDE (Provider, n_claims, high_hits),
            (l.PotentialFraud = 'Yes')::INT AS label
        FROM base JOIN (SELECT state, {med} FROM base GROUP BY 1) USING (state)
        CROSS JOIN (SELECT {allm} FROM base)
        JOIN read_parquet('{rule_providers_parquet.as_posix()}') r ON r.Provider = base.Provider
        JOIN labels l ON l.Provider = base.Provider""")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["original", "injected"], default="original")
    ap.add_argument("--sample", action="store_true")
    args = ap.parse_args()
    start = time.time()
    rp = cfg.output_path("rule_providers.parquet", args.dataset, args.sample)
    if not rp.exists():
        sys.exit(f"ERROR: {rp.name} not found. Run src.rules first.")
    con = cfg.connect(cfg.db_path(args.dataset, args.sample), read_only=True)
    build(con, rp)
    n, d, want = con.execute("SELECT count(*), count(DISTINCT Provider), "
                             "(SELECT count(*) FROM labels) FROM features").fetchone()
    if not n == d == want:
        sys.exit(f"ERROR: {n} feature rows, {d} providers, {want} labels.")
    out = cfg.output_path("features.parquet", args.dataset, args.sample)
    con.execute(f"COPY (SELECT Provider, state, {', '.join(BILLING_FEATURES + RULE_FEATURES)}, label "
                f"FROM features ORDER BY Provider) TO '{out.as_posix()}' (FORMAT parquet)")
    con.close()
    print(f"Features {args.dataset}{' sample' if args.sample else ''}: {n:,} providers x "
          f"{len(BILLING_FEATURES)} billing + {len(RULE_FEATURES)} rule features "
          f"-> {out.name} in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
