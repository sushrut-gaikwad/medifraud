"""Phase 3, Layer 1: deterministic rules over claims.

Run:  python -m src.rules --dataset original|injected [--sample]
Writes (data/outputs, suffix = dataset and _sample):
  rule_hits_*.parquet       one row per (claim, rule)
  rule_providers_*.parquet  one row per provider: hit counts and rates
Labels and the ground truth are only read for the printed report, never by a rule.
"""
import argparse
import sys
import time
from dataclasses import dataclass
from typing import Callable

from config import settings as cfg


@dataclass(frozen=True)
class Rule:
    """A rule's function takes a connection and returns SQL giving
    ClaimID, Provider, detail (at most one row per claim)."""
    id: str
    scheme: str
    name: str
    severity: str
    description: str
    sql: Callable


def r001(con):
    return """SELECT ClaimID, Provider,
            'Claim on ' || ClaimStartDt || ', ' || (ClaimStartDt - DOD)
            || ' days after death on ' || DOD AS detail
        FROM claims JOIN beneficiaries USING (BeneID) WHERE ClaimStartDt > DOD"""


def r002(con):
    # Every copy is flagged: the data cannot tell which one is the genuine claim.
    return """SELECT ClaimID, Provider,
            'One of ' || n || ' identical claims on ' || ClaimStartDt
            || ' for $' || InscClaimAmtReimbursed::BIGINT AS detail
        FROM (SELECT *, count(*) OVER (PARTITION BY BeneID, Provider, ClaimStartDt,
                  ClmDiagnosisCode_1, InscClaimAmtReimbursed) AS n FROM claims)
        WHERE n > 1"""


def r003(con):
    # Same-day transfers are excluded (strict '<' already does it; the last line says so openly).
    return """SELECT a.ClaimID, a.Provider,
            'Stay ' || a.AdmissionDt || ' to ' || a.DischargeDt || ' overlaps '
            || min(b.ClaimID || ' at ' || b.Provider) AS detail
        FROM inpatient a JOIN inpatient b
          ON a.BeneID = b.BeneID AND a.Provider <> b.Provider
         AND a.AdmissionDt < b.DischargeDt AND b.AdmissionDt < a.DischargeDt
         AND a.DischargeDt <> b.AdmissionDt AND b.DischargeDt <> a.AdmissionDt
        GROUP BY a.ClaimID, a.Provider, a.AdmissionDt, a.DischargeDt"""


PHYSICIAN_DAYS = """SELECT AttendingPhysician, ClaimStartDt, count(DISTINCT Provider) AS n
    FROM claims WHERE AttendingPhysician IS NOT NULL GROUP BY 1, 2"""


def r004(con):
    # Fixed limit: the 99.9th percentile is only 2, and real physicians reach 3.
    # The softer 2+ signal is kept as ML features (src/features.py).
    n = cfg.R004_MIN_PROVIDERS
    print(f"  R004 threshold N = {n} providers per physician per day")
    return f"""SELECT ClaimID, Provider,
            AttendingPhysician || ' billed at ' || n || ' providers on ' || ClaimStartDt AS detail
        FROM claims JOIN ({PHYSICIAN_DAYS}) USING (AttendingPhysician, ClaimStartDt)
        WHERE n >= {n}"""


def r005(con):
    # quantile_disc: a group of under 200 claims has its maximum as the threshold, so
    # small groups never flag. (Interpolating would always flag each group's top claim.)
    return """WITH g AS (SELECT *, CASE claim_type WHEN 'IP'
                THEN 'diagnosis group ' || DiagnosisGroupCode ELSE 'outpatient' END AS grp
            FROM claims),
        t AS (SELECT grp, quantile_disc(InscClaimAmtReimbursed, 0.995) AS cap
            FROM g WHERE grp IS NOT NULL GROUP BY grp)
        SELECT ClaimID, Provider, '$' || InscClaimAmtReimbursed::BIGINT
            || ' is above the 99.5th percentile ($' || cap::BIGINT || ') for ' || grp AS detail
        FROM g JOIN t USING (grp) WHERE InscClaimAmtReimbursed > cap"""


def r006(con):
    return """SELECT ClaimID, Provider, CASE WHEN ClaimEndDt < ClaimStartDt
            THEN 'Claim ends before it starts' ELSE 'Discharge before admission' END AS detail
        FROM claims WHERE ClaimEndDt < ClaimStartDt OR DischargeDt < AdmissionDt"""


RULES = [
    Rule("R001", "S1", "Billing after death", "high",
         "Claim starts after the patient's date of death", r001),
    Rule("R002", "S2", "Exact duplicate claim", "high",
         "Same patient, provider, date, diagnosis and amount under another claim ID", r002),
    Rule("R003", "S2", "Overlapping inpatient stays", "medium",
         "Patient admitted at two providers at the same time", r003),
    Rule("R004", "S3", "Impossible physician activity", "medium",
         "Physician on claims at too many providers on one day", r004),
    Rule("R005", "S4", "Extreme claim amount", "medium",
         "Amount above the 99.5th percentile of comparable claims", r005),
    Rule("R006", "DATA", "Invalid dates", "low",
         "Ends before it starts, or discharged before admission", r006),
]


def run_rules(con) -> None:
    """Fill temp tables rule_hits and rule_providers."""
    con.execute("""CREATE OR REPLACE TEMP TABLE rule_hits (ClaimID VARCHAR, Provider VARCHAR,
        rule_id VARCHAR, scheme VARCHAR, severity VARCHAR, detail VARCHAR)""")
    for r in RULES:
        con.execute(f"""INSERT INTO rule_hits SELECT ClaimID, Provider, '{r.id}', '{r.scheme}',
            '{r.severity}', detail FROM ({r.sql(con)})""")
    counts = ", ".join(f"count(*) FILTER (rule_id = '{r.id}') AS {r.id}_hits" for r in RULES)
    zeros = ", ".join(f"coalesce({r.id}_hits, 0) AS {r.id}_hits, "
                      f"coalesce({r.id}_hits, 0) / n_claims AS {r.id}_rate" for r in RULES)
    con.execute(f"""CREATE OR REPLACE TEMP TABLE rule_providers AS
        SELECT Provider, n_claims, coalesce(total_hits, 0) AS total_hits,
            coalesce(total_hits, 0) / n_claims AS total_rate,
            coalesce(high_hits, 0) AS high_hits, {zeros}
        FROM (SELECT Provider, count(*) AS n_claims FROM claims GROUP BY 1)
        LEFT JOIN (SELECT Provider, count(*) AS total_hits,
            count(*) FILTER (severity = 'high') AS high_hits, {counts}
            FROM rule_hits GROUP BY 1) USING (Provider)""")


def report(con, dataset: str, sample: bool) -> None:
    """Print hits per rule; for injected data also the planted-case detection."""
    total, base = con.execute("SELECT count(*), 100.0 * avg((PotentialFraud = 'Yes')::INT) "
                              "FROM labels").fetchone()
    print(f"  {'rule':5} {'sev':7} {'claims':>7} {'providers':>10} {'labelled fraud':>15}   name")
    for r in RULES:
        c, p, f = con.execute("""SELECT count(*), count(DISTINCT Provider),
            count(DISTINCT Provider) FILTER (PotentialFraud = 'Yes')
            FROM rule_hits JOIN labels USING (Provider) WHERE rule_id = ?""", [r.id]).fetchone()
        share = f"{f} ({100 * f / p:.0f}%)" if p else "-"
        print(f"  {r.id:5} {r.severity:7} {c:>7,} {p:>10,} {share:>15}   {r.name}")
    print(f"  (base rate: {base:.1f}% of {total:,} providers are labelled fraud)")
    n, f = con.execute("""SELECT count(*), count(*) FILTER (PotentialFraud = 'Yes')
        FROM rule_providers JOIN labels USING (Provider) WHERE high_hits > 0""").fetchone()
    print(f"  providers with a high-severity hit: {n:,}, of which labelled fraud: {f:,}")
    truth = cfg.OUTPUTS / f"injected_ground_truth{'_sample' if sample else ''}.csv"
    if dataset == "injected" and truth.exists():
        print("\n  Planted claims found by the matching scheme's rules:")
        for s, got, n in con.execute(f"""SELECT g.scheme, count(h.id), count(*)
            FROM read_csv('{truth.as_posix()}', header=true, all_varchar=true) g
            LEFT JOIN (SELECT DISTINCT scheme, ClaimID AS id FROM rule_hits) h
              ON h.scheme = g.scheme AND h.id = g.claim_or_provider_id
            WHERE g.scheme IN ('S1', 'S2', 'S3') GROUP BY 1 ORDER BY 1""").fetchall():
            print(f"    {s}: {got}/{n}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["original", "injected"], default="original")
    ap.add_argument("--sample", action="store_true")
    args = ap.parse_args()
    start = time.time()
    path = cfg.db_path(args.dataset, args.sample)
    if not path.exists():
        sys.exit(f"ERROR: {path} not found. Run src.ingest (and src.inject) first.")
    print(f"== Rules: {args.dataset}{' (sample)' if args.sample else ''} ==")
    con = cfg.connect(path, read_only=True)
    run_rules(con)
    report(con, args.dataset, args.sample)
    cfg.OUTPUTS.mkdir(parents=True, exist_ok=True)
    for table in ("rule_hits", "rule_providers"):
        out = cfg.output_path(f"{table}.parquet", args.dataset, args.sample)
        con.execute(f"COPY (SELECT * FROM {table} ORDER BY ALL) TO '{out.as_posix()}' (FORMAT parquet)")
    con.close()
    print(f"Done in {time.time() - start:.1f}s\n")


if __name__ == "__main__":
    main()
