"""Phase 1: load the raw Train CSVs into DuckDB, verify them, print a quick EDA.

Run:  python -m src.ingest            (full load)
      python -m src.ingest --sample   (about 10% of providers, all their claims)
"""
import argparse
import sys
import time

from config import settings as cfg

# CSV header order varies and does not matter; every name must match exactly.
CLAIM_IDS = ["BeneID", "ClaimID", "Provider", "AttendingPhysician",
             "OperatingPhysician", "OtherPhysician", "ClmAdmitDiagnosisCode"]
DIAG = [f"ClmDiagnosisCode_{i}" for i in range(1, 11)]
PROC = [f"ClmProcedureCode_{i}" for i in range(1, 7)]
CLAIM_DATES = ["ClaimStartDt", "ClaimEndDt"]
CLAIM_NUMS = ["InscClaimAmtReimbursed", "DeductibleAmtPaid"]
IP_ONLY = ["AdmissionDt", "DischargeDt", "DiagnosisGroupCode"]
CLAIM_COMMON = CLAIM_IDS + DIAG + PROC + CLAIM_DATES + CLAIM_NUMS

BENE_NUMS = ["NoOfMonths_PartACov", "NoOfMonths_PartBCov",
             "IPAnnualReimbursementAmt", "IPAnnualDeductibleAmt",
             "OPAnnualReimbursementAmt", "OPAnnualDeductibleAmt"]
BENE_BASE = ["BeneID", "DOB", "DOD", "Gender", "Race", "RenalDiseaseIndicator",
             "State", "County"] + BENE_NUMS

DATES = {"DOB", "DOD", "AdmissionDt", "DischargeDt", *CLAIM_DATES}
NUMS = {*CLAIM_NUMS, *BENE_NUMS}

FILES = {
    "labels": ("Train-*.csv", ["Provider", "PotentialFraud"]),
    "beneficiaries": ("Train_Beneficiarydata-*.csv", BENE_BASE),
    "inpatient": ("Train_Inpatientdata-*.csv", CLAIM_COMMON + IP_ONLY),
    "outpatient": ("Train_Outpatientdata-*.csv", CLAIM_COMMON),
}
EXPECTED_ROWS = {"labels": 5_410, "beneficiaries": 138_556,
                 "inpatient": 40_474, "outpatient": 517_737}


def find_files() -> dict:
    """Match each raw CSV by prefix; stop with a clear message if one is missing."""
    found, problems = {}, []
    for table, (pattern, _) in FILES.items():
        hits = sorted(cfg.RAW.glob(pattern))
        if len(hits) == 1:
            found[table] = hits[0]
        else:
            problems.append(f"  {pattern}: expected 1 file, found {len(hits)}")
    if problems:
        sys.exit(f"ERROR: raw data problem in {cfg.RAW}\n" + "\n".join(problems)
                 + "\nPut the 4 Kaggle Train CSVs there (unzipped) and run again.")
    return found


def csv_source(path) -> str:
    """SQL reader: everything as text so codes like '0389' keep leading zeros."""
    safe = path.as_posix().replace("'", "''")
    return f"read_csv('{safe}', header=true, all_varchar=true, nullstr=['NA', ''])"


def select_list(cols) -> str:
    """Cast dates and amounts explicitly; a bad value raises instead of vanishing."""
    out = []
    for c in cols:
        if c in DATES:
            out.append(f'CAST("{c}" AS DATE) AS "{c}"')
        elif c in NUMS:
            out.append(f'CAST("{c}" AS DOUBLE) AS "{c}"')
        elif c.startswith("ChronicCond_"):
            out.append(f'CAST("{c}" AS TINYINT) AS "{c}"')
        else:
            out.append(f'"{c}"')
    return ", ".join(out)


def check_headers(con, files) -> dict:
    """Compare real headers to the spec. Missing columns are fatal, extras are shown."""
    print("\n== Header check ==")
    columns, bad = {}, False
    for table, path in files.items():
        real = [d[0] for d in con.execute(
            f"SELECT * FROM {csv_source(path)} LIMIT 0").description]
        spec = FILES[table][1]
        missing = [c for c in spec if c not in real]
        extra = [c for c in real if c not in spec
                 and not (table == "beneficiaries" and c.startswith("ChronicCond_"))]
        chronic = [c for c in real if c.startswith("ChronicCond_")]
        if table == "beneficiaries" and not chronic:
            missing.append("ChronicCond_*")
        bad |= bool(missing)
        print(f"{'FAIL' if missing else 'OK  '} {table:14s} {len(real)} columns ({path.name})")
        if missing:
            print("     missing:", missing, "\n     real headers:", real)
        if extra:
            print("     extra (not in spec):", extra)
        columns[table] = spec + (chronic if table == "beneficiaries" else [])
    if bad:
        sys.exit("ERROR: headers differ from CLAUDE.md Section 3. Nothing was loaded.")
    return columns


def load(con, files, columns, sample: bool) -> None:
    """Create the four tables plus the unified claims view."""
    # md5 (not random) so the same providers are always sampled, on any machine.
    keep = (f"WHERE (CAST('0x' || substr(md5(Provider), 1, 8) AS BIGINT) % 100) "
            f"< {cfg.SAMPLE_PCT}" if sample else "")
    for table in ("labels", "inpatient", "outpatient"):
        con.execute(f"CREATE TABLE {table} AS SELECT {select_list(columns[table])} "
                    f"FROM {csv_source(files[table])} {keep}")
    only_used = ("WHERE BeneID IN (SELECT BeneID FROM inpatient "
                 "UNION SELECT BeneID FROM outpatient)" if sample else "")
    con.execute(f"CREATE TABLE beneficiaries AS SELECT "
                f"{select_list(columns['beneficiaries'])} "
                f"FROM {csv_source(files['beneficiaries'])} {only_used}")
    cols = ", ".join(f'"{c}"' for c in CLAIM_COMMON)
    con.execute(f"""
        CREATE VIEW claims AS
        SELECT {cols}, AdmissionDt, DischargeDt, DiagnosisGroupCode, 'IP' AS claim_type
        FROM inpatient
        UNION ALL
        SELECT {cols}, NULL::DATE, NULL::DATE, NULL::VARCHAR, 'OP' FROM outpatient""")


def eda(con, columns, sample: bool) -> None:
    """Print row counts, label balance, null rates and integrity checks."""
    one = lambda sql: con.execute(sql).fetchone()
    print("\n== Row counts ==")
    for t, exp in EXPECTED_ROWS.items():
        n = one(f"SELECT count(*) FROM {t}")[0]
        if n == 0:
            sys.exit(f"ERROR: table {t} is empty.")
        note = "" if sample else ("  OK" if n == exp else f"  DIFFERS from expected {exp:,}")
        print(f"  {t:14s} {n:>9,}{note}")

    print("\n== Label balance ==")
    for lab, n, pct in con.execute("""SELECT PotentialFraud, count(*),
            100.0 * count(*) / sum(count(*)) OVER () FROM labels
            GROUP BY 1 ORDER BY 1""").fetchall():
        print(f"  {lab}: {n:,} ({pct:.1f}%)")

    print("\n== Null rates ==")
    for t, cols in {"beneficiaries": columns["beneficiaries"],
                    "claims": CLAIM_COMMON}.items():
        exprs = ", ".join(f'100.0 * avg(("{c}" IS NULL)::INT)' for c in cols)
        rates = one(f"SELECT {exprs} "
                    f"FROM {t}")
        shown = [f"{c} {r:.1f}%" for c, r in zip(cols, rates) if r > 0]
        print(f"  {t}: " + (", ".join(shown) or "none"))
    print("  deceased beneficiaries:",
          f"{one('SELECT count(DOD) FROM beneficiaries')[0]:,}")

    print("\n== Value ranges ==")
    print("  claim dates:", *one("SELECT min(ClaimStartDt), max(ClaimEndDt) FROM claims"))
    for row in con.execute("""SELECT claim_type, count(*), avg(InscClaimAmtReimbursed),
            median(InscClaimAmtReimbursed), max(InscClaimAmtReimbursed)
            FROM claims GROUP BY 1 ORDER BY 1""").fetchall():
        print("  {}: {:,} claims, mean ${:,.0f}, median ${:,.0f}, max ${:,.0f}".format(*row))
    chronic = next(c for c in columns["beneficiaries"] if c.startswith("ChronicCond_"))
    for c in ("Gender", "RenalDiseaseIndicator", chronic):
        print(f"  {c} values:", [r[0] for r in con.execute(
            f'SELECT DISTINCT "{c}" FROM beneficiaries ORDER BY 1').fetchall()])

    print("\n== Integrity checks (want 0) ==")
    for name, sql in {
        "duplicate ClaimIDs": "SELECT count(*) - count(DISTINCT ClaimID) FROM claims",
        "duplicate BeneIDs": "SELECT count(*) - count(DISTINCT BeneID) FROM beneficiaries",
        "duplicate providers": "SELECT count(*) - count(DISTINCT Provider) FROM labels",
        "claims without a label": "SELECT count(*) FROM claims ANTI JOIN labels USING (Provider)",
        "claims without a beneficiary":
            "SELECT count(*) FROM claims ANTI JOIN beneficiaries USING (BeneID)",
        "labelled providers with no claims":
            "SELECT count(*) FROM labels ANTI JOIN claims USING (Provider)",
    }.items():
        print(f"  {name}: {one(sql)[0]:,}")

    print("\n== Preview for the rules ==")
    print("  claims after death (S1):", one("""SELECT count(*) FROM claims
        JOIN beneficiaries USING (BeneID) WHERE ClaimStartDt > DOD""")[0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", action="store_true", help="about 10%% of providers")
    args = ap.parse_args()
    start = time.time()

    files = find_files()
    path = cfg.db_path("original", args.sample)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Build in a temp file so a failed load never replaces a good database.
    building = path.with_suffix(".building")
    building.unlink(missing_ok=True)
    con = cfg.connect(building)
    try:
        columns = check_headers(con, files)
        load(con, files, columns, args.sample)
        eda(con, columns, args.sample)
    except BaseException:
        con.close()
        building.unlink(missing_ok=True)
        raise
    con.close()
    building.replace(path)
    print(f"\nDone: {path} ({path.stat().st_size / 1e6:.0f} MB) in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
