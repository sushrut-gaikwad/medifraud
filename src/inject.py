"""Phase 2: copy the data and plant known fraud in the copy.

Run:  python -m src.inject            -> data/fraud_injected.duckdb
      python -m src.inject --sample   -> data/fraud_injected_sample.duckdb
Ground truth: data/outputs/injected_ground_truth[_sample].csv
The original database is never changed.

Planted claims are clones of real ones, so amounts and codes stay realistic.
Patients are used by one scheme only, so no scheme triggers another by accident.
"""
import argparse
import csv
import random
import shutil
import sys
import time
from datetime import date, timedelta

from config import settings as cfg

N_S1_PATIENTS = 40
N_S2_DUPES, N_S2_OVERLAPS = 60, 15
S3_PHYSICIANS, S3_DAYS, S3_PROVIDERS = 2, 3, 7
RING = [f"PRV_RING_{i}" for i in range(1, 5)]
RING_DOCS = ["PHY_RING_1", "PHY_RING_2"]
N_RING_PATIENTS = 60


class Injector:
    """Holds the connection, the random generator and the ground-truth rows."""

    def __init__(self, con):
        self.con = con
        self.rng = random.Random(cfg.SEED)
        self.truth = []          # (scheme, claim_or_provider_id, note)
        self.used = set()        # patients already used by a scheme
        self.ids = {r[0] for r in con.execute("SELECT ClaimID FROM claims").fetchall()}
        # Frozen copies: later schemes never clone already planted claims.
        for t in ("inpatient", "outpatient"):
            con.execute(f"CREATE TEMP TABLE src_{t} AS SELECT * FROM {t}")

    def rows(self, sql, params=None) -> list:
        """Query result as a list of dicts."""
        cur = self.con.execute(sql, params or [])
        names = [d[0] for d in cur.description]
        return [dict(zip(names, r)) for r in cur.fetchall()]

    def new_claim_id(self) -> str:
        """Unused ID in the same style as real ones, so IDs give nothing away."""
        while True:
            cid = f"CLM{self.rng.randint(100_000, 999_999)}"
            if cid not in self.ids:
                self.ids.add(cid)
                return cid

    def add(self, table, claim, scheme=None, note="", **changes) -> str:
        """Insert a clone of `claim` with `changes`; log it if a scheme is given."""
        row = {**claim, **changes, "ClaimID": self.new_claim_id()}
        cols = ", ".join(f'"{c}"' for c in row)
        self.con.execute(f"INSERT INTO {table} ({cols}) VALUES "
                         f"({', '.join('?' * len(row))})", list(row.values()))
        if scheme:
            self.truth.append((scheme, row["ClaimID"], note))
        return row["ClaimID"]

    def unused(self, claims, n, what) -> list:
        """First n claims with distinct, not-yet-used patients."""
        out = []
        for c in claims:
            if len(out) == n:
                break
            if c["BeneID"] not in self.used:
                self.used.add(c["BeneID"])
                out.append(c)
        if len(out) < n:
            sys.exit(f"ERROR: found only {len(out)} of {n} candidates for {what}.")
        return out

    # md5 ordering = a random-looking order that is the same on every machine.
    def pick_sql(self, table, where, salt, limit) -> list:
        return self.rows(f"""SELECT c.* FROM src_{table} c JOIN beneficiaries b USING (BeneID)
            WHERE b.DOD IS NULL AND {where}
            ORDER BY md5(c.ClaimID || '{salt}') LIMIT {limit}""")

    def s1_deceased(self):
        """Give living patients a death date after their last real claim, then bill again."""
        cands = self.pick_sql("outpatient", """c.BeneID IN (
            SELECT BeneID FROM claims GROUP BY 1
            HAVING max(greatest(ClaimEndDt, ClaimStartDt)) < DATE '2009-10-31')""", "s1", 400)
        for c in self.unused(cands, N_S1_PATIENTS, "S1"):
            last = self.con.execute("SELECT max(greatest(ClaimEndDt, ClaimStartDt)) FROM claims "
                                    "WHERE BeneID = ?", [c["BeneID"]]).fetchone()[0]
            # Real DODs are always the first of a month, so ours are too.
            dod = (last.replace(day=1) + timedelta(days=32)).replace(day=1)
            self.con.execute("UPDATE beneficiaries SET DOD = ? WHERE BeneID = ?",
                             [dod, c["BeneID"]])
            span = c["ClaimEndDt"] - c["ClaimStartDt"]
            for gap in self.rng.sample(range(5, 31), self.rng.randint(1, 3)):
                start = dod + timedelta(days=gap)
                self.add("outpatient", c, "S1",
                         f"{c['BeneID']} billed {gap} days after DOD {dod}",
                         ClaimStartDt=start, ClaimEndDt=start + span)

    def s2_duplicates(self):
        """Same claim billed again under a new ClaimID."""
        n_ip = N_S2_DUPES // 6
        for table, n in (("inpatient", n_ip), ("outpatient", N_S2_DUPES - n_ip)):
            cands = self.pick_sql(table, "c.ClmDiagnosisCode_1 IS NOT NULL "
                                  "AND c.InscClaimAmtReimbursed > 0", "dup", 600)
            for c in self.unused(cands, n, "S2 duplicates"):
                self.add(table, c, "S2", f"exact duplicate of {c['ClaimID']}")

    def s2_overlaps(self):
        """Same patient admitted at a second provider during a real stay."""
        cands = self.pick_sql("inpatient", """c.DischargeDt - c.AdmissionDt >= 3
            AND c.BeneID IN (SELECT BeneID FROM src_inpatient GROUP BY 1
                             HAVING count(*) = 1)""", "ovl", 400)
        for c in self.unused(cands, N_S2_OVERLAPS, "S2 overlaps"):
            # A real hospital claim from elsewhere supplies provider and physicians.
            other = self.rows("""SELECT * FROM src_inpatient WHERE Provider <> ?
                ORDER BY md5(ClaimID || ?) LIMIT 1""", [c["Provider"], c["ClaimID"]])[0]
            start = c["AdmissionDt"] + timedelta(days=1)
            end = c["DischargeDt"] + timedelta(days=1)
            self.add("inpatient", c, "S2",
                     f"stay overlaps {c['ClaimID']} of {c['BeneID']} at {c['Provider']}",
                     Provider=other["Provider"], AdmissionDt=start, DischargeDt=end,
                     ClaimStartDt=start, ClaimEndDt=end,
                     AttendingPhysician=other["AttendingPhysician"],
                     OperatingPhysician=other["OperatingPhysician"],
                     OtherPhysician=other["OtherPhysician"])

    def s3_physicians(self):
        """Two real physicians appear at 7 providers on each of 3 days."""
        doctors = [r["p"] for r in self.rows(f"""
            SELECT AttendingPhysician p FROM src_outpatient WHERE AttendingPhysician IS NOT NULL
            GROUP BY 1 HAVING count(*) BETWEEN 10 AND 60
            ORDER BY md5(AttendingPhysician || 's3') LIMIT {S3_PHYSICIANS}""")]
        if len(doctors) < S3_PHYSICIANS:
            sys.exit("ERROR: not enough physicians for S3.")
        pool = self.pick_sql("outpatient", "true", "s3", 3000)
        for doc in doctors:
            for _ in range(S3_DAYS):
                day = date(2009, 1, 15) + timedelta(days=self.rng.randrange(300))
                seen = set()
                for c in pool:
                    if len(seen) == S3_PROVIDERS:
                        break
                    if c["Provider"] in seen or c["BeneID"] in self.used:
                        continue
                    seen.add(c["Provider"])
                    self.used.add(c["BeneID"])
                    self.add("outpatient", c, "S3",
                             f"{doc} at {S3_PROVIDERS} providers on {day}",
                             AttendingPhysician=doc, ClaimStartDt=day,
                             ClaimEndDt=day + (c["ClaimEndDt"] - c["ClaimStartDt"]))
                if len(seen) < S3_PROVIDERS:
                    sys.exit("ERROR: not enough providers for S3.")

    def s5_ring(self):
        """4 new providers and 2 physicians cross-bill the same 60 patients."""
        state = self.con.execute("SELECT State FROM beneficiaries GROUP BY 1 "
                                 "ORDER BY count(*) DESC, State LIMIT 1").fetchone()[0]
        benes = [r["BeneID"] for r in self.rows("""SELECT BeneID FROM beneficiaries
            WHERE State = ? AND DOD IS NULL ORDER BY md5(BeneID || 'ring')""", [state])
            if r["BeneID"] not in self.used][:N_RING_PATIENTS]
        if len(benes) < N_RING_PATIENTS:
            sys.exit("ERROR: not enough patients for the S5 ring.")
        self.used.update(benes)
        # Templates are ordinary, upper-middle claims: the ring hides in normal amounts.
        templates = self.pick_sql("outpatient", "c.InscClaimAmtReimbursed BETWEEN 200 AND 1500 "
                                  "AND c.ClmDiagnosisCode_1 IS NOT NULL", "ring", 500)
        self.con.executemany("INSERT INTO labels (Provider, PotentialFraud) VALUES (?, 'Yes')",
                             [[p] for p in RING])
        n = 0
        for bene in benes:
            days = iter(self.rng.sample(range(340), 12))  # distinct days: no fake S2 hits
            for prov in self.rng.sample(RING, self.rng.choice([3, 4, 4])):
                for _ in range(self.rng.randint(1, 3)):
                    c = self.rng.choice(templates)
                    start = date(2009, 1, 5) + timedelta(days=next(days))
                    self.add("outpatient", c, BeneID=bene, Provider=prov,
                             ClaimStartDt=start,
                             ClaimEndDt=min(start + (c["ClaimEndDt"] - c["ClaimStartDt"]),
                                            date(2009, 12, 31)),
                             AttendingPhysician=self.rng.choice(RING_DOCS),
                             OperatingPhysician=None, OtherPhysician=None)
                    n += 1
        for p in RING:
            self.truth.append(("S5", p, f"ring of {len(RING)} providers sharing "
                               f"{len(benes)} patients and {len(RING_DOCS)} physicians"))
        print(f"  ring: {n} claims, state {state}")


# Each check counts how many planted items the plain scheme definition can find.
CHECKS = {
    "S1 claims after death": """SELECT count(DISTINCT ClaimID) FROM gt
        JOIN claims ON ClaimID = id JOIN beneficiaries USING (BeneID)
        WHERE scheme = 'S1' AND ClaimStartDt > DOD""",
    "S2 exact duplicates": """SELECT count(DISTINCT a.ClaimID) FROM gt JOIN claims a ON a.ClaimID = id
        JOIN claims b ON a.BeneID = b.BeneID AND a.Provider = b.Provider
         AND a.ClaimStartDt = b.ClaimStartDt AND a.ClmDiagnosisCode_1 = b.ClmDiagnosisCode_1
         AND a.InscClaimAmtReimbursed = b.InscClaimAmtReimbursed AND a.ClaimID <> b.ClaimID
        WHERE scheme = 'S2' AND note LIKE 'exact%'""",
    "S2 overlapping stays": """SELECT count(DISTINCT a.ClaimID) FROM gt JOIN inpatient a ON a.ClaimID = id
        JOIN inpatient b ON a.BeneID = b.BeneID AND a.Provider <> b.Provider
         AND a.AdmissionDt < b.DischargeDt AND b.AdmissionDt < a.DischargeDt
        WHERE scheme = 'S2' AND note LIKE 'stay%'""",
    "S3 claims on 6+ provider days": """SELECT count(DISTINCT ClaimID) FROM gt JOIN claims ON ClaimID = id
        JOIN (SELECT AttendingPhysician, ClaimStartDt FROM claims GROUP BY 1, 2
              HAVING count(DISTINCT Provider) >= 6) USING (AttendingPhysician, ClaimStartDt)
        WHERE scheme = 'S3'""",
    "S5 ring providers": """SELECT count(*) FROM gt JOIN labels ON Provider = id
        WHERE scheme = 'S5' AND PotentialFraud = 'Yes'""",
}


def verify(con, truth, before) -> bool:
    """Confirm every planted case is really there and nothing else broke."""
    con.execute("CREATE TEMP TABLE gt (scheme VARCHAR, id VARCHAR, note VARCHAR)")
    con.executemany("INSERT INTO gt VALUES (?, ?, ?)", truth)
    one = lambda sql: con.execute(sql).fetchone()[0]
    want = {
        "S1 claims after death": one("SELECT count(*) FROM gt WHERE scheme = 'S1'"),
        "S2 exact duplicates": N_S2_DUPES,
        "S2 overlapping stays": N_S2_OVERLAPS,
        "S3 claims on 6+ provider days": S3_PHYSICIANS * S3_DAYS * S3_PROVIDERS,
        "S5 ring providers": len(RING),
    }
    ok = True

    def show(name, got, expected):
        nonlocal ok
        ok &= got == expected
        print(f"  {'OK  ' if got == expected else 'FAIL'} {name}: {got} (want {expected})")

    print("\n== Planted cases found ==")
    for name, sql in CHECKS.items():
        show(name, one(sql), want[name])
    show("claims after death that we did not plant", one("""SELECT count(*) FROM claims
        JOIN beneficiaries USING (BeneID) WHERE ClaimStartDt > DOD
        AND ClaimID NOT IN (SELECT id FROM gt WHERE scheme = 'S1')"""), 0)
    show("duplicate ClaimIDs", one("SELECT count(*) - count(DISTINCT ClaimID) FROM claims"), 0)
    show("claims without a label", one("SELECT count(*) FROM claims ANTI JOIN labels USING (Provider)"), 0)
    show("claims without a patient",
         one("SELECT count(*) FROM claims ANTI JOIN beneficiaries USING (BeneID)"), 0)
    show("claims outside the real date range", one(f"""SELECT count(*) FROM claims
        WHERE ClaimEndDt > DATE '{before['last']}'"""), 0)

    print("\n== Size ==")
    print(f"  claims: {before['claims']:,} -> {one('SELECT count(*) FROM claims'):,}")
    print("  ring pairs, shared patients:", con.execute("""
        SELECT a.Provider, b.Provider, count(DISTINCT a.BeneID) FROM outpatient a
        JOIN outpatient b ON a.BeneID = b.BeneID AND a.Provider < b.Provider
        WHERE a.Provider LIKE 'PRV_RING%' AND b.Provider LIKE 'PRV_RING%'
        GROUP BY 1, 2 ORDER BY 1, 2""").fetchall())
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", action="store_true")
    args = ap.parse_args()
    start = time.time()
    src, dst = cfg.db_path("original", args.sample), cfg.db_path("injected", args.sample)
    if not src.exists():
        sys.exit(f"ERROR: {src} not found. Run src.ingest first.")
    building = dst.with_suffix(".building")
    shutil.copyfile(src, building)
    con = cfg.connect(building)
    try:
        n, last = con.execute("SELECT count(*), max(ClaimEndDt) FROM claims").fetchone()
        inj = Injector(con)
        con.execute("BEGIN")
        for step in (inj.s1_deceased, inj.s2_duplicates, inj.s2_overlaps,
                     inj.s3_physicians, inj.s5_ring):
            step()
        con.execute("COMMIT")
        ok = verify(con, inj.truth, {"claims": n, "last": last})
        if not ok:
            sys.exit("ERROR: verification failed; the injected database was not saved.")
    except BaseException:
        con.close()
        building.unlink(missing_ok=True)
        raise
    con.close()
    building.replace(dst)

    cfg.OUTPUTS.mkdir(parents=True, exist_ok=True)
    out = cfg.OUTPUTS / f"injected_ground_truth{'_sample' if args.sample else ''}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scheme", "claim_or_provider_id", "note"])
        w.writerows(inj.truth)
    print(f"\nDone: {dst.name} and {out.name} ({len(inj.truth)} rows) "
          f"in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
