"""Unpack results.zip from Colab into this project and check it.

Run:  python scripts/import_colab_results.py      (results.zip in the project root)
Everything is checked in a temporary folder first; nothing is replaced unless all checks pass.
"""
import csv
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PER_DATASET = ["rule_hits.parquet", "rule_providers.parquet", "features.parquet",
               "graph_features.parquet", "graph_edges.parquet", "communities.parquet", "rings.parquet",
               "subgraph.json", "scores.parquet", "reasons.json", "metrics.json",
               "risk.parquet", "reason_codes.json"]
SITE = ["summary.json", "providers.json", "network.json", "ablation.json", "schemes.json",
        "results.json", "rings.json"]
PROVIDERS = {"original": 5_410, "injected": 5_414}
FRAUD = {"original": 506, "injected": 510}
RING = [f"PRV_RING_{i}" for i in range(1, 5)]
failures = 0


def check(ok, text) -> None:
    global failures
    failures += not ok
    print(f"  {'✅' if ok else '❌'} {text}")


def check_files(tmp: Path) -> None:
    print("\nFiles:")
    out, site = tmp / "data" / "outputs", tmp / "frontend" / "data"
    paths = [out / "injected_ground_truth.csv"] + [site / n for n in SITE]
    for ds in PROVIDERS:
        paths += [out / f"{n.rsplit('.', 1)[0]}_{ds}.{n.rsplit('.', 1)[1]}" for n in PER_DATASET]
    for p in paths:
        check(p.is_file() and p.stat().st_size > 0, p.relative_to(tmp).as_posix())
    n = len(list((site / "providers").glob("*.json")))
    check(n >= 500, f"provider pages: {n} (want 500 or more)")


def check_content(tmp: Path) -> None:
    print("\nContent:")
    out, site = tmp / "data" / "outputs", tmp / "frontend" / "data"
    for ds, want in PROVIDERS.items():
        for name in ("features", "risk", "scores"):
            df = pd.read_parquet(out / f"{name}_{ds}.parquet", columns=["Provider", "label"])
            check(len(df) == want == df["Provider"].nunique(), f"{name}_{ds}: {len(df):,} providers (want {want:,})")
            check(df["label"].sum() == FRAUD[ds], f"{name}_{ds}: {df['label'].sum()} labelled fraud (want {FRAUD[ds]})")
        for name in ("rule_hits", "graph_edges"):
            n = len(pd.read_parquet(out / f"{name}_{ds}.parquet"))
            check(n > 0, f"{name}_{ds}: {n:,} rows")
        risk = pd.read_parquet(out / f"risk_{ds}.parquet")["risk"]
        check(risk.between(0, 100).all(), f"risk_{ds}: all scores are 0-100")
    with open(out / "injected_ground_truth.csv", encoding="utf-8") as f:
        schemes = {r["scheme"] for r in csv.DictReader(f)}
    check(schemes == {"S1", "S2", "S3", "S5"}, f"ground truth schemes: {sorted(schemes)}")
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))
    for p in site.rglob("*.json"):
        load(p)
    summary, net = load(site / "summary.json"), load(site / "network.json")
    check(not summary["sample"], "website data comes from the full run, not the sample")
    check(summary["providers_scanned"] == PROVIDERS["injected"], f"providers scanned: {summary['providers_scanned']:,}")
    check(len(load(site / "providers.json")) == PROVIDERS["injected"], "queue lists every provider")
    ids = {n["id"] for n in net["nodes"]}
    check(0 < len(ids) <= 400, f"network: {len(ids)} nodes (limit 400)")
    check(set(RING) <= ids, "network contains all 4 ring providers")
    check(all((site / "providers" / f"{r}.json").is_file() for r in RING), "ring providers have pages")


def install(tmp: Path) -> None:
    """Outputs are added (local sample files stay); website data is replaced."""
    shutil.copytree(tmp / "data" / "outputs", ROOT / "data" / "outputs", dirs_exist_ok=True)
    site, new = ROOT / "frontend" / "data", ROOT / "frontend" / "data_new"
    shutil.rmtree(new, ignore_errors=True)
    shutil.copytree(tmp / "frontend" / "data", new)
    shutil.rmtree(site, ignore_errors=True)
    new.replace(site)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    src = ROOT / "results.zip"
    if not src.is_file():
        sys.exit(f"❌ {src} not found. Put results.zip in the project root folder.")
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d).resolve()
        try:
            with zipfile.ZipFile(src) as z:
                bad = [n for n in z.namelist() if not (tmp / n).resolve().is_relative_to(tmp)
                       or not n.startswith(("data/outputs/", "frontend/data/"))]
                if bad:
                    sys.exit(f"❌ unexpected paths in results.zip: {bad[:3]}")
                z.extractall(tmp)
        except zipfile.BadZipFile:
            sys.exit("❌ results.zip is damaged. Download it again.")
        check_files(tmp)
        if not failures:
            check_content(tmp)
        if failures:
            sys.exit(f"\n❌ {failures} check(s) failed. Nothing was imported.")
        install(tmp)
    print("\n✅ All checks passed. Results imported.")


if __name__ == "__main__":
    main()
