"""Run the whole project, or any stage of it.

  python -m src.pipeline --all [--sample]                  everything, both datasets
  python -m src.pipeline --all --dataset injected          the analysis stages for one dataset
  python -m src.pipeline --stage graph --dataset original  one stage
Each stage runs in its own process, so its memory is freed before the next one.
"""
import argparse
import os
import subprocess
import sys
import time

from config import settings as cfg

ANALYSIS = ["rules", "features", "graph", "models", "fusion"]
STAGES = ["ingest", "inject", *ANALYSIS, "export"]


def run(stage: str, dataset, sample: bool) -> tuple:
    """Run one stage; stop everything if it fails."""
    module = "export_frontend" if stage == "export" else stage
    cmd = [sys.executable, "-m", f"src.{module}"]
    if dataset:
        cmd += ["--dataset", dataset]
    if sample:
        cmd.append("--sample")
    name = f"{stage}{' ' + dataset if dataset else ''}"
    print(f"\n>>> {name}", flush=True)
    start = time.time()
    code = subprocess.run(cmd, cwd=cfg.ROOT, env={**os.environ, "PYTHONUTF8": "1"}).returncode
    if code:
        sys.exit(f"ERROR: stage '{name}' failed. Fix it, then rerun from that stage.")
    return name, time.time() - start


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--all", action="store_true")
    what.add_argument("--stage", choices=STAGES)
    ap.add_argument("--dataset", choices=["original", "injected"], help="default: both")
    ap.add_argument("--sample", action="store_true")
    args = ap.parse_args()

    datasets = [args.dataset] if args.dataset else ["original", "injected"]
    stages = STAGES if args.all else [args.stage]
    if args.all and args.dataset == "original":
        stages = [s for s in stages if s not in ("inject", "export")]
    jobs = [(s, None) for s in stages if s in ("ingest", "inject")]
    jobs += [(s, d) for d in datasets for s in stages if s in ANALYSIS]
    if "export" in stages and (not args.all or not args.dataset):
        jobs.append(("export", None))  # export needs both datasets

    times = [run(s, d, args.sample) for s, d in jobs]
    print("\n== Timings ==")
    for name, t in times:
        print(f"  {name:20s} {t:6.1f}s")
    print(f"  {'total':20s} {sum(t for _, t in times):6.1f}s")


if __name__ == "__main__":
    main()
