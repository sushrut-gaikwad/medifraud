"""Central paths and settings. Everything else imports from here."""
import os
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = Path(os.environ.get("FRAUD_RAW_DIR", DATA / "raw"))
OUTPUTS = DATA / "outputs"
DB_DIR = Path(os.environ.get("FRAUD_DB_DIR", DATA))
TMP = DB_DIR / "duckdb_tmp"

SEED = 42
R004_MIN_PROVIDERS = 4  # providers per physician per day
SAMPLE_PCT = 10  # percent of providers kept by --sample

# Laptop-safe limits (8 GB RAM). Colab can override with env vars.
DUCKDB_MEMORY = os.environ.get("FRAUD_DUCKDB_MEMORY", "2GB")
DUCKDB_THREADS = int(os.environ.get("FRAUD_DUCKDB_THREADS", "2"))


def db_path(dataset: str = "original", sample: bool = False) -> Path:
    """Path of the DuckDB file for a dataset ('original' or 'injected')."""
    name = {"original": "fraud", "injected": "fraud_injected"}[dataset]
    return DB_DIR / f"{name}{'_sample' if sample else ''}.duckdb"


def output_path(name: str, dataset: str, sample: bool = False) -> Path:
    """data/outputs/<stem>_<dataset>[_sample].<ext>, so runs never overwrite each other."""
    stem, ext = name.rsplit(".", 1)
    return OUTPUTS / f"{stem}_{dataset}{'_sample' if sample else ''}.{ext}"


def connect(path: Path, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open DuckDB with a memory cap; it spills to disk when it needs more."""
    TMP.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path), read_only=read_only, config={
        "memory_limit": DUCKDB_MEMORY,
        "threads": DUCKDB_THREADS,
        "temp_directory": str(TMP),
        "preserve_insertion_order": False,
    })
