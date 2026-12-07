"""Zip src/, config/ and requirements.txt into colab/colab_bundle.zip (no raw data).

Run:  python scripts/make_colab_bundle.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "colab" / "colab_bundle.zip"


def main() -> None:
    files = [ROOT / "requirements.txt"]
    for folder in ("src", "config"):
        files += sorted((ROOT / folder).rglob("*.py"))
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT).as_posix())
    print(f"Wrote {OUT.relative_to(ROOT).as_posix()}: {len(files)} files, "
          f"{OUT.stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
