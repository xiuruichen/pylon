"""Stage the Pylon forecast record as a Kaggle dataset folder (immutable forecast archives with their SHA-256 sums, plus the key result files).

Usage: uv run python scripts/stage_kaggle_dataset.py [out_dir]
Then:  uv run kaggle datasets create -p <out_dir>      (private by default; make it public on the site when ready)
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "kaggle" / "forecast_record"


def stage(out: Path) -> Path:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for sub in ("live", "games", "replay"):
        shutil.copytree(ROOT / "forecasts" / sub, out / "forecasts" / sub)
    res = out / "results"
    res.mkdir()
    for f in ("final_test_2022_2025.json", "final_preregistration_2026.json", "bayes_ratings.json", "decisions_mdp.json"):
        shutil.copy(ROOT / "docs" / "results" / f, res / f)
    for f in ("dataset-metadata.json", "README.md"):
        shutil.copy(META / f, out / f)
    return out


if __name__ == "__main__":
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "kaggle_stage" / "forecast_record"
    print(stage(dest))
