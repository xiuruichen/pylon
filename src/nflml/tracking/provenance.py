"""Run provenance: git sha, dirty flag, and raw-data hashes, stamped into every result file."""
import json
import subprocess

from nflml.config import settings


def stamp() -> dict:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "tests"], capture_output=True, text=True).stdout.strip())
    except Exception:
        sha, dirty = "unknown", True
    mf = settings.raw_dir / "manifest.json"
    data = {k: v["sha256"] for k, v in json.loads(mf.read_text()).items()} if mf.exists() else {}
    return {"git_sha": sha, "git_dirty": dirty, "data_sha256": data}
