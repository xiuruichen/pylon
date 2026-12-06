"""Export forecast/prospect JSON for the Pylon web UI (web/public/data). Copies only; never edits an archived file."""
import hashlib
import json
import shutil

from nflml.config import ROOT

SRC = ROOT / "dashboard" / "data"
OUT = ROOT / "web" / "public" / "data"


def export_web() -> dict:
    (OUT / "forecasts").mkdir(parents=True, exist_ok=True)
    items = []
    for f in sorted(SRC.glob("forecast_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("model_version") is None:   # the v1 file predates model versioning; the UI shows versioned forecasts only
            continue
        dest = OUT / "forecasts" / f.name
        shutil.copyfile(f, dest)
        items.append({"file": f"forecasts/{f.name}", "season": d["season"], "week": d["week"], "model_version": d["model_version"],
                      "replay": bool(d.get("replay")), "n_players": len(d["players"]), "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                      "generated_at": d.get("generated_at")})
    if (SRC / "prospects.json").exists():
        shutil.copyfile(SRC / "prospects.json", OUT / "prospects.json")
    index = {"forecasts": sorted(items, key=lambda i: (i["replay"], i["season"], i["week"])), "has_prospects": (SRC / "prospects.json").exists()}
    (OUT / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return index
