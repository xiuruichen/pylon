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
    # Extra views reuse the old dashboard's builders, so both front ends show the same numbers.
    from nflml.dashboard_build import games_view, track_record
    extras = {"record": track_record(), "games": games_view()}
    rat = SRC / "ratings.json"
    if extras["games"] is not None:
        extras["games"]["ratings"] = json.loads(rat.read_text(encoding="utf-8")) if rat.exists() else None
    for name, val in extras.items():
        path = OUT / f"{name}.json"
        if val is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(json.dumps(val, separators=(",", ":"), default=float), encoding="utf-8")
    for name in ("decisions",):
        if (SRC / f"{name}.json").exists():
            shutil.copyfile(SRC / f"{name}.json", OUT / f"{name}.json")
    drives = {}
    for p in sorted(SRC.glob("drives_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        drives[f"{d['season']}-{d['week']}-{d.get('model_version') or 'stacker-v1'}"] = d
    (OUT / "drives.json").write_text(json.dumps(drives, separators=(",", ":"), default=float), encoding="utf-8")
    index = {"forecasts": sorted(items, key=lambda i: (i["replay"], i["season"], i["week"])), "has_prospects": (SRC / "prospects.json").exists(),
             "has": sorted(n for n in ("record", "games", "decisions", "drives") if (OUT / f"{n}.json").exists())}
    (OUT / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return index
