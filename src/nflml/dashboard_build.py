"""Inline the newest forecast JSON into dashboard/index.html -> dashboard/dist/index.html (standalone, no server)."""
import json

from nflml.config import ROOT


def build() -> str:
    data = sorted((ROOT / "dashboard" / "data").glob("forecast_*.json"))[-1]
    html = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")
    payload = json.dumps(json.loads(data.read_text()), separators=(",", ":")).replace("</", "<\/")
    out = ROOT / "dashboard" / "dist" / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.replace("/*__DATA__*/null", payload), encoding="utf-8")
    return str(out)
