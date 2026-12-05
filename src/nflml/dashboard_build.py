"""Inline the newest forecast JSON into dashboard/index.html -> dashboard/dist/index.html (standalone, no server)."""
import json
import re

from nflml.config import ROOT


def build() -> str:
    data = sorted((ROOT / "dashboard" / "data").glob("forecast_*.json"))[-1]
    html = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")
    payload = json.dumps(json.loads(data.read_text()), separators=(",", ":")).replace("</", "<\\/")
    out = ROOT / "dashboard" / "dist" / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.replace("/*__DATA__*/null", payload), encoding="utf-8")
    return str(out)


def build_artifact() -> str:
    """Page-body variant for publishing as an artifact (no doctype/html/head/body wrapper)."""
    full = (ROOT / "dashboard" / "dist" / "index.html").read_text(encoding="utf-8")
    style = re.search(r"<style>.*?</style>", full, re.S).group(0)
    body = re.search(r"<body>(.*)</body>", full, re.S).group(1)
    head = "<title>NFLML Forecast</title>\n" + '<meta name="claude:viewport-fit-sides" content="cover">\n'
    out = ROOT / "dashboard" / "dist" / "artifact.html"
    out.write_text(head + style + "\n" + body, encoding="utf-8")
    return str(out)
