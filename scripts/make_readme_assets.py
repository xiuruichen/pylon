"""Build the README visuals as small animated SVGs: the logo and a stripped-down snapshot of the dashboard.

    uv run python scripts/make_readme_assets.py

Both are drawn from real data (the archived Week 13 forecast and the simulated drives), not mocked. Motion is only a slow pulse.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"
BG, PANEL, LINE, INK, DIM = "#0b0b0d", "#101013", "#23232c", "#ececf1", "#8b8b98"
PURPLE, TEAL, YELLOW, PINK, BLUE = "#8b7bff", "#2ee6c2", "#ffc857", "#ff7ac6", "#4aa8ff"
CIN, CLE = "#ff6a1a", "#c9a27c"
FONT = "ui-monospace, 'SFMono-Regular', 'Cascadia Mono', Menlo, Consolas, monospace"
EASE = 'calcMode="spline" keyTimes="0;0.5;1" keySplines="0.45 0 0.55 1;0.45 0 0.55 1"'


def pulse(attr: str, a, b, dur: float = 3.2, begin: float = 0.0) -> str:
    return f'<animate attributeName="{attr}" values="{a};{b};{a}" dur="{dur}s" begin="{begin}s" repeatCount="indefinite" {EASE}/>'


# ------------------------------------------------------------------ logo: a pixel pylon (post, offset stripe, pulsing cap) + wordmark
PYLON_PIXELS = [   # (col, row, colour); the post is 3 wide, one stripe pixel sits off to the side like the status glyphs it is modelled on
    (1, 0, "cap"), (2, 0, "cap"), (3, 0, "cap"),
    (1, 1, PURPLE), (2, 1, PURPLE), (3, 1, PURPLE),
    (1, 2, PURPLE), (2, 2, PURPLE), (3, 2, PURPLE),
    (1, 3, YELLOW), (2, 3, YELLOW), (3, 3, YELLOW),
    (1, 4, PURPLE), (2, 4, PURPLE), (3, 4, PURPLE),
    (1, 5, PURPLE), (2, 5, PURPLE), (3, 5, PURPLE),
    (0, 6, "#3a3a45"), (1, 6, "#3a3a45"), (2, 6, "#3a3a45"), (3, 6, "#3a3a45"), (4, 6, "#3a3a45"),
    (4, 3, PINK),
]


def pylon_icon(cell: float, x: float, y: float) -> str:
    out = []
    for c, r, col in PYLON_PIXELS:
        if col == "cap":
            out.append(f'<rect x="{x + c * cell}" y="{y + r * cell}" width="{cell}" height="{cell}" fill="{TEAL}">{pulse("opacity", 0.45, 1, 2.8)}</rect>')
        else:
            out.append(f'<rect x="{x + c * cell}" y="{y + r * cell}" width="{cell}" height="{cell}" fill="{col}"/>')
    return "".join(out)


def logo(path: Path):
    w, h, cell = 340, 110, 11
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="Pylon" shape-rendering="crispEdges">
<rect width="{w}" height="{h}" rx="22" fill="{BG}"/>
{pylon_icon(cell, 36, 17)}
<text x="116" y="69" font-family="{FONT}" font-size="40" font-weight="600" fill="{INK}" letter-spacing="1">Pylon</text>
</svg>'''
    path.write_text(svg, encoding="utf-8")


# ------------------------------------------------------------------ dashboard snapshot: scoreboard, formation, expected-points curve
def load():
    fc = json.loads((ROOT / "forecasts" / "live" / "forecast_2026_w13_stacker-v2.json").read_text(encoding="utf-8"))
    dr = json.loads((ROOT / "dashboard" / "data" / "drives_2026_w13_stacker-v2.json").read_text(encoding="utf-8"))
    return fc, dr


def snapshot(path: Path, team: str = "CIN"):
    fc, dr = load()
    g = next(x for x in fc["games"] if team in (x["home"], x["away"]))
    away = g["away"] == team
    me, opp = (g["away"], g["home"]) if away else (g["home"], g["away"])
    my_pts, opp_pts = (g["pts_away"], g["pts_home"]) if away else (g["pts_home"], g["pts_away"])
    p_me = 1 - g["p_home_win"] if away else g["p_home_win"]
    ps = [p for p in fc["players"] if p["team"] == team]
    off = dr["offenses"][team]
    touch = {t["id"]: t["tgt"] + t["car"] for t in off["touches"]}
    qb = max((p for p in ps if p["pos"] == "QB"), key=lambda p: p["expected"])
    rbs = sorted((p for p in ps if p["pos"] == "RB" and touch.get(p["id"], 0) >= 0.05), key=lambda p: -touch[p["id"]])[:2]
    wrs = sorted((p for p in ps if p["pos"] == "WR" and touch.get(p["id"], 0) >= 0.05), key=lambda p: -touch[p["id"]])[:4]
    drive = next(d for d in off["samples"] if d["result"] == "TD" and 7 <= len(d["plays"]) <= 10)
    eps = [p["ep"] for p in drive["plays"]] + [drive["pts"]]

    W, H = 960, 540
    fx0, fx1, los = 120, 840, 290
    X = lambda u: fx0 + u * (fx1 - fx0)
    Y = lambda yd: los - yd * 12
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="Pylon dashboard snapshot">',
         f'<rect width="{W}" height="{H}" rx="26" fill="{BG}"/><rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="26" fill="none" stroke="{LINE}"/>']
    # scoreboard
    s.append(f'<text x="64" y="84" font-family="{FONT}" font-size="20" letter-spacing="3" fill="{CIN}">{me}</text>'
             f'<text x="64" y="140" font-family="{FONT}" font-size="58" font-weight="600" fill="{INK}">{my_pts:.1f}</text>'
             f'<text x="{W - 64}" y="84" text-anchor="end" font-family="{FONT}" font-size="20" letter-spacing="3" fill="{CLE}">{opp}</text>'
             f'<text x="{W - 64}" y="140" text-anchor="end" font-family="{FONT}" font-size="58" font-weight="600" fill="{INK}">{opp_pts:.1f}</text>')
    bw = 200
    s.append(f'<rect x="{W / 2 - bw / 2}" y="100" width="{bw * p_me:.1f}" height="4" rx="2" fill="{CIN}"/>'
             f'<rect x="{W / 2 - bw / 2 + bw * p_me:.1f}" y="100" width="{bw * (1 - p_me):.1f}" height="4" rx="2" fill="{CLE}" opacity=".8"/>'
             f'<text x="{W / 2}" y="128" text-anchor="middle" font-family="{FONT}" font-size="13" fill="{DIM}">{p_me * 100:.0f}% win (simulated)</text>')
    # field: two lines and the formation
    s.append(f'<line x1="{fx0 - 30}" x2="{fx1 + 30}" y1="{los}" y2="{los}" stroke="{BLUE}" stroke-width="1.5" stroke-dasharray="2 7" stroke-linecap="round" opacity=".8"/>'
             f'<line x1="{fx0 - 30}" x2="{fx1 + 30}" y1="{los - 110}" y2="{los - 110}" stroke="{YELLOW}" stroke-width="1.5" stroke-dasharray="2 7" stroke-linecap="round" opacity=".7"/>')
    slots_wr = [(.07, 0), (.93, 0), (.25, -1), (.75, -1)]
    slots_rb = [(.585, -6), (.415, -6.5)]
    nodes = [(qb, .5, -5, 0.13)]
    nodes += [(p, *slots_rb[i], max(p.get("carry_share") or 0, p.get("tgt_share") or 0)) for i, p in enumerate(rbs)]
    nodes += [(p, *slots_wr[i], p.get("tgt_share") or 0) for i, p in enumerate(wrs)]
    for k, (p, u, yd, share) in enumerate(nodes):
        r = 8 + 20 * math.sqrt(min(0.4, share) / 0.4)
        a = 0.35 + 0.65 * p["p_active"]          # brightness = learned chance he plays
        cx, cy = X(u), Y(yd)
        b = (k * 0.37) % 3.2
        s.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="none" stroke="{CIN}" stroke-width="1.5" opacity="0">{pulse("r", f"{r:.1f}", f"{r * 1.9:.1f}", 3.2, b)}'
                 f'<animate attributeName="opacity" values="0.5;0;0.5" dur="3.2s" begin="{b}s" repeatCount="indefinite" {EASE}/></circle>')
        s.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{CIN}" opacity="{a:.2f}">{pulse("opacity", f"{a * .72:.2f}", f"{a:.2f}", 3.2, b)}</circle>'
                 f'<text x="{cx:.1f}" y="{cy + 4:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="{BG}">{p["pos"]}</text>')
    s.append(f'<text x="{fx0 - 30}" y="{los - 8}" font-family="{FONT}" font-size="11" fill="{DIM}">LOS</text>'
             f'<text x="{fx0 - 30}" y="{los - 118}" font-family="{FONT}" font-size="11" fill="{DIM}">1ST DOWN</text>')
    # expected-points curve of the drive
    cx0, cx1, cy0, cy1 = 120, 840, 508, 436
    ymax = max(3.5, max(eps) * 1.15)
    pts = [(cx0 + i / (len(eps) - 1) * (cx1 - cx0), cy0 - e / ymax * (cy0 - cy1)) for i, e in enumerate(eps)]
    s.append(f'<text x="{cx0}" y="{cy1 - 14}" font-family="{FONT}" font-size="11" letter-spacing="1" fill="{DIM}">EXPECTED DRIVE POINTS</text>'
             f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{CIN}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>')
    ex, ey = pts[-1]
    s.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="5" fill="{INK}">{pulse("r", "4", "7", 3.2)}</circle>'
             f'<text x="{cx1}" y="{cy1 - 14}" text-anchor="end" font-family="{FONT}" font-size="12" fill="{INK}">drive: touchdown (simulated)</text>')
    s.append("</svg>")
    path.write_text("".join(s), encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    logo(OUT / "logo.svg")
    snapshot(OUT / "snapshot.svg")
    print("logo.svg, snapshot.svg written")
