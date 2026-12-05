"""Build the README visuals: a dot-matrix banner and the animated Field GIF (from frames captured of the dashboard in .frames/).

    uv run python scripts/make_readme_assets.py

The frames are produced by driving the real dashboard (nothing is mocked): see docs/img/README.md.
"""
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"
BG, DOT_OFF = (9, 9, 11), (35, 35, 44)
PALETTE = [(139, 123, 255), (46, 230, 194), (255, 122, 198), (255, 200, 87), (74, 168, 255)]   # purple, teal, pink, yellow, blue: the dashboard's accents

# 5x5 LED glyphs (rows top to bottom, 5 bits each), same table as the dashboard scoreboard
GL = {" ": [0, 0, 0, 0, 0], "A": [14, 17, 31, 17, 17], "B": [30, 17, 30, 17, 30], "C": [15, 16, 16, 16, 15], "D": [30, 17, 17, 17, 30], "E": [31, 16, 30, 16, 31],
      "F": [31, 16, 30, 16, 16], "G": [15, 16, 19, 17, 15], "H": [17, 17, 31, 17, 17], "I": [31, 4, 4, 4, 31], "J": [7, 2, 2, 18, 12], "K": [17, 18, 28, 18, 17],
      "L": [16, 16, 16, 16, 31], "M": [17, 27, 21, 17, 17], "N": [17, 25, 21, 19, 17], "O": [14, 17, 17, 17, 14], "P": [30, 17, 30, 16, 16], "Q": [14, 17, 21, 18, 13],
      "R": [30, 17, 30, 18, 17], "S": [15, 16, 14, 1, 30], "T": [31, 4, 4, 4, 4], "U": [17, 17, 17, 17, 14], "V": [17, 17, 17, 10, 4], "W": [17, 17, 21, 27, 17],
      "X": [17, 10, 4, 10, 17], "Y": [17, 10, 4, 4, 4], "Z": [31, 2, 4, 8, 31], "-": [0, 0, 31, 0, 0], ".": [0, 0, 0, 0, 4]}


def led_text(d: ImageDraw.ImageDraw, text: str, x: int, y: int, cell: int, colors, lit_r: float = 0.42, unlit=True):
    col = 0
    for ch in text:
        g = GL.get(ch, GL[" "])
        for r in range(5):
            for k in range(5):
                on = (g[r] >> (4 - k)) & 1
                if not on and not unlit:
                    continue
                cx, cy = x + (col + k) * cell + cell // 2, y + r * cell + cell // 2
                c = colors(col + k) if on else DOT_OFF
                rad = cell * (lit_r if on else 0.2)
                d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=c)
        col += 6


def banner(path: Path, w: int = 1600, h: int = 360):
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    for gx in range(14, w, 28):                       # the dashboard's faint dot grid
        for gy in range(14, h, 28):
            d.ellipse([gx - 1.2, gy - 1.2, gx + 1.2, gy + 1.2], fill=(26, 26, 33))
    by_letter = lambda i: PALETTE[[0, 1, 3, 4, 2][min(i // 6, 4)]]   # P purple, Y teal, L yellow, O blue, N pink
    led_text(d, "PYLON", 110, 56, 24, by_letter)
    led_text(d, "CALIBRATED NFL FORECASTING", 110, 232, 8, lambda i: (150, 150, 165), unlit=False)
    # a drive strip: yard ticks and play segments, like the dashboard ribbon
    yb = 318
    for q in range(0, 101):
        x = 110 + q * 13.6
        r = 3.4 if q % 10 == 0 else 1.8 if q % 5 == 0 else 1.1
        d.ellipse([x - r, yb - r, x + r, yb + r], fill=(120, 124, 140) if q % 5 == 0 else (60, 62, 72))
    for a, b, c in [(14, 31, PALETTE[1]), (31, 38, PALETTE[1]), (38, 63, PALETTE[1]), (63, 71, PALETTE[3]), (71, 100, PALETTE[1])]:
        for q in range(int(a * 4), int(b * 4)):
            x = 110 + q / 4 * 13.6
            d.ellipse([x - 2.2, yb - 2.2, x + 2.2, yb + 2.2], fill=c)
    im.save(path, optimize=True)


def field_gif(frames_dir: Path, path: Path, width: int = 700, ms: int = 100, hold_ms: int = 1800, colors: int = 128):
    files = sorted(frames_dir.glob("f*.png"))
    if not files:
        raise SystemExit(f"no frames in {frames_dir}")
    frames = []
    for f in files:
        im = Image.open(f).convert("RGB")
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    durations = [ms] * len(frames)
    durations[-1] = hold_ms
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True, disposal=1)
    return len(frames), path.stat().st_size / 1e6


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    banner(OUT / "banner.png")
    n, mb = field_gif(ROOT / ".frames", OUT / "field.gif")
    print(f"banner.png written; field.gif: {n} frames, {mb:.2f} MB")
