"""Build the README visuals: a minimal dot-matrix logo and a calm animated snapshot of the dashboard.

    uv run python scripts/make_readme_assets.py

The snapshot frames come from the real dashboard in its minimal view (`dashboard/dist/index.html?clean=1`: scoreboard, formation, expected-points curve,
a slow pulse): see docs/img/README.md for how they are captured. Nothing is mocked.
"""
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"
BG = (9, 9, 11)
PALETTE = [(139, 123, 255), (46, 230, 194), (255, 200, 87), (74, 168, 255), (255, 122, 198)]   # P purple, Y teal, L yellow, O blue, N pink

# 5x5 LED glyphs (rows top to bottom, 5 bits each), the same table as the dashboard scoreboard
GL = {"P": [30, 17, 30, 16, 16], "Y": [17, 10, 4, 4, 4], "L": [16, 16, 16, 16, 31], "O": [14, 17, 17, 17, 14], "N": [17, 25, 21, 19, 17]}


def logo(path: Path, cell: int = 22, w: int = 900, h: int = 230):
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    word = "PYLON"
    total = (len(word) * 6 - 1) * cell
    x0, y0 = (w - total) // 2, (h - 5 * cell) // 2
    for i, ch in enumerate(word):
        for r in range(5):
            for k in range(5):
                if (GL[ch][r] >> (4 - k)) & 1:
                    cx, cy = x0 + (i * 6 + k) * cell + cell // 2, y0 + r * cell + cell // 2
                    rad = cell * 0.43
                    d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=PALETTE[i])
    im.save(path, optimize=True)


def snapshot_gif(frames_dir: Path, path: Path, width: int = 760, ms: int = 100, colors: int = 96):
    files = sorted(frames_dir.glob("f*.png"))
    if not files:
        raise SystemExit(f"no frames in {frames_dir}")
    frames = []
    for f in files:
        im = Image.open(f).convert("RGB")
        im = im.crop((0, 0, im.width, int(im.height * 0.92)))      # drop the empty strip below the formation
        frames.append(im.resize((width, round(im.height * width / im.width)), Image.LANCZOS).quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0, optimize=True, disposal=1)
    return len(frames), path.stat().st_size / 1e6


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    logo(OUT / "logo.png")
    n, mb = snapshot_gif(ROOT / ".frames", OUT / "snapshot.gif")
    print(f"logo.png written; snapshot.gif: {n} frames, {mb:.2f} MB")
