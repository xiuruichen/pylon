"""Build the README visuals: the logo and an animated snapshot of the dashboard.

    uv run python scripts/make_readme_assets.py

Logo: the word PYLON in rounded square tiles, with a field-goal post standing in for the Y. Snapshot: three real dashboard views (forecast, games vs Vegas, a pulsing
drive field) from `dashboard/dist/index.html?clean=1`, with rounded transparent corners. See docs/img/README.md for the capture. Nothing is mocked.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"
BG, EDGE = (11, 11, 13), (35, 35, 44)
INK, POST = (236, 236, 241), (255, 200, 87)

# 5x7 block letters; the Y is a field-goal post (two uprights, crossbar, stem)
GLYPHS = {
    "P": ["XXXX.", "X...X", "X...X", "XXXX.", "X....", "X....", "X...."],
    "Y": ["X...X", "X...X", "X...X", "XXXXX", "..X..", "..X..", "..X.."],
    "L": ["X....", "X....", "X....", "X....", "X....", "X....", "XXXXX"],
    "O": [".XXX.", "X...X", "X...X", "X...X", "X...X", "X...X", ".XXX."],
    "N": ["X...X", "XX..X", "X.X.X", "X.X.X", "X..XX", "X...X", "X...X"],
}


def logo(path: Path, pitch: int = 34, ss: int = 3):
    word, pad = "PYLON", 78
    cols, rows = len(word) * 6 - 1, 7
    w, h = cols * pitch + 2 * pad, rows * pitch + 2 * pad
    big = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    d.rounded_rectangle([0, 0, w * ss - 1, h * ss - 1], radius=56 * ss, fill=BG, outline=EDGE, width=2 * ss)
    tile, gap = pitch * ss, 3 * ss
    for i, ch in enumerate(word):
        for r, row in enumerate(GLYPHS[ch]):
            for k, c in enumerate(row):
                if c == "X":
                    x = (pad + (i * 6 + k) * pitch) * ss
                    y = (pad + r * pitch) * ss
                    d.rounded_rectangle([x + gap // 2, y + gap // 2, x + tile - gap // 2, y + tile - gap // 2], radius=8 * ss, fill=POST if ch == "Y" else INK)
    big.resize((w, h), Image.LANCZOS).save(path, optimize=True)


def rounded(im: Image.Image, radius: int, ss: int = 3) -> Image.Image:
    mask = Image.new("L", (im.width * ss, im.height * ss), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, mask.width - 1, mask.height - 1], radius=radius * ss, fill=255)
    return mask.resize(im.size, Image.LANCZOS)


def to_frame(path: Path, width: int, radius: int) -> Image.Image:
    im = Image.open(path).convert("RGB")
    im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    mask = rounded(im, radius)
    q = im.quantize(colors=127, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q.paste(127, mask=ImageOps.invert(mask).point(lambda v: 255 if v > 127 else 0))     # index 127 = transparent: the rounded corners
    return q


def snapshot_gif(frames_dir: Path, path: Path, width: int = 900, radius: int = 26, hold_ms: int = 3000, pulse_ms: int = 100):
    slides = [frames_dir / "s1_forecast.png", frames_dir / "s2_games.png"]
    pulse = sorted((frames_dir / "field").glob("f*.png"))
    frames = [to_frame(p, width, radius) for p in slides] + [to_frame(p, width, radius) for p in pulse]
    durations = [hold_ms] * len(slides) + [pulse_ms] * len(pulse)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, transparency=127, disposal=2)
    return len(frames), path.stat().st_size / 1e6


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    logo(OUT / "logo.png")
    n, mb = snapshot_gif(ROOT / ".frames", OUT / "snapshot.gif")
    print(f"logo.png written; snapshot.gif: {n} frames, {mb:.2f} MB")
