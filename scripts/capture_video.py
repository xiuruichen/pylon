"""Deterministic screen capture of the demo site for the project video (no NFL footage, no logos: only this dashboard).

Usage (Playwright is not a project dependency; it is pulled in only for this script):
    uv run --with playwright playwright install chromium        # once
    uv run --with playwright python scripts/capture_video.py [out_dir]

Serves site/ locally, drives it through a fixed script with fixed waits at 1600x900, records a WebM, converts it to MP4 with ffmpeg when available, and writes
captions.srt from the same timeline. Edit SCENES to change the cut; the captions are factual labels, not narration (the narration is the applicant's own).
"""
import functools
import http.server
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
W, H = 1600, 900

# (tab, seconds on the scene, caption shown while it plays)
SCENES = [
    ("forecast", 14, "Weekly player forecasts: simulated outcome distributions with calibrated ranges"),
    ("games", 14, "Game win probabilities against the Vegas closing line; team ratings with their uncertainty"),
    ("decide", 16, "Fourth-down decision model: expected points of go, field goal and punt (model output, not advice)"),
    ("field", 16, "A simulated drive, play by play"),
    ("record", 16, "Track record: every comparison, including the ones that failed"),
    ("how", 10, "Method and limits"),
]


def srt_time(t: float) -> str:
    h, m, s = int(t // 3600), int(t % 3600 // 60), t % 60
    return f"{h:02d}:{m:02d}:{int(s):02d},{int((s % 1) * 1000):03d}"


def serve(directory: Path):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def act(page, tab: str, secs: float) -> None:
    """Fixed interactions inside a scene; the rest of the time is a still hold."""
    t0 = time.time()
    if tab == "forecast":
        rows = page.locator("#tbl tbody tr")
        for i in (0, 2, 5):
            rows.nth(i).click()
            page.wait_for_timeout(3500)
    elif tab == "games":
        page.wait_for_timeout(5000)
        sel = page.locator("#mgame")
        n = sel.locator("option").count()
        for i in (0, min(3, n - 1), min(6, n - 1)):
            sel.select_option(str(i))
            page.wait_for_timeout(2800)
    elif tab == "decide":
        for ytg, yl in ((4, 45), (1, 35), (8, 25), (3, 70)):
            page.evaluate("([a,b])=>{const y=document.querySelector('#dcy'),l=document.querySelector('#dcl');y.value=a;y.dispatchEvent(new Event('input'));l.value=b;l.dispatchEvent(new Event('input'))}", [ytg, yl])
            page.wait_for_timeout(3800)
    elif tab == "record":
        for y in (0, 500, 1100, 1700):
            page.evaluate("(y)=>{const e=document.querySelector('#record');e.scrollTo({top:y,behavior:'smooth'})}", y)
            page.wait_for_timeout(3600)
    rest = secs - (time.time() - t0)
    if rest > 0:
        page.wait_for_timeout(int(rest * 1000))


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    httpd = serve(ROOT / "site")
    url = f"http://127.0.0.1:{httpd.server_address[1]}/index.html"
    timeline, caps = [], []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": W, "height": H}, record_video_dir=str(out / "raw"), record_video_size={"width": W, "height": H})
        page = ctx.new_page()
        page.goto(url)
        page.wait_for_timeout(1500)
        t_start = time.time()
        for tab, secs, caption in SCENES:
            page.click(f'button[data-v="{tab}"]')
            a = time.time() - t_start
            act(page, tab, secs)
            b = time.time() - t_start
            timeline.append({"tab": tab, "start": round(a, 2), "end": round(b, 2)})
            caps.append((a, b, caption))
        video = page.video
        ctx.close()
        path = Path(video.path())
        browser.close()
    httpd.shutdown()
    webm = out / "pylon_demo.webm"
    shutil.move(str(path), webm)
    shutil.rmtree(out / "raw", ignore_errors=True)
    (out / "captions.srt").write_text("\n".join(f"{i + 1}\n{srt_time(a + 1.5)} --> {srt_time(b + 1.5)}\n{c}\n" for i, (a, b, c) in enumerate(caps)), encoding="utf-8")
    (out / "timeline.json").write_text(json.dumps(timeline, indent=1), encoding="utf-8")
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(webm), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "30", str(out / "pylon_demo.mp4")], check=True)
    print("wrote", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "video_capture")
