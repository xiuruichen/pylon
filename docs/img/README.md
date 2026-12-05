# README images

`logo.png` and `snapshot.gif` are built by `scripts/make_readme_assets.py`.

The snapshot is the real dashboard in its minimal view: build it (`uv run nflml build-dashboard`), open `dashboard/dist/index.html?clean=1`, open the Field tab, and capture one
pulse loop (32 frames, 100 ms apart) into `.frames/` (git-ignored); the script quantizes them into the GIF. The minimal view (`?clean`) hides the lattice, yard numerals,
defenders, trails and labels and keeps the scoreboard, formation and expected-points curve.
