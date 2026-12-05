# README images

`logo.png` and `snapshot.gif` are built by `scripts/make_readme_assets.py`.

The snapshot is three real views of the dashboard in its minimal mode: build it (`uv run nflml build-dashboard`), open `dashboard/dist/index.html?clean=1` in a 1100x780 viewport,
and capture (clip x 16, y 92, 1068x640) the Forecast tab (`s1_forecast.png`), the Games tab (`s2_games.png`) and 32 frames of the Field tab, 100 ms apart, where the clusters pulse
(`field/f000.png` ...) into `.frames/` (git-ignored). The script quantizes them into one GIF with rounded transparent corners. The minimal mode (`?clean`) hides the games column, search,
notes, lattice, yard numerals, defenders, trails and labels.
