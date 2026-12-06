# Pylon web UI

React 19 + TypeScript + three.js (react-three-fiber), Vite, Tailwind. Reads forecast JSON exported by the Python side. Dark only.

```
uv run nflml export-web      # forecasts, prospects, games, record, decisions and drives into web/public/data (index.json lists them)
cd web && npm install
npm run dev                  # http://localhost:5173
npm test                     # distribution, lineup, drive and calibration math (vitest)
npm run build                # static site in dist/ (relative paths, works under /pylon/)
bash ../scripts/build_demo.sh   # builds dist/ into ../site/ and keeps the classic dashboard at ../site/classic/
```

Set `VITE_DATA_URL` to read the data from another origin. Add `?3d=0` to a route (for example `#/forecast?3d=0`) to force the flat versions, or `?3d=1` to force 3D.

## Screens (hash routes; press `/` or Ctrl+K to jump anywhere)
- **Forecast** `#/forecast`, `#/player/<id>`: player list ranked by expected points; the Outcome Field (unconditional distribution: leftmost column = does not play; brightness = conformal bands 50 / 80 / 90%; move across it for the chance of reaching a score); copy link; save a PNG card; a first-run walkthrough (replay with "how to read this").
- **Compare** `#/compare?p=<id>&p=<id>`: up to three players overlaid, a shared threshold, a start/sit line from the stored numbers, and the chance each scores more than another (independence assumed, stated on screen).
- **Lineup** `#/lineup`: QB, 2 RB, 2 WR, FLEX; the lineup total distribution (convolution of the players' stored distributions, independence assumed) and the chance of reaching a target.
- **Games**: model against the Vegas line for the week, the Matchup panel (ratings with posterior uncertainty as soft dot clouds), and the walk-forward log loss tables.
- **Decide**: fourth-down value surface (3D, or a flat grid you can tap), the model's pick with the three choices' expected points, and a simulated drive replay (outcome drawn from the model's outcome rates; the path is illustrative).
- **Record**: calibration landscape of the play probabilities (3D or flat), interval coverage, the accuracy ladder, locked test, mock-live replay, live record, what is not demonstrated, and how a forecast is made.
- **Prospects**: similarity map of draft prospects by position, comps, and the backtest finding.

Every number on screen comes from the exported JSON; the model-output screens carry a "model output, not advice" label.

## Structure
- `src/lib/dist.ts` distribution math (`pmf`, `pBeats`, `lineupPmf`, ...), `drive.ts`, `decide.ts`, `calibration.ts`, `card.ts` (PNG card on a 2D canvas, never reads WebGL back), `capability.ts` (WebGL, reduced motion, low power, `haptic()`), `spring.ts`, `data.ts` (zod schemas for every JSON file).
- `src/three/` the 3D scenes (loaded lazily; each has a flat SVG twin in `src/components/FieldFlat.tsx` or inside its screen). Weak devices and reduced-motion users get the flat twins with the same data.
- Phones get a short vibration on key taps where the browser supports it; no sound.

Known limit: the histogram stores 24 bins up to the 99.5th percentile, so the extreme tail beyond that is not shown and tail probabilities are lower bounds.

Fabric Kit (MIT, https://fabrickit.org) components are not copied yet; if any are, they go in `src/components/fabric/` with its license notice.
