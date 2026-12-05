# Pylon web UI

React 19 + TypeScript + three.js (react-three-fiber), Vite, Tailwind. Reads forecast JSON exported by the Python side.

```
uv run nflml export-web      # copies dashboard/data forecasts + prospects into web/public/data (index.json lists them)
cd web && npm install
npm run dev                  # http://localhost:5173
npm test                     # distribution math (vitest)
npm run build                # static site in dist/
npm run build:single         # one self-contained HTML in dist-single/
```

Set `VITE_DATA_URL` to read the data from another origin.

## What is on screen (all of it is the real forecast)
- **Player list**: ranked by expected points (stack x P(active)); the inline bar is the same quantity, with the faint tail showing what P(active) removes. Hovering a row previews that player, clicking selects, arrow keys browse.
- **Outcome Field**: the unconditional distribution of fantasy points. Leftmost column = probability the player does not play (exactly 0 points); the rest is the simulated distribution scaled by P(active). Brightness = conformal bands (50 / 80 / 90%). Move across the field: dots below the pointer dim and the readout is the chance of reaching that many points. Dashed lines mark the stack forecast and the calibrated consensus.
- Math lives in `src/lib/dist.ts` with tests in `src/lib/dist.test.ts`.

Known limit: the histogram stores 24 bins up to the 99.5th percentile, so the extreme tail beyond that is not shown and tail probabilities are lower bounds.

Fabric Kit (MIT, https://fabrickit.org) components will be copied into `src/components/fabric/` with its license notice when used.
