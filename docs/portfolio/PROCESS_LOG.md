# Process log: failures found and fixed

A dated, factual list of what went wrong during the project and how each problem was found and fixed. It is source material for a portfolio; narrative and reflection are for the author to add in their own words.

| Date | What went wrong | How it was found | Fix |
|---|---|---|---|
| 2026-12-04 | A `.gitignore` rule had hidden six source files (`src/nflml/data/*`) and a forecast file from git, so a clean checkout could not run | clean-clone reproduction | files restored in tag `prereg-2026-r1`; addendum in `configs/`; tests added |
| 2026-12-04 | The evaluation commands crashed on a brand-new data directory because `runs/` did not exist | clean-clone reproduction | folder created on demand, covered by a test |
| 2026-12-05 | Live game forecasts had no quarterback form or weather values, while training rows did (train/serve skew); the frozen games-v1 files were affected | audit before designing games-v2 | disclosed in `docs/results/games_v1_addendum_live_inputs.md`; rule for later models: same inputs and definitions in training and live, null-rate check before every live run |
| 2026-12-05 | The chunk 3 rating walk-forward, run as one background job, was killed for low memory (unrelated to the earlier regeneration-job report in `docs/overnight/MORNING.md`) | job exit | `bayes_points_predictor(cache_dir=...)` caches each season on disk so seasons can run as separate processes; other programs were closed to free memory (there is no local GPU) |
| 2026-12-05 | A market-free game simulator was built and failed its pre-set validation rule (0.6388 against ridge 0.6072 log loss) | validation season, scored once | written up as a negative result, not frozen (`docs/results/games_v2.md`) |
| 2026-12-05 | The learned-table plug-in check crashed on a field-position index above 99 | first run | index clipped before any result was seen; disclosed |
| 2026-12-05 | The plan's yard-bin range for the play models did not match the code | review | ledger corrected and the mismatch stated, not hidden (`docs/results/play_nn.md`) |
| 2026-12-05 | The quarterback-absence study labelled the first absence wrongly for 21 of 140 treated units, and its cohort selection depended on row order for ties | independent review, then a repeat run that gave different numbers | rule fixed (119 treated units), ties broken by player id, a command and a determinism check added |
| 2026-12-05 | The pre-specified quarterback-absence analysis failed its own pre-trend check | event-study plot | reported as failed; a post hoc re-analysis is labelled as such and called suggestive |
| 2026-12-05 | The usage-model feature join leaked information through missing rows, doubling the apparent gain | independent review | as-of join and a test; the gain fell by half and the docs were corrected |
| 2026-12-05 | A clean-clone test failed because it needed a table only another command builds | clean-clone reproduction | test now skips when the table is absent |
| 2026-12-05 | The paper draft overstated several results (consensus comparison, the line-augmented models, a GRU gain that vanishes on a subsample) | independent review | wording corrected and the caveats added |
| 2026-12-05 | In the new interface the overlaid score curves of two players were jagged: 2.5-point histogram bins were assigned to half-point cells without regard to overlap, so some cells got twice the mass | looking at the compare screen | mass is now split by overlap with each cell; a test checks the mean and that the probabilities sum to one |
| 2026-12-05 | A shared link to a player who is not in the selected forecast showed the loading animation forever, and two screens overflowed a 400 px phone width | opening an unknown link and measuring widths at 400 px | an explicit "no such player" message; dot rows now shrink with the container; overflow checked on every screen |

Process notes: a separate checker reviewed the work at each gate (after chunks 3, 6 and 9) and an advisor review preceded each design and each gate; the other chunks had no independent checker. The plan and its ledger (`docs/PLAN_V2.md`) record deviations from the original plan.
