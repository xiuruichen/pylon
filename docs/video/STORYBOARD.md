# Video storyboard (about 2:00 to 2:30)

Status: structure and facts only. The voice-over, the opening and closing lines, and anything about the applicant's own role, motivation or learning are the applicant's to write and speak (see `docs/application/FACTS.md`; any AI-assistance disclosure should follow each program's own policy). Nothing here is written in the first person on purpose.

## Technical plan
- Screen footage: `uv run --with playwright python scripts/capture_video.py` records only the demo dashboard at 1600 by 900 (WebM and MP4), with fixed waits and fixed slider values, so it can be re-made with the same cut (scene timings repeat to about a tenth of a second; the MP4 needs ffmpeg); `docs/video/capture_timeline.json` lists when each tab is on screen.
- Layout: the screen capture sits inside the applicant's own camera footage (a framed inset); the applicant records their own camera and voice.
- Captions: `docs/video/captions.srt` carries factual on-screen labels timed to the capture (offset 1.5 seconds for the page load). They describe what is shown and are not narration.
- No NFL footage, team logos or league marks; the only imagery is this project's dashboard and charts (`docs/paper/figs/`).
- Accessibility: keep captions on, avoid colour-only distinctions, keep text readable at 720p.

## Scenes
| Scene | Length | On screen | Facts available to speak to |
|---|---|---|---|
| 1. What it is | 0:10 to 0:15 | camera full frame, then logo and Forecast tab | open source, free data, weekly forecasts for fantasy football and game results, MIT license |
| 2. Forecasts | 0:20 | Forecast tab: three players selected, distribution and conformal range | outcome distributions from a simulated game; the conformal intervals covered 94.2 percent at a nominal 95 percent (the raw simulator interval covered only 69 percent at a nominal 90) |
| 3. Against the market | 0:20 | Games tab: model against Vegas, then the Matchup panel | football-only models trail the Vegas closing line by about 0.02 log loss; no model beats it in a search-adjusted test |
| 4. Decisions | 0:20 | Decide tab sliders (fourth down) | expected-points model of go, kick and punt; coaches go 13 percent of the time, the model 47 percent, and the model's go region is known to be too wide (conversion odds are pooled over all downs); labelled model output, not advice |
| 5. Honest record | 0:25 | Track record tab, then figure 1 and figure 3 from the paper | locked test scored once; forecasts archived with a hash before kickoff; several ideas failed their own tests and are reported |
| 6. Close | 0:10 to 0:15 | camera full frame, repository and demo addresses | what the next season of live forecasts will show |

## Beats the applicant may want to cover (questions, not text)
- Why this project: what question did it start from?
- What would count as success, and what did the failures change?
- What did the applicant do themselves, and what did tools do? (answer in the applicant's own words and disclose assistance as the program requires)
- What is the next step?

## Checklist before submitting
Length within the program's limit; captions match the final voice-over (re-time `captions.srt` if the cut changes); every number on screen matches `docs/results/`; the demo address works; the camera framing and audio level are checked on a phone speaker.
