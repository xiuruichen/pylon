# Pylon: calibrated, pre-registered NFL forecasting, and what did not work

Author: xiuruichen (GitHub). Repository: https://github.com/xiuruichen/pylon. Status: working paper, not peer reviewed. Every number below comes from a file in `docs/results/` or `docs/paper/inputs.json`; development and validation results are exploratory unless a frozen tag says otherwise.

## Abstract

Pylon is an open forecasting framework for NFL fantasy football and game results built around three habits: walk-forward evaluation with a locked final season, pre-registration of live forecasts with hash-archived files, and honest reporting of comparisons that fail. Against the Vegas closing line, the best market-free game models are 0.02 log loss behind (development 2018 to 2023: 0.6335 to 0.6354 against 0.6129), adding the line to football features gets within noise of it but never ahead, and a search-adjusted superior-predictive-ability test finds no model that beats the line (p = 1.00). Fantasy-point forecasts beat expert consensus ranking on locked 2022 to 2025 data (mean absolute error 4.776 against 4.983, difference -0.207 points, 95 percent CI -0.265 to -0.149). Extensions in this paper are mostly negative or modest: a dynamic Bayesian rating filter is about as good as Elo; a market-free generative game simulator built from seven play-level components fails its pre-set validation rule (0.6388 log loss against ridge 0.6072 in 2024); learned play-outcome tables beat the empirical tables on play-level log score (+0.052, CI 0.047 to 0.056) and improve drive-level scores slightly (+0.007), with gradient boosting ahead of a neural ensemble by 0.021; participation and depth-chart features reduce usage-share error by about 3 percent but cannot be served in 2026; a fourth-down decision model agrees with the direction of the literature but exaggerates its size; and a difference-in-differences study of starting-quarterback absences fails its pre-specified pre-trend check, with a post hoc re-analysis suggesting the top three pass catchers lose about two PPR points per game together.

## 1. Introduction and contribution

Public sports forecasts rarely come with their failures. This project's contribution is a protocol more than a model: a locked-test discipline, frozen live forecasts that can be audited from public files, a set of statistical tests suited to forecast comparison (Diebold and Mariano 1995 with the Harvey, Leybourne and Newbold correction; Hansen's 2005 superior-predictive-ability test; Benjamini and Hochberg 1995; adaptive conformal intervals, Gibbs and Candes 2021), and a record of what each added component bought. The models are stacked layers (an opponent-aware player simulator and a gradient-boosted stack), game-result models, and the research chunks reported here.

## 2. Data and protocol

Play-by-play, schedules, player and team statistics, injuries, snap counts and ranking data come from nflverse; free participation, charting, Next Gen Stats, depth-chart and advanced-stat tables are kept in a side folder (`docs/results/extra_data.md`). Evaluation is walk-forward by season: for each test season, every model is fitted on earlier seasons only, features are point-in-time (exponentially weighted over earlier games), and perturbation tests check that changing a game's own result does not change its features or predictions. Development is 2018 to 2023 (or 2019 to 2023 for player models), validation is 2024, and 2025 is locked and scored once at a freeze. Live forecasts are generated from frozen git tags and archived with a SHA-256 digest before kickoff (`forecasts/`, `docs/results/reproducibility.md`). A dataset of the archive is on Kaggle (private until released).

## 3. Results

### 3.1 Game-result models against the closing line (Figure 1)

Elo scores 0.6421 log loss in development; football-feature ridge and gradient-boosting models without the market 0.6354 and 0.6335; with the line added 0.6221 and 0.6172; Vegas 0.6129. In 2024: Vegas 0.5875, market-free ridge 0.6072, ridge with line 0.5910. In locked 2025: Vegas 0.6102, market-free ridge 0.6320 (+0.0218, CI +0.0009 to +0.0413), ridge with line 0.6173. Hansen's test over all models gives p = 1.00 for log loss and margin and total CRPS: once the model search is accounted for there is no evidence of beating the line.

### 3.2 Dynamic Bayesian ratings

A linear-Gaussian state space (offense, defense, home edge and league level, weekly random walk, season shrinkage, exact sum-to-zero identifiability) is run with a Kalman filter only, never a smoother, so predictions are point-in-time; hyperparameters come from a Laplace approximation. By prequential log predictive density the dynamic variant beats a no-carry-over variant by 0.020 per game (week-clustered CI 0.012 to 0.029) and a static variant by 0.090 (CI 0.070 to 0.109). As a forecaster it matches Elo (0.6381 against 0.6378) and trails ridge and Vegas. Latent-state calibration passes (standardized errors sd 0.978); calibration of two weakly identified scales fails in simulation (`docs/results/bayes_ratings.md`).

### 3.3 A market-free generative game simulator (negative result)

Seven component filters (net yards per dropback, yards per carry, sack, interception and fumble rates, neutral pass rate, possessions) set each offense's drive-model knobs; possessions alternate with start spots conditioned on the previous drive. Validation log loss is 0.6388 in 2024 against ridge 0.6072, which fails the pre-set rule of at most 0.03 worse; it is not frozen and adds nothing in stacking (`docs/results/games_v2.md`).

### 3.4 Learned play models (Figure 2)

On the drive simulator's factorization (call, pass outcome, completion yards, run yards), gradient boosting beats a five-member neural ensemble beats the empirical tables on full-play log score; in 2024 LightGBM minus tables is +0.052 (CI 0.047 to 0.056) for the context-only model deployed, and gradient boosting beats the network by 0.021 (CI 0.018 to 0.025). Team features add nothing at play level. The learned tables improve drive-result log score from drive starts by +0.0069 (CI 0.0004 to 0.0133) and a recurrent network over drive history beats a Markov network by +0.004 to +0.008 per snap. The pass criterion for the drive-level check was set after seeing the result (`docs/results/play_nn.md`).

### 3.5 Fourth-down decisions (Figure 4)

Exact dynamic programming on the drive model gives expected-points values for go, field goal and punt, verified against simulation. Graded walk-forward on 15,340 neutral-state fourth downs (2018 to 2025), coaches go 13.1 percent of the time and the model 46.6 percent; the direction agrees with Romer (2006) but the model's go region is too wide because conversion odds are pooled over all downs. A doubly robust off-policy estimate gives +0.29 EPA per play (CI 0.22 to 0.36), but only +0.09 where coaches sometimes chose the model's action; confounding by score, time and personnel is not removed (`docs/results/decisions_mdp.md`).

### 3.6 Learned usage

Adding participation-based on-field shares and depth-chart rank to the usage model cuts share error by 0.0012 to 0.0016 (about 2.5 to 3 percent; CIs exclude zero in development and 2024), while the existing learned usage model without them is no better than the plain EWMA prior. Participation data are not published for 2026, so the model cannot be served this season (`docs/results/usage_v2.md`).

### 3.7 Starting-quarterback absence (Figure 3)

A staggered difference-in-differences (Callaway and Sant'Anna 2021) on 140 treated team-seasons from 2016 to 2025 compares teams whose starter misses a game with not-yet-treated teams. The pre-specified analysis fails its pre-trend check because treated teams' pass catchers already dip in the game before the absence. A post hoc re-analysis based on earlier games gives, over the first four games, cohort PPR -2.33 per game (CI -4.31 to -0.63), cohort targets -0.73 (CI -1.60 to -0.05), team passing yards -11.8 (CI -23.1 to -2.9) (`docs/results/qb_injury.md`).

## 4. Limitations

Most comparisons are exploratory; 2024 was touched by several planned analyses, and several choices (the drive-level criterion, the post hoc base period) were made after seeing results and are labelled as such. The live record is short (the first prospective week was 13 of 2026, to be scored as games are played). Expected points, not win probability, drive the fourth-down model. The market-free simulator under-scores and its knob mapping ignores correlation between pass and run strength. The causal study is observational, with selection into treatment visible in the data. No result here should be read as a betting edge: the closing line is not beaten.

## 5. Reproducibility

Code is MIT-licensed; data come from public sources and are downloaded by `uv run nflml ingest` and `uv run nflml extra`. `docs/results/reproducibility.md` records what a clean-clone reproduction checked. Checklist (after Pineau et al. 2021): code released; dependencies locked (`uv.lock`); data sources named and versioned in the manifest; random seeds fixed; every reported number traceable to a file; hyperparameter selection described and restricted to development seasons; compute stated (CPU for all models, one Kaggle T4 smoke test); locked test scored once; negative results reported.

## References

Benjamini and Hochberg (1995), J. R. Stat. Soc. B. Callaway and Sant'Anna (2021), J. Econometrics. Diebold and Mariano (1995), J. Bus. Econ. Stat. Gibbs and Candes (2021), NeurIPS. Grinsztajn, Oyallon and Varoquaux (2022), NeurIPS Datasets and Benchmarks. Guo et al. (2017), ICML. Hansen (2005), J. Bus. Econ. Stat. Harvey, Leybourne and Newbold (1997), Int. J. Forecasting. Jiang and Li (2016), ICML. Lakshminarayanan, Pritzel and Blundell (2017), NeurIPS. Pineau et al. (2021), JMLR. Romer (2006), J. Polit. Econ. Talts et al. (2018), arXiv:1804.06788.

## Figures

![Figure 1](figs/fig1_games.png)
Figure 1. Log loss relative to Vegas (lower is better), with 95 percent game-clustered bootstrap intervals, development and validation.

![Figure 2](figs/fig2_play_models.png)
Figure 2. Full-play log score difference from the empirical tables, with intervals.

![Figure 3](figs/fig3_qb_event_study.png)
Figure 3. Event study of cohort PPR points around the starter's first missed game, for the pre-specified and post hoc bases.

![Figure 4](figs/fig4_fourth_down.png)
Figure 4. Fourth-down go-for-it rate by distance: coaches and the expected-points model.
