import json
from pathlib import Path

import typer

app = typer.Typer(no_args_is_help=True)


@app.command()
def ingest(tables: str = typer.Option("", help="Comma-separated table names (default: the core tables)")):
    """Pull nflverse tables to raw parquet (core tables by default; extras such as combine, draft_picks, players)."""
    from nflml.data.ingest import ingest as run

    typer.echo(json.dumps(run(tables=[t for t in tables.split(",") if t] or None), indent=2))


@app.command()
def backtest(
    final: bool = typer.Option(False, help="Run the locked 2022-2025 TEST split (once!)"),
    force: bool = typer.Option(False, help="Allow re-running an already-run TEST split"),
):
    """Run the baseline ladder walk-forward backtest."""
    from nflml.backtest.runner import run_ladder

    typer.echo(json.dumps(run_ladder(final=final, force=force), indent=2))


@app.command()
def backtest_stage1():
    """Team-level backtest of the Stage 1 game-script simulator (validation season)."""
    from nflml.backtest.stage1 import run_stage1

    typer.echo(json.dumps(run_stage1(), indent=2))


@app.command()
def backtest_sim(usage: bool = typer.Option(False, help="Use the learned usage model for target/carry shares")):
    """Full layered simulator vs the baseline ladder (validation season)."""
    from nflml.backtest.sim_ladder import run_sim_ladder

    typer.echo(json.dumps(run_sim_ladder(use_usage=usage), indent=2, default=float))


@app.command()
def ablate():
    """Oracle-stage ablations on the validation season."""
    from nflml.backtest.sim_ladder import run_ablation

    typer.echo(json.dumps(run_ablation(), indent=2, default=float))


@app.command()
def tune():
    """Tune simulator priors on 2019-2020 (never validation/test)."""
    from nflml.backtest.tune import run_tuning

    typer.echo(json.dumps(run_tuning(), indent=2, default=float))


@app.command()
def joint():
    """Role-pair correlations, shuffle ablation, copula comparison (validation 2021)."""
    from nflml.backtest.joint import run_joint

    typer.echo(json.dumps(run_joint(), indent=2, default=float))


@app.command()
def usage_eval():
    """Share-level evaluation of the learned usage model (fit<=2018, eval 2019-2020)."""
    from nflml.backtest.usage_eval import run_usage_eval

    typer.echo(json.dumps(run_usage_eval(), indent=2, default=float))


@app.command()
def stack():
    """Blend simulator with consensus; weights fit on 2020, evaluated on validation 2021."""
    from nflml.backtest.stack import run_stack

    typer.echo(json.dumps(run_stack(), indent=2, default=float))


@app.command()
def decisions():
    """Start/sit accuracy and lineup win probability vs ADP-drafted opponents (validation 2021)."""
    from nflml.backtest.decisions import run_decisions

    typer.echo(json.dumps(run_decisions(), indent=2, default=float))


@app.command()
def final(config: str = typer.Option(None, help="Alternate pre-registration, e.g. configs/preregistration_2026.json")):
    """ONE-SHOT pre-registered evaluation on locked held-out seasons."""
    from nflml.backtest.final import run_final

    typer.echo(json.dumps(run_final(config=config), indent=2, default=float))


@app.command()
def ecr_calib():
    """Diagnostic: ECR MAE with a walk-forward recalibrated rank-to-points curve."""
    from nflml.backtest.ecr_calib import run_ecr_calib

    typer.echo(json.dumps(run_ecr_calib(), indent=2, default=float))


@app.command()
def paired_calib():
    """Exploratory: frozen simulator vs walk-forward-calibrated ECR on 2022-2026; saves row-level predictions."""
    from nflml.backtest.ecr_calib import run_paired_calib

    typer.echo(json.dumps(run_paired_calib(), indent=2, default=float))


@app.command()
def forecast(
    n_sims: int = 1000,
    archive: bool = typer.Option(False, help="Also copy into the immutable forecasts/live archive with a sha256 (do this before kickoff)"),
    allow_blend: bool = typer.Option(False, help="Allow the 50/50 blend if the stacker's saved predictions are missing"),
):
    """Live forecast for the next unplayed week; writes dashboard/data/forecast_<season>_w<week>_<model>.json."""
    from nflml.forecast import forecast_week

    out = forecast_week(n_sims, archive=archive, allow_blend=allow_blend)
    typer.echo(f"season {out['season']} week {out['week']}: {len(out['games'])} games, {len(out['players'])} players, stack_source={out['stack_source']}")


@app.command()
def stacker_eval():
    """Walk-forward comparison of stacker designs on saved 2022-2026 predictions."""
    from nflml.backtest.stacker_eval import run_stacker_eval

    typer.echo(json.dumps(run_stacker_eval(), indent=2, default=float))


@app.command()
def pbp(long: bool = False):
    """Download play-by-play into a slim table (2016-2026 for the drive model; --long: 2012-2026 for the game models). Kept outside the raw manifest."""
    from nflml.data.pbp import build_pbp

    typer.echo(json.dumps(build_pbp(long=long), indent=2))


@app.command()
def drive_eval(season: int = 2025):
    """Validate the drive simulator: fit through season-1, compare the untuned model with that season's real drives."""
    from nflml.config import settings
    from nflml.drive import evaluate

    out = evaluate(season)
    (settings.data_dir / "runs").mkdir(parents=True, exist_ok=True)
    (settings.data_dir / "runs" / f"drive_eval_{season}.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    typer.echo(json.dumps(out, indent=2, default=float))


@app.command()
def drives(season: int = 0, week: int = 0, file: str = ""):
    """Simulate full drives for a forecast file and write dashboard/data/drives_*.json (default: the newest live forecast)."""
    from pathlib import Path

    from nflml.config import ROOT
    from nflml.drive import build_game_drives

    if file:
        path = Path(file)
    else:
        cands = sorted((ROOT / "forecasts" / "live").glob("forecast_*_stacker-v2.json"))
        path = cands[-1]
    import re

    m = re.search(r"forecast_(\d+)_w(\d+)", path.name)
    s, w = (season or int(m.group(1))), (week or int(m.group(2)))
    typer.echo(json.dumps(build_game_drives(s, w, path), indent=2))


@app.command()
def games_eval(first: int = 2018, last: int = 2024, allow_locked: bool = False, tag: str = "full"):
    """Walk-forward evaluation of game-result models vs Elo and the Vegas closing line (development 2018-2023, validation 2024; 2025 is locked)."""
    from nflml.backtest.games_eval import run

    out = run(list(range(first, last + 1)), allow_locked=allow_locked, tag=tag, full=True)
    for n, m in out["models"].items():
        mm, d = m["metrics"], m["vs_vegas"]
        typer.echo(f"{n:13s} logloss {mm['logloss']:.4f} brier {mm['brier']:.4f} acc {mm['accuracy']:.3f} margin CRPS {mm['margin_crps']:.3f} total CRPS {mm['total_crps']:.3f}"
                   + (f"  | vs vegas logloss {d['logloss'][0]:+.4f} [{d['logloss'][1]:+.4f}, {d['logloss'][2]:+.4f}]" if d else ""))


@app.command()
def games_forecast(season: int = 0, week: int = 0, archive: bool = False):
    """Forecast the next unplayed week's games (win probability, margin, total); --archive writes the immutable record. Run from the frozen tag."""
    from nflml.game_forecast import forecast_games

    out = forecast_games(season or None, week or None, archive=archive)
    typer.echo(f"{out['model_version']} {out['season']} week {out['week']}: {len(out['games'])} games, models {', '.join(out['models'])}"
               + (f", archived sha256 {out['archive_sha256']}" if archive else ""))


@app.command()
def score_games(season: int, week: int):
    """Score an archived game forecast on games that kicked off after it was generated."""
    from nflml.game_forecast import score_games as run

    out = run(season, week)
    typer.echo(json.dumps({k: out[k] for k in ("season", "week", "n_scored")}))


@app.command()
def games_status():
    """Pooled prospective record of the archived game forecasts against the Vegas benchmark."""
    from nflml.game_forecast import games_status as run

    out = run()
    typer.echo(f"{out['version']}: {out['weeks']} weeks, {out['n_games']} games scored")
    for n, m in out["models"].items():
        d = m["vs_vegas"]
        typer.echo(f"  {n:13s} logloss {m['metrics']['logloss']:.4f} margin CRPS {m['metrics']['margin_crps']:.3f}" + (f"  vs vegas {d['logloss'][0]:+.4f} [{d['logloss'][1]:+.4f}, {d['logloss'][2]:+.4f}]" if d else ""))


@app.command()
def extra(only: str = ""):
    """Download the extra free sources (plays with play_id, participation, FTN charting, next-gen stats, depth charts, PFR advanced stats) into <data_dir>/extra."""
    from nflml.data.extra import build_extra

    m = build_extra(only=[s for s in only.split(",") if s] or None)
    for name, info in m["sources"].items():
        typer.echo(f"{name:14s} seasons {info['seasons'][0] if info['seasons'] else '-'}-{info['seasons'][-1] if info['seasons'] else '-'}"
                   f"  rows {sum(info['rows'].values()):>9,}  missing {[x['season'] for x in info['missing']]}")


@app.command()
def export_web():
    """Copy forecast and prospect JSON into web/public/data for the Pylon web UI."""
    from nflml.webexport import export_web as run

    typer.echo(json.dumps(run(), indent=2))


@app.command()
def build_dashboard():
    """Inline the newest forecast into a standalone dashboard/dist/index.html."""
    from nflml.dashboard_build import build

    from nflml.dashboard_build import build_artifact

    typer.echo(build())
    typer.echo(build_artifact())


@app.command()
def walkforward(
    n_sims: int = 1000,
    force: bool = typer.Option(False, help="Rebuild seasons that already exist"),
    seasons: str = typer.Option("", help="Comma-separated seasons to (re)build, e.g. 2026; default all of 2020-2026"),
):
    """Build the walk-forward prediction table (annual refit) for 2020-2026; resumable per season."""
    from nflml.backtest.walkforward import build_walkforward

    chosen = [int(s) for s in seasons.split(",") if s] or None
    typer.echo(json.dumps(build_walkforward(seasons=chosen, n_sims=n_sims, force=force), indent=2, default=float))


@app.command()
def score_week(season: int = 2026, week: int = 13, model: str = "stacker-v2"):
    """Score an archived forecast against realized results (only games that kicked off after the archive date)."""
    from nflml.backtest.live_score import score_week as run

    typer.echo(json.dumps(run(season, week, model), indent=2, default=float))


@app.command()
def prospects():
    """Prospect model: does athleticism add value beyond draft capital? Walk-forward by draft class; writes comps."""
    from nflml.backtest.prospect_eval import run_prospect_eval

    typer.echo(json.dumps(run_prospect_eval(), indent=2, default=float))


@app.command()
def active_eval():
    """Walk-forward P(active) model and unconditional expected-points evaluation (needs the walkforward table)."""
    from nflml.backtest.active_eval import run_active_eval

    typer.echo(json.dumps(run_active_eval(), indent=2, default=float))


@app.command()
def qb_diag():
    """T4 diagnostic: simulated vs realized QB components (2021)."""
    from nflml.backtest.qb_diag import run_qb_diag

    typer.echo(json.dumps(run_qb_diag(), indent=2, default=float))


@app.command()
def stacker_v2_eval():
    """T5: walk-forward stacker v2 designs, conformal bands, and the P(active)-weighted unconditional product."""
    from nflml.backtest.stacker_v2_eval import run_stacker_v2_eval

    typer.echo(json.dumps(run_stacker_v2_eval(), indent=2, default=float))


@app.command()
def figures():
    """Generate the report figures (docs/img/*.png) from the saved result files."""
    from nflml.figures import make_figures

    typer.echo(json.dumps(make_figures(), indent=2))


@app.command()
def replay(
    season: int = 2025,
    weeks: str = typer.Option("5-18", help="Week range like 5-18 or a single week"),
    n_sims: int = 500,
    demo_week: int = typer.Option(0, help="Copy this replayed week into dashboard/data as a labelled demo"),
):
    """Mock-live replay: run the production forecast on past weeks with the future hidden, archive, and score."""
    from nflml.replay import run_replay

    a, _, b = weeks.partition("-")
    wk = list(range(int(a), int(b or a) + 1))
    out = run_replay(season, wk, n_sims, demo_week or None)
    typer.echo(json.dumps({k: v for k, v in out.items() if k != "per_week"}, indent=2, default=float))


@app.command()
def live_status(season: int = 2026, model: str = "stacker-v2"):
    """Archived live forecasts, which weeks are scored, and the pooled pre-registered comparison so far."""
    from nflml.backtest.live_score import ARCHIVE, SCORES, pool_scores

    arch = sorted(p.name for p in ARCHIVE.glob(f"forecast_{season}_w*.json"))
    scored = sorted(p.name for p in SCORES.glob(f"score_{season}_w*.json")) if SCORES.exists() else []
    typer.echo(json.dumps({"archived": arch, "scored": scored, "pooled": pool_scores(season, model)}, indent=2, default=float))


@app.command()
def audit_ecr():
    """Report FantasyPros ECR coverage and point-in-time guarantees."""
    from nflml.data.ecr_audit import audit

    typer.echo(audit())


@app.command("bayes-eval")
def bayes_eval(out: str = "docs/results/bayes_ratings.json", checks: bool = True):
    """Variant comparison, posterior predictive checks and model-checking suite for the Bayesian rating filter (needs the ml extra)."""
    from nflml.backtest.bayes_eval import run

    res = run(checks=checks)
    Path(out).write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    typer.echo(json.dumps({k: res[k] for k in ("mean_lpd", "dynamic_minus")}, indent=2))


@app.command("bayes-components")
def bayes_components(first: int = 2018, last: int = 2024, comps: str = ""):
    """Fit and cache the per-component rating filters (pass and rush yards, sack, interception, fumble, pass rate, drives) for the game simulator."""
    from nflml.backtest.bayes_eval import run_components

    const = run_components(list(range(first, last + 1)), tuple(c for c in comps.split(",") if c) or None)
    typer.echo(json.dumps(const, indent=2))


@app.command("export-ratings")
def export_ratings(season: int = 2026):
    """Write dashboard/data/ratings.json (Bayesian team ratings before the next unplayed week) for the Matchup panel; needs the ml extra."""
    from nflml.ratings_export import export

    r = export(season)
    typer.echo(f"season {r['season']} week {r['week']}: {len(r['teams'])} teams, {len(r['games'])} games")


@app.command("qb-injury")
def qb_injury(out: str = "docs/results/qb_injury_did.json", n_boot: int = 500):
    """Staggered difference-in-differences for starting-quarterback absences (chunk 9); writes the result file."""
    from nflml.causal.qb_injury import analyze

    res = analyze(n_boot=n_boot)
    Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    typer.echo(json.dumps({k: res[k] for k in ("n_units", "n_treated_by_g")}, indent=1))


@app.command("usage-extra")
def usage_extra():
    """Compare the usage model with and without participation and depth-chart features (chunk 7); writes runs/usage_extra_<time>.json."""
    from nflml.backtest.usage_extra import run

    res = run()
    typer.echo(json.dumps({k: res[k] for k in ("dev", "validation", "coverage")}, indent=1, default=float))


@app.command("play-eval")
def play_eval(mode: str = typer.Argument(..., help="tune | dev | validation")):
    """Play-outcome model comparison (empirical, LightGBM, neural ensemble); needs the ml extra. Order: tune, dev (2021-2023), then validation (2024) once."""
    from nflml.backtest import play_eval as pe
    from nflml.data.pbp import load_pbp

    pe.OUT.mkdir(parents=True, exist_ok=True)
    tf = pe.OUT / "tuning.json"
    if mode == "tune":
        res = pe.tune(load_pbp())
        tf.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    else:
        best = json.loads(tf.read_text(encoding="utf-8"))["best"]
        res = pe.run([2021, 2022, 2023] if mode == "dev" else [2024], best["lgbm"], best["nn"], mode)
    typer.echo(json.dumps({k: v for k, v in res.items() if k != "per_season"}, indent=2, default=float))


@app.command("drive-seq-eval")
def drive_seq_eval(mode: str = typer.Argument(..., help="dev | validation")):
    """Drive-outcome predictors at every snap: empirical simulator vs Markov MLP vs history GRU (needs the ml extra). Validation (2024) is scored once."""
    from nflml.backtest import drive_seq_eval as de

    if mode == "plugin":
        from nflml.data.pbp import load_pbp

        tf = json.loads((de.OUT / "tuning.json").read_text(encoding="utf-8"))["best"]["lgbm"]
        res = {"plugin_2024": de.plugin_check(load_pbp(), 2024, tf)}
        (de.OUT / "plugin_2024.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    else:
        res = de.run([2021, 2022, 2023] if mode == "dev" else [2024], mode)
    typer.echo(json.dumps({k: v for k, v in res.items() if k != "per_season"}, indent=2, default=float))


@app.command()
def decisions(through: int = 2025, first: int = 2018, last: int = 2025):
    """Solve the fourth-down MDP on the drive model fitted through a season; write the dashboard table and the coach comparison and off-policy evaluation."""
    from nflml import decision as dc
    from nflml import drive as dv
    from nflml.config import ROOT
    from nflml.data.pbp import load_pbp

    pbp = load_pbp()
    M = dv.fit(pbp, through)
    sol = dc.solve(M, dc.punt_pools(pbp, through))
    table = dc.value_table(sol) | {"fitted_through": through, "iterations": sol["iters"]}
    (ROOT / "dashboard" / "data").mkdir(parents=True, exist_ok=True)
    (ROOT / "dashboard" / "data" / "decisions.json").write_text(json.dumps(table, separators=(",", ":")), encoding="utf-8")
    plays = dc.fourth_downs(pbp, list(range(first, last + 1)))
    wf = dc.walk_forward_solutions(pbp, list(range(first, last + 1)))      # each season graded with a policy fitted on earlier seasons only
    res = {"seasons": [first, last], "fitted_through": through, "protocol": "walk-forward: policy for season s fitted through s-1",
           "comparison": dc.policy_comparison(wf, plays), "off_policy_dr": dc.ope_dr(wf, plays)}
    Path(ROOT / "docs" / "results" / "decisions_mdp.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    typer.echo(json.dumps(res, indent=2))


@app.command()
def wire_poll(force: bool = typer.Option(False, help="Ignore the per-source minimum interval")):
    """Fetch the public injury sources once and archive any change with the time it was seen (<data_dir>/wire)."""
    from nflml.wire.capture import poll_once

    typer.echo(json.dumps(poll_once(force=force), indent=2))


@app.command()
def wire_watch(interval: int = typer.Option(900, help="Seconds between polls (minimum 300)")):
    """Poll the injury sources until stopped. Run it during practice-report days and game days so every release is captured."""
    from nflml.wire.capture import watch

    watch(interval=interval)


@app.command()
def wire_build():
    """Build dashboard/data/wire.json (change feed, current board, timelines, capture health) from the archived snapshots."""
    from nflml.wire.view import build

    typer.echo(json.dumps(build(), indent=2))


@app.command()
def wire_update(season: int = 2026, week: int = 13):
    """Write a stacker-v2-wire forecast (P(active) updated from the latest official report) into forecasts/wire/. Prospective only."""
    from nflml.wire.update import run

    typer.echo(json.dumps(run(season, week), indent=2))


@app.command()
def wire_score(season: int = 2026, week: int = 13):
    """Score every wire update of a week against who played (before vs after the update, unlocked players, finished games)."""
    from nflml.wire.update import score

    typer.echo(json.dumps(score(season, week), indent=2))


if __name__ == "__main__":
    app()
