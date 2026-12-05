import json

import typer

app = typer.Typer(no_args_is_help=True)


@app.command()
def ingest():
    """Pull nflverse core tables to raw parquet."""
    from nflml.data.ingest import ingest as run

    typer.echo(json.dumps(run(), indent=2))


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
def backtest_sim():
    """Full layered simulator vs the baseline ladder (validation season)."""
    from nflml.backtest.sim_ladder import run_sim_ladder

    typer.echo(json.dumps(run_sim_ladder(), indent=2, default=float))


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
def audit_ecr():
    """Report FantasyPros ECR coverage and point-in-time guarantees."""
    from nflml.data.ecr_audit import audit

    typer.echo(audit())


if __name__ == "__main__":
    app()
