"""Typer CLI entrypoint (`xword`)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(
    name="xword",
    help="dubdub Self-Improving News Crossword Engine CLI.",
    no_args_is_help=True,
)


@app.command()
def fetch(
    date: str = typer.Option(..., "--date", help="Target news date (YYYY-MM-DD)."),
    config: Path = typer.Option(Path("config.yaml"), "--config", help="Path to config.yaml."),
    source: Optional[str] = typer.Option(None, "--source", help="Override news source."),
    force: bool = typer.Option(False, "--force", help="Force re-fetch even if cached."),
) -> None:
    """Fetch and cache one day's news corpus + committed manifest."""
    from xword.news.fetch import fetch_day

    fetch_day(date=date, config_path=config, source_override=source, force=force)


@app.command()
def run(
    config: Path = typer.Option(Path("config.yaml"), "--config", help="Path to config.yaml."),
    run_id: Optional[str] = typer.Option(None, "--run-id", help="Resume or name a specific run ID."),
    allow_dirty: bool = typer.Option(
        False, "--allow-dirty", help="Allow dirty git working tree (local dev only)."
    ),
) -> None:
    """Run the unattended 5-round self-improving creator-player loop."""
    from xword.loop import run_training_loop

    run_training_loop(config_path=config, run_id=run_id, allow_dirty=allow_dirty)


@app.command(name="eval")
def eval_cmd(
    config: Path = typer.Option(Path("config.yaml"), "--config", help="Path to config.yaml."),
    run_id: str = typer.Option(..., "--run-id", help="Trained run ID to evaluate."),
    stretch: bool = typer.Option(False, "--stretch", help="Include 4 stretch dates (10 days total)."),
    ablations: bool = typer.Option(False, "--ablations", help="Include surrogate_only and playbook_only arms."),
) -> None:
    """Evaluate v0 vs static vs v5 on held-out news days with paired bootstrap CIs."""
    from xword.evaluate import run_evaluation

    run_evaluation(
        config_path=config,
        run_id=run_id,
        use_stretch=stretch,
        include_ablations=ablations,
    )


@app.command()
def final(
    run_id: str = typer.Option(..., "--run-id", help="Trained run ID whose final CreatorState to freeze."),
    dates: str = typer.Option(..., "--dates", help="Comma-separated YYYY-MM-DD dates for final-1..3."),
    config: Path = typer.Option(Path("config.yaml"), "--config", help="Path to config.yaml."),
) -> None:
    """Generate deliverables/final-1..3.json using the frozen final CreatorState."""
    from xword.loop import run_final_generation

    date_list = [d.strip() for d in dates.split(",") if d.strip()]
    run_final_generation(config_path=config, run_id=run_id, dates=date_list)


@app.command()
def inspect(
    puzzle_json: Path = typer.Argument(..., help="Path to a puzzle JSON file to inspect."),
) -> None:
    """Render a 9x9 crossword grid, clues, sources, and play traces in the terminal."""
    from xword.report import inspect_puzzle

    inspect_puzzle(puzzle_path=puzzle_json)


@app.command()
def showcase(
    config: Path = typer.Option(Path("config.yaml"), "--config", help="Path to config.yaml."),
    run_id: str = typer.Option("live-v1", "--run-id", help="Trained run ID to visualize."),
    out: Path = typer.Option(
        Path("deliverables/play.html"), "--out", help="Output HTML path."
    ),
) -> None:
    """Build the self-contained offline Crossword Observatory (deliverables/play.html)."""
    from xword.showcase import export_showcase

    target = export_showcase(config_path=config, run_id=run_id, out_path=out)
    typer.echo(f"Built offline Crossword Observatory at {target} ({target.stat().st_size:,} bytes)")


if __name__ == "__main__":
    app()
