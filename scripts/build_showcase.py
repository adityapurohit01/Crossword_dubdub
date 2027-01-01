"""Build the self-contained offline deliverables/play.html Crossword Observatory."""

from __future__ import annotations

from pathlib import Path
import typer

from xword.showcase import export_showcase

app = typer.Typer(add_completion=False)


@app.command()
def main(
    config: Path = typer.Option(Path("config.yaml"), "--config", help="Path to config.yaml."),
    run_id: str = typer.Option("live-v1", "--run-id", help="Run ID under runs/ to bundle."),
    deliverables_dir: Path = typer.Option(Path("deliverables"), "--deliverables", help="Deliverables folder."),
    out: Path = typer.Option(Path("deliverables/play.html"), "--out", help="Output HTML file."),
) -> None:
    """Build standalone offline deliverables/play.html."""
    target = export_showcase(
        config_path=config,
        run_id=run_id,
        deliverables_dir=deliverables_dir,
        out_path=out,
    )
    typer.echo(f"Wrote {target} ({target.stat().st_size:,} bytes)")


if __name__ == "__main__":
    app()
