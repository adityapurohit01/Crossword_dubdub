"""Improvement log generation (.jsonl + .md) and terminal puzzle inspector."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from pydantic import BaseModel, Field

from xword.models import PersonaPlayResult


class RoundReportRecord(BaseModel):
    """Structured per-round metrics written to improvement_log.jsonl."""

    round_num: int
    puzzle_id: str
    news_date: str
    git_commit: str
    player_freeze_hash: str
    solved_per_persona: dict[str, int]
    gave_up_per_persona: dict[str, bool]
    predicted_solves: dict[str, float]
    predicted_p_in_band: dict[str, float]
    brier_score: float
    top_weight_shifts: list[dict[str, float | str]] = Field(default_factory=list)
    playbook_diff: list[dict[str, str]] = Field(default_factory=list)
    feature_mix: dict[str, float | dict[str, int]] = Field(default_factory=dict)
    token_spend_usd: float = 0.0
    summary_text: str = ""


def append_improvement_jsonl(record: RoundReportRecord, jsonl_path: Path) -> None:
    """Append one round record to improvement_log.jsonl."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(record.model_dump_json() + "\n")


def load_improvement_jsonl(jsonl_path: Path) -> list[RoundReportRecord]:
    """Read all logged round records from improvement_log.jsonl."""
    if not jsonl_path.exists():
        return []
    records: list[RoundReportRecord] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(RoundReportRecord.model_validate_json(line))
    return records


def write_improvement_markdown(records: list[RoundReportRecord], md_path: Path) -> None:
    """Generate human-readable improvement_log.md strictly from logged RoundReportRecords."""
    lines: list[str] = [
        "# Improvement Log",
        "",
        "Metrics below are generated deterministically from logged round artifacts.",
        "",
        "| Round | Date | Sports | Ent | CurrAff | In-Band | Pre-Play Brier | Spend (USD) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for rec in records:
        s = rec.solved_per_persona.get("sports_fan", 0)
        e = rec.solved_per_persona.get("entertainment_fan", 0)
        c = rec.solved_per_persona.get("current_affairs_fan", 0)
        in_band = sum(1 for v in (s, e, c) if 5 <= v <= 6)
        lines.append(
            f"| {rec.round_num} ({rec.puzzle_id}) | {rec.news_date} | "
            f"{s}/8 | {e}/8 | {c}/8 | {in_band}/3 | {rec.brier_score:.4f} | "
            f"${rec.token_spend_usd:.4f} |"
        )

    for rec in records:
        lines.extend(
            [
                "",
                f"## Round {rec.round_num}: {rec.puzzle_id} ({rec.news_date})",
                f"- **Git SHA**: `{rec.git_commit}` | **Player Freeze Hash**: `{rec.player_freeze_hash[:16]}...`",
                f"- **Solved vs Predicted**: "
                + ", ".join(
                    f"`{p}`={rec.solved_per_persona[p]}/8 (pred {rec.predicted_solves.get(p, 0.0):.2f}, "
                    f"P[5-6]={rec.predicted_p_in_band.get(p, 0.0):.2f})"
                    for p in ("sports_fan", "entertainment_fan", "current_affairs_fan")
                ),
                f"- **Pre-Play Brier Score**: `{rec.brier_score:.4f}`",
                f"- **Feature Mix**: `{json.dumps(rec.feature_mix)}`",
            ]
        )
        if rec.top_weight_shifts:
            shift_str = ", ".join(
                f"{ws['feature']}: {ws['before']:+.3f} -> {ws['after']:+.3f}"
                for ws in rec.top_weight_shifts
            )
            lines.append(f"- **Top Weight Shifts**: {shift_str}")
        if rec.playbook_diff:
            lines.append(f"- **ACE Playbook Diff**: `{json.dumps(rec.playbook_diff)}`")
        if rec.summary_text:
            lines.append(f"- **Summary**: {rec.summary_text}")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def inspect_puzzle(puzzle_path: Path) -> None:
    """Render 9x9 crossword grid, clues, sources, and play-by-play in the terminal."""
    data = json.loads(puzzle_path.read_text(encoding="utf-8"))
    typer.echo(f"=== {data.get('puzzle_id')} ({data.get('news_date')}) ===")
    typer.echo("\nGRID:")
    for row in data.get("grid", []):
        typer.echo("  " + " ".join(row))

    typer.echo("\nWORDS & CLUES:")
    for entry in data.get("words", []):
        src = entry.get("source", {})
        typer.echo(
            f"  {entry['id']:>3} ({entry['direction']:6s} r{entry['row']}c{entry['col']}, "
            f"len={len(entry['answer'])}, {entry.get('topic', '?')}): "
            f"{entry['clue']}  [{entry['answer']}]"
        )
        if src:
            typer.echo(f"      source ({src.get('published_date')}): {src.get('url')}")

    typer.echo("\nPLAYS:")
    for play in data.get("plays", []):
        typer.echo(
            f"  {play['persona']}: {play['words_solved']}/8 solved | "
            f"gave_up={play['gave_up']} | attempts={len(play['attempts'])}"
        )

    traces_path = puzzle_path.parent / "traces.json"
    if traces_path.exists():
        raw_traces = json.loads(traces_path.read_text(encoding="utf-8"))
        typer.echo("\nDETAILED TRACES:")
        for item in raw_traces:
            tr = PersonaPlayResult.model_validate(item)
            typer.echo(
                f"  {tr.persona}: {tr.words_solved}/8 solved | gave_up={tr.gave_up} | "
                f"final_streak={tr.final_streak}"
            )
            for att in tr.attempts:
                mark = "OK" if att.correct else "MISS"
                g = att.guess or "<EMPTY>"
                typer.echo(
                    f"    t{att.turn:02d} {att.word:>3} [{att.pattern_before}] -> {g:<9} "
                    f"({mark}, conf={att.confidence:.2f})"
                )
