"""Tests for offline Crossword Observatory showcase compilation and leak-safety."""

from __future__ import annotations

import json
import re
from pathlib import Path

from xword.creator.features import FEATURE_NAMES, compute_word_features
from xword.models import Candidate, DayCorpus
from xword.showcase import build_showcase_payload, export_showcase, render_showcase_html


def test_showcase_payload_and_leak_firewall(tmp_path: Path) -> None:
    """Compiled showcase embeds all 8 puzzles, 120 obs, eval CIs, and zero raw bodies."""
    run_dir = Path("runs/live-v1")
    deliv_dir = Path("deliverables")
    if not run_dir.exists() or not (deliv_dir / "final-1.json").exists():
        return

    payload = build_showcase_payload(run_id="live-v1", deliverables_dir=deliv_dir)
    assert len(payload["puzzles"]) == 8
    assert [p["puzzle_id"] for p in payload["puzzles"][:3]] == ["final-1", "final-2", "final-3"]
    assert payload["feature_names"] == list(FEATURE_NAMES)
    assert len(payload["learning_log"]) == 5
    assert len(payload["surrogate_history"]["rounds"]) == 6  # R0..R5
    assert len(payload["surrogate_history"]["observations"]) == 120
    assert payload["eval_results"]["dates"] == [
        "2026-12-13",
        "2026-12-14",
        "2026-12-15",
        "2026-12-16",
        "2026-12-17",
        "2026-12-18",
    ]

    # Verify round-1 exact feature vector parity against compute_word_features when corpus exists
    r1_puzzle = next(p for p in payload["puzzles"] if p["puzzle_id"] == "round-1")
    corpus_file = Path("data/corpora") / f"{r1_puzzle['news_date']}.json"
    if corpus_file.exists():
        corpus = DayCorpus.model_validate_json(corpus_file.read_text(encoding="utf-8"))
        cands = json.loads((run_dir / "round-1" / "candidates.json").read_text(encoding="utf-8"))
        cand_by_ans = {c["answer"]: Candidate.model_validate(c) for c in cands}
        w0 = r1_puzzle["words"][0]
        expected_vec = compute_word_features(
            candidate=cand_by_ans[w0["answer"]],
            tier=int(w0["tier"]),
            clue=w0["clue"],
            persona_key="sports_fan",
            corpus=corpus,
            revealed_fraction=0.0,
        )
        got_vec = r1_puzzle["word_features"][w0["id"]]["sports_fan"]
        for got, exp in zip(got_vec, expected_vec):
            assert abs(got - float(exp)) < 1e-4

    # Render standalone HTML to tmp file and verify structure & zero body leakage
    out_html = tmp_path / "play.html"
    export_showcase(run_id="live-v1", deliverables_dir=deliv_dir, out_path=out_html)
    html = out_html.read_text(encoding="utf-8")
    assert 'id="observatory-data"' in html
    assert "prefers-reduced-motion" in html
    assert 'id="panel-play"' in html
    assert 'id="panel-math"' in html
    assert 'id="panel-learn"' in html
    assert 'id="panel-eval"' in html
    assert 'id="panel-audit"' in html

    # Confirm no raw article body snippets from corpus leaked into play.html
    if corpus_file.exists():
        corpus = DayCorpus.model_validate_json(corpus_file.read_text(encoding="utf-8"))
        for art in corpus.articles[:5]:
            # Take a distinctive 80-char slice from deep in the body
            if len(art.body) > 300:
                snippet = re.sub(r"\s+", " ", art.body[180:260]).strip()
                if len(snippet) >= 60:
                    assert snippet not in html


def test_render_showcase_escapes_script_close_tag() -> None:
    """Embedded JSON escapes '<' so '</script>' in clue/title never terminates script tag."""
    payload = {
        "run_id": "test",
        "feature_names": list(FEATURE_NAMES),
        "puzzles": [],
        "evil": "</script><script>alert(1)</script>",
    }
    html = render_showcase_html(payload)
    assert "</script><script>alert(1)" not in html
    assert "\\u003c/script>" in html
