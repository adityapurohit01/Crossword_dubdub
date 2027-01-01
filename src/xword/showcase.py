"""Safe offline data compiler and HTML bundler for the Crossword Observatory."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from xword.config import load_config
from xword.creator.features import (
    FEATURE_NAMES,
    build_persona_reading_texts,
    compute_word_features,
    tokenize_alpha,
)
from xword.models import Candidate, CreatorState, DayCorpus
from xword.news.corpus import load_corpus
from xword.report import load_improvement_jsonl
from xword.rules import MISS_LIMITS, PERSONAS


def _normalize_clue(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _compute_puzzle_crossings(words: list[dict[str, Any]]) -> list[list[int]]:
    """Return adjacency matrix indices: for each word i, list of intersecting word indices."""
    cell_map: dict[tuple[int, int], list[int]] = {}
    for idx, w in enumerate(words):
        dr, dc = (0, 1) if w["direction"] == "across" else (1, 0)
        r0, c0 = int(w["row"]) - 1, int(w["col"]) - 1
        for step in range(len(w["answer"])):
            cell_map.setdefault((r0 + dr * step, c0 + dc * step), []).append(idx)

    adj: list[set[int]] = [set() for _ in words]
    for entries in cell_map.values():
        if len(entries) >= 2:
            for a in entries:
                for b in entries:
                    if a != b:
                        adj[a].add(b)
    return [sorted(s) for s in adj]


def _synthesize_traces_from_plays(puzzle: dict[str, Any]) -> list[dict[str, Any]]:
    """Build turn-by-turn pattern_before/correct replay traces when traces.json is absent."""
    words_by_id = {w["id"]: w for w in puzzle.get("words", [])}
    out: list[dict[str, Any]] = []
    for play in puzzle.get("plays", []):
        board = [["#" for _ in range(9)] for _ in range(9)]
        for r_idx, row in enumerate(puzzle.get("grid", [])):
            for c_idx, ch in enumerate(row):
                board[r_idx][c_idx] = "#" if ch == "#" else "_"

        streak = 0
        attempts_out: list[dict[str, Any]] = []
        for turn_idx, att in enumerate(play.get("attempts", []), start=1):
            wid = att["word"]
            guess = att.get("guess", "")
            w = words_by_id[wid]
            dr, dc = (0, 1) if w["direction"] == "across" else (1, 0)
            r0, c0 = int(w["row"]) - 1, int(w["col"]) - 1
            pattern_before = "".join(
                board[r0 + dr * k][c0 + dc * k] for k in range(len(w["answer"]))
            )
            correct = bool(guess) and guess.upper() == w["answer"].upper()
            if correct:
                streak = 0
                for k, ch in enumerate(w["answer"].upper()):
                    board[r0 + dr * k][c0 + dc * k] = ch
            else:
                streak += 1
            attempts_out.append(
                {
                    "word": wid,
                    "guess": guess,
                    "correct": correct,
                    "pattern_before": pattern_before,
                    "candidates": [{"guess": guess, "confidence": 1.0}] if guess else [],
                    "confidence": 1.0 if guess else 0.0,
                    "turn": turn_idx,
                }
            )
        out.append(
            {
                "persona": play["persona"],
                "words_solved": play["words_solved"],
                "gave_up": play["gave_up"],
                "final_streak": streak,
                "attempts": attempts_out,
            }
        )
    return out


def _compute_features_for_puzzle(
    puzzle: dict[str, Any],
    candidates_list: list[dict[str, Any]] | None,
    top1_tiers: list[int] | None,
    data_dir: Path,
) -> tuple[dict[str, dict[str, list[float]]], list[dict[str, Any]]]:
    """Compute base 10-element features per word & persona without leaking raw bodies."""
    words = puzzle.get("words", [])
    cand_by_ans = {c["answer"]: c for c in (candidates_list or [])}
    news_date = puzzle["news_date"]
    corpus_file = data_dir / "corpora" / f"{news_date}.json"
    corpus: DayCorpus | None = load_corpus(news_date, data_dir) if corpus_file.exists() else None

    reading_texts = build_persona_reading_texts(corpus) if corpus else None
    all_headlines = "\n".join(a.title for a in corpus.articles) if corpus else None
    article_map = {a.id: a for a in corpus.articles} if corpus else None

    word_features: dict[str, dict[str, list[float]]] = {}
    enriched_words: list[dict[str, Any]] = []

    for idx, w in enumerate(words):
        ans = w["answer"]
        cand_raw = cand_by_ans.get(ans)
        tier: int | None = top1_tiers[idx] if top1_tiers and idx < len(top1_tiers) else None
        if tier is None and cand_raw:
            norm_clue = _normalize_clue(w["clue"])
            for t_str, c_text in cand_raw.get("clues", {}).items():
                if _normalize_clue(c_text) == norm_clue:
                    tier = int(t_str)
                    break

        verifier_score = float(cand_raw["verifier_score"]) if cand_raw else None
        tier_for_vec = tier if tier in (1, 2, 3) else 1

        feats_by_persona: dict[str, list[float]] = {}
        if corpus and cand_raw:
            cand_obj = Candidate.model_validate(cand_raw)
            for p_key in PERSONAS:
                vec = compute_word_features(
                    candidate=cand_obj,
                    tier=tier_for_vec,
                    clue=w["clue"],
                    persona_key=p_key,
                    corpus=corpus,
                    article_map=article_map,
                    persona_reading_texts=reading_texts,
                    all_headlines_text=all_headlines,
                    revealed_fraction=0.0,
                )
                feats_by_persona[p_key] = [round(float(v), 6) for v in vec]
        elif corpus:
            # Final puzzles share sample_puzzle.json schema without saved candidates.json:
            # compute exact features directly from the saved corpus + word metadata.
            from wordfreq import zipf_frequency

            from xword.creator.features import text_contains_answer

            art_title = w.get("source", {}).get("title", "")
            clue_toks = tokenize_alpha(w["clue"])
            head_toks = tokenize_alpha(art_title)
            overlap = (
                len(clue_toks & head_toks) / len(clue_toks | head_toks)
                if clue_toks and head_toks
                else 0.0
            )
            commonness = float(zipf_frequency(ans.lower(), "en")) / 8.0
            length_scaled = (len(ans) - 6.0) / 3.0
            in_headline = (
                1.0 if all_headlines and text_contains_answer(all_headlines, ans) else 0.0
            )
            for p_key, spec in PERSONAS.items():
                own_topic = 1.0 if w.get("topic") in spec.full_topics else 0.0
                in_reading = (
                    1.0
                    if reading_texts and text_contains_answer(reading_texts[p_key], ans)
                    else 0.0
                )
                feats_by_persona[p_key] = [
                    round(float(v), 6)
                    for v in (
                        1.0,
                        own_topic,
                        in_reading,
                        in_headline,
                        1.0 if tier_for_vec == 2 else 0.0,
                        1.0 if tier_for_vec == 3 else 0.0,
                        commonness,
                        length_scaled,
                        0.0,
                        overlap,
                    )
                ]

        word_features[w["id"]] = feats_by_persona
        enriched_words.append(
            {
                **w,
                "tier": tier,
                "verifier_score": verifier_score,
            }
        )

    return word_features, enriched_words


def _summarize_spend_ledger(path: Path) -> dict[str, Any]:
    """Aggregate exact API call counts, cache hits, tokens, and USD cost from a ledger."""
    if not path.exists():
        return {"present": False}
    raw = json.loads(path.read_text(encoding="utf-8"))
    records = raw.get("records", [])
    by_role = Counter(r["task_tag"].split(":")[0] for r in records)
    by_stage = Counter(":".join(r["task_tag"].split(":")[:2]) for r in records)
    live_calls = sum(1 for r in records if not r.get("cached", False))
    cache_hits = sum(1 for r in records if r.get("cached", False))
    return {
        "present": True,
        "total_calls": len(records),
        "live_calls": live_calls,
        "cache_hits": cache_hits,
        "input_tokens": int(raw.get("total_input_tokens", 0)),
        "output_tokens": int(raw.get("total_output_tokens", 0)),
        "cost_usd": round(float(raw.get("total_cost_usd", 0.0)), 6),
        "by_role": dict(by_role),
        "by_stage": dict(by_stage),
    }


def _summarize_final_batch(path: Path) -> dict[str, dict[str, Any]]:
    """Extract per-puzzle API call breakdown for final-1..3 (latest batch)."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    records = raw.get("records", [])
    # final_spend.json had an earlier standalone 2026-12-31 test at indices 0..29
    # before the 3-puzzle final batch starting at creator:extract:2026-12-29:sports.
    start_idx = 0
    for idx, rec in enumerate(records):
        if rec["task_tag"] == "creator:extract:2026-12-29:sports":
            start_idx = idx
            break
    batch = records[start_idx:]
    out: dict[str, dict[str, Any]] = {}
    for pid, dt in (("final-1", "2026-12-29"), ("final-2", "2026-12-30"), ("final-3", "2026-12-31")):
        creator_recs = [r for r in batch if dt in r["task_tag"]]
        player_recs = [r for r in batch if f":{pid}:" in r["task_tag"]]
        out[pid] = {
            "date": dt,
            "creator_calls": len(creator_recs),
            "creator_cached": sum(1 for r in creator_recs if r.get("cached")),
            "player_calls": len(player_recs),
            "player_by_persona": dict(Counter(r["task_tag"].split(":")[2] for r in player_recs)),
            "total_calls": len(creator_recs) + len(player_recs),
            "cost_usd": round(
                sum(float(r.get("cost_usd", 0.0)) for r in creator_recs + player_recs), 6
            ),
        }
    return out


def build_showcase_payload(
    *,
    config_path: Path = Path("config.yaml"),
    run_id: str = "live-v1",
    deliverables_dir: Path = Path("deliverables"),
) -> dict[str, Any]:
    """Compile all leak-free puzzle, math, learning, eval, and audit telemetry."""
    cfg = load_config(config_path)
    run_dir = cfg.run.runs_dir / run_id
    data_dir = cfg.run.data_dir

    puzzles: list[dict[str, Any]] = []

    # 1. Load Final 1..3
    for pid in ("final-1", "final-2", "final-3"):
        p_path = deliverables_dir / f"{pid}.json"
        if not p_path.exists():
            continue
        raw = json.loads(p_path.read_text(encoding="utf-8"))
        word_features, enriched_words = _compute_features_for_puzzle(
            raw, candidates_list=None, top1_tiers=None, data_dir=data_dir
        )
        puzzles.append(
            {
                "puzzle_id": raw["puzzle_id"],
                "news_date": raw["news_date"],
                "kind": "final",
                "grid": raw["grid"],
                "words": enriched_words,
                "crossings": _compute_puzzle_crossings(enriched_words),
                "word_features": word_features,
                "plays": raw["plays"],
                "traces": _synthesize_traces_from_plays(raw),
                "predictions": None,
                "top10": None,
                "meta": {"selection_reason": "Frozen v5 final generation (deterministic w_map)"},
            }
        )

    # 2. Load Training Rounds 1..5
    surrogate_rounds: list[dict[str, Any]] = []
    ace_proposals: list[dict[str, Any]] = []
    last_state: CreatorState | None = None
    round_api_breakdown: dict[str, dict[str, Any]] = {}

    spend_path = run_dir / "spend.json"
    spend_records = (
        json.loads(spend_path.read_text(encoding="utf-8")).get("records", [])
        if spend_path.exists()
        else []
    )

    for r_num in range(1, 6):
        r_dir = run_dir / f"round-{r_num}"
        p_path = r_dir / f"round-{r_num}.json"
        if not p_path.exists():
            continue
        raw = json.loads(p_path.read_text(encoding="utf-8"))
        cand_path = r_dir / "candidates.json"
        cands = json.loads(cand_path.read_text(encoding="utf-8")) if cand_path.exists() else []
        top10_path = r_dir / "top10.json"
        top10 = json.loads(top10_path.read_text(encoding="utf-8")) if top10_path.exists() else []
        top1_tiers = top10[0]["tiers"] if top10 else None
        pred_path = r_dir / "predictions.json"
        preds = json.loads(pred_path.read_text(encoding="utf-8")) if pred_path.exists() else None
        trace_path = r_dir / "traces.json"
        traces = (
            json.loads(trace_path.read_text(encoding="utf-8"))
            if trace_path.exists()
            else _synthesize_traces_from_plays(raw)
        )
        meta_path = r_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        manifest_path = r_dir / "manifest.json"
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.exists()
            else {}
        )

        word_features, enriched_words = _compute_features_for_puzzle(
            raw, candidates_list=cands, top1_tiers=top1_tiers, data_dir=data_dir
        )

        puzzles.append(
            {
                "puzzle_id": raw["puzzle_id"],
                "news_date": raw["news_date"],
                "kind": "train",
                "round_num": r_num,
                "grid": raw["grid"],
                "words": enriched_words,
                "crossings": _compute_puzzle_crossings(enriched_words),
                "word_features": word_features,
                "plays": raw["plays"],
                "traces": traces,
                "predictions": preds,
                "top10": top10,
                "meta": {
                    **meta,
                    "candidate_count": len(cands),
                    "article_count": len(manifest.get("articles", [])),
                    "dropped_counts": manifest.get("dropped_counts", {}),
                },
            }
        )

        state_before_path = r_dir / "state_before.json"
        state_after_path = r_dir / "state_after.json"
        if r_num == 1 and state_before_path.exists():
            sb = CreatorState.model_validate_json(state_before_path.read_text(encoding="utf-8"))
            surrogate_rounds.append(
                {
                    "round_num": 0,
                    "version": sb.version,
                    "n_observations": len(sb.observations),
                    "weight_mean": [round(float(x), 6) for x in sb.weight_mean],
                    "weight_cov": [[round(float(v), 6) for v in row] for row in sb.weight_cov],
                }
            )
        if state_after_path.exists():
            sa = CreatorState.model_validate_json(state_after_path.read_text(encoding="utf-8"))
            last_state = sa
            surrogate_rounds.append(
                {
                    "round_num": r_num,
                    "version": sa.version,
                    "n_observations": len(sa.observations),
                    "weight_mean": [round(float(x), 6) for x in sa.weight_mean],
                    "weight_cov": [[round(float(v), 6) for v in row] for row in sa.weight_cov],
                }
            )

        dt = raw["news_date"]
        c_recs = [
            r
            for r in spend_records
            if dt in r["task_tag"] or r["task_tag"].endswith(f":round-{r_num}")
        ]
        p_recs = [r for r in spend_records if f":round-{r_num}:" in r["task_tag"]]
        round_api_breakdown[f"round-{r_num}"] = {
            "date": dt,
            "creator_calls": len(c_recs),
            "player_calls": len(p_recs),
            "player_by_persona": dict(Counter(r["task_tag"].split(":")[2] for r in p_recs)),
            "total_calls": len(c_recs) + len(p_recs),
        }

    # 3. Learning log (including ACE diffs)
    log_records = [
        rec.model_dump() for rec in load_improvement_jsonl(run_dir / "improvement_log.jsonl")
    ]
    for rec in log_records:
        for diff in rec.get("playbook_diff", []):
            ace_proposals.append(
                {
                    "round_num": rec["round_num"],
                    "news_date": rec["news_date"],
                    **diff,
                }
            )

    # 4. Held-out Eval results
    eval_path = run_dir / "eval_results.json"
    eval_results = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else None

    # 5. Audit / Spend / Observations
    freeze_hash_path = run_dir / "player_freeze_hash.txt"
    freeze_hash = (
        freeze_hash_path.read_text(encoding="utf-8").strip()
        if freeze_hash_path.exists()
        else ""
    )

    observations = (
        [
            {
                "round_num": o.round_num,
                "persona": o.persona,
                "word_id": o.word_id,
                "features": [round(float(v), 6) for v in o.features],
                "solved": o.solved,
            }
            for o in last_state.observations
        ]
        if last_state
        else []
    )

    return {
        "run_id": run_id,
        "feature_names": list(FEATURE_NAMES),
        "personas": {
            k: {
                "key": spec.key,
                "description": spec.description,
                "full_topics": list(spec.full_topics),
                "miss_limit": spec.miss_limit,
            }
            for k, spec in PERSONAS.items()
        },
        "miss_limits": dict(MISS_LIMITS),
        "config_summary": {
            "creator_provider": cfg.llm.creator.provider,
            "creator_model": cfg.llm.creator.model,
            "player_provider": cfg.llm.player.fallback_provider or cfg.llm.player.provider,
            "player_model": cfg.llm.player.fallback_model or cfg.llm.player.model,
            "prior_variance": cfg.creator.prior_variance,
            "mc_rollouts": cfg.creator.mc_rollouts,
            "stage_a_top_k": cfg.creator.stage_a_top_k,
            "max_grid_layouts": cfg.creator.max_layouts,
            "dist_penalty": cfg.creator.band_penalty_weight,
            "quality_bonus": cfg.creator.quality_weight,
            "dates": cfg.dates.model_dump(),
        },
        "puzzles": puzzles,
        "surrogate_history": {
            "rounds": surrogate_rounds,
            "observations": observations,
            "playbook": [b.model_dump() for b in last_state.playbook] if last_state else [],
            "ace_proposals": ace_proposals,
        },
        "learning_log": log_records,
        "eval_results": eval_results,
        "audit": {
            "player_freeze_hash": freeze_hash,
            "git_commit": log_records[0]["git_commit"] if log_records else "",
            "spend": {
                "train": _summarize_spend_ledger(run_dir / "spend.json"),
                "eval": _summarize_spend_ledger(run_dir / "eval_spend.json"),
                "final": _summarize_spend_ledger(run_dir / "final_spend.json"),
                "final_by_puzzle": _summarize_final_batch(run_dir / "final_spend.json"),
                "train_by_round": round_api_breakdown,
            },
        },
    }


def render_showcase_html(
    payload: dict[str, Any],
    template_path: Path | None = None,
) -> str:
    """Inject the compiled JSON payload cleanly into the offline HTML template."""
    tpl_path = template_path or (Path(__file__).parent / "ui" / "template.html")
    template = tpl_path.read_text(encoding="utf-8")
    # Escape '<' as '\u003c' inside embedded JSON to prevent accidental </script> termination.
    payload_json = json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
    marker = "/*__OBSERVATORY_DATA__*/"
    if marker not in template:
        raise ValueError(f"Template {tpl_path} missing placeholder marker {marker!r}")
    return template.replace(marker, payload_json, 1)


def export_showcase(
    *,
    config_path: Path = Path("config.yaml"),
    run_id: str = "live-v1",
    deliverables_dir: Path = Path("deliverables"),
    out_path: Path = Path("deliverables/play.html"),
) -> Path:
    """Compile showcase payload from disk artifacts and write standalone HTML."""
    payload = build_showcase_payload(
        config_path=config_path,
        run_id=run_id,
        deliverables_dir=deliverables_dir,
    )
    html = render_showcase_html(payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
