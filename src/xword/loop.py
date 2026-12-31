"""Unattended 5-round resumable training loop and frozen final puzzle generation."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import typer

from xword.checker import (
    build_exported_puzzle_dict,
    export_and_check_puzzle,
    layout_to_public_puzzle,
)
from xword.config import AppConfig, load_config
from xword.creator.extract import extract_and_draft_candidates
from xword.creator.features import (
    FEATURE_NAMES,
    build_persona_reading_texts,
    compute_word_features,
)
from xword.creator.grid import GridLayout, generate_layouts
from xword.creator.optimize import OptimizationResult, PERSONA_KEYS, select_best_puzzle
from xword.creator.reflect import reflect_on_round
from xword.creator.surrogate import BayesianLogisticSurrogate, brier_score
from xword.creator.validate import validate_candidates
from xword.llm import LLMClient
from xword.mock_llm import default_mock_handler
from xword.models import (
    Candidate,
    CreatorState,
    DayCorpus,
    PersonaPlayResult,
    PlaybookBullet,
    PlaybookEvidence,
    PublicEntry,
    SurrogateObservation,
)
from xword.news.fetch import fetch_and_cache_day
from xword.player.harness import compute_player_freeze_hash, play_puzzle
from xword.report import (
    RoundReportRecord,
    append_improvement_jsonl,
    load_improvement_jsonl,
    write_improvement_markdown,
)


def check_git_state(require_clean: bool) -> str:
    """Verify git cleanliness when required and return HEAD commit SHA."""
    try:
        top = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            text=True,
            check=False,
        )
        if top.returncode != 0 or top.stdout.strip() != "true":
            if require_clean:
                raise RuntimeError(
                    "Git repository required for official `xword run` (use `--allow-dirty` for dev)."
                )
            return "no-git"

        if require_clean:
            status = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
            )
            if status.stdout.strip():
                raise RuntimeError(
                    "Working tree is dirty. Commit changes before official `xword run`, "
                    "or pass `--allow-dirty` for local dev."
                )

        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        return sha.stdout.strip() if sha.returncode == 0 else "uncommitted-head"
    except FileNotFoundError:
        if require_clean:
            raise RuntimeError("git executable not found.")
        return "no-git"


def create_puzzle_from_corpus(
    *,
    puzzle_id: str,
    corpus: DayCorpus,
    state: CreatorState,
    llm: LLMClient,
    config: AppConfig,
    seed: int,
    deterministic: bool,
    static_prompt_mode: bool = False,
) -> tuple[OptimizationResult, list[Candidate], list[GridLayout]]:
    """Run Creator extract -> validate -> grid -> optimize on one DayCorpus."""
    if static_prompt_mode:
        playbook = [
            PlaybookBullet(
                id="static_target_guide",
                rule=(
                    "Target 5-6 solved words per persona (sports=3 misses, ent=4, curr=6): "
                    "balance headline clues with body-detail clues and familiar general words."
                ),
                evidence=[PlaybookEvidence(round=1, word="1A", persona="sports_fan")],
            )
        ]
    else:
        playbook = state.playbook

    drafted = extract_and_draft_candidates(
        corpus=corpus,
        llm=llm,
        playbook=playbook,
        max_clue_chars=config.creator.max_clue_chars,
    )
    verified = validate_candidates(
        candidates=drafted,
        corpus=corpus,
        llm=llm,
        min_verifier_score=config.creator.min_verifier_score,
        max_clue_chars=config.creator.max_clue_chars,
    )
    if len(verified) < config.game.words_per_puzzle:
        raise RuntimeError(
            f"Only {len(verified)} verified candidates for {corpus.news_date}; need >= 8."
        )

    layouts = generate_layouts(
        verified,
        seed=seed,
        max_layouts=config.creator.max_layouts,
        timeout_seconds=config.creator.grid_search_timeout_seconds,
        words_per_puzzle=config.game.words_per_puzzle,
    )
    if not layouts:
        raise RuntimeError(f"Grid search produced 0 valid 9x9 layouts for {corpus.news_date}.")

    surrogate = BayesianLogisticSurrogate.from_state(
        state,
        prior_variance=config.creator.prior_variance,
        tol=config.creator.newton_tol,
        max_iter=config.creator.newton_max_iter,
    )
    opt = select_best_puzzle(
        layouts=layouts,
        corpus=corpus,
        surrogate=surrogate,
        config=config,
        seed=seed,
        deterministic=deterministic,
        has_observations=(not static_prompt_mode and len(state.observations) > 0),
    )
    return opt, verified, layouts


def play_all_personas(
    *,
    puzzle_id: str,
    opt: OptimizationResult,
    corpus: DayCorpus,
    llm: LLMClient,
) -> list[PersonaPlayResult]:
    """Evaluate a puzzle using the frozen Player harness across all 3 personas."""
    answer_lookup = {pw.id: pw.candidate.answer for pw in opt.layout.words}
    public_puzzle = layout_to_public_puzzle(puzzle_id, opt.layout, opt.tiers)

    results: list[PersonaPlayResult] = []
    for p_key in PERSONA_KEYS:
        res = play_puzzle(
            puzzle=public_puzzle,
            corpus=corpus,
            persona_key=p_key,
            llm=llm,
            check_guess=lambda wid, guess: answer_lookup.get(wid) == guess,
        )
        results.append(res)
    return results


def build_round_observations(
    *,
    round_num: int,
    opt: OptimizationResult,
    traces: list[PersonaPlayResult],
    corpus: DayCorpus,
) -> list[SurrogateObservation]:
    """Extract censored word-attempt observations (excluding unattempted words after give-up)."""
    article_map = {a.id: a for a in corpus.articles}
    reading_texts = build_persona_reading_texts(corpus)
    all_headlines = "\n".join(a.title for a in corpus.articles)
    word_map = {
        pw.id: (pw.candidate, tier)
        for pw, tier in zip(opt.layout.words, opt.tiers)
    }

    obs: list[SurrogateObservation] = []
    for tr in traces:
        for att in tr.attempts:
            cand, tier = word_map[att.word]
            clue = cand.clues.get(tier) or next(iter(cand.clues.values()))
            rev_frac = (
                sum(1 for ch in att.pattern_before if ch != "_") / len(att.pattern_before)
                if att.pattern_before
                else 0.0
            )
            fvec = compute_word_features(
                candidate=cand,
                tier=tier,
                clue=clue,
                persona_key=tr.persona,
                corpus=corpus,
                article_map=article_map,
                persona_reading_texts=reading_texts,
                all_headlines_text=all_headlines,
                revealed_fraction=rev_frac,
            )
            obs.append(
                SurrogateObservation(
                    round_num=round_num,
                    persona=tr.persona,
                    word_id=att.word,
                    features=[float(x) for x in fvec],
                    solved=1 if att.correct else 0,
                )
            )
    return obs


def run_training_loop(
    config_path: Path,
    run_id: str | None = None,
    allow_dirty: bool = False,
) -> Path:
    """Execute the unattended, crash-resumable 5-round Creator-Player training loop."""
    config = load_config(config_path)
    git_sha = check_git_state(require_clean=config.run.require_clean_git and not allow_dirty)

    actual_run_id = run_id or (
        f"{config.run.id_prefix}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    )
    run_dir = config.run.runs_dir / actual_run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    ledger_path = run_dir / "spend.json"
    mock_fn = default_mock_handler if config.llm.mode == "mock" else None
    llm = LLMClient(config, ledger_path=ledger_path, mock_handler=mock_fn)

    freeze_hash_initial = compute_player_freeze_hash(config)
    hash_file = run_dir / "player_freeze_hash.txt"
    if hash_file.exists():
        recorded = hash_file.read_text(encoding="utf-8").strip()
        if recorded != freeze_hash_initial:
            raise RuntimeError(
                f"Player freeze hash changed since run started: {recorded} != {freeze_hash_initial}"
            )
    else:
        hash_file.write_text(freeze_hash_initial, encoding="utf-8")

    state = CreatorState(
        version=0,
        feature_names=list(FEATURE_NAMES),
        weight_mean=[0.0] * len(FEATURE_NAMES),
        weight_cov=(
            config.creator.prior_variance * np.eye(len(FEATURE_NAMES))
        ).tolist(),
        observations=[],
        playbook=[],
    )

    seen_answers: set[str] = set()
    jsonl_path = run_dir / "improvement_log.jsonl"
    md_path = run_dir / "improvement_log.md"
    news_source_override = "mock" if config.llm.mode == "mock" else None

    for round_idx, news_date in enumerate(config.dates.train, start=1):
        round_dir = run_dir / f"round-{round_idx}"
        state_after_path = round_dir / "state_after.json"
        puzzle_path = round_dir / f"round-{round_idx}.json"

        current_hash = compute_player_freeze_hash(config)
        if current_hash != freeze_hash_initial:
            raise RuntimeError(
                f"Player freeze hash drifted at round {round_idx}: "
                f"{current_hash} != {freeze_hash_initial}"
            )

        if state_after_path.exists() and puzzle_path.exists():
            state = CreatorState.model_validate_json(
                state_after_path.read_text(encoding="utf-8")
            )
            puzzle_data = json.loads(puzzle_path.read_text(encoding="utf-8"))
            seen_answers.update(w["answer"] for w in puzzle_data["words"])
            typer.echo(f"Skipping completed round-{round_idx} ({news_date})")
            continue

        round_dir.mkdir(parents=True, exist_ok=True)
        corpus, manifest = fetch_and_cache_day(
            news_date=news_date, config=config, source_override=news_source_override
        )
        (round_dir / "manifest.json").write_text(
            manifest.model_dump_json(indent=2), encoding="utf-8"
        )
        (round_dir / "state_before.json").write_text(
            state.model_dump_json(indent=2), encoding="utf-8"
        )

        spend_before = llm.ledger.total_cost_usd
        puzzle_id = f"round-{round_idx}"
        opt, verified, _layouts = create_puzzle_from_corpus(
            puzzle_id=puzzle_id,
            corpus=corpus,
            state=state,
            llm=llm,
            config=config,
            seed=config.run.seed + round_idx,
            deterministic=False,
        )

        (round_dir / "candidates.json").write_text(
            json.dumps([c.model_dump() for c in verified], indent=2), encoding="utf-8"
        )
        (round_dir / "top10.json").write_text(
            json.dumps([f.model_dump() for f in opt.top10], indent=2), encoding="utf-8"
        )
        (round_dir / "predictions.json").write_text(
            json.dumps([p.model_dump() for p in opt.predictions], indent=2),
            encoding="utf-8",
        )

        traces = play_all_personas(
            puzzle_id=puzzle_id, opt=opt, corpus=corpus, llm=llm
        )
        puzzle_dict = build_exported_puzzle_dict(
            puzzle_id=puzzle_id,
            news_date=corpus.news_date,
            layout=opt.layout,
            tiers=opt.tiers,
            corpus=corpus,
            traces=traces,
        )
        export_and_check_puzzle(puzzle_dict, puzzle_path)
        (round_dir / "traces.json").write_text(
            json.dumps([t.model_dump() for t in traces], indent=2), encoding="utf-8"
        )

        surrogate_before = BayesianLogisticSurrogate.from_state(
            state,
            prior_variance=config.creator.prior_variance,
            tol=config.creator.newton_tol,
            max_iter=config.creator.newton_max_iter,
        )
        round_obs = build_round_observations(
            round_num=round_idx, opt=opt, traces=traces, corpus=corpus
        )
        if round_obs:
            X_round = np.array([o.features for o in round_obs], dtype=np.float64)
            y_round = np.array([o.solved for o in round_obs], dtype=np.float64)
            round_brier = brier_score(y_round, surrogate_before.predict_proba(X_round))
        else:
            round_brier = 0.0

        cum_obs = list(state.observations) + round_obs
        surrogate_after = BayesianLogisticSurrogate(
            n_features=len(FEATURE_NAMES),
            prior_variance=config.creator.prior_variance,
            tol=config.creator.newton_tol,
            max_iter=config.creator.newton_max_iter,
        ).fit_observations(cum_obs)

        answers_map = {pw.id: pw.candidate.answer for pw in opt.layout.words}
        tiers_map = {pw.id: t for pw, t in zip(opt.layout.words, opt.tiers)}
        pub_entries = layout_to_public_puzzle(puzzle_id, opt.layout, opt.tiers).entries
        pred_summary = "; ".join(
            f"{p.persona}: E={p.expected_solved:.2f}, P[5-6]={p.p_in_band:.2f}"
            for p in opt.predictions
        )
        new_playbook, pb_diff = reflect_on_round(
            round_num=round_idx,
            entries=pub_entries,
            answers=answers_map,
            tiers=tiers_map,
            traces=traces,
            predictions_summary=pred_summary,
            current_playbook=state.playbook,
            seen_answers=seen_answers,
            corpus=corpus,
            llm=llm,
            max_bullets=config.creator.max_playbook_bullets,
            max_chars=config.creator.max_bullet_chars,
        )
        seen_answers.update(answers_map.values())

        fnames, w_mean_after, w_cov_after = surrogate_after.to_state_fields()
        new_state = CreatorState(
            version=state.version + 1,
            feature_names=fnames,
            weight_mean=w_mean_after,
            weight_cov=w_cov_after,
            observations=cum_obs,
            playbook=new_playbook,
        )
        state_after_path.write_text(new_state.model_dump_json(indent=2), encoding="utf-8")

        w_before = np.array(state.weight_mean, dtype=np.float64)
        w_after = np.array(w_mean_after, dtype=np.float64)
        deltas = np.abs(w_after - w_before)
        top_idx = np.argsort(-deltas)[:4]
        weight_shifts = [
            {
                "feature": FEATURE_NAMES[int(i)],
                "before": round(float(w_before[int(i)]), 4),
                "after": round(float(w_after[int(i)]), 4),
            }
            for i in top_idx
        ]

        topic_mix: dict[str, int] = {}
        tier_mix: dict[str, int] = {}
        for pw, t in zip(opt.layout.words, opt.tiers):
            topic_mix[pw.candidate.topic] = topic_mix.get(pw.candidate.topic, 0) + 1
            tier_mix[f"T{t}"] = tier_mix.get(f"T{t}", 0) + 1

        solved_dict = {t.persona: t.words_solved for t in traces}
        gave_up_dict = {t.persona: t.gave_up for t in traces}
        in_band = sum(1 for v in solved_dict.values() if 5 <= v <= 6)
        round_spend = llm.ledger.total_cost_usd - spend_before

        meta = {
            "round_num": round_idx,
            "news_date": news_date,
            "git_commit": git_sha,
            "player_freeze_hash": current_hash,
            "selection_reason": opt.selection_reason,
            "round_spend_usd": round_spend,
            "total_spend_usd": llm.ledger.total_cost_usd,
        }
        (round_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        rec = RoundReportRecord(
            round_num=round_idx,
            puzzle_id=puzzle_id,
            news_date=news_date,
            git_commit=git_sha,
            player_freeze_hash=current_hash,
            solved_per_persona=solved_dict,
            gave_up_per_persona=gave_up_dict,
            predicted_solves={p.persona: p.expected_solved for p in opt.predictions},
            predicted_p_in_band={p.persona: p.p_in_band for p in opt.predictions},
            brier_score=round_brier,
            top_weight_shifts=weight_shifts,
            playbook_diff=pb_diff,
            feature_mix={"topics": topic_mix, "tiers": tier_mix},
            token_spend_usd=round_spend,
            summary_text=(
                f"{in_band}/3 personas landed in [5, 6] "
                f"(sports={solved_dict['sports_fan']}, ent={solved_dict['entertainment_fan']}, "
                f"curr={solved_dict['current_affairs_fan']}); pre-play Brier={round_brier:.4f}; "
                f"cumulative observations={len(cum_obs)}."
            ),
        )
        append_improvement_jsonl(rec, jsonl_path)
        all_recs = load_improvement_jsonl(jsonl_path)
        write_improvement_markdown(all_recs, md_path)

        state = new_state
        typer.echo(f"Completed {puzzle_id} ({news_date}): {rec.summary_text}")

    return run_dir


def run_final_generation(
    config_path: Path,
    run_id: str,
    dates: list[str],
) -> list[Path]:
    """Generate deliverables/final-1..3.json with frozen final CreatorState (no updates)."""
    config = load_config(config_path)
    run_dir = config.run.runs_dir / run_id
    state_candidates = sorted(run_dir.glob("round-*/state_after.json"))
    if not state_candidates:
        raise FileNotFoundError(f"No state_after.json found under {run_dir}")
    frozen_state = CreatorState.model_validate_json(
        state_candidates[-1].read_text(encoding="utf-8")
    )

    mock_fn = default_mock_handler if config.llm.mode == "mock" else None
    llm = LLMClient(config, ledger_path=run_dir / "final_spend.json", mock_handler=mock_fn)
    news_source_override = "mock" if config.llm.mode == "mock" else None

    deliverables_dir = config.run.deliverables_dir
    deliverables_dir.mkdir(parents=True, exist_ok=True)
    exported: list[Path] = []

    for idx, news_date in enumerate(dates, start=1):
        puzzle_id = f"final-{idx}"
        corpus, _manifest = fetch_and_cache_day(
            news_date=news_date, config=config, source_override=news_source_override
        )
        opt, _verified, _layouts = create_puzzle_from_corpus(
            puzzle_id=puzzle_id,
            corpus=corpus,
            state=frozen_state,
            llm=llm,
            config=config,
            seed=config.run.seed + 100 + idx,
            deterministic=True,
        )
        traces = play_all_personas(
            puzzle_id=puzzle_id, opt=opt, corpus=corpus, llm=llm
        )
        puzzle_dict = build_exported_puzzle_dict(
            puzzle_id=puzzle_id,
            news_date=corpus.news_date,
            layout=opt.layout,
            tiers=opt.tiers,
            corpus=corpus,
            traces=traces,
        )
        out_path = deliverables_dir / f"{puzzle_id}.json"
        export_and_check_puzzle(puzzle_dict, out_path)
        exported.append(out_path)
        typer.echo(f"Exported and verified {out_path}")

    log_src = run_dir / "improvement_log.md"
    if log_src.exists():
        shutil.copy2(log_src, deliverables_dir / "improvement_log.md")

    return exported
