"""Deterministic Player turn loop, pattern filter, streak caps, and freeze hash."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Callable

from xword.config import AppConfig
from xword.llm import LLMClient
from xword.models import (
    AttemptTrace,
    CandidateGuess,
    DayCorpus,
    PersonaPlayResult,
    PublicEntry,
    PublicPuzzle,
)
from xword.player.agent import query_player_candidates
from xword.player.prompt import PLAYER_SYSTEM_PROMPT_TEMPLATE, build_reading_set
from xword.rules import GRID_SIZE, MISS_LIMITS, PERSONAS

CheckGuessFn = Callable[[str, str], bool]


def compute_player_freeze_hash(config: AppConfig) -> str:
    """Compute SHA-256 over Player source files, frozen prompt, model ID, and params."""
    player_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()

    for py_file in sorted(player_dir.glob("*.py")):
        h.update(py_file.name.encode("utf-8"))
        h.update(b"\n")
        h.update(py_file.read_bytes())
        h.update(b"\n")

    player_cfg = config.llm.player
    provider = player_cfg.provider
    model = player_cfg.model
    if config.llm.mode == "mock":
        provider = "mock"
        model = "mock"
    elif provider == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
        provider = player_cfg.fallback_provider
        model = player_cfg.fallback_model

    meta = {
        "system_prompt": PLAYER_SYSTEM_PROMPT_TEMPLATE,
        "provider": provider,
        "model": model,
        "temperature": player_cfg.temperature,
        "max_output_tokens": player_cfg.max_output_tokens,
        "miss_limits": MISS_LIMITS,
    }
    h.update(json.dumps(meta, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def _init_board(mask: list[str]) -> list[list[str]]:
    if len(mask) != GRID_SIZE:
        raise ValueError(f"Expected {GRID_SIZE} grid rows, got {len(mask)}")
    board: list[list[str]] = []
    for row in mask:
        if len(row) != GRID_SIZE:
            raise ValueError(f"Expected {GRID_SIZE} grid cols, got {len(row)}")
        board.append(["#" if ch == "#" else "_" for ch in row])
    return board


def _entry_cells(entry: PublicEntry) -> list[tuple[int, int]]:
    r0 = entry.row - 1
    c0 = entry.col - 1
    if entry.direction == "across":
        return [(r0, c0 + i) for i in range(entry.length)]
    return [(r0 + i, c0) for i in range(entry.length)]


def _read_pattern(board: list[list[str]], entry: PublicEntry) -> str:
    return "".join(board[r][c] for r, c in _entry_cells(entry))


def _write_word(board: list[list[str]], entry: PublicEntry, word: str) -> None:
    for (r, c), ch in zip(_entry_cells(entry), word):
        board[r][c] = ch


def matches_pattern(guess: str, pattern: str) -> bool:
    """Enforce exact length, A-Z characters, and crossing-letter agreement."""
    if len(guess) != len(pattern):
        return False
    if not re.fullmatch(r"[A-Z]+", guess):
        return False
    for g_ch, p_ch in zip(guess, pattern):
        if p_ch != "_" and g_ch != p_ch:
            return False
    return True


def play_puzzle(
    *,
    puzzle: PublicPuzzle,
    corpus: DayCorpus,
    persona_key: str,
    llm: LLMClient,
    check_guess: CheckGuessFn,
) -> PersonaPlayResult:
    """Run the deterministic crossword play harness for one persona."""
    if persona_key not in PERSONAS:
        raise ValueError(f"Unknown persona: {persona_key!r}")

    limit = MISS_LIMITS[persona_key]
    persona = PERSONAS[persona_key]
    reading_set = build_reading_set(corpus, persona)
    board = _init_board(puzzle.mask)
    entry_order = {e.id: idx for idx, e in enumerate(puzzle.entries)}
    entry_map = {e.id: e for e in puzzle.entries}

    solved: set[str] = set()
    attempted_ever: set[str] = set()
    missed_at_pattern: dict[str, str] = {}
    attempts: list[AttemptTrace] = []
    streak = 0
    turn = 0
    llm_round = 0

    def _submit_crossing_completions() -> bool:
        """Auto-submit any unsolved word fully revealed by crossings. Returns True if any solved."""
        nonlocal streak, turn
        any_new_solve = False
        for entry in puzzle.entries:
            if entry.id in solved:
                continue
            pat = _read_pattern(board, entry)
            if "_" in pat:
                continue
            if entry.id in missed_at_pattern and missed_at_pattern[entry.id] == pat:
                continue
            if streak >= limit:
                break
            turn += 1
            ok = bool(check_guess(entry.id, pat))
            attempts.append(
                AttemptTrace(
                    word=entry.id,
                    guess=pat,
                    correct=ok,
                    pattern_before=pat,
                    candidates=[CandidateGuess(guess=pat, confidence=1.0)],
                    confidence=1.0,
                    turn=turn,
                )
            )
            attempted_ever.add(entry.id)
            if ok:
                solved.add(entry.id)
                streak = 0
                any_new_solve = True
            else:
                streak += 1
                missed_at_pattern[entry.id] = pat
        return any_new_solve

    while streak < limit and len(solved) < len(puzzle.entries):
        if _submit_crossing_completions():
            continue
        if streak >= limit or len(solved) >= len(puzzle.entries):
            break

        patterns: dict[str, str] = {}
        eligible_ids: list[str] = []
        for entry in puzzle.entries:
            if entry.id in solved:
                continue
            pat = _read_pattern(board, entry)
            patterns[entry.id] = pat
            if entry.id in missed_at_pattern and missed_at_pattern[entry.id] == pat:
                continue
            eligible_ids.append(entry.id)

        if not eligible_ids:
            break

        llm_round += 1
        raw_candidates = query_player_candidates(
            llm=llm,
            puzzle=puzzle,
            corpus=corpus,
            persona_key=persona_key,
            patterns=patterns,
            eligible_ids=eligible_ids,
            turn_num=llm_round,
            reading_set=reading_set,
        )

        # Build prioritized queue of valid candidates across all eligible unsolved clues.
        valid_by_word: dict[str, list[CandidateGuess]] = {}
        for eid in eligible_ids:
            pat = patterns[eid]
            valid = [c for c in raw_candidates.get(eid, []) if matches_pattern(c.guess, pat)]
            if valid:
                valid_by_word[eid] = valid

        if not valid_by_word:
            break

        # Flatten and rank (confidence desc, canonical entry order asc).
        ranked_actions: list[tuple[float, int, str, CandidateGuess]] = []
        for eid, cands in valid_by_word.items():
            for cand in cands:
                ranked_actions.append((cand.confidence, -entry_order[eid], eid, cand))
        ranked_actions.sort(key=lambda item: (item[0], item[1]), reverse=True)

        made_progress = False
        for _conf, _neg_idx, eid, cand in ranked_actions:
            if streak >= limit:
                break
            if eid in solved:
                continue
            pat_now = _read_pattern(board, entry_map[eid])
            if eid in missed_at_pattern and missed_at_pattern[eid] == pat_now:
                continue
            if not matches_pattern(cand.guess, pat_now):
                continue

            turn += 1
            ok = bool(check_guess(eid, cand.guess))
            attempts.append(
                AttemptTrace(
                    word=eid,
                    guess=cand.guess,
                    correct=ok,
                    pattern_before=pat_now,
                    candidates=valid_by_word[eid],
                    confidence=cand.confidence,
                    turn=turn,
                )
            )
            attempted_ever.add(eid)
            if ok:
                _write_word(board, entry_map[eid], cand.guess)
                solved.add(eid)
                streak = 0
                made_progress = True
                break  # Re-query LLM with newly revealed crossing letters
            else:
                streak += 1
                missed_at_pattern[eid] = pat_now

        if not made_progress:
            # No valid candidate succeeded in this round; proceed to empty-guess padding if allowed.
            break

    # Rule #8: Pad never-attempted unsolved words with empty guesses in canonical ID order,
    # ALWAYS checking streak < limit BEFORE appending every single empty guess.
    for entry in puzzle.entries:
        if entry.id in solved or entry.id in attempted_ever:
            continue
        if streak >= limit:
            break
        turn += 1
        pat = _read_pattern(board, entry)
        _ = check_guess(entry.id, "")
        attempts.append(
            AttemptTrace(
                word=entry.id,
                guess="",
                correct=False,
                pattern_before=pat,
                candidates=[],
                confidence=0.0,
                turn=turn,
            )
        )
        attempted_ever.add(entry.id)
        streak += 1

    return PersonaPlayResult(
        persona=persona_key,
        words_solved=len(solved),
        gave_up=(streak >= limit),
        final_streak=streak,
        attempts=attempts,
    )
