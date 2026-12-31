"""Deterministic seeded MRV/beam 9x9 crossword layout generator."""

from __future__ import annotations

import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass

from xword.models import Candidate, Direction
from xword.rules import GRID_SIZE, TOPICS, WORDS_PER_PUZZLE


@dataclass(frozen=True)
class PlacedWord:
    """Single word placed on a 9x9 grid with canonical crossword ID."""

    id: str
    candidate: Candidate
    direction: Direction
    row: int  # 1-based
    col: int  # 1-based


@dataclass
class GridLayout:
    """Complete valid 9x9 8-word crossword layout."""

    mask: list[str]
    filled_grid: list[str]
    words: list[PlacedWord]
    crossings: int
    across_count: int
    down_count: int


def _can_place(
    board: list[list[str]],
    dir_mask: list[list[int]],
    word: str,
    r0: int,
    c0: int,
    direction: Direction,
) -> tuple[bool, int]:
    """Check incremental placement invariants; return (valid, new_crossings)."""
    length = len(word)
    dr, dc = (0, 1) if direction == "across" else (1, 0)
    dir_bit = 1 if direction == "across" else 2

    end_r = r0 + dr * (length - 1)
    end_c = c0 + dc * (length - 1)
    if r0 < 0 or c0 < 0 or end_r >= GRID_SIZE or end_c >= GRID_SIZE:
        return False, 0

    # Must have boundary / empty cell immediately before start and after end
    br, bc = r0 - dr, c0 - dc
    if 0 <= br < GRID_SIZE and 0 <= bc < GRID_SIZE and board[br][bc] != "#":
        return False, 0
    ar, ac = end_r + dr, end_c + dc
    if 0 <= ar < GRID_SIZE and 0 <= ac < GRID_SIZE and board[ar][ac] != "#":
        return False, 0

    crossings = 0
    for i, ch in enumerate(word):
        ri = r0 + dr * i
        ci = c0 + dc * i
        existing = board[ri][ci]
        if existing != "#":
            if existing != ch:
                return False, 0
            if dir_mask[ri][ci] & dir_bit:
                return False, 0
            crossings += 1
        else:
            # Empty cell: perpendicular neighbors must also be empty (no accidental 2-letter runs)
            p1r, p1c = ri - dc, ci - dr
            if 0 <= p1r < GRID_SIZE and 0 <= p1c < GRID_SIZE and board[p1r][p1c] != "#":
                return False, 0
            p2r, p2c = ri + dc, ci + dr
            if 0 <= p2r < GRID_SIZE and 0 <= p2c < GRID_SIZE and board[p2r][p2c] != "#":
                return False, 0

    return True, crossings


def _apply_word(
    board: list[list[str]],
    dir_mask: list[list[int]],
    word: str,
    r0: int,
    c0: int,
    direction: Direction,
) -> list[tuple[int, int, str, int]]:
    """Mutate board and dir_mask in-place and return undo log."""
    dr, dc = (0, 1) if direction == "across" else (1, 0)
    dir_bit = 1 if direction == "across" else 2
    undo: list[tuple[int, int, str, int]] = []
    for i, ch in enumerate(word):
        ri = r0 + dr * i
        ci = c0 + dc * i
        undo.append((ri, ci, board[ri][ci], dir_mask[ri][ci]))
        board[ri][ci] = ch
        dir_mask[ri][ci] |= dir_bit
    return undo


def _undo_word(
    board: list[list[str]],
    dir_mask: list[list[int]],
    undo: list[tuple[int, int, str, int]],
) -> None:
    for ri, ci, prev_ch, prev_mask in undo:
        board[ri][ci] = prev_ch
        dir_mask[ri][ci] = prev_mask


def _extract_runs(board: list[list[str]]) -> set[tuple[Direction, int, int, str]]:
    """Extract every maximal horizontal or vertical run of length >= 2."""
    runs: set[tuple[Direction, int, int, str]] = set()
    # Horizontal runs
    for r in range(GRID_SIZE):
        c = 0
        while c < GRID_SIZE:
            if board[r][c] == "#":
                c += 1
                continue
            start_c = c
            chars: list[str] = []
            while c < GRID_SIZE and board[r][c] != "#":
                chars.append(board[r][c])
                c += 1
            if len(chars) >= 2:
                runs.add(("across", r + 1, start_c + 1, "".join(chars)))

    # Vertical runs
    for c in range(GRID_SIZE):
        r = 0
        while r < GRID_SIZE:
            if board[r][c] == "#":
                r += 1
                continue
            start_r = r
            chars = []
            while r < GRID_SIZE and board[r][c] != "#":
                chars.append(board[r][c])
                r += 1
            if len(chars) >= 2:
                runs.add(("down", start_r + 1, c + 1, "".join(chars)))
    return runs


def _is_single_connected_component(board: list[list[str]]) -> bool:
    """Verify all letter cells form a single 4-connected component."""
    cells = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE) if board[r][c] != "#"]
    if not cells:
        return False
    cell_set = set(cells)
    visited = {cells[0]}
    q = deque([cells[0]])
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb = (r + dr, c + dc)
            if nb in cell_set and nb not in visited:
                visited.add(nb)
                q.append(nb)
    return len(visited) == len(cell_set)


def _canonical_number_and_build(
    board: list[list[str]],
    raw_placements: list[tuple[Candidate, Direction, int, int]],
) -> GridLayout | None:
    """Verify final invariants, assign standard row-major numbering, and build GridLayout."""
    expected_runs = {(d, r0 + 1, c0 + 1, cand.answer) for cand, d, r0, c0 in raw_placements}
    actual_runs = _extract_runs(board)
    if actual_runs != expected_runs:
        return None
    if not _is_single_connected_component(board):
        return None

    starts_across: dict[tuple[int, int], Candidate] = {}
    starts_down: dict[tuple[int, int], Candidate] = {}
    for cand, d, r0, c0 in raw_placements:
        if d == "across":
            starts_across[(r0, c0)] = cand
        else:
            starts_down[(r0, c0)] = cand

    placed: list[PlacedWord] = []
    clue_num = 0
    across_count = 0
    down_count = 0

    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            is_a = (r, c) in starts_across
            is_d = (r, c) in starts_down
            if not (is_a or is_d):
                continue
            clue_num += 1
            if is_a:
                across_count += 1
                placed.append(
                    PlacedWord(
                        id=f"{clue_num}A",
                        candidate=starts_across[(r, c)],
                        direction="across",
                        row=r + 1,
                        col=c + 1,
                    )
                )
            if is_d:
                down_count += 1
                placed.append(
                    PlacedWord(
                        id=f"{clue_num}D",
                        candidate=starts_down[(r, c)],
                        direction="down",
                        row=r + 1,
                        col=c + 1,
                    )
                )

    crossings = 0
    # Compute exact intersection cell count (cells shared by across and down words)
    cell_counts: dict[tuple[int, int], int] = defaultdict(int)
    for cand, d, r0, c0 in raw_placements:
        dr, dc = (0, 1) if d == "across" else (1, 0)
        for i in range(len(cand.answer)):
            cell_counts[(r0 + dr * i, c0 + dc * i)] += 1
    crossings = sum(1 for cnt in cell_counts.values() if cnt == 2)

    filled_grid = ["".join(row) for row in board]
    mask = ["".join("#" if ch == "#" else "." for ch in row) for row in board]

    return GridLayout(
        mask=mask,
        filled_grid=filled_grid,
        words=placed,
        crossings=crossings,
        across_count=across_count,
        down_count=down_count,
    )


def generate_layouts(
    candidates: list[Candidate],
    *,
    seed: int = 42,
    max_layouts: int = 2000,
    timeout_seconds: float = 4.5,
    words_per_puzzle: int = WORDS_PER_PUZZLE,
    min_per_topic: int = 1,
    max_per_topic: int = 4,
) -> list[GridLayout]:
    """Generate up to max_layouts distinct valid 9x9 connected 8-word layouts."""
    t_start = time.monotonic()
    rng = random.Random(seed)

    # Deduplicate candidates by unique uppercase answer (keep highest verifier_score).
    best_by_answer: dict[str, Candidate] = {}
    for cand in candidates:
        prev = best_by_answer.get(cand.answer)
        if prev is None or cand.verifier_score > prev.verifier_score:
            best_by_answer[cand.answer] = cand
    pool = sorted(best_by_answer.values(), key=lambda c: (-c.verifier_score, c.answer))
    if len(pool) < words_per_puzzle:
        return []

    # Pre-index letter positions: char -> list[(cand_idx, pos)]
    letter_index: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for idx, cand in enumerate(pool):
        for pos, ch in enumerate(cand.answer):
            letter_index[ch].append((idx, pos))

    layouts: list[GridLayout] = []
    seen_signatures: set[tuple[str, ...]] = set()
    seen_word_sets: dict[tuple[str, ...], int] = defaultdict(int)

    board = [["#"] * GRID_SIZE for _ in range(GRID_SIZE)]
    dir_mask = [[0] * GRID_SIZE for _ in range(GRID_SIZE)]
    used_articles: set[str] = set()
    used_answers: set[str] = set()
    topic_counts: dict[str, int] = {t: 0 for t in TOPICS}
    placed_raw: list[tuple[Candidate, Direction, int, int]] = []

    def _can_still_meet_topics(remaining_slots: int) -> bool:
        needed = sum(max(0, min_per_topic - topic_counts[t]) for t in TOPICS)
        return needed <= remaining_slots

    def _find_next_moves() -> list[tuple[int, Candidate, Direction, int, int]]:
        """Find valid intersecting placements ordered by MRV / crossing potential."""
        # Collect open anchor cells (cells with exactly one direction currently passing through)
        anchors: list[tuple[int, int, str, Direction]] = []
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                m = dir_mask[r][c]
                if m == 1:
                    anchors.append((r, c, board[r][c], "down"))
                elif m == 2:
                    anchors.append((r, c, board[r][c], "across"))

        moves_by_anchor: list[list[tuple[int, Candidate, Direction, int, int]]] = []
        for ar, ac, ch, target_dir in anchors:
            anchor_moves: list[tuple[int, Candidate, Direction, int, int]] = []
            for idx, pos in letter_index.get(ch, ()):
                cand = pool[idx]
                if cand.answer in used_answers or cand.article_id in used_articles:
                    continue
                if topic_counts[cand.topic] >= max_per_topic:
                    continue
                r0 = ar - pos if target_dir == "down" else ar
                c0 = ac if target_dir == "down" else ac - pos
                ok, crossings = _can_place(board, dir_mask, cand.answer, r0, c0, target_dir)
                if ok:
                    anchor_moves.append((crossings, cand, target_dir, r0, c0))
            if anchor_moves:
                moves_by_anchor.append(anchor_moves)

        if not moves_by_anchor:
            return []

        # MRV heuristic: prefer anchors with fewer legal extensions to prune dead ends fast,
        # while mixing across anchors so we don't starve valid branches.
        moves_by_anchor.sort(key=len)
        flat: list[tuple[int, Candidate, Direction, int, int]] = []
        seen_move: set[tuple[str, Direction, int, int]] = set()
        for group in moves_by_anchor:
            rng.shuffle(group)
            # Prioritize multi-crossing placements and scarce topics
            group.sort(
                key=lambda m: (
                    m[0],
                    1 if topic_counts[m[1].topic] < min_per_topic else 0,
                    m[1].verifier_score,
                ),
                reverse=True,
            )
            for m in group:
                key = (m[1].answer, m[2], m[3], m[4])
                if key not in seen_move:
                    seen_move.add(key)
                    flat.append(m)
        return flat

    node_budget = 0
    restart_cap = 0

    def _dfs(depth: int) -> None:
        nonlocal node_budget, restart_cap
        if len(layouts) >= max_layouts:
            return
        if time.monotonic() - t_start >= timeout_seconds:
            return
        if node_budget <= 0 or restart_cap <= 0:
            return
        node_budget -= 1

        if depth == words_per_puzzle:
            if any(topic_counts[t] < min_per_topic for t in TOPICS):
                return
            word_set_key = tuple(sorted(c.answer for c, _, _, _ in placed_raw))
            if seen_word_sets[word_set_key] >= 3:
                return
            layout = _canonical_number_and_build(board, placed_raw)
            if layout is None:
                return
            sig = tuple(layout.filled_grid)
            if sig not in seen_signatures:
                seen_signatures.add(sig)
                seen_word_sets[word_set_key] += 1
                layouts.append(layout)
                restart_cap -= 1
            return

        remaining = words_per_puzzle - depth
        if not _can_still_meet_topics(remaining):
            return

        moves = _find_next_moves()
        if not moves:
            return

        for _crossings, cand, direction, r0, c0 in moves[:18]:
            if len(layouts) >= max_layouts or time.monotonic() - t_start >= timeout_seconds:
                return
            if node_budget <= 0 or restart_cap <= 0:
                return
            undo = _apply_word(board, dir_mask, cand.answer, r0, c0, direction)
            used_articles.add(cand.article_id)
            used_answers.add(cand.answer)
            topic_counts[cand.topic] += 1
            placed_raw.append((cand, direction, r0, c0))

            _dfs(depth + 1)

            placed_raw.pop()
            topic_counts[cand.topic] -= 1
            used_answers.remove(cand.answer)
            used_articles.remove(cand.article_id)
            _undo_word(board, dir_mask, undo)

    # Multi-start search across diverse starting words and central anchors
    start_anchors: list[tuple[Direction, int, int]] = []
    for direction in ("across", "down"):
        for r in range(1, GRID_SIZE - 1):
            for c in range(1, GRID_SIZE - 1):
                start_anchors.append((direction, r, c))
    start_anchors.extend([("across", 0, 0), ("down", 0, 0), ("across", 4, 0), ("down", 0, 4)])

    root_candidates = list(pool)
    attempt_idx = 0
    while len(layouts) < max_layouts and time.monotonic() - t_start < timeout_seconds:
        rng.shuffle(root_candidates)
        found_any_this_pass = False
        for cand in root_candidates:
            if len(layouts) >= max_layouts or time.monotonic() - t_start >= timeout_seconds:
                break
            valid_starts = [
                (d, r, c)
                for d, r, c in start_anchors
                if _can_place(board, dir_mask, cand.answer, r, c, d)[0]
            ]
            if not valid_starts:
                continue
            d, r, c = rng.choice(valid_starts)
            undo = _apply_word(board, dir_mask, cand.answer, r, c, d)
            used_articles.add(cand.article_id)
            used_answers.add(cand.answer)
            topic_counts[cand.topic] += 1
            placed_raw.append((cand, d, r, c))

            before_count = len(layouts)
            node_budget = 650
            restart_cap = 25
            _dfs(1)
            if len(layouts) > before_count:
                found_any_this_pass = True

            placed_raw.pop()
            topic_counts[cand.topic] -= 1
            used_answers.remove(cand.answer)
            used_articles.remove(cand.article_id)
            _undo_word(board, dir_mask, undo)

        attempt_idx += 1
        if not found_any_this_pass and attempt_idx >= 3:
            break

    return layouts
