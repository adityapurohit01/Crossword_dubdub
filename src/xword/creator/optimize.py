"""Two-stage puzzle selector (analytical Stage A + vectorized NumPy MC Stage B)."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, Field

from xword.config import AppConfig
from xword.creator.features import (
    FEATURE_NAMES,
    REVEALED_FRACTION_IDX,
    build_persona_reading_texts,
    compute_word_features,
)
from xword.creator.grid import GridLayout
from xword.creator.surrogate import BayesianLogisticSurrogate, sigmoid
from xword.models import DayCorpus
from xword.rules import MISS_LIMITS, PERSONAS, TARGET_SOLVE_BAND

PERSONA_KEYS: tuple[str, ...] = ("sports_fan", "entertainment_fan", "current_affairs_fan")
PERSONA_LIMITS_ARR = np.array([MISS_LIMITS[k] for k in PERSONA_KEYS], dtype=np.int32)


class PersonaPrediction(BaseModel):
    """Pre-play predicted solve distribution for one persona."""

    persona: str
    expected_solved: float
    p_in_band: float
    expected_dist_from_band: float


class FinalistSummary(BaseModel):
    """Logged candidate layout finalist from Stage B."""

    rank: int
    answers: list[str]
    tiers: list[int]
    objective: float
    quality_score: float
    predictions: list[PersonaPrediction] = Field(default_factory=list)
    reason: str = ""


@dataclass
class OptimizationResult:
    """Selected layout, clue tiers, pre-play predictions, and top-10 log."""

    layout: GridLayout
    tiers: list[int]
    objective: float
    quality_score: float
    predictions: list[PersonaPrediction]
    top10: list[FinalistSummary]
    used_weights: list[float]
    selection_reason: str


def compute_crossing_mask(layout: GridLayout) -> np.ndarray:
    """Return boolean tensor (8, 8, 9) where [w_src, w_dst, pos] is True if w_src reveals pos of w_dst."""
    n_words = len(layout.words)
    max_len = 9
    cross_pos = np.zeros((n_words, n_words, max_len), dtype=bool)

    cell_to_words: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for w_idx, pw in enumerate(layout.words):
        dr, dc = (0, 1) if pw.direction == "across" else (1, 0)
        r0, c0 = pw.row - 1, pw.col - 1
        for pos in range(len(pw.candidate.answer)):
            cell_to_words.setdefault((r0 + dr * pos, c0 + dc * pos), []).append((w_idx, pos))

    for entries in cell_to_words.values():
        if len(entries) >= 2:
            for w_src, _ in entries:
                for w_dst, pos_dst in entries:
                    if w_src != w_dst:
                        cross_pos[w_src, w_dst, pos_dst] = True
    return cross_pos


def compute_quality_score(layout: GridLayout) -> float:
    """Compute 0-1 puzzle quality score from verifier scores, crossings, and A/D balance."""
    avg_verifier = float(np.mean([w.candidate.verifier_score for w in layout.words])) / 5.0
    crossing_norm = min(1.0, layout.crossings / 12.0)
    balance = 1.0 - abs(layout.across_count - layout.down_count) / max(1, len(layout.words))
    return float(np.clip(0.5 * avg_verifier + 0.3 * crossing_norm + 0.2 * balance, 0.0, 1.0))


def _precompute_candidate_base_features(
    layouts: list[GridLayout],
    corpus: DayCorpus,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Precompute 10-feature vectors once per unique (persona, candidate, tier)."""
    from wordfreq import zipf_frequency
    from xword.creator.features import strip_accents, tokenize_alpha

    reading_texts = build_persona_reading_texts(corpus)
    article_map = {a.id: a for a in corpus.articles}
    all_headlines = "\n".join(a.title for a in corpus.articles)

    # Pre-normalize reading texts and headlines ONCE (not per candidate)
    norm_reading_tokens = {
        p_key: set(re.findall(r"[a-z0-9]+", strip_accents(txt).lower()))
        for p_key, txt in reading_texts.items()
    }
    norm_reading_clean = {
        p_key: strip_accents(txt).lower() for p_key, txt in reading_texts.items()
    }
    norm_headlines_clean = strip_accents(all_headlines).lower()
    norm_headline_tokens = set(re.findall(r"[a-z0-9]+", norm_headlines_clean))
    art_headline_tokens = {a.id: tokenize_alpha(a.title) for a in corpus.articles}

    def _fast_contains(clean_lower: str, tok_set: set[str], ans_lower: str) -> float:
        if ans_lower in tok_set:
            return 1.0
        # Fallback for multi-token phrases like "NEWDELHI"
        tokens = re.findall(r"[a-z0-9]+", clean_lower)
        for width in (2, 3):
            for i in range(len(tokens) - width + 1):
                if "".join(tokens[i : i + width]) == ans_lower:
                    return 1.0
        return 0.0

    seen_cands: dict[str, object] = {}
    for lay in layouts:
        for pw in lay.words:
            seen_cands[pw.candidate.answer] = pw.candidate

    cache: dict[tuple[str, str, int], np.ndarray] = {}
    for ans, cand in seen_cands.items():
        ans_low = ans.lower()
        commonness = float(zipf_frequency(ans_low, "en")) / 8.0
        length_scaled = (len(ans) - 6.0) / 3.0
        in_headline = _fast_contains(norm_headlines_clean, norm_headline_tokens, ans_low)
        head_toks = art_headline_tokens[cand.article_id]  # type: ignore[attr-defined]

        for p_key in PERSONA_KEYS:
            spec = PERSONAS[p_key]
            own_topic = 1.0 if cand.topic in spec.full_topics else 0.0  # type: ignore[attr-defined]
            in_reading = _fast_contains(
                norm_reading_clean[p_key], norm_reading_tokens[p_key], ans_low
            )
            for tier in (1, 2, 3):
                clue = cand.clues.get(tier) or next(iter(cand.clues.values()))  # type: ignore[attr-defined]
                clue_toks = tokenize_alpha(clue)
                overlap = (
                    len(clue_toks & head_toks) / len(clue_toks | head_toks)
                    if clue_toks and head_toks
                    else 0.0
                )
                cache[(p_key, ans, tier)] = np.array(
                    [
                        1.0,
                        own_topic,
                        in_reading,
                        in_headline,
                        1.0 if tier == 2 else 0.0,
                        1.0 if tier == 3 else 0.0,
                        commonness,
                        length_scaled,
                        0.0,
                        float(overlap),
                    ],
                    dtype=np.float64,
                )
    return cache


def _precompute_layout_features(
    layout: GridLayout,
    feat_cache: dict[tuple[str, str, int], np.ndarray],
) -> np.ndarray:
    """Assemble (3 personas, 8 words, 3 tiers, 10 features) from precomputed candidate cache."""
    n_p = len(PERSONA_KEYS)
    n_w = len(layout.words)
    n_f = len(FEATURE_NAMES)
    feats = np.zeros((n_p, n_w, 3, n_f), dtype=np.float64)

    for p_idx, p_key in enumerate(PERSONA_KEYS):
        for w_idx, pw in enumerate(layout.words):
            ans = pw.candidate.answer
            for t_idx, tier in enumerate((1, 2, 3)):
                feats[p_idx, w_idx, t_idx, :] = feat_cache[(p_key, ans, tier)]
    return feats


def simulate_mc_vectorized(
    *,
    base_logits: np.ndarray,
    rev_slope: np.ndarray | float,
    word_lengths: np.ndarray,
    cross_pos: np.ndarray,
    u_draws: np.ndarray,
    miss_limits: np.ndarray = PERSONA_LIMITS_ARR,
    auto_complete_crossings: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized NumPy simulation matching the Player harness dynamics.

    Args:
        base_logits: (P, W) static logit w^T x_0 for each (persona, word).
        rev_slope: scalar or (P,) weight on revealed_fraction.
        word_lengths: (W,) integer word lengths.
        cross_pos: (W, W, 9) boolean crossing mask from compute_crossing_mask().
        u_draws: (R, P, W) shared uniform draws in [0, 1).
        miss_limits: (P,) streak caps (default [3, 4, 6]).
        auto_complete_crossings: whether 100%-revealed crossing words auto-solve without u draw.

    Returns:
        solved_counts: (R, P) int array of words solved per rollout & persona.
        final_streaks: (R, P) int array of final consecutive miss streaks.
        gave_up: (R, P) bool array.
    """
    R, P, W = u_draws.shape
    N = R * P
    lengths = np.asarray(word_lengths, dtype=np.int32)
    inv_lengths = 1.0 / lengths[None, :]  # (1, W)
    limits_rp = np.broadcast_to(np.asarray(miss_limits, dtype=np.int32)[None, :], (R, P)).reshape(N)

    # Broadcast base_logits and u_draws into contiguous (N, W) arrays
    base_n = np.broadcast_to(base_logits[None, :, :], (R, P, W)).reshape(N, W)
    u_n = u_draws.reshape(N, W)

    # Each cell of w_dst is crossed by at most 1 perpendicular word, so cross_adj[w_src, w_dst]
    # gives exact revealed letter count delta directly via a tiny (N, W) @ (W, W) dot product.
    cross_adj = cross_pos.sum(axis=-1).astype(np.int32)  # (W_src, W_dst)

    solved = np.zeros((N, W), dtype=bool)
    attempted_ever = np.zeros((N, W), dtype=bool)
    last_missed_rev = np.full((N, W), -1, dtype=np.int32)
    streak = np.zeros(N, dtype=np.int32)
    padded_done = np.zeros(N, dtype=bool)

    max_steps = W * 3 + int(np.max(limits_rp)) + 4
    for _ in range(max_steps):
        solved_cnt = solved.sum(axis=1)
        active_idx = np.flatnonzero((streak < limits_rp) & (solved_cnt < W) & (~padded_done))
        if active_idx.size == 0:
            break

        s_act = solved[active_idx]
        rev_counts = s_act.astype(np.int32) @ cross_adj  # (A, W)
        lmr_act = last_missed_rev[active_idx]

        if auto_complete_crossings:
            fully_rev = (~s_act) & (rev_counts == lengths[None, :]) & (rev_counts > lmr_act)
            has_full = np.any(fully_rev, axis=1)
            if np.any(has_full):
                full_rows = active_idx[has_full]
                w_full = np.argmax(fully_rev[has_full], axis=1)
                attempted_ever[full_rows, w_full] = True
                solved[full_rows, w_full] = True
                streak[full_rows] = 0
                if np.all(has_full):
                    continue
                # Filter down to remaining active rows without crossing completion
                rem_mask = ~has_full
                active_idx = active_idx[rem_mask]
                s_act = s_act[rem_mask]
                rev_counts = rev_counts[rem_mask]
                lmr_act = lmr_act[rem_mask]

        eligible = (~s_act) & (rev_counts > lmr_act)
        has_elig = np.any(eligible, axis=1)

        if np.any(has_elig):
            e_rows = active_idx[has_elig]
            e_mask = eligible[has_elig]
            rev_frac = rev_counts[has_elig] * inv_lengths
            logits = base_n[e_rows] + rev_slope * rev_frac
            p_solve = 1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))
            scores = np.where(e_mask, p_solve, -1.0)
            w_star = np.argmax(scores, axis=1)
            p_star = p_solve[np.arange(e_rows.size), w_star]
            u_star = u_n[e_rows, w_star]
            hit = u_star < p_star

            attempted_ever[e_rows, w_star] = True
            hit_rows = e_rows[hit]
            hit_w = w_star[hit]
            solved[hit_rows, hit_w] = True
            streak[hit_rows] = 0

            miss = ~hit
            if np.any(miss):
                miss_rows = e_rows[miss]
                miss_w = w_star[miss]
                last_missed_rev[miss_rows, miss_w] = rev_counts[has_elig][miss, miss_w]
                streak[miss_rows] += 1

        no_elig = ~has_elig
        if np.any(no_elig):
            ne_rows = active_idx[no_elig]
            never_att = (~solved[ne_rows]) & (~attempted_ever[ne_rows])
            has_unatt = np.any(never_att, axis=1)
            padded_done[ne_rows[~has_unatt]] = True
            if np.any(has_unatt):
                pad_rows = ne_rows[has_unatt]
                w_pad = np.argmax(never_att[has_unatt], axis=1)
                attempted_ever[pad_rows, w_pad] = True
                streak[pad_rows] += 1

    # Drain any remaining Rule #8 empty-guess padding
    for _ in range(W):
        solved_cnt = solved.sum(axis=1)
        pad_idx = np.flatnonzero((streak < limits_rp) & (solved_cnt < W) & (~padded_done))
        if pad_idx.size == 0:
            break
        never_att = (~solved[pad_idx]) & (~attempted_ever[pad_idx])
        has_unatt = np.any(never_att, axis=1)
        padded_done[pad_idx[~has_unatt]] = True
        if not np.any(has_unatt):
            break
        rows = pad_idx[has_unatt]
        w_pad = np.argmax(never_att[has_unatt], axis=1)
        attempted_ever[rows, w_pad] = True
        streak[rows] += 1

    solved_counts = solved.sum(axis=1).astype(np.int32).reshape(R, P)
    streak_out = streak.reshape(R, P)
    gave_up = streak_out >= np.asarray(miss_limits, dtype=np.int32)[None, :]
    return solved_counts, streak_out, gave_up


def evaluate_mc_objective(
    *,
    solved_counts: np.ndarray,
    quality_score: float,
    band_penalty_weight: float,
    quality_weight: float,
) -> tuple[float, list[PersonaPrediction]]:
    """Compute the creator objective and per-persona predictions from MC rollouts."""
    low, high = TARGET_SOLVE_BAND
    predictions: list[PersonaPrediction] = []
    obj = 0.0

    for p_idx, p_key in enumerate(PERSONA_KEYS):
        sc = solved_counts[:, p_idx].astype(np.float64)
        in_band = float(np.mean((sc >= low) & (sc <= high)))
        dist = np.where(sc < low, low - sc, np.where(sc > high, sc - high, 0.0))
        mean_dist = float(np.mean(dist))
        exp_solved = float(np.mean(sc))
        obj += in_band - band_penalty_weight * mean_dist
        predictions.append(
            PersonaPrediction(
                persona=p_key,
                expected_solved=exp_solved,
                p_in_band=in_band,
                expected_dist_from_band=mean_dist,
            )
        )

    obj += quality_weight * quality_score
    return float(obj), predictions


def _select_round1_diversity(
    layouts: list[GridLayout],
    corpus: DayCorpus,
    config: AppConfig,
) -> OptimizationResult:
    """Round 1 (no observations yet): pick a high-quality, maximally diverse puzzle."""
    feat_cache = _precompute_candidate_base_features(layouts[:200], corpus)

    best_score = -1e9
    best_layout = layouts[0]
    best_tiers = [1, 2, 3, 1, 2, 3, 1, 2]
    top_entries: list[tuple[float, GridLayout, list[int], float]] = []

    for layout in layouts[:200]:
        feats = _precompute_layout_features(layout, feat_cache)
        # Assign balanced tiers {1, 2, 3} across the 8 words (cycling deterministically)
        tiers: list[int] = []
        for idx, pw in enumerate(layout.words):
            pref = (idx % 3) + 1
            if pref in pw.candidate.clues:
                tiers.append(pref)
            else:
                tiers.append(sorted(pw.candidate.clues.keys())[0])

        # Measure diversity in topic balance, tiers, and answer_in_reading_set variance
        reading_flags = np.array(
            [
                feats[p_idx, w_idx, tiers[w_idx] - 1, 2]
                for p_idx in range(len(PERSONA_KEYS))
                for w_idx in range(len(layout.words))
            ],
            dtype=np.float64,
        )
        tier_counts = np.bincount(np.array(tiers), minlength=4)[1:4]
        tier_balance = 1.0 - float(np.std(tier_counts)) / 3.0
        vis_balance = 1.0 - abs(float(np.mean(reading_flags)) - 0.5) * 2.0
        q_score = compute_quality_score(layout)
        div_score = 0.4 * vis_balance + 0.3 * tier_balance + 0.3 * q_score
        top_entries.append((div_score, layout, tiers, q_score))
        if div_score > best_score:
            best_score = div_score
            best_layout = layout
            best_tiers = tiers

    top_entries.sort(key=lambda item: item[0], reverse=True)
    default_preds = [
        PersonaPrediction(
            persona=p_key,
            expected_solved=4.0,
            p_in_band=0.0,
            expected_dist_from_band=1.0,
        )
        for p_key in PERSONA_KEYS
    ]
    top10 = [
        FinalistSummary(
            rank=idx + 1,
            answers=[w.candidate.answer for w in lay.words],
            tiers=trs,
            objective=round(sc, 4),
            quality_score=round(qs, 4),
            predictions=default_preds,
            reason="Round-1 feature diversity score (no prior observations)",
        )
        for idx, (sc, lay, trs, qs) in enumerate(top_entries[:10])
    ]
    return OptimizationResult(
        layout=best_layout,
        tiers=best_tiers,
        objective=best_score,
        quality_score=compute_quality_score(best_layout),
        predictions=default_preds,
        top10=top10,
        used_weights=[0.0] * len(FEATURE_NAMES),
        selection_reason="Round 1 cold-start: maximized feature diversity across topics, tiers, and reading-set visibility.",
    )


def select_best_puzzle(
    *,
    layouts: list[GridLayout],
    corpus: DayCorpus,
    surrogate: BayesianLogisticSurrogate,
    config: AppConfig,
    seed: int = 42,
    deterministic: bool = False,
    has_observations: bool = True,
) -> OptimizationResult:
    """Run two-stage optimization (Stage A top-50 filter + Stage B vectorized MC)."""
    if not layouts:
        raise ValueError("No valid layouts supplied to select_best_puzzle.")

    if not has_observations:
        return _select_round1_diversity(layouts, corpus, config)

    rng = np.random.default_rng(seed)
    w_vec = surrogate.w_map if deterministic else surrogate.sample_weights(rng)
    rev_slope = float(w_vec[REVEALED_FRACTION_IDX])

    feat_cache = _precompute_candidate_base_features(layouts, corpus)

    # Stage A: Vectorized analytical screening under default mixed tiers
    default_tiers = [((i % 3) + 1) for i in range(len(layouts[0].words))]
    n_layouts = len(layouts)
    n_p = len(PERSONA_KEYS)
    n_w = len(layouts[0].words)
    n_f = len(FEATURE_NAMES)

    stage_a_feats = np.zeros((n_layouts, n_p, n_w, n_f), dtype=np.float64)
    quality_scores = np.zeros(n_layouts, dtype=np.float64)
    for l_idx, layout in enumerate(layouts):
        quality_scores[l_idx] = compute_quality_score(layout)
        for p_idx, p_key in enumerate(PERSONA_KEYS):
            for w_idx, pw in enumerate(layout.words):
                t = default_tiers[w_idx]
                fvec = feat_cache[(p_key, pw.candidate.answer, t)].copy()
                fvec[REVEALED_FRACTION_IDX] = 0.25
                stage_a_feats[l_idx, p_idx, w_idx, :] = fvec

    stage_a_probs = sigmoid(stage_a_feats @ w_vec)  # (N_layouts, P, W)
    expected_solves = stage_a_probs.sum(axis=-1)  # (N_layouts, P)
    stage_a_scores = (
        -np.sum(np.abs(expected_solves - 5.5), axis=-1)
        + config.creator.quality_weight * quality_scores
    )
    ranked_indices = np.argsort(-stage_a_scores)

    # Pick top-K diverse layouts (preferring word-sets differing by >= 2 words)
    top_k = min(config.creator.stage_a_top_k, n_layouts)
    selected_indices: list[int] = []
    selected_word_sets: list[set[str]] = []
    for idx in ranked_indices:
        ws = {w.candidate.answer for w in layouts[int(idx)].words}
        if all(len(ws ^ prev_ws) >= 4 for prev_ws in selected_word_sets):
            selected_indices.append(int(idx))
            selected_word_sets.append(ws)
            if len(selected_indices) >= top_k:
                break
    if len(selected_indices) < top_k:
        used_set = set(selected_indices)
        for idx in ranked_indices:
            ii = int(idx)
            if ii not in used_set:
                selected_indices.append(ii)
                used_set.add(ii)
                if len(selected_indices) >= top_k:
                    break

    # Stage B: Greedy coordinate ascent over clue tiers + 500x vectorized NumPy MC
    mc_rollouts = config.creator.mc_rollouts
    shared_u = rng.random((mc_rollouts, n_p, n_w))
    finalists: list[tuple[float, GridLayout, list[int], float, list[PersonaPrediction]]] = []

    for l_idx in selected_indices:
        layout = layouts[l_idx]
        q_score = float(quality_scores[l_idx])
        cross_pos = compute_crossing_mask(layout)
        word_lengths = np.array([len(w.candidate.answer) for w in layout.words], dtype=np.int32)
        feat_tensor = _precompute_layout_features(layout, feat_cache)
        # (P, W, 3 tiers)
        all_tier_logits = feat_tensor @ w_vec

        # Initialize each word to Tier 2 (or first available tier)
        tiers = [
            2 if 2 in pw.candidate.clues else sorted(pw.candidate.clues.keys())[0]
            for pw in layout.words
        ]

        def _eval_tiers(cand_tiers: list[int]) -> tuple[float, list[PersonaPrediction]]:
            b_logits = np.array(
                [
                    [all_tier_logits[p_idx, w_idx, cand_tiers[w_idx] - 1] for w_idx in range(n_w)]
                    for p_idx in range(n_p)
                ],
                dtype=np.float64,
            )
            sc, _st, _gu = simulate_mc_vectorized(
                base_logits=b_logits,
                rev_slope=rev_slope,
                word_lengths=word_lengths,
                cross_pos=cross_pos,
                u_draws=shared_u,
            )
            return evaluate_mc_objective(
                solved_counts=sc,
                quality_score=q_score,
                band_penalty_weight=config.creator.band_penalty_weight,
                quality_weight=config.creator.quality_weight,
            )

        best_obj, best_preds = _eval_tiers(tiers)
        for _pass in range(2):
            improved = False
            for w_idx, pw in enumerate(layout.words):
                orig_t = tiers[w_idx]
                for cand_t in sorted(pw.candidate.clues.keys()):
                    if cand_t == tiers[w_idx]:
                        continue
                    trial_tiers = list(tiers)
                    trial_tiers[w_idx] = cand_t
                    trial_obj, trial_preds = _eval_tiers(trial_tiers)
                    if trial_obj > best_obj + 1e-9:
                        best_obj = trial_obj
                        best_preds = trial_preds
                        tiers = trial_tiers
                        improved = True
                if tiers[w_idx] != orig_t:
                    improved = True
            if not improved:
                break

        finalists.append((best_obj, layout, tiers, q_score, best_preds))

    finalists.sort(key=lambda item: item[0], reverse=True)
    win_obj, win_layout, win_tiers, win_q, win_preds = finalists[0]

    pred_summary = ", ".join(
        f"{p.persona}: E[solved]={p.expected_solved:.2f} (P[5-6]={p.p_in_band:.2f})"
        for p in win_preds
    )
    reason = (
        f"Highest Stage-B MC objective ({win_obj:.4f}; quality={win_q:.3f}) across "
        f"{len(selected_indices)} Stage-A finalists: {pred_summary}"
    )

    top10 = [
        FinalistSummary(
            rank=idx + 1,
            answers=[w.candidate.answer for w in lay.words],
            tiers=trs,
            objective=round(obj, 4),
            quality_score=round(qs, 4),
            predictions=preds,
            reason=(
                "Winner"
                if idx == 0
                else f"Delta objective vs winner: {obj - win_obj:+.4f}"
            ),
        )
        for idx, (obj, lay, trs, qs, preds) in enumerate(finalists[:10])
    ]

    return OptimizationResult(
        layout=win_layout,
        tiers=win_tiers,
        objective=win_obj,
        quality_score=win_q,
        predictions=win_preds,
        top10=top10,
        used_weights=[float(x) for x in w_vec],
        selection_reason=reason,
    )
