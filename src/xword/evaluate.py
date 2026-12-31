"""Held-out evaluation (`xword eval`): v0 vs static vs v5 with paired bootstrap CIs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import typer

from xword.checker import build_exported_puzzle_dict, verify_puzzle_invariants
from xword.config import load_config
from xword.creator.features import FEATURE_NAMES
from xword.creator.optimize import PERSONA_KEYS
from xword.creator.surrogate import BayesianLogisticSurrogate, brier_score
from xword.llm import LLMClient
from xword.loop import (
    build_round_observations,
    create_puzzle_from_corpus,
    play_all_personas,
)
from xword.mock_llm import default_mock_handler
from xword.models import CreatorState
from xword.news.fetch import fetch_and_cache_day
from xword.rules import TARGET_SOLVE_BAND


def _dist_from_band(solved: int) -> float:
    low, high = TARGET_SOLVE_BAND
    if solved < low:
        return float(low - solved)
    if solved > high:
        return float(solved - high)
    return 0.0


def bootstrap_mean_ci(
    vals: np.ndarray,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute day-level bootstrap mean and 95% CI."""
    arr = np.asarray(vals, dtype=np.float64)
    point = float(np.mean(arr))
    if arr.size <= 1:
        return point, point, point
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return point, float(lo), float(hi)


def paired_bootstrap_ci(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute paired day-level bootstrap 95% CI for mean(vals_a - vals_b)."""
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    return bootstrap_mean_ci(diff, n_resamples=n_resamples, seed=seed)


def run_evaluation(
    config_path: Path,
    run_id: str,
    use_stretch: bool = False,
    include_ablations: bool = False,
) -> Path:
    """Evaluate v0 vs static vs v5 on held-out days (never mutating CreatorState)."""
    config = load_config(config_path)
    run_dir = config.run.runs_dir / run_id
    state_files = sorted(run_dir.glob("round-*/state_after.json"))
    if not state_files:
        raise FileNotFoundError(f"No trained state_after.json found under {run_dir}")

    v5_state = CreatorState.model_validate_json(state_files[-1].read_text(encoding="utf-8"))
    v0_state = CreatorState(
        version=0,
        feature_names=list(FEATURE_NAMES),
        weight_mean=[0.0] * len(FEATURE_NAMES),
        weight_cov=(config.creator.prior_variance * np.eye(len(FEATURE_NAMES))).tolist(),
        observations=[],
        playbook=[],
    )

    arms: dict[str, tuple[CreatorState, bool]] = {
        "v0": (v0_state, False),
        "static": (v0_state, True),
        "v5": (v5_state, False),
    }
    if include_ablations:
        arms["surrogate_only"] = (v5_state.model_copy(update={"playbook": []}), False)
        arms["playbook_only"] = (
            v0_state.model_copy(update={"playbook": v5_state.playbook}),
            False,
        )

    eval_dates = list(config.dates.eval)
    if use_stretch:
        eval_dates = list(config.dates.eval_stretch) + eval_dates

    mock_fn = default_mock_handler if config.llm.mode == "mock" else None
    llm = LLMClient(config, ledger_path=run_dir / "eval_spend.json", mock_handler=mock_fn)
    news_source_override = "mock" if config.llm.mode == "mock" else None

    per_arm_days: dict[str, list[dict[str, Any]]] = {name: [] for name in arms}

    for day_idx, news_date in enumerate(eval_dates):
        corpus, _manifest = fetch_and_cache_day(
            news_date=news_date, config=config, source_override=news_source_override
        )
        for arm_name, (arm_state, is_static) in arms.items():
            pid = f"eval-{arm_name}-{news_date}"
            opt, _verified, _layouts = create_puzzle_from_corpus(
                puzzle_id=pid,
                corpus=corpus,
                state=arm_state,
                llm=llm,
                config=config,
                seed=config.run.seed + 500 + day_idx,
                deterministic=True,
                static_prompt_mode=is_static,
            )
            traces = play_all_personas(puzzle_id=pid, opt=opt, corpus=corpus, llm=llm)
            puzzle_dict = build_exported_puzzle_dict(
                puzzle_id=pid,
                news_date=corpus.news_date,
                layout=opt.layout,
                tiers=opt.tiers,
                corpus=corpus,
                traces=traces,
            )
            verify_puzzle_invariants(puzzle_dict)

            solved_map = {t.persona: t.words_solved for t in traces}
            in_band_day = float(
                np.mean([1.0 if 5 <= solved_map[p] <= 6 else 0.0 for p in PERSONA_KEYS])
            )
            dist_day = float(np.mean([_dist_from_band(solved_map[p]) for p in PERSONA_KEYS]))

            surrogate = BayesianLogisticSurrogate.from_state(
                arm_state,
                prior_variance=config.creator.prior_variance,
                tol=config.creator.newton_tol,
                max_iter=config.creator.newton_max_iter,
            )
            obs = build_round_observations(
                round_num=0, opt=opt, traces=traces, corpus=corpus
            )
            if obs:
                X = np.array([o.features for o in obs], dtype=np.float64)
                y = np.array([o.solved for o in obs], dtype=np.float64)
                day_brier = brier_score(y, surrogate.predict_proba(X))
            else:
                day_brier = 0.0

            per_arm_days[arm_name].append(
                {
                    "date": news_date,
                    "solved": solved_map,
                    "in_band_share": in_band_day,
                    "mean_dist": dist_day,
                    "brier": day_brier,
                }
            )

    n_boot = config.eval.bootstrap_resamples
    summary: dict[str, Any] = {"dates": eval_dates, "arms": {}, "comparisons": {}}

    for arm_name, rows in per_arm_days.items():
        in_band_arr = np.array([r["in_band_share"] for r in rows], dtype=np.float64)
        dist_arr = np.array([r["mean_dist"] for r in rows], dtype=np.float64)
        brier_arr = np.array([r["brier"] for r in rows], dtype=np.float64)

        ib_m, ib_lo, ib_hi = bootstrap_mean_ci(in_band_arr, n_resamples=n_boot, seed=config.run.seed)
        d_m, d_lo, d_hi = bootstrap_mean_ci(dist_arr, n_resamples=n_boot, seed=config.run.seed)
        br_m, br_lo, br_hi = bootstrap_mean_ci(brier_arr, n_resamples=n_boot, seed=config.run.seed)

        per_persona: dict[str, dict[str, float]] = {}
        for p_key in PERSONA_KEYS:
            p_ib = np.array(
                [1.0 if 5 <= r["solved"][p_key] <= 6 else 0.0 for r in rows],
                dtype=np.float64,
            )
            p_dist = np.array([_dist_from_band(r["solved"][p_key]) for r in rows], dtype=np.float64)
            per_persona[p_key] = {
                "in_band_share": float(np.mean(p_ib)),
                "mean_dist": float(np.mean(p_dist)),
                "mean_solved": float(np.mean([r["solved"][p_key] for r in rows])),
            }

        summary["arms"][arm_name] = {
            "in_band_share": {"mean": ib_m, "ci95": [ib_lo, ib_hi]},
            "mean_dist": {"mean": d_m, "ci95": [d_lo, d_hi]},
            "brier": {"mean": br_m, "ci95": [br_lo, br_hi]},
            "per_persona": per_persona,
            "days": rows,
        }

    for baseline in ("v0", "static"):
        if baseline in per_arm_days and "v5" in per_arm_days:
            ib_v5 = np.array([r["in_band_share"] for r in per_arm_days["v5"]])
            ib_base = np.array([r["in_band_share"] for r in per_arm_days[baseline]])
            d_v5 = np.array([r["mean_dist"] for r in per_arm_days["v5"]])
            d_base = np.array([r["mean_dist"] for r in per_arm_days[baseline]])
            br_v5 = np.array([r["brier"] for r in per_arm_days["v5"]])
            br_base = np.array([r["brier"] for r in per_arm_days[baseline]])

            ib_diff = paired_bootstrap_ci(ib_v5, ib_base, n_resamples=n_boot, seed=config.run.seed)
            d_diff = paired_bootstrap_ci(d_v5, d_base, n_resamples=n_boot, seed=config.run.seed)
            br_diff = paired_bootstrap_ci(br_v5, br_base, n_resamples=n_boot, seed=config.run.seed)
            summary["comparisons"][f"v5_minus_{baseline}"] = {
                "in_band_share_diff": list(ib_diff),
                "mean_dist_diff": list(d_diff),
                "brier_diff": list(br_diff),
            }

    out_json = run_dir / "eval_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        f"# Held-Out Evaluation ({len(eval_dates)} days: {eval_dates[0]} .. {eval_dates[-1]})",
        "",
        "| Arm | In-Band [5,6] Share (95% CI) | Mean Dist from [5,6] (95% CI) | Brier Score (95% CI) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for arm_name, arm_data in summary["arms"].items():
        ib = arm_data["in_band_share"]
        dm = arm_data["mean_dist"]
        br = arm_data["brier"]
        md_lines.append(
            f"| `{arm_name}` | {ib['mean']:.3f} [{ib['ci95'][0]:.3f}, {ib['ci95'][1]:.3f}] | "
            f"{dm['mean']:.3f} [{dm['ci95'][0]:.3f}, {dm['ci95'][1]:.3f}] | "
            f"{br['mean']:.4f} [{br['ci95'][0]:.4f}, {br['ci95'][1]:.4f}] |"
        )
    md_lines.extend(["", "## Paired Bootstrap Differences (2,000 day resamples)", ""])
    for comp_name, comp in summary["comparisons"].items():
        ibd = comp["in_band_share_diff"]
        dd = comp["mean_dist_diff"]
        brd = comp["brier_diff"]
        md_lines.append(
            f"- **{comp_name}**: in_band={ibd[0]:+.3f} [{ibd[1]:+.3f}, {ibd[2]:+.3f}], "
            f"dist={dd[0]:+.3f} [{dd[1]:+.3f}, {dd[2]:+.3f}], "
            f"brier={brd[0]:+.4f} [{brd[1]:+.4f}, {brd[2]:+.4f}]"
        )

    out_md = run_dir / "eval_summary.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    typer.echo(out_md.read_text(encoding="utf-8"))
    return out_json
