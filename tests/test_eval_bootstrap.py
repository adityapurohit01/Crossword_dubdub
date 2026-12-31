"""Tests for held-out evaluation and paired day-level bootstrap 95% CIs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from xword.config import load_config
from xword.evaluate import paired_bootstrap_ci, run_evaluation
from xword.loop import run_training_loop
from xword.models import CreatorState


def test_paired_bootstrap_ci_bounds() -> None:
    a = np.array([0.8, 0.9, 0.7, 0.85, 0.95, 0.8])
    b = np.array([0.3, 0.4, 0.2, 0.35, 0.45, 0.3])
    diff, lo, hi = paired_bootstrap_ci(a, b, n_resamples=1000, seed=42)
    assert abs(diff - 0.5) < 1e-9
    assert lo > 0.4
    assert hi < 0.6


def test_eval_pipeline_mock_and_state_immutability(tmp_path: Path) -> None:
    base_cfg = load_config(Path("config.yaml"))
    cfg_dict = base_cfg.model_dump(mode="json")
    cfg_dict["run"]["data_dir"] = str(tmp_path / "data")
    cfg_dict["run"]["runs_dir"] = str(tmp_path / "runs")
    cfg_dict["run"]["deliverables_dir"] = str(tmp_path / "deliverables")
    cfg_dict["run"]["cache_dir"] = str(tmp_path / "cache")
    cfg_dict["llm"]["mode"] = "mock"
    cfg_dict["dates"]["train"] = ["2026-12-22", "2026-12-23"]
    cfg_dict["dates"]["eval"] = ["2026-12-13", "2026-12-14", "2026-12-15"]
    cfg_dict["creator"]["max_layouts"] = 60
    cfg_dict["creator"]["stage_a_top_k"] = 10
    cfg_dict["creator"]["mc_rollouts"] = 60
    cfg_dict["eval"]["bootstrap_resamples"] = 200

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    run_dir = run_training_loop(config_path=cfg_path, run_id="eval-test", allow_dirty=True)
    before_bytes = (run_dir / "round-2" / "state_after.json").read_bytes()

    eval_json = run_evaluation(
        config_path=cfg_path,
        run_id="eval-test",
        use_stretch=False,
        include_ablations=True,
    )
    assert eval_json.exists()
    assert (run_dir / "eval_summary.md").exists()

    data = json.loads(eval_json.read_text(encoding="utf-8"))
    assert set(data["arms"].keys()) == {"v0", "static", "v5", "surrogate_only", "playbook_only"}
    assert "v5_minus_v0" in data["comparisons"]
    assert "v5_minus_static" in data["comparisons"]

    # Eval MUST NOT mutate CreatorState
    after_bytes = (run_dir / "round-2" / "state_after.json").read_bytes()
    assert before_bytes == after_bytes
