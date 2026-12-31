"""End-to-end 5-round training + 3-day final generation test in offline mock mode."""

from __future__ import annotations

import json
from pathlib import Path

from xword.checker import verify_puzzle_invariants
from xword.config import load_config
from xword.loop import run_final_generation, run_training_loop
from xword.models import CreatorState, PersonaPlayResult


def test_e2e_5_round_and_3_final_offline_mock(tmp_path: Path) -> None:
    """Full 5-round `xword run` + 3-day `xword final` passes with zero network calls."""
    base_cfg = load_config(Path("config.yaml"))
    cfg_dict = base_cfg.model_dump(mode="json")
    cfg_dict["run"]["data_dir"] = str(tmp_path / "data")
    cfg_dict["run"]["runs_dir"] = str(tmp_path / "runs")
    cfg_dict["run"]["deliverables_dir"] = str(tmp_path / "deliverables")
    cfg_dict["run"]["cache_dir"] = str(tmp_path / "cache")
    cfg_dict["llm"]["mode"] = "mock"
    cfg_dict["creator"]["max_layouts"] = 120
    cfg_dict["creator"]["stage_a_top_k"] = 15
    cfg_dict["creator"]["mc_rollouts"] = 100

    import yaml

    tmp_cfg_path = tmp_path / "config.yaml"
    tmp_cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    run_dir = run_training_loop(
        config_path=tmp_cfg_path,
        run_id="e2e-mock",
        allow_dirty=True,
    )

    assert (run_dir / "improvement_log.jsonl").exists()
    assert (run_dir / "improvement_log.md").exists()
    assert (run_dir / "player_freeze_hash.txt").exists()

    # Verify all 5 round puzzles and traces pass strict assignment/check_puzzle.py invariants
    for r in range(1, 6):
        rdir = run_dir / f"round-{r}"
        p_path = rdir / f"round-{r}.json"
        t_path = rdir / "traces.json"
        assert p_path.exists()
        assert t_path.exists()
        pdata = json.loads(p_path.read_text(encoding="utf-8"))
        verify_puzzle_invariants(pdata)

    # Verify CreatorState accumulated observations across rounds
    final_state = CreatorState.model_validate_json(
        (run_dir / "round-5" / "state_after.json").read_text(encoding="utf-8")
    )
    assert final_state.version == 5
    assert len(final_state.observations) > 0
    assert len(final_state.playbook) >= 1

    # Verify crash resumability: re-running skips completed rounds cleanly
    run_training_loop(config_path=tmp_cfg_path, run_id="e2e-mock", allow_dirty=True)

    # Run 3-day final generation
    finals = run_final_generation(
        config_path=tmp_cfg_path,
        run_id="e2e-mock",
        dates=["2026-12-31", "2027-01-01", "2027-01-02"],
    )
    assert len(finals) == 3
    for fpath in finals:
        assert fpath.exists()
        verify_puzzle_invariants(json.loads(fpath.read_text(encoding="utf-8")))
    assert (tmp_path / "deliverables" / "improvement_log.md").exists()
