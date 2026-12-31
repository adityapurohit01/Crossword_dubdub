"""Unit tests for the multi-provider LLM adapter, disk cache, and spend cap."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel

from xword.config import load_config
from xword.llm import LLMClient, SpendCapExceededError


class SampleResponse(BaseModel):
    answer: str
    score: int


def test_mock_llm_cache_and_ledger(tmp_path: Path) -> None:
    """Mock LLM validates schema, caches responses to disk, and logs ledger entries."""
    cfg = load_config(Path("config.yaml"))
    cfg.run.cache_dir = tmp_path / "cache"
    cfg.llm.mode = "mock"
    ledger_path = tmp_path / "spend.json"

    calls = 0

    def handler(task_tag: str, prompt: str, model_cls: type[BaseModel]) -> BaseModel:
        nonlocal calls
        calls += 1
        return SampleResponse(answer="KOHLI", score=5)

    client = LLMClient(cfg, ledger_path=ledger_path, mock_handler=handler)
    r1 = client.generate_structured(
        role="creator",
        system_instruction="sys",
        prompt="hello",
        response_model=SampleResponse,
        task_tag="test_call",
    )
    r2 = client.generate_structured(
        role="creator",
        system_instruction="sys",
        prompt="hello",
        response_model=SampleResponse,
        task_tag="test_call",
    )
    assert r1 == r2
    assert calls == 1
    assert len(client.ledger.records) == 2
    assert client.ledger.records[0].cached is False
    assert client.ledger.records[1].cached is True
    assert ledger_path.exists()


def test_spend_cap_aborts_before_live_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SpendCapExceededError triggers before making an over-budget live call."""
    cfg = load_config(Path("config.yaml"))
    cfg.run.cache_dir = tmp_path / "cache"
    cfg.llm.mode = "live"
    cfg.llm.spend_cap_usd = 0.001

    client = LLMClient(cfg, ledger_path=tmp_path / "spend.json")
    client.ledger.total_cost_usd = 0.001

    def fail_if_called(**kwargs):
        raise AssertionError("Live provider should not be called when spend cap is reached.")

    monkeypatch.setattr(client, "_call_live_provider", fail_if_called)

    with pytest.raises(SpendCapExceededError):
        client.generate_structured(
            role="creator",
            system_instruction="sys",
            prompt="hello",
            response_model=SampleResponse,
            task_tag="over_budget",
            use_cache=False,
        )
