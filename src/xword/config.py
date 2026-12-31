"""Configuration loader backed by config.yaml and .env."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

from xword.rules import assert_disjoint_dates


class RunConfig(BaseModel):
    """Run paths and determinism controls."""

    id_prefix: str = "run"
    seed: int = 42
    require_clean_git: bool = True
    data_dir: Path = Path("data")
    runs_dir: Path = Path("runs")
    deliverables_dir: Path = Path("deliverables")
    cache_dir: Path = Path(".cache/llm")


class ModelSpec(BaseModel):
    """LLM endpoint configuration for Creator."""

    provider: Literal["google", "anthropic", "openai", "mock"] = "google"
    model: str = "gemini-3.8-flash"
    temperature: float = 0.2
    max_output_tokens: int = 4096


class PlayerModelSpec(BaseModel):
    """LLM endpoint configuration for the frozen Player."""

    provider: Literal["google", "anthropic", "openai", "mock"] = "anthropic"
    model: str = "claude-haiku-5-5"
    temperature: float = 0.0
    max_output_tokens: int = 2048
    fallback_provider: Literal["google", "anthropic", "openai", "mock"] = "google"
    fallback_model: str = "gemini-3.5-flash-lite"


class LLMConfig(BaseModel):
    """Adapter mode, spend cap, and retry parameters."""

    mode: Literal["live", "mock"] = "live"
    creator: ModelSpec = Field(default_factory=ModelSpec)
    player: PlayerModelSpec = Field(default_factory=PlayerModelSpec)
    spend_cap_usd: float = 10.0
    max_retries: int = 4
    backoff_base_seconds: float = 1.5


class NewsConfig(BaseModel):
    """Daily news fetch and filtering rules."""

    primary_source: Literal["newsapi_ai", "indian_express_archive", "gdelt", "indian_rss", "mock"] = "indian_express_archive"
    fallback_source: Literal["newsapi_ai", "indian_express_archive", "gdelt", "indian_rss", "mock"] = "indian_rss"
    min_articles_per_topic: int = 6
    target_articles_per_topic: int = 9
    min_word_count: int = 150
    timezone: str = "Asia/Kolkata"
    topics: list[str] = Field(
        default_factory=lambda: ["sports", "entertainment", "current_affairs"]
    )


class DatesConfig(BaseModel):
    """Strictly disjoint date splits."""

    dev: list[str]
    eval: list[str]
    eval_stretch: list[str] = Field(default_factory=list)
    train: list[str]
    final: list[str]

    @model_validator(mode="after")
    def _validate_disjoint(self) -> DatesConfig:
        assert_disjoint_dates(
            dev=self.dev,
            eval_dates=self.eval + self.eval_stretch,
            train=self.train,
            final=self.final,
        )
        return self


class PersonaConfig(BaseModel):
    """Per-persona config block."""

    full_topics: list[str]
    miss_limit: int


class GameConfig(BaseModel):
    """Crossword game constants."""

    grid_size: int = 9
    words_per_puzzle: int = 8
    target_solve_band: tuple[int, int] = (5, 6)
    personas: dict[str, PersonaConfig]


class CreatorConfig(BaseModel):
    """Grid search, surrogate, optimizer, and playbook parameters."""

    max_layouts: int = 2000
    grid_search_timeout_seconds: float = 4.5
    stage_a_top_k: int = 50
    mc_rollouts: int = 500
    prior_variance: float = 2.0
    newton_tol: float = 1e-6
    newton_max_iter: int = 100
    band_penalty_weight: float = 0.2
    quality_weight: float = 0.1
    min_verifier_score: float = 4.0
    max_playbook_bullets: int = 12
    max_bullet_chars: int = 200
    max_clue_chars: int = 80


class EvalConfig(BaseModel):
    """Held-out evaluation parameters."""

    bootstrap_resamples: int = 2000


class AppConfig(BaseModel):
    """Top-level validated application configuration."""

    run: RunConfig = Field(default_factory=RunConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    news: NewsConfig = Field(default_factory=NewsConfig)
    dates: DatesConfig
    game: GameConfig
    creator: CreatorConfig = Field(default_factory=CreatorConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)


def load_config(config_path: Path = Path("config.yaml")) -> AppConfig:
    """Load .env (if present) and parse config.yaml into AppConfig."""
    env_file = config_path.resolve().parent / ".env"
    if env_file.exists():
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        load_dotenv(dotenv_path=Path(".env"), override=False)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return AppConfig.model_validate(raw)
