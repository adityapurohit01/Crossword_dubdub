"""Multi-provider LLM adapter with disk cache, retries, spend cap, and mock mode."""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar

from pydantic import BaseModel, Field

from xword.config import AppConfig

T = TypeVar("T", bound=BaseModel)

# Approximate USD per 1M tokens (input, output) for budget protection.
MODEL_PRICING_PER_MTOK: dict[str, tuple[float, float]] = {
    "gemini-3.8-flash": (1.50, 7.50),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "claude-haiku-5-5": (0.10, 0.50),
    "gpt-4o-mini": (0.15, 0.60),
    "mock": (0.0, 0.0),
}


class SpendCapExceededError(RuntimeError):
    """Raised when an LLM request would breach config.llm.spend_cap_usd."""


class SpendRecord(BaseModel):
    """Single logged LLM invocation."""

    timestamp: str
    provider: str
    model: str
    task_tag: str
    cached: bool
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class SpendLedger(BaseModel):
    """Cumulative token and USD spend tracker."""

    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    records: list[SpendRecord] = Field(default_factory=list)

    def add(self, record: SpendRecord) -> None:
        """Append a spend record and update totals."""
        self.records.append(record)
        self.total_input_tokens += record.input_tokens
        self.total_output_tokens += record.output_tokens
        self.total_cost_usd += record.cost_usd


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Compute estimated USD cost from token counts."""
    in_rate, out_rate = MODEL_PRICING_PER_MTOK.get(model, (2.0, 10.0))
    return (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0


MockHandler = Callable[[str, str, type[BaseModel]], BaseModel]


class LLMClient:
    """Unified structured-JSON LLM adapter with disk caching and spend limits."""

    def __init__(
        self,
        config: AppConfig,
        ledger_path: Path | None = None,
        mode_override: str | None = None,
        mock_handler: MockHandler | None = None,
    ) -> None:
        self.config = config
        self.mode = mode_override or config.llm.mode
        self.cache_dir = config.run.cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = ledger_path
        self.mock_handler = mock_handler
        if ledger_path and ledger_path.exists():
            self.ledger = SpendLedger.model_validate_json(
                ledger_path.read_text(encoding="utf-8")
            )
        else:
            self.ledger = SpendLedger()

    def _save_ledger(self) -> None:
        if self.ledger_path is not None:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            self.ledger_path.write_text(
                self.ledger.model_dump_json(indent=2), encoding="utf-8"
            )

    def _cache_key(
        self,
        provider: str,
        model: str,
        system_instruction: str,
        prompt: str,
        temperature: float,
        max_output_tokens: int,
        schema: dict[str, Any],
    ) -> str:
        payload = {
            "provider": provider,
            "model": model,
            "system_instruction": system_instruction,
            "prompt": prompt,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "schema": schema,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        return digest

    def _check_spend_cap(self, model: str, prompt: str, system_instruction: str, max_out: int) -> None:
        cap = self.config.llm.spend_cap_usd
        if self.ledger.total_cost_usd >= cap:
            raise SpendCapExceededError(
                f"Spend cap ${cap:.2f} already reached (${self.ledger.total_cost_usd:.4f})."
            )
        approx_in = (len(prompt) + len(system_instruction)) // 3
        worst_case_cost = estimate_cost_usd(model, approx_in, max_out)
        if self.ledger.total_cost_usd + worst_case_cost > cap:
            raise SpendCapExceededError(
                f"Projected call cost (${worst_case_cost:.4f}) would exceed spend cap "
                f"${cap:.2f} (spent ${self.ledger.total_cost_usd:.4f})."
            )

    def generate_structured(
        self,
        *,
        role: str,
        system_instruction: str,
        prompt: str,
        response_model: type[T],
        task_tag: str = "generic",
        use_cache: bool = True,
    ) -> T:
        """Call the configured provider for role ('creator'|'player') and validate JSON."""
        if role == "creator":
            provider = self.config.llm.creator.provider
            model = self.config.llm.creator.model
            temperature = self.config.llm.creator.temperature
            max_output_tokens = self.config.llm.creator.max_output_tokens
        elif role == "player":
            player_cfg = self.config.llm.player
            provider = player_cfg.provider
            model = player_cfg.model
            if (
                self.mode == "live"
                and provider == "anthropic"
                and not os.getenv("ANTHROPIC_API_KEY")
            ):
                provider = player_cfg.fallback_provider
                model = player_cfg.fallback_model
            temperature = player_cfg.temperature
            max_output_tokens = player_cfg.max_output_tokens
        else:
            raise ValueError(f"Unknown LLM role: {role!r}")

        if self.mode == "mock":
            provider = "mock"
            model = "mock"

        schema = response_model.model_json_schema()
        cache_key = self._cache_key(
            provider, model, system_instruction, prompt, temperature, max_output_tokens, schema
        )
        cache_file = self.cache_dir / f"{provider}_{model}_{cache_key}.json"

        if use_cache and cache_file.exists():
            cached_payload = json.loads(cache_file.read_text(encoding="utf-8"))
            validated = response_model.model_validate(cached_payload["response"])
            self.ledger.add(
                SpendRecord(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    provider=provider,
                    model=model,
                    task_tag=task_tag,
                    cached=True,
                )
            )
            self._save_ledger()
            return validated

        if provider == "mock":
            if self.mock_handler is None:
                raise RuntimeError(
                    f"Mock mode enabled for {task_tag}, but no mock_handler was provided."
                )
            result = self.mock_handler(task_tag, prompt, response_model)
            validated = response_model.model_validate(result.model_dump())
            if use_cache:
                cache_file.write_text(
                    json.dumps({"response": validated.model_dump()}, indent=2),
                    encoding="utf-8",
                )
            self.ledger.add(
                SpendRecord(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    provider="mock",
                    model="mock",
                    task_tag=task_tag,
                    cached=False,
                )
            )
            self._save_ledger()
            return validated

        self._check_spend_cap(model, prompt, system_instruction, max_output_tokens)

        last_err: Exception | None = None
        for attempt in range(self.config.llm.max_retries + 1):
            try:
                import threading

                box: dict[str, Any] = {}

                def _worker() -> None:
                    try:
                        box["result"] = self._call_live_provider(
                            provider=provider,
                            model=model,
                            system_instruction=system_instruction,
                            prompt=prompt,
                            temperature=temperature,
                            max_output_tokens=max_output_tokens,
                            schema=schema,
                        )
                    except BaseException as exc:  # noqa: BLE001
                        box["error"] = exc

                t = threading.Thread(target=_worker, daemon=True)
                t.start()
                t.join(timeout=75.0)
                if t.is_alive():
                    raise TimeoutError(
                        f"Live LLM call timed out after 75s ({provider}/{model}, {task_tag})"
                    )
                if "error" in box:
                    raise box["error"]
                raw_text, in_tok, out_tok = box["result"]
                validated = response_model.model_validate_json(raw_text)
                cost = estimate_cost_usd(model, in_tok, out_tok)
                if use_cache:
                    cache_file.write_text(
                        json.dumps({"response": validated.model_dump()}, indent=2),
                        encoding="utf-8",
                    )
                self.ledger.add(
                    SpendRecord(
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        provider=provider,
                        model=model,
                        task_tag=task_tag,
                        cached=False,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        cost_usd=cost,
                    )
                )
                self._save_ledger()
                return validated
            except SpendCapExceededError:
                raise
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt >= self.config.llm.max_retries:
                    break
                delay = min(20.0, self.config.llm.backoff_base_seconds * (2**attempt))
                print(
                    f"[LLM retry {attempt + 1}/{self.config.llm.max_retries}] "
                    f"{provider}/{model} ({task_tag}): {type(exc).__name__}; sleeping {delay:.1f}s",
                    flush=True,
                )
                time.sleep(delay)

        raise RuntimeError(
            f"LLM call failed after {self.config.llm.max_retries + 1} attempts "
            f"({provider}/{model}, {task_tag}): {last_err}"
        ) from last_err

    def _call_live_provider(
        self,
        *,
        provider: str,
        model: str,
        system_instruction: str,
        prompt: str,
        temperature: float,
        max_output_tokens: int,
        schema: dict[str, Any],
    ) -> tuple[str, int, int]:
        if provider == "google":
            from google import genai

            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is not set.")
            client = genai.Client(
                api_key=api_key,
                http_options={"timeout": 60_000},
            )
            try:
                interaction = client.interactions.create(
                    model=model,
                    input=prompt,
                    system_instruction=system_instruction,
                    generation_config={
                        "temperature": temperature,
                        "max_output_tokens": max_output_tokens,
                    },
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": schema,
                    },
                    store=False,
                )
                usage = getattr(interaction, "usage", None)
                in_tok = int(getattr(usage, "total_input_tokens", 0) or 0)
                out_tok = int(getattr(usage, "total_output_tokens", 0) or 0)
                text = interaction.output_text or ""
                return text, in_tok, out_tok
            finally:
                close_fn = getattr(client, "close", None)
                if callable(close_fn):
                    close_fn()

        if provider == "anthropic":
            import anthropic

            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError("ANTHROPIC_API_KEY is not set.")
            client = anthropic.Anthropic(api_key=api_key)
            msg = client.messages.create(
                model=model,
                max_tokens=max_output_tokens,
                temperature=temperature,
                system=system_instruction,
                messages=[{"role": "user", "content": prompt}],
                tools=[
                    {
                        "name": "structured_response",
                        "description": "Return the structured JSON output matching the schema.",
                        "input_schema": schema,
                    }
                ],
                tool_choice={"type": "tool", "name": "structured_response"},
            )
            in_tok = int(getattr(msg.usage, "input_tokens", 0) or 0)
            out_tok = int(getattr(msg.usage, "output_tokens", 0) or 0)
            for block in msg.content:
                if getattr(block, "type", None) == "tool_use":
                    return json.dumps(block.input), in_tok, out_tok
            raise RuntimeError("Anthropic response did not contain structured tool_use output.")

        if provider == "openai":
            import openai

            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is not set.")
            client = openai.OpenAI(api_key=api_key)
            resp = client.chat.completions.create(
                model=model,
                temperature=temperature,
                max_tokens=max_output_tokens,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "response",
                        "strict": False,
                        "schema": schema,
                    },
                },
            )
            usage = resp.usage
            in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            content = resp.choices[0].message.content or ""
            return content, in_tok, out_tok

        raise ValueError(f"Unsupported LLM provider: {provider!r}")
