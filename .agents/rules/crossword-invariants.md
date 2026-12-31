---
trigger: glob
globs: "*.py, **/*.py"
description: "Python 3.11+, Pydantic v2, NumPy vectorization, and crossword validator invariants."
---

# Python & Crossword Engineering Rules

- Use Python 3.11+, `uv`, Pydantic v2, `numpy`, `httpx`, `wordfreq`, `typer`, and `pytest`. No LangChain, CrewAI, vector DBs, or web servers.
- Always run client-side Pydantic validation after structured LLM JSON responses; never trust LLM character counts or schema length constraints.
- Enforce `answer.lower() not in re.sub(r"[^a-z]", "", clue.lower())` in code and reject answers shorter than 3 or longer than 9 letters (`^[A-Z]{3,9}$`).
- Keep Monte Carlo rollouts vectorized in NumPy. Never run unvectorized nested Python loops over thousands of layouts.
- Support a deterministic `mock` LLM provider so the entire test suite and end-to-end pipeline run offline with zero network calls.
- Never commit API keys or raw article bodies (`data/` must be gitignored).
