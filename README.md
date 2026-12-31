# dubdub Self-Improving News Crossword Engine

Hybrid Bayesian surrogate + ACE incremental playbook engine that turns daily news into 9x9, 8-word crosswords tuned so three distinct reader personas each land in the `[5, 6]` solved-word target band.

## Setup

1. Place the read-only starter files into `assignment/`:
   - `assignment/brief.pdf`
   - `assignment/check_puzzle.py`
   - `assignment/sample_puzzle.json`
2. Copy `.env.example` to `.env` and add your API keys (`NEWSAPI_AI_KEY`, `GEMINI_API_KEY`, and optionally `ANTHROPIC_API_KEY`).
3. Create the virtual environment and install dependencies with `uv`:
   ```bash
   uv sync --extra dev
   ```

## CLI Commands

```bash
uv run xword --help
uv run xword fetch --date 2026-12-31
uv run xword run --config config.yaml
uv run xword eval --config config.yaml
uv run xword final --run-id <id> --dates 2026-12-31,2027-01-01,2027-01-02
uv run xword inspect deliverables/final-1.json
```

## Architecture

- **News Layer (`src/xword/news/`)**: Deterministic daily corpus fetching via NewsAPI.ai (primary), Indian English RSS + `trafilatura` (live fallback), and `MockNewsSource` (offline tests). Raw bodies stay in gitignored `data/`; lightweight manifests go in `runs/`.
- **Frozen Player (`src/xword/player/`)**: Strictly isolated from `creator/` via AST tests. Simulates `sports_fan` (3 misses), `entertainment_fan` (4 misses), and `current_affairs_fan` (6 misses) with SHA-256 freeze verification.
- **Creator (`src/xword/creator/`)**: Candidate & 3-tier clue extraction, deterministic + fairness validation, MRV/beam 9x9 grid search, Bayesian logistic regression (`N(0, 2I)` prior, Newton MAP + Laplace + Thompson sampling), two-stage vectorized NumPy MC selector, and ACE JSON-delta playbook reflector.

## Running Tests

```bash
uv run pytest
```
