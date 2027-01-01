# dubdub Self-Improving News Crossword Engine

Hybrid Bayesian logistic regression surrogate + ACE incremental playbook engine that turns daily news into `9x9`, 8-word crosswords tuned so three distinct reader personas (`sports_fan`, `entertainment_fan`, `current_affairs_fan`) each land in the `[5, 6]` solved-word target band.

## Architecture

```text
Daily News (IndianExpressArchive / IndianRss / Gdelt / NewsApiAi / Mock)
   │  (raw bodies -> gitignored data/corpora/; metadata -> runs/manifests/)
   ▼
CREATOR: Extract 3-tier clues -> Deterministic + Batched Fairness Gate
         -> MRV/Beam 9x9 Grid Search (<=2,000 legal layouts)
         -> Stage-A Analytical Top-50 -> Stage-B 500x Vectorized NumPy MC
   │
   ├── PublicPuzzle (no answers, topics, URLs) ──► FROZEN PLAYER (AST-isolated)
   │                                                  │
   └── Bayesian MAP/Laplace Refit + ACE Delta ◄───────┴── Play Traces (3/4/6 limits)
```

## Quickstart

1. Install dependencies with `uv`:
   ```bash
   uv sync --extra dev
   ```
2. Copy `.env.example` to `.env` and set `GEMINI_API_KEY` (and optionally `ANTHROPIC_API_KEY` / `NEWSAPI_AI_KEY`).
3. Verify the test suite (`mock` mode, zero network calls) and official checker:
   ```bash
   uv run pytest -v
   python assignment/check_puzzle.py deliverables/final-1.json deliverables/final-2.json deliverables/final-3.json
   ```

## CLI Commands

```bash
uv run xword fetch --date 2026-12-31
uv run xword run --config config.yaml --run-id live-v1
uv run xword eval --config config.yaml --run-id live-v1
uv run xword final --run-id live-v1 --dates 2026-12-29,2026-12-30,2026-12-31
uv run xword inspect deliverables/final-1.json
```

## Deliverables

- `deliverables/final-1.json`, `final-2.json`, `final-3.json`: Frozen-creator final crosswords with embedded 3-persona plays (all passing `assignment/check_puzzle.py`).
- `deliverables/improvement_log.md`: Code-generated per-round calibration & trace summary from `runs/live-v1/`.
- `deliverables/ONE_PAGE.md`: One-page engineering & experimental writeup grounded in logged artifacts.
- `deliverables/play.html`: Standalone zero-server Crossword Observatory for all 8 final & training puzzles, interactive math/MC simulator, learning trajectories, and held-out CIs (generated via `uv run xword showcase` or `python scripts/build_showcase.py`).
- `docs/WALKTHROUGH_NOTES.md`: Technical defense sheet covering the Player harness, Bayesian surrogate, and two-stage MC optimizer.
