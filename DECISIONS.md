# Architecture & Engineering Decisions

This log records significant engineering choices, their rationale, and rejected alternatives across milestones.

---

## ADR-000: Hybrid Bayesian Surrogate + ACE Delta Playbook Architecture
- **Decision**: Separate statistical difficulty calibration (word-level Bayesian logistic regression with `N(0, 2I)` prior, Newton MAP + Laplace covariance, Thompson sampling, and vectorized NumPy MC rollout selection) from linguistic clue guidance (ACE itemized JSON-delta playbook with `<= 12` evidence-cited bullets).
- **Alternatives Rejected**:
  1. *Pure full-prompt rewriting*: With ~120–150 binary word-attempt outcomes across 5 rounds, rewriting entire system prompts overfits noise and oscillates.
  2. *Player-in-the-loop generation*: Violates independence and mimics test-time leakage.
  3. *LLM-drawn crossword grids*: LLMs violate 9x9 adjacency, numbering, and crossing invariants; deterministic MRV/beam search enforces `check_puzzle.py` by construction.
  4. *Guardian API*: Free developer tier prohibits AI/LLM use; replaced with NewsAPI.ai (Event Registry) primary + Indian RSS fallback.
  5. *Heavy agent frameworks (LangChain/CrewAI)*: Replaced with a thin multi-provider adapter (`src/xword/llm.py`) for deterministic caching, spend caps, and zero-cost `mock` mode.

## ADR-001: Keyless Indian Express Daily Archive + Trafilatura Historical News Provider
- **Decision**: Add `IndianExpressArchiveSource` (`https://indianexpress.com/archive/YYYY/MM/DD/` + `trafilatura` body extraction + `robots.txt` check) as the default historical/backfill `NewsSource`, keeping `NewsApiAiSource` pluggable when `NEWSAPI_AI_KEY` is present, `GdeltSource`, and `IndianRssSource` for live-day snapshots.
- **Rationale**: `assignment/brief.pdf` requires daily news provenance (`source.url` + matching `published_date`) without mandating a specific vendor API. GDELT DOC 2.0 returned `HTTP 429` under load, whereas Indian Express's date-indexed archive allows `robots.txt`-compliant access to categorized English articles (`sports/`, `entertainment/`, `india/`, `business/`, `technology/`) with exact `+05:30` IST `article:published_time` tags and zero API keys.
- **Alternatives Rejected**: Blocking execution on `NewsAPI.ai` login issues, GDELT rate-limited polling, or Guardian API (prohibited AI terms).

## ADR-002: Reliable Live Gemini Model Selection (`gemini-3.5-flash-lite`)
- **Decision**: Configure `gemini-3.5-flash-lite` in `config.yaml` for Creator (`temperature=0.2`) and Player fallback (`temperature=0.0`), with a 60s HTTP timeout in `src/xword/llm.py`.
- **Rationale**: Live probing on `2026-12-31` showed `gemini-3.8-flash` returning `503 UNAVAILABLE` and `gemini-4-hydrogen`/`gemini-3.6-flash` timing out at `>20s`, whereas `gemini-3.5-flash-lite` completed structured JSON extraction in `5.5s` at `$0.30/$2.50` per MTok.
- **Alternatives Rejected**: Allowing silent >3m hangs without client timeouts, or failing live runs waiting on transient 503 capacity spikes (and `ANTHROPIC_API_KEY` is not yet configured).


