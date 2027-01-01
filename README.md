# dubdub Self-Improving News Crossword Engine

A closed-loop, self-improving AI crossword engine (**Hybrid Bayesian Surrogate + ACE Delta Playbook**) that turns one day's news into a connected `9×9`, 8-word crossword tuned so three distinct reader personas—with asymmetric article access and asymmetric patience—each solve **`5` or `6` of `8`** words.

> **Interactive Offline Observatory:** Open [`deliverables/play.html`](deliverables/play.html) directly in any browser (zero web server required) to play all 8 final & training puzzles, watch animated turn-by-turn persona replays, and interact live with the logistic sigmoid, damped Newton-Raphson MAP solver, `10×10` Laplace covariance, Thompson sampling, and 500× Monte Carlo rollout simulator.

---

## Table of Contents

- [1. Problem & Persona Mechanics](#1-problem--persona-mechanics)
- [2. End-to-End Architecture](#2-end-to-end-architecture)
- [3. How the Creator Learns & Optimizes](#3-how-the-creator-learns--optimizes)
- [4. Hard Integrity & Zero-Leakage Invariants](#4-hard-integrity--zero-leakage-invariants)
- [5. Verified Experimental Results (`live-v1`)](#5-verified-experimental-results-live-v1)
- [6. Repository Structure](#6-repository-structure)
- [7. Quickstart & CLI Reference](#7-quickstart--cli-reference)
- [8. Deliverables](#8-deliverables)

---

## 1. Problem & Persona Mechanics

Each puzzle has a **`9×9`** grid containing **exactly `8` connected words** (`^[A-Z]{3,9}$`), all grounded in a single calendar day's news (`source.published_date == puzzle.news_date`). The frozen Player plays the exact same puzzle independently as three personas targeting the **`[5, 6]` solved-word band**:

| Persona Key | Full Article Access (`title + body`) | Everything Else (`title` only) | Miss Limit (Gives Up) |
| :--- | :--- | :--- | :---: |
| `sports_fan` | `sports` (cricket, football, other sports) | Headlines only | **3** consecutive misses |
| `entertainment_fan` | `entertainment` (films, music, celebrities) | Headlines only | **4** consecutive misses |
| `current_affairs_fan` | `current_affairs` (politics, business, tech) | Headlines only | **6** consecutive misses |

---

## 2. End-to-End Architecture

Five training rounds produce only ~`120` correlated word-attempt outcomes. Pure full-prompt rewriting overfits noise and oscillates. This engine **separates language generation from mathematical difficulty calibration**:

```mermaid
flowchart LR
    N["Daily News Ingestion<br/>(IndianExpress / RSS / NewsAPI.ai / Mock)"] -->|"Filter, Dedupe & Safety Drop<br/>24-30 articles/day"| C["DayCorpus<br/>(raw bodies gitignored)"]

    subgraph CREATOR ["CREATOR PIPELINE (src/xword/creator/)"]
        direction TB
        C --> E["1. Extract + 3 Clue Tiers<br/>(6 LLM calls/day)"]
        E --> V["2. Deterministic Gate + Fairness Verifier<br/>(1 LLM call/day, score >= 4.0)"]
        V --> G["3. Seeded MRV / Beam Grid Search<br/>(up to 2,000 legal 9x9 layouts)"]
        G --> SA["4. Stage-A Analytical Screen<br/>(Top 50 diverse layouts)"]
        SA --> SB["5. Stage-B Tier Search + 500x NumPy MC<br/>(Thompson draw w ~ N(w_map, Sigma))"]
    end

    SB -->|"PublicPuzzle ONLY<br/>(grid mask + lengths + clues;<br/>ZERO answers/topics/URLs)"| FW{{"AST-Isolated Firewall"}}

    subgraph PLAYER ["FROZEN PLAYER HARNESS (src/xword/player/)"]
        direction TB
        FW --> P1["sports_fan (3-miss cap)"]
        FW --> P2["entertainment_fan (4-miss cap)"]
        FW --> P3["current_affairs_fan (6-miss cap)"]
    end

    P1 & P2 & P3 -->|"Play Traces & Censored Outcomes"| UPD["Bayesian Refit (Newton MAP + Laplace)<br/>+ ACE JSON-Delta Reflector (1 LLM call)"]
    UPD -->|"Updated CreatorState"| SB
    SB --> CHK["assignment/check_puzzle.py Gate"]
```

### Turn-by-Turn Player Execution Loop

```mermaid
sequenceDiagram
    participant H as Python Player Harness
    participant LLM as Frozen Player LLM (temp=0.0)
    participant B as 9x9 Live Board

    H->>H: Check streak >= LIMIT[persona] before every step
    H->>LLM: Send persona reading set + unsolved clue patterns
    LLM-->>H: Up to 5 uppercase candidates + confidence per clue
    H->>H: Deterministic regex length & crossing-letter filter
    alt Eligible highest-confidence candidate exists
        H->>B: Submit single highest-confidence guess
        alt Guess matches answer
            B-->>H: Correct -> fill grid letters, streak = 0, unlock crossings
        else Wrong guess
            B-->>H: Miss -> streak += 1 (retry word only after new crossing letter)
        end
    else No valid candidate for any eligible word
        H->>H: Record empty guess ("") while streak < LIMIT[persona]
    end
```

---

## 3. How the Creator Learns & Optimizes

### A. 10-Feature Representation (`src/xword/creator/features.py`)

For every `(persona, word, revealed_fraction)` triple at decision time, code computes:

| Index | Feature | Definition |
| :---: | :--- | :--- |
| `0` | `bias` | Constant `1.0` |
| `1` | `own_topic` | `1.0` if word topic is in persona's full-article topics |
| `2` | `answer_in_reading_set` | `1.0` if answer appears in persona's allowed reading text |
| `3` | `answer_in_any_headline` | `1.0` if answer appears in any headline of that day |
| `4` | `tier2` | `1.0` for Tier 2 (paraphrase clue) |
| `5` | `tier3` | `1.0` for Tier 3 (body-specific oblique clue) |
| `6` | `commonness` | `wordfreq.zipf_frequency(answer.lower(), "en") / 8.0` |
| `7` | `length_scaled` | `(len(answer) - 6.0) / 3.0` |
| `8` | `revealed_fraction` | Fraction of letters already filled by intersecting solves |
| `9` | `clue_headline_overlap` | Token Jaccard similarity between clue text and source headline |

### B. Pure NumPy Bayesian Surrogate (`src/xword/creator/surrogate.py`)

- **Prior**: Neutral isotropic Gaussian $w \sim \mathcal{N}(0, 2I)$ — no signs or difficulty weights are hardcoded.
- **MAP Estimate via Damped Newton-Raphson (IRLS)** (converged to $\lVert \nabla \rVert_2 < 10^{-6}$):

```math
g = X^{\top}(p - y) + \frac{1}{2}w, \qquad H = X^{\top}\,\mathrm{diag}(p(1-p))\,X + \frac{1}{2}I, \qquad \Sigma = H^{-1}
```
- **Proper Censoring**: Only actual attempted words (including empty guesses recorded before stopping) become training rows; unattempted words left after a persona gives up are excluded rather than mislabeled.
- **Thompson Sampling**: Training rounds draw $w_{\text{TS}} = w_{\text{MAP}} + L z$ where $LL^\top = \Sigma$, balancing exploration and calibration; held-out `eval` and `final` runs freeze $w_{\text{MAP}}$ deterministically.

### C. Two-Stage Vectorized Selector (`src/xword/creator/optimize.py`)

1. **Grid Search (`src/xword/creator/grid.py`)**: Seeded MRV backtracking builds up to `2,000` distinct legal `9×9` grids in `< 5s` (8 distinct articles, `1–4` words per topic, zero 2-letter accidental runs, single 4-connected component).
2. **Stage A**: One vectorized matrix multiply scores all layouts under balanced default tiers and keeps the top `50` diverse layouts.
3. **Stage B**: Greedy coordinate ascent searches clue tiers $\{1, 2, 3\}$ using **`500` vectorized NumPy Monte Carlo rollouts per persona**, simulating exact solve order, crossing-letter unlocks, retry-on-new-letter, and miss limits (`3 / 4 / 6`):

```math
\mathrm{Objective} = \sum_{p} \Bigl[\, P(5 \le \mathrm{solved}_p \le 6) - 0.2 \cdot E\bigl[\mathrm{dist}_{[5,6]}(\mathrm{solved}_p)\bigr] \,\Bigr] + 0.1 \cdot \mathrm{quality\_score}
```

```mermaid
flowchart LR
    Cands["35-50 Verified Candidates"] --> Grids["<= 2,000 Legal 9x9 Grids"]
    Grids -->|"Stage A Analytical Filter"| Top50["Top 50 Diverse Layouts"]
    Top50 -->|"Stage B Tier Search x 500 MC"| Win["Winning Layout + Tier Assignment"]
```

---

## 4. Hard Integrity & Zero-Leakage Invariants

1. **Zero Leakage AST Firewall**: [`src/xword/player/`](src/xword/player/) imports nothing from [`src/xword/creator/`](src/xword/creator/) (enforced by [`tests/test_leakage.py`](tests/test_leakage.py)). The Player sees only `PublicPuzzle` + persona reading text.
2. **No Player-in-the-Loop**: The Creator never queries the Player LLM or any simulated LLM while constructing a puzzle.
3. **Frozen Player SHA-256 Lock**: Every round hashes `src/xword/player/*.py`, prompts, model ID, and temperature (`63eecd28bffc9a08...`) and aborts if drift occurs.
4. **Clean Git & Disjoint Dates**: `xword run` enforces a clean git tree (unless `--allow-dirty` for dev) and asserts strictly disjoint `eval` (`Dec 13–18`), `dev` (`Dec 19–20`), `train` (`Dec 22–26`), and `final` (`Dec 29–31`) date splits.
5. **Untouched Final Checker Gate**: [`assignment/check_puzzle.py`](assignment/check_puzzle.py) is never modified and runs as the final export check on every generated puzzle.

---

## 5. Verified Experimental Results (`live-v1`)

All live runs below used `gemini-3.5-flash-lite` (`temp=0.2` Creator, `temp=0.0` Player) over Indian Express Archive / The Hindu news articles, spending **`$2.5678`** total (`$0.4885` training + `$1.6999` 6-day eval + `$0.3794` finals).

### 5-Round Autonomous Training Loop (`2026-12-22` .. `2026-12-26`)

| Round | Date | `sports_fan` | `entertainment_fan` | `current_affairs_fan` | In `[5, 6]` | Pre-Play Brier | Obs ($n$) | Spend (USD) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `round-1` | `2026-12-22` | `7/8` | `4/8` | `7/8` | `0/3` | `0.2500` | `24` | `$0.0205` |
| `round-2` | `2026-12-23` | `7/8` | `6/8` | `7/8` | `1/3` | `0.1060` | `48` | `$0.1137` |
| `round-3` | `2026-12-24` | `8/8` | `5/8` | `7/8` | `1/3` | `0.1234` | `72` | `$0.1359` |
| `round-4` | `2026-12-25` | `6/8` | `4/8` | `5/8` | `2/3` | `0.1328` | `96` | `$0.1038` |
| `round-5` | `2026-12-26` | `7/8` | `8/8` | `7/8` | `0/3` | **`0.0764`** | `120` | `$0.1147` |

- **Pre-play Brier calibration** dropped **`69.4%`** (`0.2500` → `0.0764`).
- **Learned `w_map` at Round 5**: strongly positive on `answer_in_reading_set` (`+2.567`), `own_topic` (`+1.273`), `answer_in_any_headline` (`+1.241`), `commonness` (`+0.787`), `clue_headline_overlap` (`+0.351`), `revealed_fraction` (`+0.288`); negative on `tier3` (`-0.434`), `tier2` (`-0.424`), and `length_scaled` (`-0.282`).
- **ACE Playbook Honesty Note**: All 9 proposed delta rules across Rounds 1–5 were deterministically rejected (`rejected_invalid_evidence`) because the reflector cited answer strings rather than canonical grid IDs (`"1A"`). Honoring strict unattended integrity, no manual patches were injected; all held-out gains in `v5` come from the Bayesian surrogate + 500× MC selector.

### Held-Out Evaluation (`2026-12-13` .. `2026-12-18`, 6 Disjoint Days, 2,000 Bootstrap Resamples)

| Arm | `[5, 6]` In-Band Share (95% CI) | Mean Dist from `[5, 6]` (95% CI) | Pre-Play Brier | Per-Persona Mean Solves (S / E / C) |
| :--- | :---: | :---: | :---: | :---: |
| `v0` (uncalibrated) | `0.389` `[0.222, 0.556]` | `0.944` `[0.556, 1.444]` | `0.2500` | `6.83 / 6.50 / 6.00` |
| `static` (target-aware prompt) | `0.556` `[0.444, 0.667]` | `0.556` `[0.389, 0.778]` | `0.2500` | `6.67 / 5.83 / 6.17` |
| **`v5` (learned surrogate)** | **`0.556`** `[0.444, 0.667]` | `0.667` `[0.444, 0.889]` | **`0.1490`** `[0.117, 0.175]` | **`5.00 / 5.00 / 5.00`** |

- **`v5 − v0`**: `+16.7 pp` in-band hit rate (`[+0.000, +0.389]`), `-0.278` mean distance reduction, and `-0.1010` Brier improvement (`[-0.1331, -0.0746]`).
- **`v5 − static`**: Tied on `[5, 6]` hit rate (`0.556`), while `v5` centered all three personas on `5.00 / 5.00 / 5.00`.

### Final Unseen Puzzles (`deliverables/final-1..3.json`)

| Puzzle | News Date | `sports_fan` | `entertainment_fan` | `current_affairs_fan` | `check_puzzle.py` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| [`final-1.json`](deliverables/final-1.json) | `2026-12-29` | **`5/8`** *(gave up)* | `8/8` | **`5/8`** | `PASS` |
| [`final-2.json`](deliverables/final-2.json) | `2026-12-30` | `7/8` | **`5/8`** | `7/8` | `PASS` |
| [`final-3.json`](deliverables/final-3.json) | `2026-12-31` | **`5/8`** *(gave up)* | **`5/8`** | `3/8` | `PASS` |

---

## 6. Repository Structure

```text
assignment/                  Read-only brief.pdf, check_puzzle.py, sample_puzzle.json
scripts/
  build_showcase.py          Rebuilds offline deliverables/play.html
  validate_outputs_hook.py   Cross-OS validator running check_puzzle.py on exports
src/xword/
  cli.py                     Typer CLI (`xword`: fetch, run, eval, final, inspect, showcase)
  config.py                  Pydantic v2 config loader (config.yaml + .env)
  rules.py                   Persona table, limits (3/4/6), leakage & date-disjoint checks
  models.py                  Core Pydantic contracts (Article, PublicPuzzle, CreatorState, ...)
  checker.py                 Python wrapper around assignment/check_puzzle.py
  llm.py                     Multi-provider adapter (google, anthropic, openai, mock), cache, spend cap
  mock_llm.py                Deterministic mock LLM responses for $0 offline CI
  news/
    sources.py               IndianExpressArchiveSource, IndianRssSource, NewsApiAiSource, GdeltSource, MockNewsSource
    filter.py                Deduplication, word-count filter, editorial safety filter
    corpus.py                DayCorpus (data/ gitignored) & CorpusManifest (runs/ committed)
    fetch.py                 Daily snapshot & historical backfill
  player/                    STRICT: imports NOTHING from creator/
    prompt.py                Frozen persona reading-set prompt builder
    agent.py                 Structured top-5 candidate + confidence parser
    harness.py               Deterministic turn loop, streak caps, SHA-256 freeze hash
  creator/
    extract.py               Candidate + Tier 1/2/3 clue drafting
    validate.py              Regex/substring leakage gate + batched fairness verifier
    features.py              10-feature deterministic extractor
    grid.py                  Seeded MRV/beam 9x9 layout generator
    surrogate.py             Bayesian logistic regression (Newton MAP + Laplace + Thompson)
    optimize.py              Stage-A filter + Stage-B greedy tier search + 500x NumPy MC
    reflect.py               ACE JSON-delta playbook updater & validator
  loop.py                    Resumable 5-round training loop & frozen final generator
  evaluate.py                Disjoint held-out comparison (`v0` vs `static` vs `v5`) + bootstrap CIs
  report.py                  `improvement_log.jsonl/.md` & terminal `xword inspect`
  showcase.py                Leak-free data compiler for `deliverables/play.html`
  ui/template.html           Offline 5-tab Crossword Observatory frontend
tests/                       30 unit, property, parity, firewall, and end-to-end mock tests
runs/                        Committed run manifests, traces, states, and eval results (no bodies)
deliverables/                Final puzzles, improvement_log.md, ONE_PAGE.md, play.html
docs/WALKTHROUGH_NOTES.md    Live technical walkthrough cheat-sheet
```

---

## 7. Quickstart & CLI Reference

### Setup

```bash
# 1. Install dependencies (Python 3.11+ & uv)
uv sync --extra dev

# 2. Configure API keys for live runs (.env is gitignored; offline tests need 0 keys)
cp .env.example .env
# Set GEMINI_API_KEY=... (optional: ANTHROPIC_API_KEY=..., NEWSAPI_AI_KEY=...)
```

### Verification (Zero Network / Zero Cost)

```bash
# Run all 30 tests (uses deterministic mock provider)
uv run pytest -v

# Validate all deliverables with the official assignment checker
python assignment/check_puzzle.py deliverables/final-1.json deliverables/final-2.json deliverables/final-3.json
```

### Engine Commands

```bash
# Fetch & cache one day's news corpus (raw bodies saved to data/corpora/, manifest to runs/manifests/)
uv run xword fetch --date 2026-12-31

# Run full unattended 5-round learning loop (requires clean git tree unless --allow-dirty)
uv run xword run --config config.yaml --run-id live-v1

# Run 6-day held-out comparison (v0 vs static vs v5 with 2,000 bootstrap CIs)
uv run xword eval --config config.yaml --run-id live-v1

# Generate 3 unseen final puzzles from frozen CreatorState
uv run xword final --run-id live-v1 --dates 2026-12-29,2026-12-30,2026-12-31

# Inspect any puzzle & play-by-play in the terminal
uv run xword inspect deliverables/final-1.json

# Rebuild the standalone offline Crossword Observatory UI
uv run xword showcase --run-id live-v1 --out deliverables/play.html
```

---

## 8. Deliverables

- [`deliverables/final-1.json`](deliverables/final-1.json), [`final-2.json`](deliverables/final-2.json), [`final-3.json`](deliverables/final-3.json) — Three unseen-date puzzles with embedded 3-persona plays (all `PASS` on `assignment/check_puzzle.py`).
- [`deliverables/improvement_log.md`](deliverables/improvement_log.md) — Code-generated per-round calibration, weight shifts, and ACE audit log.
- [`deliverables/ONE_PAGE.md`](deliverables/ONE_PAGE.md) — Concise engineering writeup covering choices, rejected alternatives, learned weights, eval results, and LLM-vs-human player differences.
- [`deliverables/play.html`](deliverables/play.html) — Self-contained offline **Crossword Observatory** UI (playable 9×9 crosswords, animated Persona Replay Theatre, interactive math/Newton/Monte Carlo lab, learning trajectories, and held-out CIs).
- [`docs/WALKTHROUGH_NOTES.md`](docs/WALKTHROUGH_NOTES.md) & [`DECISIONS.md`](DECISIONS.md) — Formula derivations, architectural trade-offs, and decision records.
