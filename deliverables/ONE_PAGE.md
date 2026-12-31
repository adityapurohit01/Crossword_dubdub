# Self-Improving News Crossword Engine — Technical Summary (`live-v1`)

## 1. Key Design Choices & Rejected Alternatives
- **Hybrid Bayesian Surrogate + ACE Playbook vs. Pure Prompt Reflection / DSPy / GEPA**: Five rounds generate only `120` correlated word-attempt outcomes. Full-prompt rewriting or generic prompt optimizers fit noise and oscillate. Separating statistical calibration (word-level Bayesian logistic regression, $\mathcal{N}(0, 2I)$ prior, Newton MAP + Laplace covariance, Thompson sampling, censored unattempted words) from linguistic guidance (ACE JSON-delta playbook) keeps updates stable and interpretable.
- **No Player-in-the-Loop & Deterministic Grids**: The Creator never queries the Player LLM while constructing puzzles; instead it uses a seeded MRV/beam `9x9` generator (`<=2,000` legal layouts) followed by Stage-A analytical filtering (top `50` diverse layouts) and Stage-B greedy tier search over `500` vectorized NumPy MC rollouts per persona. LLM-drawn grids were rejected due to frequent adjacency/numbering violations.
- **Lean Adapter & Compliant News Ingestion**: Replaced heavy frameworks (LangChain/CrewAI) with a thin `LLMClient` (`.cache/llm/` disk cache, spend ledger, `mock` mode). Replaced Guardian API (prohibited AI terms) and login-blocked NewsAPI.ai with `robots.txt`-compliant `IndianExpressArchiveSource` + `IndianRssSource` + `trafilatura` (with `NewsApiAiSource` and `GdeltSource` retained as pluggable backends).
- **Frozen Player & Model Choice**: `src/xword/player/` is AST-isolated from `creator/` and SHA-256 hash-locked (`63eecd28bffc9a08...`) across all 5 training rounds. Because `ANTHROPIC_API_KEY` was not configured and `gemini-3.8-flash` hit `503 UNAVAILABLE` spikes on Dec 31, both Creator (`temp=0.2`) and Player (`temp=0.0`) used `gemini-3.5-flash-lite` (`$2.57` total spend across 5-round training `$0.49`, 6-day 3-arm eval `$1.70`, and final puzzles `$0.38`).

## 2. What the Creator Learned (`runs/live-v1/`, `n=120` attempts)
- **Surrogate Weights (`w_map`)**: Starting from zero prior, the surrogate recovered domain-sensible difficulty predictors and cut pre-play Brier score from **`0.2500`** (Round 1) to **`0.0764`** (Round 5):
  - Positive (easier): `answer_in_reading_set` (`+2.567`), `own_topic` (`+1.273`), `answer_in_any_headline` (`+1.241`), `commonness` (`+0.787`), `clue_headline_overlap` (`+0.351`), `revealed_fraction` (`+0.288`).
  - Negative (harder): `tier3` (`-0.434`), `tier2` (`-0.424`), `length_scaled` (`-0.282`).
- **ACE Playbook Outcome**: Every proposed ACE op in `live-v1` was rejected by the strict deterministic validator (`rejected_invalid_evidence`) because the reflector cited answer strings (e.g., `"LANNING"`) instead of canonical grid IDs (`"1A"`). Honoring no-edit integrity, no prompt patches were injected mid-run; all held-out gains in `v5` came solely from the Bayesian surrogate and MC selector.

## 3. Held-Out Evaluation (`2026-12-13` .. `2026-12-18`, 6 Disjoint Days, 2,000 Bootstrap Resamples)

| Arm | `[5, 6]` In-Band Share (95% CI) | Mean Dist from `[5, 6]` | Pre-Play Brier |
| :--- | :---: | :---: | :---: |
| `v0` (uncalibrated) | `0.389` `[0.222, 0.556]` | `0.944` `[0.556, 1.444]` | `0.2500` |
| `static` (target-aware prompt) | `0.556` `[0.444, 0.667]` | `0.556` `[0.389, 0.778]` | `0.2500` |
| `v5` (learned surrogate) | `0.556` `[0.444, 0.667]` | `0.667` `[0.444, 0.889]` | `0.1490` `[0.117, 0.175]` |

- **`v5` vs. `v0`**: Improved `[5, 6]` hit rate by **`+16.7 pp`** (`[+0.000, +0.389]`), pulled per-persona mean solves from `[6.83, 6.50, 6.00]` down into `[5.00, 5.00, 5.00]`, reduced mean distance by `-0.278`, and improved Brier by **`-0.1010`** (`[-0.1331, -0.0746]`).
- **`v5` vs. `static`**: Tied on `[5, 6]` share (`0.000 [-0.222, +0.222]`) and trailed slightly on mean distance (`+0.111 [-0.333, +0.500]`) because `v5`'s ACE playbook stayed empty (`rejected_invalid_evidence`) and `n=120` correlated attempts leave posterior uncertainty (`diag(Sigma) ~ 0.33–1.21`), while `static` received explicit target-band guidance during clue drafting. Across the 3 unseen final puzzles (`final-1..3.json`, `2026-12-29..31`), `v5` landed `5/9` (`55.6%`) persona-plays in `[5, 6]` (`5/8/5`, `7/5/7`, `5/5/3`), consistent with held-out eval. Notice also our 10-feature list acts as an inductive prior.

## 4. Where the LLM Player Differs from a Real Human
1. **Verbatim article recall** within its prompt context vs. human gist memory.
2. **No genuine fan intuition** or lifelong cultural/sports trivia outside parametric weights.
3. **Simultaneous scoring** across all unsolved clues each turn rather than natural thematic hopping.
4. **Mechanical streak stops** (`3/4/6` misses, including empty-guess padding) vs. human perseverance or partial guessing.
5. **Per-word right/wrong check-button feedback** after each attempt (never seeing the answer key, but confirming hits immediately).
6. **Parametric pretraining leakage** beyond headlines and **subword tokenization** vs. exact character-pattern constraint intuition.
