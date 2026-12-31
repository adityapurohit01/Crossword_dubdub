# Technical Walkthrough Cheat-Sheet (`docs/WALKTHROUGH_NOTES.md`)

Concise defense guide covering the Player harness, Bayesian surrogate, and two-stage vectorized optimizer from the committed codebase (`m6-freeze`, run `live-v1`).

---

## 1. Frozen Player Harness (`src/xword/player/`)
- **Isolation & Freeze**: AST test (`tests/test_leakage.py`) guarantees `src/xword/player/` imports nothing from `src/xword/creator/`. `compute_player_freeze_hash()` hashes all `player/*.py` files, `PLAYER_SYSTEM_PROMPT_TEMPLATE`, model ID, temperature (`0.0`), and `MISS_LIMITS` (`sports_fan=3`, `entertainment_fan=4`, `current_affairs_fan=6`), aborting if the hash drifts across rounds.
- **Zero-Leakage Interface**: `play_puzzle()` receives only `PublicPuzzle` (`puzzle_id`, `mask`, `entries` with `id/direction/row/col/length/clue`), `DayCorpus` (full bodies only for `persona.full_topics`, headlines only elsewhere), and an oracle predicate `check_guess(word_id, guess) -> bool`. On a correct guess, the harness writes `guess` onto its local `9x9` board.
- **Deterministic Turn Loop**:
  1. Auto-submit any unsolved word 100% revealed by crossing letters (checking `streak < limit` first).
  2. Query the Player LLM once for all eligible unsolved clues (never re-attempting a missed word unless a crossing letter altered its pattern).
  3. Filter candidates strictly in Python by exact length and crossing-letter regex (`matches_pattern`).
  4. Submit the highest-confidence valid candidate: hit resets `streak = 0` and updates the board; miss increments `streak += 1` and moves to the next candidate.
  5. When no valid candidates remain, pad never-attempted words in canonical ID order with `""`, **always checking `if streak >= limit: break` before appending** (`Rule #6/#7`).

---

## 2. Word-Level Bayesian Surrogate (`src/xword/creator/surrogate.py`)
- **Features** ($x \in \mathbb{R}^{10}$ per `(persona, word, revealed_fraction)`):
  `bias`, `own_topic`, `answer_in_reading_set`, `answer_in_any_headline`, `tier2`, `tier3`, `commonness` (`wordfreq.zipf_frequency / 8`), `length_scaled` (`(L - 6)/3`), `revealed_fraction`, `clue_headline_overlap` (Jaccard).
- **Model & Isotropic Prior**: Logistic likelihood $p_i = \sigma(x_i^T w)$ with neutral prior $w \sim \mathcal{N}(0, \sigma_0^2 I)$, $\sigma_0^2 = 2.0$ ($\tau = 1/\sigma_0^2 = 0.5$).
- **MAP via Damped Newton-Raphson (IRLS)**: Minimize negative log-posterior
  $$J(w) = -\sum_{i=1}^n \big[y_i \log p_i + (1 - y_i)\log(1 - p_i)\big] + \frac{\tau}{2}\|w\|_2^2$$
  using gradient $g = X^T(p - y) + \tau w$, Hessian $H = X^T \operatorname{diag}(p(1-p)) X + \tau I$, Newton step $\Delta w = -H^{-1} g$, and Armijo backtracking line search until $\|g\|_2 < 10^{-6}$.
- **Laplace Covariance & Thompson Sampling**: Posterior covariance $\Sigma = H(w_{\text{MAP}})^{-1}$. Training rounds sample $w \sim \mathcal{N}(w_{\text{MAP}}, \Sigma)$ via Cholesky for exploration; `eval`/`final` use deterministic $w_{\text{MAP}}$.
- **Censoring**: Only actually attempted words (including pre-stop `""` guesses) enter `(X, y)`. Unattempted words after `gave_up` are excluded so stopping rules do not bias difficulty estimates downward.
- **Observed `live-v1` Fit (`n=120`)**: Pre-play Brier fell from `0.2500` (Round 1) to `0.0764` (Round 5), recovering positive `answer_in_reading_set` (`+2.567`), `own_topic` (`+1.273`), `answer_in_any_headline` (`+1.241`), `commonness` (`+0.787`), `revealed_fraction` (`+0.288`) and negative `tier2` (`-0.424`), `tier3` (`-0.434`), `length_scaled` (`-0.282`).

---

## 3. Two-Stage Vectorized Selector (`src/xword/creator/optimize.py`)
- **Stage A (Analytical Screening)**: Evaluates up to `2,000` legal MRV/beam layouts under default mixed tiers via one vectorized tensor multiply $\sigma(X_{\text{layouts}} w)$, selecting the **top 50 diverse layouts** (enforcing $\ge 4$ symmetric word-set differences where available) closest to `5.5` expected solves per persona.
- **Stage B (Greedy Tier Ascent + Vectorized NumPy MC)**:
  - Because two perpendicular words never overlap, revealed letter counts per rollout update via a compact `(R*P, 8) @ (8, 8)` integer crossing-matrix dot product (`simulate_mc_vectorized`), verified 1-to-1 against `play_puzzle` in `tests/test_simulator_parity.py`.
  - For each of the 50 finalists, runs up to 2 passes of greedy coordinate ascent over the 8 words' tiers `{1, 2, 3}` using `R = 500` shared-CRN uniform draws `u[rollout, persona, word]` (keeping retries monotonic as crossings reveal letters):
    $$\max_{\text{layout, tiers}} \sum_{p=1}^3 \Big[ P(5 \le \text{solved}_p \le 6) - 0.2\,\mathbb{E}\big[\operatorname{dist}([5,6], \text{solved}_p)\big] \Big] + 0.1 \cdot \text{quality\_score}$$
