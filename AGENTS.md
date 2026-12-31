
# dubdub Self-Improving News Crossword Engine — Hard Invariants

1. **Brief Wins**: Read `assignment/brief.pdf`, `assignment/check_puzzle.py`, and `assignment/sample_puzzle.json` first. Never modify `assignment/check_puzzle.py`. Import its `check()` as the final gate on every exported puzzle.
2. **Zero Leakage Firewall**: `src/xword/player/` MUST NEVER import anything from `src/xword/creator/`. The Player receives only `PublicPuzzle` (grid mask, numbering, lengths, clue text) and `DayCorpus`—never answers, topics, or source URLs.
3. **No Player-in-the-Loop**: The Creator never calls the Player or any simulated-player LLM while building a puzzle. It learns strictly from completed rounds.
4. **Frozen Player & Clean Git**: Hash the Player's source files, prompt, model ID, and parameters every round; abort if the hash changes. Require a clean git tree at the start of official `xword run` and log the commit SHA.
5. **Deterministic Game Mechanics**: Grid placement, canonical numbering, clue-answer substring stripping (`re.sub(r"[^a-z]", "", clue.lower())`), length/pattern candidate filtering, miss streaks (3/4/6), `gave_up`, and `words_solved` are enforced strictly in Python code.
6. **Check-Before-Append**: In the Player harness, check `if streak >= LIMIT[persona]: break` BEFORE every attempt—including empty-guess padding—so `check_puzzle.py` never fails with "kept playing after giving up".
7. **Honest Reporting**: Never cherry-pick runs, fabricate metrics, or edit prompts/code/weights between rounds.
