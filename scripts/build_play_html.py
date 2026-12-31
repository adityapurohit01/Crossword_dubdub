"""Generate standalone zero-server deliverables/play.html from deliverables/final-*.json."""

from __future__ import annotations

import json
from pathlib import Path


def build_play_html(deliverables_dir: Path = Path("deliverables")) -> Path:
    """Embed final-1..3.json into a standalone offline interactive crossword HTML page."""
    puzzle_files = sorted(deliverables_dir.glob("final-*.json"))
    if not puzzle_files:
        raise FileNotFoundError(f"No final-*.json found in {deliverables_dir}")

    puzzles = [json.loads(p.read_text(encoding="utf-8")) for p in puzzle_files]
    embedded_json = json.dumps(puzzles).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>dubdub News Crosswords — Final Showcase</title>
  <style>
    :root {{
      --bg-light: #f7f7f5;
      --bg-dark: #121417;
      --card-light: #ffffff;
      --card-dark: #1b1f24;
      --text-light: #181a1f;
      --text-dark: #eef1f5;
      --muted-light: #5a6270;
      --muted-dark: #9aa4b2;
      --border-light: #d6dbe2;
      --border-dark: #2f3640;
      --accent-light: #1f5eff;
      --accent-dark: #6ba4ff;
      --active-cell-light: #dbe7ff;
      --active-cell-dark: #213757;
      --word-cell-light: #eff4ff;
      --word-cell-dark: #1a273c;
      --ok-light: #147d3f;
      --ok-dark: #4cd97b;
      --err-light: #c62828;
      --err-dark: #ff6b6b;

      --bg: var(--bg-light);
      --card: var(--card-light);
      --text: var(--text-light);
      --muted: var(--muted-light);
      --border: var(--border-light);
      --accent: var(--accent-light);
      --active-cell: var(--active-cell-light);
      --word-cell: var(--word-cell-light);
      --ok: var(--ok-light);
      --err: var(--err-light);
      color-scheme: light dark;
      accent-color: var(--accent);
    }}

    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: var(--bg-dark);
        --card: var(--card-dark);
        --text: var(--text-dark);
        --muted: var(--muted-dark);
        --border: var(--border-dark);
        --accent: var(--accent-dark);
        --active-cell: var(--active-cell-dark);
        --word-cell: var(--word-cell-dark);
        --ok: var(--ok-dark);
        --err: var(--err-dark);
      }}
    }}

    @supports (color: light-dark(white, black)) {{
      :root {{
        --bg: light-dark(var(--bg-light), var(--bg-dark));
        --card: light-dark(var(--card-light), var(--card-dark));
        --text: light-dark(var(--text-light), var(--text-dark));
        --muted: light-dark(var(--muted-light), var(--muted-dark));
        --border: light-dark(var(--border-light), var(--border-dark));
        --accent: light-dark(var(--accent-light), var(--accent-dark));
        --active-cell: light-dark(var(--active-cell-light), var(--active-cell-dark));
        --word-cell: light-dark(var(--word-cell-light), var(--word-cell-dark));
        --ok: light-dark(var(--ok-light), var(--ok-dark));
        --err: light-dark(var(--err-light), var(--err-dark));
      }}
    }}

    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
      padding: 1.25rem;
    }}
    .wrap {{ max-width: 1080px; margin: 0 auto; }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 0.75rem;
      margin-bottom: 1rem;
    }}
    h1 {{ font-size: 1.35rem; margin: 0; }}
    .tabs {{ display: flex; gap: 0.5rem; flex-wrap: wrap; }}
    button {{
      font: inherit;
      padding: 0.45rem 0.85rem;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--text);
      cursor: pointer;
    }}
    button.active, button.primary {{
      background: var(--accent);
      color: #ffffff;
      border-color: var(--accent);
    }}
    .main {{
      display: grid;
      grid-template-columns: auto 1fr;
      gap: 1.5rem;
      align-items: start;
    }}
    @media (max-width: 820px) {{
      .main {{ grid-template-columns: 1fr; }}
    }}
    .board-card, .clues-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(9, 40px);
      grid-template-rows: repeat(9, 40px);
      gap: 2px;
      background: var(--border);
      border: 2px solid var(--border);
      width: fit-content;
    }}
    .cell {{
      position: relative;
      width: 40px;
      height: 40px;
      background: var(--card);
      display: flex;
      align-items: center;
      justify-content: center;
    }}
    .cell.black {{ background: #1c1e22; }}
    .cell.in-word {{ background: var(--word-cell); }}
    .cell.focused {{ background: var(--active-cell); outline: 2px solid var(--accent); z-index: 1; }}
    .cell .num {{
      position: absolute;
      top: 2px;
      left: 3px;
      font-size: 0.62rem;
      color: var(--muted);
      pointer-events: none;
    }}
    .cell input {{
      width: 100%;
      height: 100%;
      border: 0;
      background: transparent;
      text-align: center;
      font-size: 1.1rem;
      font-weight: 700;
      text-transform: uppercase;
      color: inherit;
      caret-color: transparent;
      outline: none;
      cursor: pointer;
    }}
    .cell input.ok {{ color: var(--ok); }}
    .cell input.bad {{ color: var(--err); }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      margin-top: 0.85rem;
    }}
    .status {{
      margin-top: 0.6rem;
      font-size: 0.9rem;
      color: var(--muted);
      min-height: 1.4em;
    }}
    .clue-cols {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 1rem;
    }}
    @media (max-width: 600px) {{
      .clue-cols {{ grid-template-columns: 1fr; }}
    }}
    .clue-list {{ list-style: none; padding: 0; margin: 0.4rem 0 0; }}
    .clue-item {{
      padding: 0.4rem 0.5rem;
      border-radius: 6px;
      cursor: pointer;
      font-size: 0.9rem;
      border: 1px solid transparent;
    }}
    .clue-item.active {{
      background: var(--word-cell);
      border-color: var(--accent);
    }}
    .clue-src {{
      display: block;
      font-size: 0.75rem;
      color: var(--muted);
      margin-top: 0.15rem;
    }}
    .plays {{
      margin-top: 1rem;
      padding-top: 0.85rem;
      border-top: 1px solid var(--border);
      font-size: 0.88rem;
    }}
    .play-pill {{
      display: inline-block;
      padding: 0.25rem 0.55rem;
      margin: 0.2rem 0.35rem 0.2rem 0;
      border-radius: 999px;
      border: 1px solid var(--border);
    }}
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>dubdub Self-Improving News Crosswords</h1>
    <div class="tabs" role="tablist" id="puzzle-tabs"></div>
  </header>

  <div class="main">
    <section class="board-card">
      <div id="grid" class="grid" role="grid" aria-label="9 by 9 crossword grid"></div>
      <div class="controls">
        <button id="toggle-dir" type="button">Direction: Across</button>
        <button id="check-word" class="primary" type="button">Check Word</button>
        <button id="reveal-letter" type="button">Reveal Letter</button>
        <button id="reveal-all" type="button">Reveal Puzzle</button>
        <button id="clear-all" type="button">Clear</button>
      </div>
      <div id="status" class="status" aria-live="polite"></div>
      <div id="plays" class="plays"></div>
    </section>

    <section class="clues-card">
      <div class="clue-cols">
        <div>
          <strong>Across</strong>
          <ul id="across-clues" class="clue-list"></ul>
        </div>
        <div>
          <strong>Down</strong>
          <ul id="down-clues" class="clue-list"></ul>
        </div>
      </div>
    </section>
  </div>
</div>

<script id="puzzle-data" type="application/json">{embedded_json}</script>
<script>
const PUZZLES = JSON.parse(document.getElementById("puzzle-data").textContent);
let currentIdx = 0;
let activeDir = "across";
let activeWordId = null;
let focusedRC = null;
let cellInputs = [];

function getPuzzle() {{ return PUZZLES[currentIdx]; }}

function wordCells(w) {{
  const out = [];
  const dr = w.direction === "down" ? 1 : 0;
  const dc = w.direction === "across" ? 1 : 0;
  for (let i = 0; i < w.answer.length; i++) {{
    out.push([w.row - 1 + dr * i, w.col - 1 + dc * i]);
  }}
  return out;
}}

function wordsAtCell(p, r, c) {{
  return p.words.filter(w => wordCells(w).some(([wr, wc]) => wr === r && wc === c));
}}

function selectCell(r, c, preferDir = null) {{
  const p = getPuzzle();
  const matches = wordsAtCell(p, r, c);
  if (!matches.length) return;
  if (preferDir) {{
    const m = matches.find(w => w.direction === preferDir);
    if (m) {{ activeDir = m.direction; activeWordId = m.id; }}
  }} else if (!matches.some(w => w.id === activeWordId)) {{
    const m = matches.find(w => w.direction === activeDir) || matches[0];
    activeDir = m.direction;
    activeWordId = m.id;
  }}
  focusedRC = [r, c];
  const inp = cellInputs[r][c];
  if (inp) {{
    updateRovingTabindex(inp);
    inp.focus();
    inp.scrollIntoView({{ block: "nearest", inline: "nearest" }});
  }}
  renderHighlights();
}}

function updateRovingTabindex(targetInput) {{
  for (let r = 0; r < 9; r++) {{
    for (let c = 0; c < 9; c++) {{
      const inp = cellInputs[r][c];
      if (inp) inp.tabIndex = inp === targetInput ? 0 : -1;
    }}
  }}
}}

function spatialStep(currentInput, dir) {{
  const candidates = [];
  for (let r = 0; r < 9; r++) {{
    for (let c = 0; c < 9; c++) {{
      const el = cellInputs[r][c];
      if (el && el.checkVisibility()) candidates.push({{ el, r, c, rect: el.getBoundingClientRect() }});
    }}
  }}
  const cur = currentInput.getBoundingClientRect();
  const curCx = (cur.left + cur.right) / 2;
  const curCy = (cur.top + cur.bottom) / 2;
  const tol = 2;

  const filtered = candidates.filter(cand => {{
    if (cand.el === currentInput) return false;
    if (dir === "ArrowRight") return cand.rect.left >= cur.right - tol;
    if (dir === "ArrowLeft") return cand.rect.right <= cur.left + tol;
    if (dir === "ArrowDown") return cand.rect.top >= cur.bottom - tol;
    if (dir === "ArrowUp") return cand.rect.bottom <= cur.top + tol;
    return false;
  }});
  if (!filtered.length) return false;

  const horizontal = dir === "ArrowLeft" || dir === "ArrowRight";
  const aligned = filtered.filter(cand => {{
    if (horizontal) return cand.rect.bottom > cur.top && cand.rect.top < cur.bottom;
    return cand.rect.right > cur.left && cand.rect.left < cur.right;
  }});
  const pool = aligned.length ? aligned : filtered;
  pool.sort((a, b) => {{
    const gapA = dir === "ArrowRight" ? a.rect.left - cur.right
      : dir === "ArrowLeft" ? cur.left - a.rect.right
      : dir === "ArrowDown" ? a.rect.top - cur.bottom
      : cur.top - a.rect.bottom;
    const gapB = dir === "ArrowRight" ? b.rect.left - cur.right
      : dir === "ArrowLeft" ? cur.left - b.rect.right
      : dir === "ArrowDown" ? b.rect.top - cur.bottom
      : cur.top - b.rect.bottom;
    const perpA = horizontal ? Math.abs((a.rect.top + a.rect.bottom) / 2 - curCy) : Math.abs((a.rect.left + a.rect.right) / 2 - curCx);
    const perpB = horizontal ? Math.abs((b.rect.top + b.rect.bottom) / 2 - curCy) : Math.abs((b.rect.left + b.rect.right) / 2 - curCx);
    const scoreA = aligned.length ? gapA + perpA * 0.01 : gapA + 2 * perpA;
    const scoreB = aligned.length ? gapB + perpB * 0.01 : gapB + 2 * perpB;
    return scoreA - scoreB;
  }});
  const winner = pool[0];
  selectCell(winner.r, winner.c);
  return true;
}}

function renderHighlights() {{
  const p = getPuzzle();
  const activeWord = p.words.find(w => w.id === activeWordId);
  const wCells = new Set(activeWord ? wordCells(activeWord).map(([r, c]) => `${{r}},${{c}}`) : []);
  document.querySelectorAll(".cell").forEach(el => {{
    el.classList.remove("in-word", "focused");
  }});
  for (let r = 0; r < 9; r++) {{
    for (let c = 0; c < 9; c++) {{
      const inp = cellInputs[r][c];
      if (!inp) continue;
      const cell = inp.parentElement;
      if (wCells.has(`${{r}},${{c}}`)) cell.classList.add("in-word");
      if (focusedRC && focusedRC[0] === r && focusedRC[1] === c) cell.classList.add("focused");
    }}
  }}
  document.querySelectorAll(".clue-item").forEach(el => {{
    el.classList.toggle("active", el.dataset.wid === activeWordId);
  }});
  document.getElementById("toggle-dir").textContent = `Direction: ${{activeDir === "across" ? "Across" : "Down"}}`;
}}

function renderPuzzle() {{
  const p = getPuzzle();
  document.querySelectorAll("#puzzle-tabs button").forEach((b, i) => b.classList.toggle("active", i === currentIdx));

  const gridEl = document.getElementById("grid");
  gridEl.innerHTML = "";
  cellInputs = Array.from({{ length: 9 }}, () => Array(9).fill(null));
  const numMap = {{}};
  p.words.forEach(w => {{
    const key = `${{w.row - 1}},${{w.col - 1}}`;
    numMap[key] = parseInt(w.id, 10);
  }});

  let firstWhite = null;
  for (let r = 0; r < 9; r++) {{
    for (let c = 0; c < 9; c++) {{
      const cell = document.createElement("div");
      const ch = p.grid[r][c];
      if (ch === "#") {{
        cell.className = "cell black";
        cell.setAttribute("role", "gridcell");
        cell.setAttribute("aria-disabled", "true");
        gridEl.appendChild(cell);
        continue;
      }}
      cell.className = "cell";
      cell.setAttribute("role", "gridcell");
      if (numMap[`${{r}},${{c}}`]) {{
        const span = document.createElement("span");
        span.className = "num";
        span.textContent = numMap[`${{r}},${{c}}`];
        cell.appendChild(span);
      }}
      const inp = document.createElement("input");
      inp.maxLength = 1;
      inp.setAttribute("aria-label", `Row ${{r + 1}} Column ${{c + 1}}`);
      inp.tabIndex = firstWhite ? -1 : 0;
      if (!firstWhite) firstWhite = [r, c];

      inp.addEventListener("click", () => {{
        if (focusedRC && focusedRC[0] === r && focusedRC[1] === c) {{
          const matches = wordsAtCell(p, r, c);
          if (matches.length > 1) {{
            const alt = matches.find(w => w.direction !== activeDir);
            if (alt) selectCell(r, c, alt.direction);
          }}
        }} else {{
          selectCell(r, c);
        }}
      }});

      inp.addEventListener("keydown", (e) => {{
        if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(e.key)) {{
          if (e.ctrlKey || e.metaKey || e.altKey) return;
          if (spatialStep(inp, e.key)) e.preventDefault();
          return;
        }}
        if (e.key === "Backspace") {{
          e.preventDefault();
          inp.classList.remove("ok", "bad");
          if (inp.value) {{
            inp.value = "";
          }} else {{
            const w = p.words.find(x => x.id === activeWordId);
            if (w) {{
              const cells = wordCells(w);
              const idx = cells.findIndex(([wr, wc]) => wr === r && wc === c);
              if (idx > 0) {{
                const [pr, pc] = cells[idx - 1];
                selectCell(pr, pc, activeDir);
              }}
            }}
          }}
          return;
        }}
        if (/^[a-zA-Z]$/.test(e.key)) {{
          e.preventDefault();
          inp.value = e.key.toUpperCase();
          inp.classList.remove("ok", "bad");
          const w = p.words.find(x => x.id === activeWordId);
          if (w) {{
            const cells = wordCells(w);
            const idx = cells.findIndex(([wr, wc]) => wr === r && wc === c);
            if (idx >= 0 && idx + 1 < cells.length) {{
              const [nr, nc] = cells[idx + 1];
              selectCell(nr, nc, activeDir);
            }}
          }}
        }}
      }});

      cell.appendChild(inp);
      gridEl.appendChild(cell);
      cellInputs[r][c] = inp;
    }}
  }}

  const acrossUl = document.getElementById("across-clues");
  const downUl = document.getElementById("down-clues");
  acrossUl.innerHTML = "";
  downUl.innerHTML = "";
  p.words.forEach(w => {{
    const li = document.createElement("li");
    li.className = "clue-item";
    li.dataset.wid = w.id;
    li.innerHTML = `<strong>${{w.id}}</strong> (${{w.answer.length}}) ${{w.clue}}`
      + `<span class="clue-src">${{w.topic}} · ${{w.source.published_date}}</span>`;
    li.addEventListener("click", () => selectCell(w.row - 1, w.col - 1, w.direction));
    (w.direction === "across" ? acrossUl : downUl).appendChild(li);
  }});

  const playsEl = document.getElementById("plays");
  playsEl.innerHTML = "<strong>Frozen Player Benchmarks:</strong><br>" + p.plays.map(pl =>
    `<span class="play-pill">${{pl.persona}}: <strong>${{pl.words_solved}}/8</strong>${{pl.gave_up ? " (gave up)" : ""}}</span>`
  ).join("");

  document.getElementById("status").textContent = `${{p.puzzle_id}} (${{p.news_date}}) loaded. Click any cell or clue to play.`;
  if (p.words.length) selectCell(p.words[0].row - 1, p.words[0].col - 1, p.words[0].direction);
}}

document.getElementById("toggle-dir").addEventListener("click", () => {{
  const p = getPuzzle();
  if (!focusedRC) return;
  const matches = wordsAtCell(p, focusedRC[0], focusedRC[1]);
  const alt = matches.find(w => w.direction !== activeDir);
  if (alt) selectCell(focusedRC[0], focusedRC[1], alt.direction);
  else {{ activeDir = activeDir === "across" ? "down" : "across"; renderHighlights(); }}
}});

document.getElementById("check-word").addEventListener("click", () => {{
  const p = getPuzzle();
  const w = p.words.find(x => x.id === activeWordId);
  if (!w) return;
  const cells = wordCells(w);
  let allOk = true;
  cells.forEach(([r, c], i) => {{
    const inp = cellInputs[r][c];
    const ok = inp.value.toUpperCase() === w.answer[i];
    inp.classList.toggle("ok", ok);
    inp.classList.toggle("bad", !ok && inp.value !== "");
    if (!ok) allOk = false;
  }});
  document.getElementById("status").textContent = allOk ? `${{w.id}} is correct!` : `${{w.id}} has missing or incorrect letters.`;
}});

document.getElementById("reveal-letter").addEventListener("click", () => {{
  const p = getPuzzle();
  if (!focusedRC) return;
  const [r, c] = focusedRC;
  const inp = cellInputs[r][c];
  if (inp) {{
    inp.value = p.grid[r][c];
    inp.classList.remove("bad");
    inp.classList.add("ok");
  }}
}});

document.getElementById("reveal-all").addEventListener("click", () => {{
  const p = getPuzzle();
  for (let r = 0; r < 9; r++) {{
    for (let c = 0; c < 9; c++) {{
      if (cellInputs[r][c]) {{
        cellInputs[r][c].value = p.grid[r][c];
        cellInputs[r][c].classList.remove("bad");
        cellInputs[r][c].classList.add("ok");
      }}
    }}
  }}
  document.getElementById("status").textContent = "All answers revealed.";
}});

document.getElementById("clear-all").addEventListener("click", () => {{
  for (let r = 0; r < 9; r++) {{
    for (let c = 0; c < 9; c++) {{
      if (cellInputs[r][c]) {{
        cellInputs[r][c].value = "";
        cellInputs[r][c].classList.remove("ok", "bad");
      }}
    }}
  }}
  document.getElementById("status").textContent = "Grid cleared.";
}});

const tabsEl = document.getElementById("puzzle-tabs");
PUZZLES.forEach((p, idx) => {{
  const btn = document.createElement("button");
  btn.type = "button";
  btn.textContent = `${{p.puzzle_id}} (${{p.news_date}})`;
  btn.addEventListener("click", () => {{ currentIdx = idx; renderPuzzle(); }});
  tabsEl.appendChild(btn);
}});

renderPuzzle();
</script>
</body>
</html>
"""
    out_path = deliverables_dir / "play.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    path = build_play_html()
    print(f"Generated {path}")
