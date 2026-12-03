// Nonogram solver for make.fun nonogram-solver-01.
//
// Method: exact per-line solving by forward/backward dynamic programming over
// the block-placement automaton, queue-driven propagation to a fixed point,
// then two complementary searches under one deterministic work budget:
//   - min-conflicts local search over the cells propagation left free, with
//     per-line minimum-flip costs from a cost DP, deterministic noise and
//     restarts — its best grid becomes the hint that guides exact search;
//   - exact CDCL-style search: trail-based decisions with the same line DP
//     as propagation, contradiction probing, whole-line branching guided by
//     the hint, and nogood learning — every contradiction is analyzed into
//     a set of decision literals that cannot hold together, so failed
//     combinations are never repeated. Luby restarts keep one bad dive from
//     spending the whole budget.
// The budget counts DP work, never the clock, and every tie-break is fixed
// or driven by a PRNG seeded from the puzzle itself, so two runs write the
// same bytes. Every instance always gets a well-formed answer file: a
// placeholder grid is written first and overwritten once solved; a puzzle
// that exhausts its budget keeps its most-determined partial grid.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget in DP state-visits, calibrated so the whole set stays well
// under the 60 s wall even if every puzzle burns its full cap on a slower
// grader. Pass 1 gives each puzzle an area-scaled cap; pass 2 shares what
// the solved puzzles left behind among the unsolved ones.
// Passes 1-7 share PHASE1_CAP exactly as the round-3 candidate did;
// pass 8 (below) may spend the extra GLOBAL_WORK_CAP - PHASE1_CAP on
// large puzzles still unsolved after pass 7, with a v2-style recipe
// for trajectory diversity. Because passes 1-7 see identical caps,
// every solve they already produce is preserved byte for byte.
const PHASE1_CAP = 1950000000;
const GLOBAL_WORK_CAP = 2300000000;
// Pass 9 (round 4): a purely additive endgame pass. Passes 1-8 keep
// their exact budgets and trajectories; pass 9 only spends on
// puzzles still unsolved after pass 8 and its replay, so no
// puzzle solved earlier can be lost.
const PASS9_CAP = GLOBAL_WORK_CAP + 160000000;
let LINE_CACHE_CAP = 64;
let ENDGAME_DEEP = false;
const PASS1_PER_AREA = 70000;
const PASS1_MAX = 170000000;
// Cumulative local-search cap per puzzle: past this, extra flips barely
// improve the hint grid, so the budget belongs to exact search.
const MC_WORK_CAP = 30000000;
// The Luby sequence (1, 1, 2, 1, 1, 2, 4, ...) scales restart allowances
// in exact search, mixing short and long restarts.
function luby(i) {
  let k = 1;
  while ((1 << k) - 1 < i) k++;
  if (i === (1 << k) - 1) return 1 << (k - 1);
  return luby(i - (1 << (k - 1)) + 1);
}

const BUDGET = { budgetExhausted: true };
const INF = 1000000000;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const head = lines[0].trim().split(/\s+/).map(Number);
  const width = head[0];
  const height = head[1];
  const clue = (l) => {
    const t = (l ?? '0').trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number).filter((v) => v > 0);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols, lines: null };
}

// Deterministic PRNG (mulberry32), seeded from the puzzle's own clues.
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function puzzleSeed(puz) {
  let h = 0x811c9dc5;
  const mix = (v) => { h = Math.imul(h ^ (v & 0xff), 0x01000193); h = Math.imul(h ^ ((v >> 8) & 0xff), 0x01000193); };
  mix(puz.width);
  mix(puz.height);
  for (const clue of puz.rows) { mix(clue.length); for (const b of clue) mix(b); }
  for (const clue of puz.cols) { mix(clue.length); for (const b of clue) mix(b); }
  return h >>> 0;
}

// One line's block-placement automaton. State (j, r): j blocks closed, r
// cells of block j placed so far (r == clue[j] means the block just ended).
function buildLine(cells, clue) {
  const k = clue.length;
  const offset = [];
  let total = 0;
  for (let j = 0; j < k; j++) {
    offset.push(total);
    total += clue[j] + 1;
  }
  offset.push(total);
  total += 1;
  const onF = new Int32Array(total).fill(-1);
  const onE = new Int32Array(total).fill(-1);
  const accept = new Uint8Array(total);
  for (let j = 0; j < k; j++) {
    for (let r = 0; r <= clue[j]; r++) {
      const s = offset[j] + r;
      if (r < clue[j]) onF[s] = offset[j] + r + 1;
      if (r === 0) onE[s] = s;
      else if (r === clue[j]) onE[s] = offset[j + 1];
    }
  }
  onE[offset[k]] = offset[k];
  accept[offset[k]] = 1;
  if (k > 0) accept[offset[k - 1] + clue[k - 1]] = 1;
  const n = cells.length;
  return {
    cells,
    clue,
    onF,
    onE,
    accept,
    nStates: total,
    F: new Uint8Array((n + 1) * total),
    B: new Uint8Array((n + 1) * total),
    active: new Int32Array((n + 1) * total),
    activeLen: new Int32Array(n + 1),
    fbActive: new Int32Array((n + 1) * total),
    fbActiveLen: new Int32Array(n + 1),
    costF: new Int32Array((n + 1) * total).fill(INF),
    costB: new Int32Array((n + 1) * total).fill(INF),
    mcBuf: new Int32Array((n + 1) * total),
    repBuf: new Int32Array((n + 1) * total),
    Fcost: new Int32Array(n),
    Ecost: new Int32Array(n),
    cntA: new Float64Array(total),
    cntB: new Float64Array(total),
    cntActA: new Int32Array(total),
    cntActB: new Int32Array(total),
    cntStamp: new Int32Array(total),
    cntGen: 0,
    cost: 0,
    id: 0,
    isRow: true,
    fbState: new Int8Array(n),
    rowCanF: new Uint8Array(n),
    rowCanE: new Uint8Array(n),
    cb: new Uint8Array(total),
    lcState: new Int8Array(n),
    lcFixed: new Uint8Array(n),
    lcValid: false,
    lcCharge: 0,
    fbValid: false,
    fbOk: false,
  };
}

function buildLines(puz) {
  const { width, height, rows, cols } = puz;
  const lines = [];
  for (let y = 0; y < height; y++) {
    const cells = new Int32Array(width);
    for (let x = 0; x < width; x++) cells[x] = y * width + x;
    const line = buildLine(cells, rows[y]);
    line.id = y;
    line.isRow = true;
    lines.push(line);
  }
  for (let x = 0; x < width; x++) {
    const cells = new Int32Array(height);
    for (let y = 0; y < height; y++) cells[y] = y * width + x;
    const line = buildLine(cells, cols[x]);
    line.id = height + x;
    line.isRow = false;
    lines.push(line);
  }
  puz.lines = lines;
}

// Forward/backward feasibility tables for one line under the current grid:
// F[i] holds the automaton states reachable after i cells, B[i] those that
// can still reach an accepting state. Returns false on contradiction.
function computeFB(line, grid, work) {
  const { cells, onF, onE, accept, nStates, F, B, fbActive, fbActiveLen } = line;
  const n = cells.length;
  // Incremental recompute: lines are usually re-solved after a single
  // crossing assignment, so the forward table before the first changed
  // cell and the backward rows after they stabilize are still valid.
  // fbState snapshots the grid at the last successful call.
  let fd = 0;
  if (line.fbValid) {
    fd = n;
    for (let i = 0; i < n; i++) {
      if (grid[cells[i]] !== line.fbState[i]) { fd = i; break; }
    }
    if (fd === n) { work.used += n; return line.fbOk; }
  }
  let visits = 0;
  if (fd === 0) {
    // Clear only the entries the previous call set (the active lists track
    // them exactly); filling both tables would cost more than the DP itself.
    for (let i = 0; i <= n; i++) {
      const base = i * nStates;
      for (let a = 0; a < fbActiveLen[i]; a++) {
        const s = fbActive[base + a];
        F[base + s] = 0;
        B[base + s] = 0;
      }
    }
    fbActiveLen.fill(0);
    F[0] = 1;
    fbActive[0] = 0;
    fbActiveLen[0] = 1;
  } else {
    // Clear forward entries past the first change; backward entries are
    // overwritten below for every state that stays reachable.
    for (let i = fd + 1; i <= n; i++) {
      const base = i * nStates;
      for (let a = 0; a < fbActiveLen[i]; a++) F[base + fbActive[base + a]] = 0;
      fbActiveLen[i] = 0;
    }
  }
  for (let i = fd; i < n; i++) {
    const c = grid[cells[i]];
    const fj = (i + 1) * nStates;
    const ai = i * nStates;
    const aj = (i + 1) * nStates;
    let nextLen = 0;
    visits += fbActiveLen[i];
    if (c === UNKNOWN) {
      for (let a = 0; a < fbActiveLen[i]; a++) {
        const s = fbActive[ai + a];
        const tf = onF[s];
        if (tf >= 0 && !F[fj + tf]) { F[fj + tf] = 1; fbActive[aj + nextLen++] = tf; }
        const te = onE[s];
        if (te >= 0 && !F[fj + te]) { F[fj + te] = 1; fbActive[aj + nextLen++] = te; }
      }
    } else if (c === FILLED) {
      for (let a = 0; a < fbActiveLen[i]; a++) {
        const s = fbActive[ai + a];
        const tf = onF[s];
        if (tf >= 0 && !F[fj + tf]) { F[fj + tf] = 1; fbActive[aj + nextLen++] = tf; }
      }
    } else {
      for (let a = 0; a < fbActiveLen[i]; a++) {
        const s = fbActive[ai + a];
        const te = onE[s];
        if (te >= 0 && !F[fj + te]) { F[fj + te] = 1; fbActive[aj + nextLen++] = te; }
      }
    }
    fbActiveLen[i + 1] = nextLen;
    if (nextLen === 0) { line.fbValid = false; work.used += visits + n; return false; }
  }
  const bn = n * nStates;
  let ok = false;
  for (let a = 0; a < fbActiveLen[n]; a++) {
    const s = fbActive[bn + a];
    B[bn + s] = accept[s] ? 1 : 0;
    if (accept[s]) ok = true;
  }
  if (!ok) { line.fbValid = false; work.used += visits + n; return false; }
  for (let i = n - 1; i >= 0; i--) {
    const c = grid[cells[i]];
    const bi = i * nStates;
    const bj = (i + 1) * nStates;
    const ai = i * nStates;
    let rowChanged = i >= fd;
    let canF = 0;
    let canE = 0;
    visits += fbActiveLen[i];
    if (c === UNKNOWN) {
      for (let a = 0; a < fbActiveLen[i]; a++) {
        const s = fbActive[ai + a];
        let v = 0;
        const tf = onF[s];
        if (tf >= 0 && F[bj + tf] && B[bj + tf]) { v = 1; canF = 1; }
        const te = onE[s];
        if (te >= 0 && F[bj + te] && B[bj + te]) { v = 1; canE = 1; }
        if (B[bi + s] !== v) { B[bi + s] = v; rowChanged = true; }
      }
    } else if (c === FILLED) {
      for (let a = 0; a < fbActiveLen[i]; a++) {
        const s = fbActive[ai + a];
        let v = 0;
        const tf = onF[s];
        if (tf >= 0 && F[bj + tf] && B[bj + tf]) { v = 1; canF = 1; }
        if (B[bi + s] !== v) { B[bi + s] = v; rowChanged = true; }
      }
    } else {
      for (let a = 0; a < fbActiveLen[i]; a++) {
        const s = fbActive[ai + a];
        let v = 0;
        const te = onE[s];
        if (te >= 0 && F[bj + te] && B[bj + te]) { v = 1; canE = 1; }
        if (B[bi + s] !== v) { B[bi + s] = v; rowChanged = true; }
      }
    }
    line.rowCanF[i] = canF;
    line.rowCanE[i] = canE;
    // Rows before the first change whose values stabilized cannot affect
    // earlier rows (they read only this row's values).
    if (!rowChanged) break;
  }
  for (let i = fd; i < n; i++) line.fbState[i] = grid[cells[i]];
  line.fbValid = true;
  line.fbOk = true;
  work.used += visits + n;
  return true;
}

// Exact line solve: assigns every cell that has the same value in all valid
// completions of the line. Returns the number of newly assigned cells (their
// grid indices are pushed onto `changed`), or -1 on contradiction.
function solveLine(line, grid, changed, work) {
  if (!computeFB(line, grid, work)) return -1;
  const { cells, rowCanF, rowCanE } = line;
  const n = cells.length;
  let assigned = 0;
  for (let i = 0; i < n; i++) {
    const idx = cells[i];
    if (grid[idx] !== UNKNOWN) continue;
    const canF = rowCanF[i] === 1;
    const canE = rowCanE[i] === 1;
    if (canF && !canE) { grid[idx] = FILLED; changed.push(idx); assigned++; }
    else if (canE && !canF) { grid[idx] = EMPTY; changed.push(idx); assigned++; }
    else if (!canF && !canE) return -1;
  }
  return assigned;
}

// Number of completions of a line consistent with the grid, capped at
// cap + 1 (enough to decide whether enumerating them is worthwhile).
function countCompletions(line, grid, cap, work) {
  const { cells, onF, onE, accept, nStates, cntA, cntB, cntActA, cntActB, cntStamp } = line;
  const n = cells.length;
  const cap1 = cap + 1;
  let cur = cntA;
  let nxt = cntB;
  let actCur = cntActA;
  let actNxt = cntActB;
  cur.fill(0);
  cur[0] = 1;
  actCur[0] = 0;
  let actLen = 1;
  for (let i = 0; i < n; i++) {
    const c = grid[cells[i]];
    const gen = ++line.cntGen;
    let nextLen = 0;
    for (let q = 0; q < actLen; q++) {
      const s = actCur[q];
      const ways = cur[s];
      if (c !== EMPTY) { const t = onF[s]; if (t >= 0) { if (cntStamp[t] !== gen) { cntStamp[t] = gen; nxt[t] = 0; actNxt[nextLen++] = t; } nxt[t] = Math.min(cap1, nxt[t] + ways); } }
      if (c !== FILLED) { const t = onE[s]; if (t >= 0) { if (cntStamp[t] !== gen) { cntStamp[t] = gen; nxt[t] = 0; actNxt[nextLen++] = t; } nxt[t] = Math.min(cap1, nxt[t] + ways); } }
    }
    const tmp = cur; cur = nxt; nxt = tmp;
    const ta = actCur; actCur = actNxt; actNxt = ta;
    actLen = nextLen;
    if (actLen === 0) break;
  }
  let total = 0;
  for (let q = 0; q < actLen; q++) { const s = actCur[q]; if (accept[s]) total = Math.min(cap1, total + cur[s]); }
  work.used += n * nStates;
  return total;
}

// Count completions of a line under a local value array (indexed by
// position in the line, not by cell). Used for minimal-reason tests,
// where the constraint set is a small subset of the line's cells.
function countLocal(line, vals, cap, work) {
  const { onF, onE, accept, nStates, cntA, cntB, cntActA, cntActB, cntStamp } = line;
  const n = vals.length;
  const cap1 = cap + 1;
  let cur = cntA;
  let nxt = cntB;
  let actCur = cntActA;
  let actNxt = cntActB;
  cur.fill(0);
  cur[0] = 1;
  actCur[0] = 0;
  let actLen = 1;
  for (let i = 0; i < n; i++) {
    const c = vals[i];
    const gen = ++line.cntGen;
    let nextLen = 0;
    for (let q = 0; q < actLen; q++) {
      const s = actCur[q];
      const ways = cur[s];
      if (c !== EMPTY) { const t = onF[s]; if (t >= 0) { if (cntStamp[t] !== gen) { cntStamp[t] = gen; nxt[t] = 0; actNxt[nextLen++] = t; } nxt[t] = Math.min(cap1, nxt[t] + ways); } }
      if (c !== FILLED) { const t = onE[s]; if (t >= 0) { if (cntStamp[t] !== gen) { cntStamp[t] = gen; nxt[t] = 0; actNxt[nextLen++] = t; } nxt[t] = Math.min(cap1, nxt[t] + ways); } }
    }
    const tmp = cur; cur = nxt; nxt = tmp;
    const ta = actCur; actCur = actNxt; actNxt = ta;
    actLen = nextLen;
    if (actLen === 0) break;
  }
  let total = 0;
  for (let q = 0; q < actLen; q++) { const s = actCur[q]; if (accept[s]) total = Math.min(cap1, total + cur[s]); }
  work.used += n * nStates;
  return total;
}

// Enumerate completions of a line (values for its unknown cells only), at
// most `cap` of them. Caller checks countCompletions first.
function enumerateCompletions(line, grid, cap, work) {
  if (!computeFB(line, grid, work)) return [];
  const { cells, onF, onE, nStates, F, B } = line;
  const n = cells.length;
  const out = [];
  const chosen = new Int8Array(n);
  const walk = (i, states) => {
    if (out.length >= cap) return;
    if (i === n) {
      const vals = [];
      for (let j = 0; j < n; j++) if (grid[cells[j]] === UNKNOWN) vals.push(chosen[j]);
      out.push(vals);
      return;
    }
    const idx = cells[i];
    const bj = (i + 1) * nStates;
    const tryVal = (v) => {
      const next = [];
      for (const s of states) {
        const t = v === FILLED ? onF[s] : onE[s];
        if (t >= 0 && F[bj + t] && B[bj + t] && !next.includes(t)) next.push(t);
      }
      if (next.length === 0) return;
      chosen[i] = v;
      walk(i + 1, next);
    };
    if (grid[idx] === FILLED) tryVal(FILLED);
    else if (grid[idx] === EMPTY) tryVal(EMPTY);
    else { tryVal(FILLED); tryVal(EMPTY); }
  };
  walk(0, [0]);
  return out;
}

// Minimum hint-disagreements from each (position, state) to an accepting
// state, respecting the grid's fixed cells. Cost counts unknown cells whose
// completion value differs from the hint. Returns the table (position i at
// i * nStates), or null when the line has no completion at all.
function minCostTable(line, grid, hint, work) {
  const { cells, onF, onE, accept, nStates, mcBuf: mc } = line;
  const n = cells.length;
  mc.fill(INF);
  for (let s = 0; s < nStates; s++) if (accept[s]) mc[n * nStates + s] = 0;
  for (let i = n - 1; i >= 0; i--) {
    const idx = cells[i];
    const c = grid[idx];
    const h = hint[idx];
    const bi = i * nStates;
    const bj = (i + 1) * nStates;
    for (let s = 0; s < nStates; s++) {
      let best = INF;
      if (c !== EMPTY) {
        const t = onF[s];
        if (t >= 0 && mc[bj + t] < INF) {
          const add = c === UNKNOWN && h === EMPTY ? 1 : 0;
          if (mc[bj + t] + add < best) best = mc[bj + t] + add;
        }
      }
      if (c !== FILLED) {
        const t = onE[s];
        if (t >= 0 && mc[bj + t] < INF) {
          const add = c === UNKNOWN && h === FILLED ? 1 : 0;
          if (mc[bj + t] + add < best) best = mc[bj + t] + add;
        }
      }
      mc[bi + s] = best;
    }
  }
  work.used += n * nStates;
  return mc[0] >= INF ? null : mc;
}

// Enumerate completions of a line whose hint-disagreement cost is at most
// `bound`, at most `cap` of them, cheapest first (ties broken
// lexicographically so the order is fixed). `truncated` means more
// completions exist within the bound than the cap allows — the line is too
// ambiguous to branch on at this bound.
function enumerateBounded(line, grid, hint, mc, bound, cap, work) {
  const { cells, onF, onE, accept, nStates } = line;
  const n = cells.length;
  const list = [];
  const chosen = new Int8Array(n);
  let truncated = false;
  let steps = 0;
  const stepCap = cap * 64 + 4096;
  const walk = (i, s, cost) => {
    if (truncated) return;
    if (++steps > stepCap) { truncated = true; return; }
    if (cost + mc[i * nStates + s] > bound) return;
    if (i === n) {
      if (!accept[s]) return;
      if (list.length >= cap) { truncated = true; return; }
      const vals = [];
      for (let j = 0; j < n; j++) if (grid[cells[j]] === UNKNOWN) vals.push(chosen[j]);
      list.push({ vals, cost });
      return;
    }
    const idx = cells[i];
    const c = grid[idx];
    const tryVal = (v) => {
      const t = v === FILLED ? onF[s] : onE[s];
      if (t < 0) return;
      const add = c === UNKNOWN && hint[idx] !== v ? 1 : 0;
      chosen[i] = v;
      walk(i + 1, t, cost + add);
    };
    if (c === FILLED) tryVal(FILLED);
    else if (c === EMPTY) tryVal(EMPTY);
    else if (hint[idx] === FILLED) { tryVal(FILLED); tryVal(EMPTY); }
    else { tryVal(EMPTY); tryVal(FILLED); }
  };
  walk(0, 0, 0);
  work.used += steps;
  list.sort((a, b) => {
    if (a.cost !== b.cost) return a.cost - b.cost;
    for (let j = 0; j < a.vals.length; j++) if (a.vals[j] !== b.vals[j]) return a.vals[j] - b.vals[j];
    return 0;
  });
  return { list, truncated };
}

// Propagate line solving to a fixed point. `seedLines` are the lines to
// (re)solve first; crossing lines are queued as cells change. Newly assigned
// cell indices are appended to `assignedOut` when given. Returns the number
// of newly assigned cells, or -1 on contradiction.
function propagate(puz, grid, seedLines, work, assignedOut) {
  const L = puz.lines.length;
  const inQ = new Uint8Array(L);
  const queue = [];
  for (const li of seedLines) {
    if (!inQ[li]) { inQ[li] = 1; queue.push(li); }
  }
  let assigned = 0;
  const changed = [];
  for (let head = 0; head < queue.length; head++) {
    const li = queue[head];
    inQ[li] = 0;
    changed.length = 0;
    const r = solveLine(puz.lines[li], grid, changed, work);
    if (r < 0) return -1;
    assigned += r;
    for (const idx of changed) {
      if (assignedOut) assignedOut.push(idx);
      const cross = li < puz.height ? puz.height + (idx % puz.width) : (idx / puz.width) | 0;
      if (!inQ[cross]) { inQ[cross] = 1; queue.push(cross); }
    }
    if (work.used > work.cap) throw BUDGET;
  }
  return assigned;
}


// ---------------------------------------------------------------------------
// Belief propagation over the line factor graph. Each line is a factor,
// each cell a variable; messages are log-odds. A line's message to a cell
// comes from the weighted counting DP over its completions (cells weighted
// by the odds arriving from the crossing lines), divided by the cell's own
// incoming odds so messages stay extrinsic. Iterated to near-convergence,
// the beliefs (row message + column message) locate the solution basin of
// the density-0.5 puzzles far better than local search does: confident
// cells are right ~99% of the time, which makes decimation (fix the
// confident cells, propagate, repeat) and BP-guided branching strong.
// All decisions use beliefs quantized to a 0.25 grid, so floating-point
// noise far below that grid cannot change any choice.
// ---------------------------------------------------------------------------

const BP_DAMPING = 0.9;
const BP_MAX_ITERS = 14;
const bpQuant = (v) => Math.round(v * 4) / 4;

// Weighted counting DP for one line: writes extrinsic log-odds messages
// for its unknown cells into outLog. odds[i] is the incoming odds for
// cell i from the crossing side. Returns false on contradiction.
function bpLineMessages(line, grid, odds, outLog, scratch, work) {
  const { cells, onF, onE, accept, nStates } = line;
  const n = cells.length;
  const F = scratch.F;
  const B = scratch.B;
  const actF = scratch.actF;
  const actFLen = scratch.actFLen;
  const actB = scratch.actB;
  const actBLen = scratch.actBLen;
  const stamp = scratch.stamp;
  const stampB = scratch.stampB;
  if (scratch.gen > 1000000000) { stamp.fill(0); stampB.fill(0); scratch.gen = 0; }
  const genCall = ++scratch.gen;
  F[0] = 1;
  actF[0] = 0;
  actFLen[0] = 1;
  for (let i = 0; i < n; i++) {
    const idx = cells[i];
    const c = grid[idx];
    const a = odds[idx];
    const fi = i * nStates;
    const fj = (i + 1) * nStates;
    const gen = ++scratch.gen;
    let nextLen = 0;
    for (let q = 0; q < actFLen[i]; q++) {
      const s = actF[fi + q];
      const v = F[fi + s];
      if (c !== EMPTY) { const t = onF[s]; if (t >= 0) { if (stamp[t] !== gen) { stamp[t] = gen; actF[fj + nextLen++] = t; F[fj + t] = v * a; } else F[fj + t] += v * a; } }
      if (c !== FILLED) { const t = onE[s]; if (t >= 0) { if (stamp[t] !== gen) { stamp[t] = gen; actF[fj + nextLen++] = t; F[fj + t] = v; } else F[fj + t] += v; } }
    }
    for (let x = 1; x < nextLen; x++) {
      const val = actF[fj + x];
      let y = x - 1;
      while (y >= 0 && actF[fj + y] > val) { actF[fj + y + 1] = actF[fj + y]; y--; }
      actF[fj + y + 1] = val;
    }
    actFLen[i + 1] = nextLen;
    let sum = 0;
    for (let q = 0; q < nextLen; q++) sum += F[fj + actF[fj + q]];
    if (sum === 0) return false;
    for (let q = 0; q < nextLen; q++) F[fj + actF[fj + q]] /= sum;
  }
  const bn = n * nStates;
  let bLen = 0;
  for (let s = 0; s < nStates; s++) if (accept[s]) { B[bn + s] = 1; stampB[bn + s] = genCall; actB[bn + bLen++] = s; }
  actBLen[n] = bLen;
  for (let i = n - 1; i >= 0; i--) {
    const idx = cells[i];
    const c = grid[idx];
    const a = odds[idx];
    const bi = i * nStates;
    const bj = (i + 1) * nStates;
    const gen = ++scratch.gen;
    let len = 0;
    for (let q = 0; q < actBLen[i + 1]; q++) {
      const t = actB[bj + q];
      if (c !== EMPTY && t > 0 && onF[t - 1] === t) { const s = t - 1; if (stamp[s] !== gen) { stamp[s] = gen; actB[bi + len++] = s; } }
      if (c !== FILLED) {
        if (onE[t] === t && stamp[t] !== gen) { stamp[t] = gen; actB[bi + len++] = t; }
        if (t > 0 && onE[t - 1] === t) { const s = t - 1; if (stamp[s] !== gen) { stamp[s] = gen; actB[bi + len++] = s; } }
      }
    }
    for (let x = 1; x < len; x++) {
      const val = actB[bi + x];
      let y = x - 1;
      while (y >= 0 && actB[bi + y] > val) { actB[bi + y + 1] = actB[bi + y]; y--; }
      actB[bi + y + 1] = val;
    }
    actBLen[i] = len;
    let sum = 0;
    for (let q = 0; q < len; q++) {
      const s = actB[bi + q];
      let v = 0;
      if (c !== EMPTY) { const t = onF[s]; if (t >= 0 && stampB[bj + t] === genCall) v += a * B[bj + t]; }
      if (c !== FILLED) { const t = onE[s]; if (t >= 0 && stampB[bj + t] === genCall) v += B[bj + t]; }
      B[bi + s] = v;
      stampB[bi + s] = genCall;
      sum += v;
    }
    if (sum === 0) return false;
    for (let q = 0; q < len; q++) B[bi + actB[bi + q]] /= sum;
  }
  for (let i = 0; i < n; i++) {
    const idx = cells[i];
    if (grid[idx] !== UNKNOWN) continue;
    const a = odds[idx];
    const fi = i * nStates;
    const bj = (i + 1) * nStates;
    let wF = 0;
    let wE = 0;
    for (let q = 0; q < actFLen[i]; q++) {
      const s = actF[fi + q];
      const v = F[fi + s];
      const tf = onF[s];
      if (tf >= 0 && stampB[bj + tf] === genCall) wF += v * a * B[bj + tf];
      const te = onE[s];
      if (te >= 0 && stampB[bj + te] === genCall) wE += v * B[bj + te];
    }
    const msgOdds = wE > 0 && a > 0 ? (wF / wE) / a : 1;
    outLog[idx] = Math.log(Math.min(1e9, Math.max(1e-9, msgOdds)));
  }
  work.used += n * nStates * 3;
  return true;
}

// Run BP on `grid` until beliefs settle (or the iteration cap hits),
// warm-starting from the messages stored in state.bp. Fills state.bp with
// quantized beliefs and majority values. Returns false on contradiction.
function runBP(puz, state, grid, work, maxIters = BP_MAX_ITERS, damping = BP_DAMPING, reset = false, softCap = Infinity) {
  const N = puz.width * puz.height;
  // Exact-grid cache: decimation slices repeatedly ask for beliefs on
  // the same base grid (the proven grid changes only when new facts
  // commit), and re-running BP there buys nothing. Cold runs
  // (reset=true, used for cross-validation diversity) bypass it.
  if (!reset && state.bp && state.bp.runs > 0 && state._bpGrid) {
    let same = true;
    for (let i = 0; i < N; i++) if (state._bpGrid[i] !== grid[i]) { same = false; break; }
    if (same) return true;
  }
  if (!state.bp) {
    let maxStates = 0;
    let maxN = 0;
    for (const line of puz.lines) {
      if (line.nStates > maxStates) maxStates = line.nStates;
      if (line.cells.length > maxN) maxN = line.cells.length;
    }
    state.bp = {
      rowMsg: new Float64Array(N),
      colMsg: new Float64Array(N),
      belief: new Float64Array(N),
      val: new Int8Array(N),
      odds: new Float64Array(N),
      tmp: new Float64Array(N),
      scratch: {
        F: new Float64Array((maxN + 1) * maxStates),
        B: new Float64Array((maxN + 1) * maxStates),
        actF: new Int32Array((maxN + 1) * maxStates),
        actFLen: new Int32Array(maxN + 1),
        actB: new Int32Array((maxN + 1) * maxStates),
        actBLen: new Int32Array(maxN + 1),
        stamp: new Int32Array(maxStates),
        stampB: new Int32Array((maxN + 1) * maxStates),
        gen: 0,
      },
      runs: 0,
    };
  }
  const bp = state.bp;
  const { rowMsg, colMsg, odds, tmp, scratch } = bp;
  if (reset) { rowMsg.fill(0); colMsg.fill(0); }
  for (let iter = 0; iter < maxIters; iter++) {
    let maxDelta = 0;
    for (let i = 0; i < N; i++) odds[i] = Math.exp(Math.max(-20, Math.min(20, colMsg[i])));
    for (const line of puz.lines) {
      if (!line.isRow) continue;
      if (!bpLineMessages(line, grid, odds, tmp, scratch, work)) return false;
    }
    for (let i = 0; i < N; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const nv = (1 - damping) * rowMsg[i] + damping * tmp[i];
      const d = Math.abs(nv - rowMsg[i]);
      if (d > maxDelta) maxDelta = d;
      rowMsg[i] = nv;
    }
    for (let i = 0; i < N; i++) odds[i] = Math.exp(Math.max(-20, Math.min(20, rowMsg[i])));
    for (const line of puz.lines) {
      if (line.isRow) continue;
      if (!bpLineMessages(line, grid, odds, tmp, scratch, work)) return false;
    }
    for (let i = 0; i < N; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const nv = (1 - damping) * colMsg[i] + damping * tmp[i];
      const d = Math.abs(nv - colMsg[i]);
      if (d > maxDelta) maxDelta = d;
      colMsg[i] = nv;
    }
    // Soft cap: a decimation slice that cannot afford full BP
    // convergence still gets usable beliefs from a few iterations
    // instead of a BUDGET throw that wastes the whole slice.
    if (work.used >= softCap && iter >= 1) break;
    if (work.used > work.cap) throw BUDGET;
    if (maxDelta < 0.02 && iter >= 3) break;
  }
  for (let i = 0; i < N; i++) {
    bp.belief[i] = bpQuant(rowMsg[i] + colMsg[i]);
    bp.val[i] = bp.belief[i] > 0 ? FILLED : EMPTY;
  }
  bp.runs++;
  if (damping === BP_DAMPING) state._bpGrid = grid.slice();
  return true;
}

// BP decimation: fix confident cells in batches (most confident first),
// propagating after each batch. A batch that contradicts is rolled back
// and its cells marked suspect — CDCL branches on those instead of
// trusting them. Starts from the most-determined consistent partial
// available, so slices deepen cumulatively. Returns the decimated grid
// (a consistent partial), or null when BP itself contradicts.
// Whether decimation should distrust fixing cell i to val: the value
// was refuted by CDCL at least twice, or the cell was refuted both
// ways (genuinely ambiguous — leave it to search).
function refutedSuspect(state, i, val) {
  // Any refutation marks the cell: in weak-belief cores the opposite
  // value is a coin toss, and re-fixing it re-poisons the next round.
  // Search still decides the cell freely via phases and probing.
  return state.refutedCount[i] >= 1;
}

function bpDecimate(puz, state, threshold, work, fromBest = false, decCap = Infinity, agreeMC = false) {
  const N = puz.width * puz.height;
  // Two starts, alternated across slices: the clean proven base (safe —
  // assumptions carry only BP-chosen cells) and the deepest consistent
  // partial (deeper, but its search-chosen cells can be wrong and the
  // cleanup search must refute them). Each wins on different instances.
  let grid = (fromBest && state.best.unknowns < state.unknowns ? state.best.grid : state.grid).slice();
  const suspect = new Uint8Array(N);
  // The base grid is propagation-closed, so after fixing a batch only
  // the batch cells' lines (and their crossings, queued by propagate)
  // can force anything new; seeding every line would re-scan the
  // whole grid per batch.
  const touchedLines = (cells) => {
    const seen = new Set();
    const out = [];
    for (const i of cells) {
      const r = (i / puz.width) | 0;
      const c = puz.height + (i % puz.width);
      if (!seen.has(r)) { seen.add(r); out.push(r); }
      if (!seen.has(c)) { seen.add(c); out.push(c); }
    }
    return out;
  };
  // With agreeMC, a candidate must also match the best local-search
  // grid: BP and MC err on different cells, so their intersection is
  // far cleaner than either alone.
  const mcGrid = agreeMC && state.mcBest.grid && state.mcBest.cost <= 80 ? state.mcBest.grid : null;
  const countUnk = () => { let u = 0; for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) u++; return u; };
  for (let round = 0; round < 10; round++) {
    if (work.used >= decCap) return grid;
    // Later rounds warm-start from the previous messages, so a few
    // iterations re-converge beliefs on the deepened grid. Budget
    // exhaustion mid-BP leaves the previous beliefs in place; the
    // partial grid so far is still a sound assumption set, so return
    // it instead of aborting the whole slice.
    let bpOk;
    try {
      bpOk = runBP(puz, state, grid, work, round === 0 ? BP_MAX_ITERS : 6, BP_DAMPING, false, decCap);
    } catch (e) {
      if (e !== BUDGET) throw e;
      return grid;
    }
    if (!bpOk) return null;
    const cand = [];
    for (let i = 0; i < N; i++) {
      if (grid[i] !== UNKNOWN || suspect[i] || Math.abs(state.bp.belief[i]) < threshold) continue;
      if (refutedSuspect(state, i, state.bp.val[i])) continue;
      if (mcGrid && mcGrid[i] !== state.bp.val[i]) continue;
      cand.push(i);
    }
    if (cand.length === 0) break;
    cand.sort((a, b) => Math.abs(state.bp.belief[b]) - Math.abs(state.bp.belief[a]) || a - b);
    let fixedThisRound = 0;
    const BATCH = 250;
    for (let s = 0; s < cand.length; s += BATCH) {
      if (work.used >= decCap) return grid;
      const batch = cand.slice(s, s + BATCH);
      const snapshot = grid.slice();
      for (const i of batch) grid[i] = state.bp.val[i];
      let r;
      try {
        r = propagate(puz, grid, touchedLines(batch), work, null);
      } catch (e) {
        if (e !== BUDGET) throw e;
        // Propagation stopped mid-queue: the snapshot is the last
        // closed consistent partial, so hand that back.
        return snapshot;
      }
      if (r < 0) {
        grid = snapshot;
        for (const i of batch) suspect[i] = 1;
        continue;
      }
      fixedThisRound += batch.length;
      const unk = countUnk();
      if (unk < state.best.unknowns) { state.best.grid = grid.slice(); state.best.unknowns = unk; }
      if (unk === 0) return grid;
    }
    if (fixedThisRound === 0) break;
  }
  return grid;
}

// Fine-grained BP decimation for endgame cores: fix only the most
// confident handful of cells, refresh beliefs, repeat. Coarse batches
// let early wrong fixings compound before beliefs can react; small
// batches with a bisect on contradiction keep the good fixings and
// isolate the culprits. Starts from the deepest consistent partial.
function bpDecimateFine(puz, state, work, decCap) {
  const N = puz.width * puz.height;
  let grid = state.best.grid.slice();
  const suspect = new Uint8Array(N);
  const countUnk = () => { let u = 0; for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) u++; return u; };
  const touchedLines = (cells) => {
    const seen = new Set();
    const out = [];
    for (const i of cells) {
      const r = (i / puz.width) | 0;
      const c = puz.height + (i % puz.width);
      if (!seen.has(r)) { seen.add(r); out.push(r); }
      if (!seen.has(c)) { seen.add(c); out.push(c); }
    }
    return out;
  };
  // Apply a batch of fixings; on contradiction bisect so the consistent
  // prefix survives and only true culprits become suspect.
  const applyBatch = (cells) => {
    if (cells.length === 0) return true;
    const snapshot = grid.slice();
    for (const i of cells) grid[i] = state.bp.val[i];
    let r;
    try {
      r = propagate(puz, grid, touchedLines(cells), work, null);
    } catch (e) {
      if (e !== BUDGET) throw e;
      grid = snapshot;
      return false;
    }
    if (r >= 0) return true;
    grid = snapshot;
    if (cells.length === 1) { suspect[cells[0]] = 1; return false; }
    const mid = cells.length >> 1;
    const a = applyBatch(cells.slice(0, mid));
    const b = applyBatch(cells.slice(mid));
    return a || b;
  };
  for (let round = 0; round < 240; round++) {
    if (work.used >= decCap) break;
    let bpOk;
    try {
      bpOk = runBP(puz, state, grid, work, round === 0 ? 6 : 2, BP_DAMPING, false, decCap);
    } catch (e) {
      if (e !== BUDGET) throw e;
      break;
    }
    if (!bpOk) return null;
    const cand = [];
    for (let i = 0; i < N; i++) {
      if (grid[i] === UNKNOWN && !suspect[i] && !refutedSuspect(state, i, state.bp.val[i])) cand.push(i);
    }
    if (cand.length === 0) break;
    cand.sort((a, b) => Math.abs(state.bp.belief[b]) - Math.abs(state.bp.belief[a]) || a - b);
    const batch = cand.slice(0, 25);
    const before = countUnk();
    applyBatch(batch);
    const unk = countUnk();
    if (unk < state.best.unknowns) { state.best.grid = grid.slice(); state.best.unknowns = unk; }
    if (unk === 0) return grid;
    if (unk >= before) break; // no progress: every top cell is suspect or contradicted
  }
  return grid;
}

// Cross-validated BP decimation: two BP runs with different damping
// from cold starts, fixing only cells where both runs agree
// confidently. A single BP run's confident errors are its fixed
// point's quirks; independent runs err on different cells, so their
// intersection carries far fewer wrong fixings into the cleanup.
function bpDecimateXVal(puz, state, work, decCap, fromBest = true) {
  const N = puz.width * puz.height;
  let grid = (fromBest && state.best.unknowns < state.unknowns ? state.best.grid : state.grid).slice();
  const suspect = new Uint8Array(N);
  const countUnk = () => { let u = 0; for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) u++; return u; };
  const touchedLines = (cells) => {
    const seen = new Set();
    const out = [];
    for (const i of cells) {
      const r = (i / puz.width) | 0;
      const c = puz.height + (i % puz.width);
      if (!seen.has(r)) { seen.add(r); out.push(r); }
      if (!seen.has(c)) { seen.add(c); out.push(c); }
    }
    return out;
  };
  const applyBatch = (cells, vals) => {
    if (cells.length === 0) return true;
    const snapshot = grid.slice();
    for (const i of cells) grid[i] = vals[i];
    let r;
    try {
      r = propagate(puz, grid, touchedLines(cells), work, null);
    } catch (e) {
      if (e !== BUDGET) throw e;
      grid = snapshot;
      return false;
    }
    if (r >= 0) return true;
    grid = snapshot;
    if (cells.length === 1) { suspect[cells[0]] = 1; return false; }
    const mid = cells.length >> 1;
    const a = applyBatch(cells.slice(0, mid), vals);
    const b = applyBatch(cells.slice(mid), vals);
    return a || b;
  };
  for (let round = 0; round < 8; round++) {
    if (work.used >= decCap) break;
    let okA, okB;
    try {
      okA = runBP(puz, state, grid, work, BP_MAX_ITERS, 0.85, true, decCap);
      if (!okA) return null;
      const beliefA = state.bp.belief.slice();
      const valA = state.bp.val.slice();
      okB = runBP(puz, state, grid, work, BP_MAX_ITERS, 0.6, true, decCap);
      if (!okB) return null;
      const cand = [];
      const strength = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        if (grid[i] !== UNKNOWN || suspect[i]) continue;
        if (valA[i] !== state.bp.val[i]) continue;
        const s = Math.min(Math.abs(beliefA[i]), Math.abs(state.bp.belief[i]));
        if (s < 3) continue;
        if (refutedSuspect(state, i, state.bp.val[i])) continue;
        strength[i] = s;
        cand.push(i);
      }
      if (cand.length === 0) break;
      cand.sort((a, b) => strength[b] - strength[a] || a - b);
      const before = countUnk();
      for (let s0 = 0; s0 < cand.length; s0 += 100) {
        if (work.used >= decCap) break;
        const batch = cand.slice(s0, s0 + 100).filter((i) => grid[i] === UNKNOWN && !suspect[i]);
        if (batch.length > 0) applyBatch(batch, state.bp.val);
        if (countUnk() === 0) return grid;
      }
      const unk = countUnk();
      if (unk < state.best.unknowns) { state.best.grid = grid.slice(); state.best.unknowns = unk; }
      if (unk >= before) break;
    } catch (e) {
      if (e !== BUDGET) throw e;
      break;
    }
  }
  return grid;
}

// Decimation driven by local-search consensus instead of BP beliefs:
// cells where most independent MC restarts agree are fixed (in strength
// order, bisecting on contradiction), then CDCL cleans up. BP and MC
// fail on different cores, so this covers the instances where BP
// settles in the wrong basin.
function mcDecimate(puz, state, work, decCap) {
  const N = puz.width * puz.height;
  const pool = state.mcBest.pool;
  if (!pool) return null;
  let fresh = pool.filter((p) => p.fresh);
  if (fresh.length < 4) fresh = pool;
  if (fresh.length < 4) return null;
  const grids = fresh.slice(0, 8).map((p) => p.grid);
  const val = new Int8Array(N);
  const strength = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    if (state.grid[i] !== UNKNOWN) continue;
    let f = 0;
    for (const g of grids) if (g[i] === FILLED) f++;
    const maj = Math.max(f, grids.length - f);
    val[i] = f * 2 >= grids.length ? FILLED : EMPTY;
    strength[i] = maj / grids.length;
  }
  let grid = state.best.grid.slice();
  const suspect = new Uint8Array(N);
  const countUnk = () => { let u = 0; for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) u++; return u; };
  const touchedLines = (cells) => {
    const seen = new Set();
    const out = [];
    for (const i of cells) {
      const r = (i / puz.width) | 0;
      const c = puz.height + (i % puz.width);
      if (!seen.has(r)) { seen.add(r); out.push(r); }
      if (!seen.has(c)) { seen.add(c); out.push(c); }
    }
    return out;
  };
  const applyBatch = (cells) => {
    if (cells.length === 0) return true;
    const snapshot = grid.slice();
    for (const i of cells) grid[i] = val[i];
    let r;
    try {
      r = propagate(puz, grid, touchedLines(cells), work, null);
    } catch (e) {
      if (e !== BUDGET) throw e;
      grid = snapshot;
      return false;
    }
    if (r >= 0) return true;
    grid = snapshot;
    if (cells.length === 1) { suspect[cells[0]] = 1; return false; }
    const mid = cells.length >> 1;
    const a = applyBatch(cells.slice(0, mid));
    const b = applyBatch(cells.slice(mid));
    return a || b;
  };
  const cand = [];
  for (let i = 0; i < N; i++) {
    if (grid[i] === UNKNOWN && !suspect[i] && strength[i] >= 0.7 && !refutedSuspect(state, i, val[i])) cand.push(i);
  }
  cand.sort((a, b) => strength[b] - strength[a] || a - b);
  for (let s = 0; s < cand.length; s += 25) {
    if (work.used >= decCap) break;
    const batch = cand.slice(s, s + 25).filter((i) => grid[i] === UNKNOWN && !suspect[i]);
    if (batch.length === 0) continue;
    applyBatch(batch);
    const unk = countUnk();
    if (unk < state.best.unknowns) { state.best.grid = grid.slice(); state.best.unknowns = unk; }
    if (unk === 0) return grid;
  }
  return grid;
}

// ---------------------------------------------------------------------------
// Exact search with nogood learning (CDCL-style), over the same exact line
// DP used for propagation. Assignments live on a trail with decision
// levels; every implication records its reason (the line-mates that forced
// it, or the nogood that forced it). A contradiction is analyzed by
// resolving reasons back to a first-UIP nogood: a set of decision literals
// that cannot hold together. Nogoods persist across restarts and slices,
// so the search never repeats a failed combination — the cure for the
// thrashing plain backtracking suffers on the large puzzles. Branching
// still prefers whole lines (exact completions, or the completions nearest
// the local-search hint) with single-cell branching as the fallback, and
// probing (trying both values of a cell) feeds both forcing and learning.
// ---------------------------------------------------------------------------

// Forced assignments of one line under the current grid, without writing
// the grid: pushes [cellIndex, value] pairs into `out`. Returns false on
// contradiction. (solveLine above writes the grid directly; the trail
// search needs assignments it can record and undo.)
// Direct run check for a line with at most one unknown cell (optionally
// overridden): far cheaper than the DP, and late in the search most
// line solves are of this form.
function lineRunsOk(line, grid, overridePos, overrideVal) {
  const { cells, clue } = line;
  let bi = 0;
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    const v = i === overridePos ? overrideVal : grid[cells[i]];
    if (v === FILLED) {
      run++;
      if (bi >= clue.length || run > clue[bi]) return false;
    } else if (run > 0) {
      if (run !== clue[bi]) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || run !== clue[bi]) return false;
    bi++;
  }
  return bi === clue.length;
}

function solveLineAssignments(line, grid, out, work) {
  const { cells, onF, onE, nStates, F, B, fbActive, fbActiveLen } = line;
  const n = cells.length;
  let unkCount = 0;
  let unkPos = -1;
  for (let i = 0; i < n; i++) {
    if (grid[cells[i]] === UNKNOWN) { unkCount++; unkPos = i; if (unkCount > 1) break; }
  }
  if (unkCount <= 1) {
    work.used += n * 3;
    if (unkCount === 0) return lineRunsOk(line, grid, -1, 0);
    const canF = lineRunsOk(line, grid, unkPos, FILLED);
    const canE = lineRunsOk(line, grid, unkPos, EMPTY);
    if (canF && !canE) out.push(cells[unkPos], FILLED);
    else if (canE && !canF) out.push(cells[unkPos], EMPTY);
    else if (!canF && !canE) return false;
    return true;
  }
  if (!computeFB(line, grid, work)) return false;
  for (let i = 0; i < n; i++) {
    const idx = cells[i];
    if (grid[idx] !== UNKNOWN) continue;
    const canF = line.rowCanF[i] === 1;
    const canE = line.rowCanE[i] === 1;
    if (canF && !canE) out.push(idx, FILLED);
    else if (canE && !canF) out.push(idx, EMPTY);
    else if (!canF && !canE) return false;
  }
  return true;
}

const litId = (cell, val) => cell * 2 + (val === FILLED ? 1 : 0);

// Run exact search until the puzzle is solved, the assumptions prove
// unsatisfiable, or the work cap throws BUDGET. `assumptions` is an
// Int8Array of extra level-0 decision values (UNKNOWN elsewhere) or null.
// Nogoods and cell activity live in state.search and persist across calls.
function search(puz, state, work, hint, salt, assumptions, assumptionsAsDecisions = false, opts = {}) {
  try {
    const r = searchImpl(puz, state, work, hint, salt, assumptions, assumptionsAsDecisions, opts);
    if (state._commitProven) state._commitProven();
    return r;
  } catch (e) {
    if (state._commitProven) { try { state._commitProven(); } catch { /* bookkeeping only */ } }
    throw e;
  }
}

// Shared empty reason for cells loaded from the proven base grid: they
// are consequences of the clues alone, so conflict analysis resolves
// straight through them.
const EMPTY_REASON = [];

function searchImpl(puz, state, work, hint, salt, assumptions, assumptionsAsDecisions = false, opts = {}) {
  const N = puz.width * puz.height;
  const L = puz.lines.length;
  const S = state.search;
  const lbdQueue = [];
  let lbdSum = 0;
  let lbdCount = 0;
  const grid = new Int8Array(N);
  const levelOf = new Int32Array(N).fill(-1);
  const trailPos = new Int32Array(N).fill(-1);
  // An assignment is tainted when its reason closure reaches an assumption:
  // conflict analysis may not skip tainted level-0 implications the way it
  // skips implications of the clues alone.
  const tainted = new Uint8Array(N);
  const assumptionCells = new Uint8Array(N);
  // Assumption cells in either mode (plain level-0 or as-decisions):
  // when conflict analysis flips one, the cell is recorded as refuted
  // so later decimation rounds stop trusting it.
  const assumptionMark = new Uint8Array(N);
  const phase = new Int8Array(N); // last assigned value per cell (phase saving)
  const lineVer = new Int32Array(L);
  let ver = 0;
  // Probe stamps persist across probing phases within one search: a cell
  // probed clean stays skipped until one of its lines changes.
  const cellStamp = new Int32Array(N).fill(-1);
  const kaArr = new Float64Array(N); // probing sort keys, rebuilt per pass
  const gainF = new Float64Array(N);
  const gainE = new Float64Array(N);
  const probedCells = [];
  const targetPhase = new Int8Array(N);
  let targetUnknowns = Infinity;
  let entryUnknowns = 0;
  // Per-line solve cache keyed by a hash of the line's exact cell states
  // (verified against a stored snapshot, so collisions cannot corrupt
  // results): probing re-solves the same lines with unchanged states
  // constantly, and hashing is far cheaper than the DP.
  const lineCache = [];
  for (let li = 0; li < L; li++) lineCache.push(new Map());
  const tCell = [];
  const tVal = [];
  const tReason = []; // per trail entry: array of reason lits, or null for a decision
  // Cells proven by probing intersections at a clean level 0 (both probe
  // values imply them from clue consequences alone): committed to the
  // base grid when the slice ends, like other level-0 proven facts.
  const probeProven = [];
  const level0Clean = !(assumptions && !assumptionsAsDecisions);
  let provenCommitted = false;
  const commitProven = () => {
    if (provenCommitted) return;
    provenCommitted = true;
    state._commitProven = null;
    try {
      const additions = [];
      for (let i = 0; i < tCell.length; i++) {
        const cell = tCell[i];
        if (levelOf[cell] === 0 && tReason[i] !== null && tReason[i].length > 0 && !tainted[cell] && state.grid[cell] === UNKNOWN) {
          additions.push(cell, tVal[i]);
        }
      }
      for (let i = 0; i < probeProven.length; i += 2) {
        if (state.grid[probeProven[i]] === UNKNOWN) additions.push(probeProven[i], probeProven[i + 1]);
      }
      if (additions.length === 0) return;
      const snapshot = state.grid.slice();
      for (let i = 0; i < additions.length; i += 2) state.grid[additions[i]] = additions[i + 1];
      const mini = { used: 0, cap: 8000000 };
      const r = propagate(puz, state.grid, puz.lines.map((_, i) => i), mini, null);
      work.used += mini.used;
      if (r < 0) { state.grid.set(snapshot); return; } // insurance; proven facts cannot contradict
      let unk = 0;
      for (let i = 0; i < N; i++) {
        if (state.grid[i] === UNKNOWN) unk++;
        else state.fixed[i] = 1;
      }
      state.unknowns = unk;
      state.dl0Grid = state.grid.slice();
      if (unk < state.best.unknowns) { state.best.grid = state.grid.slice(); state.best.unknowns = unk; }
      if (unk === 0) state.solvedGrid = state.grid.slice();
    } catch { /* bookkeeping must never break the search */ }
  };
  state._commitProven = commitProven;
  const levelStart = [0];
  let decisionLevel = 0;
  let unknowns = N;
  const lineQueue = [];
  let lineQueueHead = 0;
  const inLineQ = new Uint8Array(L);
  const lineDirty = new Uint8Array(L);
  const enqueueLine = (li) => { lineDirty[li] = 1; if (!inLineQ[li]) { inLineQ[li] = 1; lineQueue.push(li); } };
  // Incremental per-line state hash for the solve cache: assign/cancel
  // xor a position+value mix in/out, so the cache key costs O(1) per
  // assignment instead of O(line length) per solve. Snapshot comparison
  // on cache hits keeps collisions harmless.
  const lineHash = new Int32Array(L);
  const lineHash2 = new Int32Array(L);
  // Non-separable mixes with an avalanche finalizer: a plain
  // P(pos)^Q(val) mix lets value swaps between two cells cancel out,
  // which would make distinct line states collide in both hashes.
  const mixHash = (pos, val) => {
    let h = Math.imul(pos + 1, 2654435761) ^ Math.imul(val + 7, 40503);
    h = Math.imul(h ^ (h >>> 13), 2246822519);
    return (h ^ (h >>> 15)) | 0;
  };
  const mixHash2 = (pos, val) => {
    let h = Math.imul(pos + 3, 3266489917) ^ Math.imul(val + 11, 668265263);
    h = Math.imul(h ^ (h >>> 11), 2654435761);
    return (h ^ (h >>> 14)) | 0;
  };
  // Precomputed per-cell hash contributions: assign/cancel then cost a
  // few xors instead of four avalanche mixes.
  const mixRow = [null, new Int32Array(N), new Int32Array(N)];
  const mixCol = [null, new Int32Array(N), new Int32Array(N)];
  const mixRow2 = [null, new Int32Array(N), new Int32Array(N)];
  const mixCol2 = [null, new Int32Array(N), new Int32Array(N)];
  for (let cell = 0; cell < N; cell++) {
    const r = (cell / puz.width) | 0;
    const c = cell % puz.width;
    mixRow[FILLED][cell] = mixHash(c, FILLED);
    mixRow[EMPTY][cell] = mixHash(c, EMPTY);
    mixCol[FILLED][cell] = mixHash(r, FILLED);
    mixCol[EMPTY][cell] = mixHash(r, EMPTY);
    mixRow2[FILLED][cell] = mixHash2(c, FILLED);
    mixRow2[EMPTY][cell] = mixHash2(c, EMPTY);
    mixCol2[FILLED][cell] = mixHash2(r, FILLED);
    mixCol2[EMPTY][cell] = mixHash2(r, EMPTY);
  }
  // Generation-stamped scratch for LBD counting and nogood minimization
  // (avoids Set/Map allocation in the conflict hot path).
  const lbdStamp = new Int32Array(N + 2);
  let lbdGen = 0;
  const minInStamp = new Int32Array(N);
  const minMemoStamp = new Int32Array(N);
  const minMemoVal = new Int8Array(N);
  let minGen = 0;
  // Scratch for probing intersection reasons (see probingPhase).
  const clStamp = new Int32Array(N);
  let clGen = 0;
  // Cached branching focus component (see branchDecision).
  const focusMark = new Int32Array(N);
  let focusGen = 0;
  let focusCells = [];
  // Watched-literal lists over nogoods, rebuilt from the persistent store.
  const watches = new Array(2 * N);
  for (let i = 0; i < 2 * N; i++) watches[i] = [];
  for (let id = 0; id < S.nogoods.length; id++) {
    const ng = S.nogoods[id];
    watches[ng.lits[0]].push(id);
    if (ng.lits.length > 1) watches[ng.lits[1]].push(id);
  }
  let conflict = null; // {seed: [lits]} once propagation contradicts
  const litTrue = (lit) => grid[lit >> 1] === ((lit & 1) ? FILLED : EMPTY);
  const litFalse = (lit) => grid[lit >> 1] !== UNKNOWN && !litTrue(lit);

  function assign(cell, val, reason, isAssumption = false) {
    if (grid[cell] !== UNKNOWN) {
      // Re-assigning an assigned cell would corrupt the trail and the
      // unknowns counter; same value is a no-op, opposite is a conflict.
      if (grid[cell] !== val && !conflict) conflict = { seed: [litId(cell, grid[cell])] };
      return;
    }
    grid[cell] = val;
    levelOf[cell] = decisionLevel;
    trailPos[cell] = tCell.length;
    tainted[cell] = isAssumption ? 1 : 0;
    // A decision at level 0 can only be a stray assumption (search
    // decisions always open a fresh level first, and proven-base cells
    // carry the shared empty reason): taint it so its implications are
    // never mistaken for clue consequences.
    if (reason === null && decisionLevel === 0) tainted[cell] = 1;
    if (isAssumption) assumptionCells[cell] = 1;
    if (reason) for (const q of reason) if (tainted[q >> 1]) { tainted[cell] = 1; break; }
    tCell.push(cell);
    tVal.push(val);
    tReason.push(reason);
    unknowns--;
    ver++;
    lineVer[(cell / puz.width) | 0] = ver;
    lineVer[puz.height + (cell % puz.width)] = ver;
    lineHash[(cell / puz.width) | 0] ^= mixRow[val][cell];
    lineHash[puz.height + (cell % puz.width)] ^= mixCol[val][cell];
    lineHash2[(cell / puz.width) | 0] ^= mixRow2[val][cell];
    lineHash2[puz.height + (cell % puz.width)] ^= mixCol2[val][cell];
    enqueueLine((cell / puz.width) | 0);
    enqueueLine(puz.height + (cell % puz.width));
    // Nogood watches on the literal that just became true.
    const lit = litId(cell, val);
    const ws = watches[lit];
    let wcost = ws.length;
    for (let wi = 0; wi < ws.length; wi++) {
      const id = ws[wi];
      const ng = S.nogoods[id];
      const lits = ng.lits;
      if (lits.length === 1) { conflict = { seed: lits.slice() }; work.used += wcost; if (work.used > work.cap) throw BUDGET; return; }
      // Make lits[1] the other watched literal.
      if (lits[0] === lit) { lits[0] = lits[1]; lits[1] = lit; }
      const other = lits[0];
      if (litFalse(other)) continue; // nogood satisfied
      let moved = false;
      for (let k = 2; k < lits.length; k++) {
        wcost++;
        if (!litTrue(lits[k])) {
          lits[1] = lits[k];
          lits[k] = lit;
          watches[lits[1]].push(id);
          ws[wi] = ws[ws.length - 1];
          ws.pop();
          wi--;
          moved = true;
          break;
        }
      }
      if (moved) continue;
      if (litTrue(other)) { conflict = { seed: lits.slice() }; work.used += wcost; if (work.used > work.cap) throw BUDGET; return; }
      // Unit: force `other` false.
      const oc = other >> 1;
      const reason = [];
      for (const q of lits) if (q !== other) reason.push(q);
      wcost += lits.length;
      assign(oc, (other & 1) ? EMPTY : FILLED, reason);
      if (conflict) { work.used += wcost; if (work.used > work.cap) throw BUDGET; return; }
    }
    work.used += wcost;
    if (work.used > work.cap) throw BUDGET;
  }

  function propagateAll() {
    while (lineQueueHead < lineQueue.length) {
      const li = lineQueue[lineQueueHead++];
      inLineQ[li] = 0;
      lineDirty[li] = 0;
      const line = puz.lines[li];
      const cache = lineCache[li];
      const hash = lineHash[li];
      work.used += 8;
      let forced = null;
      let contra = false;
      const hit = cache.get(hash);
      // Two independent incremental hashes make a false hit negligible;
      // the second hash replaces an O(line length) snapshot comparison.
      if (hit && hit.h2 === lineHash2[li]) { forced = hit.forced; contra = hit.contra; }
      if (forced === null) {
        forced = [];
        const ok = solveLineAssignments(line, grid, forced, work);
        contra = !ok;
        if (cache.size >= LINE_CACHE_CAP) cache.delete(cache.keys().next().value);
        cache.set(hash, { h2: lineHash2[li], forced, contra });
      }
      if (contra) {
        const seed = [];
        for (let i = 0; i < line.cells.length; i++) {
          const idx = line.cells[i];
          if (grid[idx] !== UNKNOWN) seed.push(litId(idx, grid[idx]));
        }
        conflict = { seed };
        if (work.used > work.cap) throw BUDGET;
        return;
      }
      if (forced.length === 0) {
        if (work.used > work.cap) throw BUDGET;
        continue;
      }
      // Reason for each forced cell: the line-mates assigned before this
      // solve (they jointly force every cell this solve assigns).
      // Pre-scan: if every forced cell is already assigned its
      // forced value, the mates list is never needed.
      let needMates = false;
      for (let f = 0; f < forced.length; f += 2) {
        if (grid[forced[f]] !== forced[f + 1]) { needMates = true; break; }
      }
      if (!needMates) {
        if (work.used > work.cap) throw BUDGET;
        continue;
      }
      const mates = [];
      for (let i = 0; i < line.cells.length; i++) {
        const idx = line.cells[i];
        if (grid[idx] !== UNKNOWN) mates.push(litId(idx, grid[idx]));
      }
      for (let f = 0; f < forced.length; f += 2) {
        const idx = forced[f];
        if (grid[idx] !== UNKNOWN) {
          if (grid[idx] !== forced[f + 1]) { conflict = { seed: mates.concat(litId(idx, grid[idx])) }; return; }
          continue;
        }
        assign(idx, forced[f + 1], mates);
        if (conflict) return;
      }
      if (work.used > work.cap) throw BUDGET;
    }
    lineQueue.length = 0;
    lineQueueHead = 0;
  }

  function cancelTo(level, posOverride = -1) {
    // levelStart[k] is the trail length when level k began, so cancelling
    // to `level` pops back to the start of level + 1 — assignments made at
    // `level` itself (including level-0 assertions after a backjump) stay.
    // posOverride pops to an exact trail position instead (used to make
    // a nogood asserting when several decisions share one level).
    const target = posOverride >= 0 ? posOverride : level >= decisionLevel ? tCell.length : levelStart[level + 1];
    while (tCell.length > target) {
      const cell = tCell.pop();
      phase[cell] = tVal.pop();
      tReason.pop();
      grid[cell] = UNKNOWN;
      levelOf[cell] = -1;
      trailPos[cell] = -1;
      tainted[cell] = 0;
      unknowns++;
      ver++;
      lineVer[(cell / puz.width) | 0] = ver;
      lineVer[puz.height + (cell % puz.width)] = ver;
      lineHash[(cell / puz.width) | 0] ^= mixRow[phase[cell]][cell];
      lineHash[puz.height + (cell % puz.width)] ^= mixCol[phase[cell]][cell];
      lineHash2[(cell / puz.width) | 0] ^= mixRow2[phase[cell]][cell];
      lineHash2[puz.height + (cell % puz.width)] ^= mixCol2[phase[cell]][cell];
      work.used += 3;
    }
    levelStart.length = level + 1;
    decisionLevel = level;
    lineQueue.length = 0;
    lineQueueHead = 0;
    inLineQ.fill(0);
    conflict = null;
    // Lines left unsolved when a conflict interrupted propagation are
    // still dirty; requeue them so surviving assignments get checked.
    for (let li = 0; li < L; li++) if (lineDirty[li]) enqueueLine(li);
  }

  function newLevel() {
    decisionLevel++;
    levelStart[decisionLevel] = tCell.length;
  }

  // 1UIP conflict analysis: resolve the conflict's reasons until one
  // current-level literal remains. Returns {lits, backjumpLevel} where
  // lits[0] is the asserting literal (the assignment that must flip), or
  // null when the conflict is at level 0 with no asserting literal (the
  // assumptions, if any, are unsatisfiable).
  const seen = new Uint8Array(N);
  function analyze(seed) {
    const learnt = [];
    const seenList = [];
    let pathC = 0;
    let p = -1;
    let idx = tCell.length - 1;
    let reasonLits = seed;
    for (;;) {
      if (work.used > work.cap) throw BUDGET;
      const pending = [];
      for (const q of reasonLits) {
        work.used += 8;
        const cell = q >> 1;
        if (seen[cell]) continue;
        const lvl = levelOf[cell];
        const isDec = tReason[trailPos[cell]] === null;
        if (lvl === 0 && !isDec && !tainted[cell]) continue;
        seen[cell] = 1;
        seenList.push(cell);
        S.activity[cell] += S.bump;
        if (lvl === 0 && !isDec) {
          // Tainted level-0 implication: resolve through it so the
          // assumption literals behind it reach the nogood.
          for (const r of tReason[trailPos[cell]]) pending.push(r);
        } else if (lvl >= decisionLevel && decisionLevel > 0) pathC++;
        else learnt.push(q);
      }
      if (pending.length > 0) { reasonLits = pending; continue; }
      while (idx >= 0 && (!seen[tCell[idx]] || (levelOf[tCell[idx]] === 0 && tReason[trailPos[tCell[idx]]] !== null && tainted[tCell[idx]]))) idx--;
      if (idx < 0) {
        for (const c of seenList) seen[c] = 0;
        // The conflict closure exhausted the trail: the literals
        // collected are an unsatisfiable core (their assumption
        // literals are the blockers a caller can free to make
        // progress). Record it for core-guided freeing.
        S.lastCore = learnt.slice();
        return null;
      }
      p = tCell[idx];
      idx--;
      seen[p] = 0;
      pathC--;
      if (pathC <= 0) break;
      reasonLits = tReason[trailPos[p]];
      if (reasonLits === null) {
        // p is a decision but other current-level literals remain in
        // the conflict clause (assumption tiers put several decisions
        // on one level). A decision cannot be resolved away, so its
        // literal joins the nogood and resolution continues; stopping
        // here would drop the remaining literals and learn a clause
        // stronger than the conflict justifies.
        learnt.push(litId(p, grid[p]));
        reasonLits = [];
      }
    }
    learnt.push(litId(p, grid[p]));
    // Asserting literal first.
    const asserting = learnt.pop();
    learnt.unshift(asserting);
    for (const c of seenList) seen[c] = 0;
    return { lits: learnt, assertCell: p };
  }

  // Self-subsuming minimization: a learnt literal is redundant when every
  // literal in its reason closure is already in the nogood or implied by
  // the clues alone. Smaller nogoods prune far more.
  function minimizeLearnt(learnt) {
    // Line-mate reasons make raw learnt clauses huge (hundreds of
    // literals); minimization is what turns them into nogoods that
    // actually prune, so it runs well past the small-clause range.
    if (learnt.length <= 2 || learnt.length > 600) return learnt;
    minGen++;
    const gen = minGen;
    for (const q of learnt) minInStamp[q >> 1] = gen;
    let calls = 0;
    const redundant = (cell, depth) => {
      work.used += 8;
      if (++calls > 8000) return false;
      if (minMemoStamp[cell] === gen) return minMemoVal[cell] === 1;
      if (depth > 64) return false;
      const reason = tReason[trailPos[cell]];
      if (reason === null) { minMemoStamp[cell] = gen; minMemoVal[cell] = 0; return false; }
      let ok = true;
      for (const r of reason) {
        const rc = r >> 1;
        if (minInStamp[rc] === gen) continue;
        if (levelOf[rc] === 0 && tReason[trailPos[rc]] !== null && !tainted[rc]) continue;
        if (!redundant(rc, depth + 1)) { ok = false; break; }
      }
      minMemoStamp[cell] = gen;
      minMemoVal[cell] = ok ? 1 : 0;
      return ok;
    };
    const out = [learnt[0]];
    for (let i = 1; i < learnt.length; i++) {
      if (!redundant(learnt[i] >> 1, 0)) out.push(learnt[i]);
    }
    return out;
  }

  function learnAndBackjump() {
    if (work.used > work.cap) throw BUDGET;
    S.conflicts++;
    S.bump *= 1.05;
    if (S.bump > 1e100) {
      for (let i = 0; i < N; i++) S.activity[i] *= 1e-100;
      S.bump = 1;
    }
    const res = analyze(conflict.seed);
    conflict = null;
    if (!res) return false;
    const lits = minimizeLearnt(res.lits);
    // lits[0] is the UIP literal from conflict analysis. With one
    // decision per level it is the only current-level literal, so the
    // classic backjump to the second-highest level makes the nogood
    // asserting. Should another current-level literal ever appear
    // (several decisions sharing a level), fall back to popping the
    // trail to just before the last-assigned literal and asserting
    // that one instead.
    let assertCell = res.assertCell;
    let backjumpLevel = 0;
    if (lits.length > 1) {
      let maxI = 1;
      for (let i = 2; i < lits.length; i++) {
        if (levelOf[lits[i] >> 1] > levelOf[lits[maxI] >> 1]) maxI = i;
      }
      const tmp = lits[1];
      lits[1] = lits[maxI];
      lits[maxI] = tmp;
      backjumpLevel = levelOf[lits[1] >> 1];
    }
    // The classic level backjump is valid only when it actually pops
    // the asserting cell: cancelTo(backjumpLevel) keeps every
    // assignment at levels <= backjumpLevel, so the UIP must sit
    // strictly above it. A conflict whose seed carries no
    // current-level literal (the last decision was irrelevant to it)
    // yields a UIP at a lower level, possibly level with the
    // backjump target; taking the classic path then would leave the
    // asserting cell assigned, the assert would be skipped, and the
    // freshly learned nogood would sit violated but undetected
    // (watches fire on assignment, and nothing reassigns its
    // literals), silently corrupting every later state. The
    // trail-position path below handles those cases: it asserts the
    // last-assigned literal instead, which the pop always removes.
    const classic = backjumpLevel < levelOf[assertCell];
    if (!classic) {
      let assertIdx = 0;
      for (let i = 1; i < lits.length; i++) {
        const a = lits[i] >> 1;
        const b = lits[assertIdx] >> 1;
        if (levelOf[a] > levelOf[b] || (levelOf[a] === levelOf[b] && trailPos[a] > trailPos[b])) assertIdx = i;
      }
      const assertLit = lits[assertIdx];
      lits[assertIdx] = lits[0];
      lits[0] = assertLit;
      assertCell = assertLit >> 1;
      if (lits.length > 1) {
        let maxI = 1;
        for (let i = 2; i < lits.length; i++) {
          const a = lits[i] >> 1;
          const b = lits[maxI] >> 1;
          if (levelOf[a] > levelOf[b] || (levelOf[a] === levelOf[b] && trailPos[a] > trailPos[b])) maxI = i;
        }
        const tmp = lits[1];
        lits[1] = lits[maxI];
        lits[maxI] = tmp;
      }
    }
    if (lits.length > 1 || levelOf[assertCell] > 0 || tReason[trailPos[assertCell]] === null) {
      // LBD: distinct decision levels in the nogood — low-LBD ("glue")
      // nogoods are the ones worth keeping and restarting around.
      lbdGen++;
      let lbd = 0;
      for (const q of lits) {
        const lv = levelOf[q >> 1];
        if (lbdStamp[lv] !== lbdGen) { lbdStamp[lv] = lbdGen; lbd++; }
      }
      const id = S.nogoods.length;
      S.nogoods.push({ lits: Int32Array.from(lits), lbd });
      watches[lits[0]].push(id);
      if (lits.length > 1) watches[lits[1]].push(id);
      lbdQueue.push(lbd);
      if (lbdQueue.length > 50) lbdQueue.shift();
      lbdSum += lbd;
      lbdCount++;
      if (S.nogoods.length > 20000) pruneNogoods();
    }
    // Backjump: classic level-based when the nogood asserts that way,
    // else pop the trail to just before the asserting cell (every
    // other literal stays assigned, so its negation is forced).
    if (classic) cancelTo(backjumpLevel);
    else cancelTo(levelOf[assertCell], trailPos[assertCell]);
    // Asserting the negation of an assumption means the assumptions are
    // jointly unsatisfiable: keep the nogood, end the slice. In
    // as-decisions mode the flip is recorded instead, so later
    // decimation rounds can drop the refuted cell.
    if (assumptionMark[assertCell]) {
      // lits[0] is the refuted literal itself: bit 1 = FILLED refuted,
      // bit 2 = EMPTY refuted.
      state.refutedMask[assertCell] |= (lits[0] & 1) ? 1 : 2;
      if (state.refutedCount[assertCell] < 65535) state.refutedCount[assertCell]++;
    }
    if (assumptionCells[assertCell]) return false;
    // Assert the negation of the asserting literal.
    if (grid[assertCell] === UNKNOWN) {
      const reason = lits.slice(1);
      assign(assertCell, (lits[0] & 1) ? EMPTY : FILLED, reason);
    }
    return true;
  }

  function pruneNogoods() {
    const kept = S.nogoods.filter((ng) => (ng.lbd ?? 99) <= 6 || ng.lits.length <= 4);
    kept.sort((a, b) => (a.lbd ?? 99) - (b.lbd ?? 99) || a.lits.length - b.lits.length);
    S.nogoods = kept.slice(0, 10000);
    for (let i = 0; i < 2 * N; i++) watches[i].length = 0;
    for (let id = 0; id < S.nogoods.length; id++) {
      const ng = S.nogoods[id];
      watches[ng.lits[0]].push(id);
      if (ng.lits.length > 1) watches[ng.lits[1]].push(id);
    }
  }

  // Initial propagation from the clues alone, then assumptions. Plain
  // assumptions become level-0 decisions (their literals appear in learned
  // nogoods, keeping those nogoods valid for later slices). Guided
  // assumptions (a best partial grid) become ordinary decision levels: a
  // refuted assumption just teaches a nogood and the dive continues.
  // Load the proven base grid first (clue consequences committed by
  // earlier slices); watches fire during these assigns, so unit nogoods
  // force their cells before line propagation even starts.
  for (let i = 0; i < N; i++) if (state.grid[i] !== UNKNOWN && grid[i] === UNKNOWN) assign(i, state.grid[i], EMPTY_REASON);
  for (let li = 0; li < L; li++) enqueueLine(li);
  if (!conflict) propagateAll();
  if (conflict) return null;
  // Level-0 closure under clues + learned nogoods: cells forced here are
  // implied for every later slice, so local search can fix them too.
  state.dl0Grid = grid.slice();
  if (assumptions && assumptionsAsDecisions) {
    levelStart[0] = tCell.length;
    for (let i = 0; i < N; i++) if (assumptions[i] !== UNKNOWN) targetPhase[i] = assumptions[i];
    targetUnknowns = state.best.unknowns;
    const order = [];
    for (let i = 0; i < N; i++) if (assumptions[i] !== UNKNOWN && grid[i] === UNKNOWN) order.push(i);
    // Most-confident assumptions first, one decision level each:
    // textbook 1UIP needs a single decision per level for its
    // asserting backjump to be valid, and grouping assumptions into
    // shared levels silently breaks that invariant. Confidence order
    // still puts the most trusted assumptions at the lowest levels,
    // where refuting them costs the search the most work.
    if (state.bp) order.sort((a, b) => Math.abs(state.bp.belief[b]) - Math.abs(state.bp.belief[a]) || S.activity[b] - S.activity[a] || a - b);
    else order.sort((a, b) => S.activity[b] - S.activity[a] || a - b);
    // Batch loading: stack the assumption decisions (one level each,
    // as 1UIP requires) without propagating after every one, then
    // drain propagation once and resolve whatever conflicts surface.
    // Propagating per assumption costs a queue drain per cell for
    // the same final state; conflicts found during the drain are
    // learned and backjumped exactly as before, and loading resumes
    // with the assumptions still unassigned.
    let oi = 0;
    const loadBatch = () => {
      while (oi < order.length) {
        const i = order[oi++];
        if (grid[i] !== UNKNOWN) continue;
        assumptionMark[i] = 1;
        newLevel();
        assign(i, assumptions[i], null);
        if (conflict) return false;
        if (work.used > work.cap) throw BUDGET;
      }
      return true;
    };
    while (true) {
      const done = loadBatch();
      if (!conflict) propagateAll();
      while (conflict) {
        if (!learnAndBackjump()) return null;
        if (!conflict) propagateAll();
        if (work.used > work.cap) throw BUDGET;
      }
      if (done) break;
    }
  } else if (assumptions) {
    for (let i = 0; i < N; i++) {
      if (assumptions[i] === UNKNOWN) continue;
      if (grid[i] !== UNKNOWN) {
        if (grid[i] !== assumptions[i]) return null;
        continue;
      }
      assumptionMark[i] = 1;
      assign(i, assumptions[i], null, true);
      if (conflict) { learnAndBackjump(); return null; }
    }
    propagateAll();
    if (conflict) { learnAndBackjump(); return null; }
    // Level-0 assignments (initial propagation and assumptions) are
    // permanent: backjumping to level 0 must keep them.
    levelStart[0] = tCell.length;
  } else {
    levelStart[0] = tCell.length;
  }
  // Assumption loading can end on a learnAndBackjump whose assert
  // enqueued lines nobody has propagated yet; drain propagation (and
  // resolve any conflict it surfaces) before recording the entry
  // state, or the best partial and the BP run below would be built
  // on a grid whose contradictions are still sitting in the queue.
  if (!conflict) propagateAll();
  while (conflict) {
    if (!learnAndBackjump()) return null;
    if (!conflict) propagateAll();
    if (work.used > work.cap) throw BUDGET;
  }
  if (unknowns < state.best.unknowns) { state.best.grid = grid.slice(); state.best.unknowns = unknowns; }
  entryUnknowns = unknowns;

  // BP guidance for hard cores: beliefs recomputed here and at restarts
  // drive branching, probing order, and phase saving. Small puzzles keep
  // the plain v1 behavior (propagation and probing already finish them).
  let bpActive = false;
  let bpUnknownsAtRun = Infinity;
  if (entryUnknowns > 250) {
    // A fresh BP run costs ~10M work on the large band; on a short
    // slice that starves the search it was meant to guide. Reuse the
    // beliefs already computed (decimation ran BP on a close cousin
    // of this grid) when the slice cannot comfortably afford a run,
    // and soft-cap the run when it can.
    const remaining = work.cap - work.used;
    if (remaining > 30000000) {
      if (runBP(puz, state, grid, work, BP_MAX_ITERS, BP_DAMPING, false, work.used + Math.floor(remaining * 0.35))) {
        bpActive = true;
        bpUnknownsAtRun = unknowns;
        for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) phase[i] = state.bp.val[i];
      }
    } else if (state.bp && state.bp.runs > 0) {
      bpActive = true;
      bpUnknownsAtRun = unknowns;
      for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) phase[i] = state.bp.val[i];
    }
  }

  const lineUnknowns = new Int32Array(L);
  const refreshLineUnknowns = () => {
    for (const line of puz.lines) {
      let u = 0;
      for (let i = 0; i < line.cells.length; i++) if (grid[line.cells[i]] === UNKNOWN) u++;
      lineUnknowns[line.id] = u;
    }
  };
  const tieOf = (line, s) => (s === 0 ? line.id : ((Math.imul(line.id + 1, 2654435761) + Math.imul(s, 40503)) >>> 0) % 1000003);
  const tieOf2 = (cell, s) => (s === 0 ? cell : ((Math.imul(cell + 1, 2654435761) + Math.imul(s, 40503)) >>> 0) % 1000003);

  let restartIdx = 0;
  let conflictsAtRestart = S.conflicts;
  let probeStallRounds = 0;
  const RESTART_CONFLICTS = 100;
  let rng = mulberry32((state.seedBase + Math.imul(salt + 1, 0x9e3779b9)) >>> 0);

  // Probing: try both values of the most constrained unknown cells, in
  // passes while forcing keeps coming. A contradiction learns a nogood and
  // forces the other value; cells both probes imply identically are
  // forced. Cells whose lines have not changed since their last probe in
  // this phase are skipped. Returns branch-cell gains for the caller.
  function probingPhase(saltNow) {
    let forcedAny = false;
    let forcedCount = 0;
    let branchCell = -1;
    let branchScore = -1;
    let branchGainF = 0;
    let branchGainE = 0;
    probedCells.length = 0;
    const phaseWork0 = work.used;
    // Endgame cores get full probing: every unknown cell probed both
    // ways, iterated to a fixed point. Capped probing is right while
    // thousands of cells are open, but on a few-hundred-cell core the
    // intersections and failed literals are exactly what closes it.
    const endgameProbe = unknowns < 900;
    const phaseWorkCap = opts.probeWorkCap ?? (endgameProbe ? Infinity : unknowns < 300 ? Infinity : entryUnknowns < 2500 ? 8000000 : 4000000);
    const probeCap = endgameProbe ? 100000 : decisionLevel === 0 || unknowns < 300 ? 2000 : (unknowns > 2500 ? 400 : unknowns > 1200 ? 700 : 1400);
    for (let pass = 0; pass < (endgameProbe ? 12 : 8); pass++) {
      const passStartUnk = unknowns;
      refreshLineUnknowns();
      // Only cells whose lines changed since their last probe can force
      // anything new; filtering them out before the sort keeps the same
      // probe order at a fraction of the cost.
      const order = [];
      for (let cell = 0; cell < N; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const rowLine = (cell / puz.width) | 0;
        const colLine = puz.height + (cell % puz.width);
        if (lineVer[rowLine] <= cellStamp[cell] && lineVer[colLine] <= cellStamp[cell]) continue;
        order.push(cell);
      }
      // One Float64 sort key per cell (belief, then constraint key, then
      // clamped activity): the comparator becomes a single subtraction.
      for (const cell of order) {
        const r = lineUnknowns[(cell / puz.width) | 0];
        const c = lineUnknowns[puz.height + (cell % puz.width)];
        const ka = Math.min(r, c) * 1024 + r + c;
        kaArr[cell] = (bpActive ? -Math.abs(state.bp.belief[cell]) * 1099511627776 : 0)
          + ka * 1048576 - Math.min(S.activity[cell], 1048575);
      }
      order.sort((a, b) => kaArr[a] - kaArr[b] || tieOf2(a, saltNow) - tieOf2(b, saltNow));
      let forcedThisPass = 0;
      let probed = 0;
      branchCell = -1;
      branchScore = -1;
      for (const cell of order) {
        if (grid[cell] !== UNKNOWN) continue;
        const rowLine = (cell / puz.width) | 0;
        const colLine = puz.height + (cell % puz.width);
        if (lineVer[rowLine] <= cellStamp[cell] && lineVer[colLine] <= cellStamp[cell]) continue;
        if (probed >= probeCap) break;
        if (work.used - phaseWork0 > phaseWorkCap) break;
        probed++;
        const implied = [null, null];
        const gains = [0, 0];
        let contradicted = false;
        const probeBaseLevel = decisionLevel;
        for (let vi = 0; vi < 2; vi++) {
          const v = vi === 0 ? FILLED : EMPTY;
          const savedLevel = decisionLevel;
          newLevel();
          const trailBefore = tCell.length;
          assign(cell, v, null);
          if (!conflict) propagateAll();
          if (conflict) {
            const ok = learnAndBackjump();
            contradicted = true;
            forcedAny = true;
            forcedCount++;
            forcedThisPass++;
            if (!ok) return { forcedAny, forcedCount, dead: true, branchCell, branchGainF, branchGainE };
            break;
          }
          const set = [];
          for (let t = trailBefore + 1; t < tCell.length; t++) set.push(tCell[t], tVal[t]);
          implied[vi] = set;
          gains[vi] = set.length / 2 + 1;
          cancelTo(savedLevel);
          if (work.used > work.cap) throw BUDGET;
        }
        if (contradicted) continue;
        // Intersection forcing: a cell implied by both probe values is
        // implied by the current assignments alone. Install it as a
        // true implication whose reason is the union of the two
        // branches' dependency leaves (decisions and assumptions the
        // implication ultimately rests on), minus the probed cell
        // itself. Installing it as a bare decision instead would let
        // backjumps discard it and pollute every nogood that touches
        // it with a pseudo-decision literal; with a real reason,
        // conflict analysis resolves through it and it survives any
        // backjump that keeps its reason. The branches are re-run to
        // read the implication graphs (propagation is deterministic,
        // so they reproduce exactly), which costs extra work only
        // when an intersection actually exists.
        const inE = new Map();
        for (let t = 0; t < implied[1].length; t += 2) inE.set(implied[1][t], implied[1][t + 1]);
        const cand = [];
        for (let t = 0; t < implied[0].length; t += 2) {
          const idx = implied[0][t];
          if (inE.get(idx) === implied[0][t + 1] && grid[idx] === UNKNOWN) cand.push(idx, implied[0][t + 1]);
        }
        let forcedHere = false;
        if (cand.length > 0) {
          const leavesOf = (root) => {
            clGen++;
            const leaves = [];
            const leafSet = new Set();
            const stack = [root];
            let visited = 0;
            while (stack.length > 0) {
              const c = stack.pop();
              if (clStamp[c] === clGen) continue;
              clStamp[c] = clGen;
              if (++visited > 4000) return null;
              const tp = trailPos[c];
              if (tp < 0) return null;
              const reason = tReason[tp];
              if (reason === null) {
                if (c === root) return null;
                const lit = litId(c, grid[c]);
                if (!leafSet.has(lit)) { leafSet.add(lit); leaves.push(lit); }
              } else if (levelOf[c] === 0 && !tainted[c] && c !== root) {
                continue; // clue consequence: no leaf needed
              } else {
                for (const q of reason) stack.push(q >> 1);
              }
              if (leaves.length > 256) return null;
            }
            work.used += visited * 4;
            return leaves;
          };
          const reasonOf = new Map();
          let bail = false;
          for (let vi = 0; vi < 2 && !bail; vi++) {
            const v = vi === 0 ? FILLED : EMPTY;
            const savedLevel = decisionLevel;
            newLevel();
            assign(cell, v, null);
            if (!conflict) propagateAll();
            if (conflict) {
              // Cannot happen (the first run of this branch was clean),
              // but route it through learning if it ever does.
              const ok = learnAndBackjump();
              forcedAny = true;
              forcedCount++;
              forcedThisPass++;
              if (!ok) return { forcedAny, forcedCount, dead: true, branchCell, branchGainF, branchGainE };
              bail = true;
              break;
            }
            for (let t = 0; t < cand.length; t += 2) {
              const idx = cand[t];
              if (grid[idx] !== cand[t + 1]) continue;
              const leaves = leavesOf(idx);
              if (leaves === null) { reasonOf.set(idx, null); continue; }
              const prev = reasonOf.get(idx);
              if (prev === null) continue;
              if (prev === undefined) reasonOf.set(idx, leaves);
              else {
                const merged = prev.slice();
                const seenL = new Set(prev);
                for (const q of leaves) if (!seenL.has(q)) { seenL.add(q); merged.push(q); }
                reasonOf.set(idx, merged.length > 256 ? null : merged);
              }
            }
            cancelTo(savedLevel);
            if (work.used > work.cap) throw BUDGET;
          }
          if (!bail) {
            for (let t = 0; t < cand.length; t += 2) {
              const idx = cand[t];
              const val = cand[t + 1];
              if (grid[idx] !== UNKNOWN) continue;
              const raw = reasonOf.get(idx);
              const reason = raw ? raw.filter((q) => (q >> 1) !== cell && (q >> 1) !== idx) : null;
              if (reason && reason.length <= 256) {
                assign(idx, val, reason);
              } else {
                // Dependency closure too large to be useful: fall back
                // to a decision level of its own (sound, just weaker).
                newLevel();
                assign(idx, val, null);
              }
              if (probeBaseLevel === 0 && level0Clean) probeProven.push(idx, val);
              forcedHere = true;
              if (!conflict) propagateAll();
              if (conflict) {
                const ok = learnAndBackjump();
                forcedAny = true;
                forcedCount++;
                forcedThisPass++;
                if (!ok) return { forcedAny, forcedCount, dead: true, branchCell, branchGainF, branchGainE };
                break;
              }
              if (work.used > work.cap) throw BUDGET;
            }
          }
        }
        if (forcedHere) {
          forcedAny = true;
          forcedCount++;
          forcedThisPass++;
          continue;
        }
        cellStamp[cell] = ver;
        gainF[cell] = gains[0];
        gainE[cell] = gains[1];
        probedCells.push(cell);
        const score = Math.min(gains[0], gains[1]) * 8192 + gains[0] + gains[1] + S.activity[cell];
        if (score > branchScore) {
          branchScore = score;
          branchCell = cell;
          branchGainF = gains[0];
          branchGainE = gains[1];
        }
      }
      if (unknowns === 0) break;
      if (forcedThisPass <= Math.max(2, (probed / 80) | 0)) break;
    }
    return { forcedAny, forcedCount, dead: false, branchCell, branchGainF, branchGainE };
  }

  // Nested probing: when ordinary probing stalls at the frontier, take the
  // strongest branch candidates and probe one level deeper — under each
  // candidate value, probe the most constrained cells again. A cell that
  // contradicts both ways under a candidate value refutes that value, and
  // the ordinary conflict machinery learns the nogood. Returns 'dead' when
  // the search is exhausted, 'forced' when a value was refuted or cells
  // were forced, else 'none'.
  function nestedProbingPhase(probeInfo) {
    // Endgame cores need depth: joint contradictions that single-cell
    // probing cannot see surface only when a candidate value is probed
    // again underneath. Wider and deeper here, cheap elsewhere.
    const deep = unknowns < 900;
    const candCap = deep ? 24 : 6;
    const miniCapMax = deep ? 200 : 40;
    const workCapPhase = deep ? 120000000 : 24000000;
    const candidates = [];
    const seenCand = new Set();
    if (probeInfo.branchCell >= 0 && grid[probeInfo.branchCell] === UNKNOWN) {
      candidates.push(probeInfo.branchCell);
      seenCand.add(probeInfo.branchCell);
    }
    const byGain = probedCells
      .filter((i) => grid[i] === UNKNOWN && !seenCand.has(i))
      .sort((a, b) => Math.min(gainF[b], gainE[b]) - Math.min(gainF[a], gainE[a]) || a - b);
    for (const i of byGain) {
      if (candidates.length >= candCap) break;
      candidates.push(i);
      seenCand.add(i);
    }
    if (candidates.length === 0) return 'none';
    const phaseWork0 = work.used;
    for (const cell of candidates) {
      if (grid[cell] !== UNKNOWN) continue;
      for (let vi = 0; vi < 2; vi++) {
        const v = vi === 0 ? FILLED : EMPTY;
        const savedLevel = decisionLevel;
        newLevel();
        assign(cell, v, null);
        if (!conflict) propagateAll();
        if (conflict) {
          if (!learnAndBackjump()) return 'dead';
          return 'forced';
        }
        // Mini-probing under this candidate value.
        refreshLineUnknowns();
        const order = [];
        for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) order.push(i);
        order.sort((a, b) => {
          const ra = lineUnknowns[(a / puz.width) | 0];
          const ca = lineUnknowns[puz.height + (a % puz.width)];
          const rb = lineUnknowns[(b / puz.width) | 0];
          const cb = lineUnknowns[puz.height + (b % puz.width)];
          return Math.min(ra, ca) - Math.min(rb, cb) || S.activity[b] - S.activity[a] || a - b;
        });
        let refuter = -1;
        const miniCap = Math.min(order.length, miniCapMax);
        for (let oi = 0; oi < miniCap && refuter < 0; oi++) {
          const y = order[oi];
          if (grid[y] !== UNKNOWN) continue;
          let bothBad = true;
          for (let wi = 0; wi < 2; wi++) {
            const w = wi === 0 ? FILLED : EMPTY;
            const lvl = decisionLevel;
            newLevel();
            assign(y, w, null);
            if (!conflict) propagateAll();
            const bad = !!conflict;
            if (conflict) conflict = null;
            cancelTo(lvl);
            if (!bad) { bothBad = false; break; }
          }
          if (bothBad) refuter = y;
          if (work.used - phaseWork0 > workCapPhase) break;
        }
        if (refuter >= 0) {
          // Drive the refutation through the learning machinery: Y=F
          // conflicts (learns), then Y=E conflicts (learns X's negation).
          newLevel();
          assign(refuter, FILLED, null);
          if (!conflict) propagateAll();
          if (conflict) {
            if (!learnAndBackjump()) return 'dead';
          }
          if (grid[refuter] === UNKNOWN) {
            newLevel();
            assign(refuter, EMPTY, null);
            if (!conflict) propagateAll();
            if (conflict) {
              if (!learnAndBackjump()) return 'dead';
            }
          }
          if (decisionLevel < savedLevel) return 'forced';
          cancelTo(savedLevel);
          // The candidate value is refuted: force the other value.
          if (grid[cell] === UNKNOWN) {
            newLevel();
            assign(cell, v === FILLED ? EMPTY : FILLED, null);
            if (!conflict) propagateAll();
            if (conflict) {
              if (!learnAndBackjump()) return 'dead';
            }
          }
          return 'forced';
        }
        cancelTo(savedLevel);
        if (work.used - phaseWork0 > workCapPhase) return 'none';
        if (work.used > work.cap) throw BUDGET;
      }
    }
    return 'none';
  }

  // Choose and apply one branching decision. Returns false when the search
  // is dead (level-0 conflict with nothing assertable). Branching focuses
  // on the smallest independent component of unknown cells: lines with at
  // least two unknowns link their cells, so each component can be solved
  // without touching the others.
  function branchDecision(saltNow, probeInfo) {
    refreshLineUnknowns();
    // The focus component is cached across decisions: assignments only
    // shrink it, so recompute components only when it is exhausted or
    // mostly solved. A stale focus is still a sound branching
    // restriction — components are independent, and branching inside a
    // union of them just postpones the split.
    let focusLeft = 0;
    for (const i of focusCells) if (grid[i] === UNKNOWN) focusLeft++;
    if (focusLeft === 0 || focusLeft * 4 < focusCells.length) {
      const parent = new Int32Array(N).fill(-1);
      const find = (a) => {
        let root = a;
        while (parent[root] !== root) root = parent[root];
        while (parent[a] !== root) { const nxt = parent[a]; parent[a] = root; a = nxt; }
        return root;
      };
      for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) parent[i] = i;
      for (const line of puz.lines) {
        if (lineUnknowns[line.id] < 2) continue;
        let first = -1;
        for (let i = 0; i < line.cells.length; i++) {
          const idx = line.cells[i];
          if (grid[idx] !== UNKNOWN) continue;
          if (first < 0) first = idx;
          else {
            const ra = find(first);
            const rb = find(idx);
            if (ra !== rb) parent[rb] = ra;
          }
        }
      }
      const compSize = new Map();
      for (let i = 0; i < N; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const r = find(i);
        compSize.set(r, (compSize.get(r) ?? 0) + 1);
      }
      let focusRoot = -1;
      let focusSize = Infinity;
      for (const [r, sz] of compSize) {
        if (sz < focusSize || (sz === focusSize && r < focusRoot)) { focusSize = sz; focusRoot = r; }
      }
      focusGen++;
      focusCells = [];
      if (focusRoot >= 0) {
        for (let i = 0; i < N; i++) {
          if (grid[i] === UNKNOWN && find(i) === focusRoot) {
            focusMark[i] = focusGen;
            focusCells.push(i);
          }
        }
      }
    }
    const inFocus = (idx) => focusMark[idx] === focusGen && grid[idx] === UNKNOWN;
    const candidates = [];
    for (const line of puz.lines) {
      if (lineUnknowns[line.id] < 2) continue;
      let touches = false;
      for (let i = 0; i < line.cells.length; i++) if (inFocus(line.cells[i])) { touches = true; break; }
      if (touches) candidates.push(line);
    }
    candidates.sort((a, b) => lineUnknowns[a.id] - lineUnknowns[b.id] || tieOf(a, saltNow) - tieOf(b, saltNow));
    let line = null;
    let completions = null;
    let exactCount = Infinity;
    let exactKey = Infinity;
    let exactLine = null;
    for (let ci = 0; ci < candidates.length && ci < 20; ci++) {
      const cnt = countCompletions(candidates[ci], grid, 512, work);
      const key = cnt * 1000004 + tieOf(candidates[ci], saltNow);
      if (key < exactKey) { exactKey = key; exactCount = cnt; exactLine = candidates[ci]; }
      if (exactCount <= 32) break;
      if (work.used > work.cap) throw BUDGET;
    }
    if (exactLine && exactCount <= (unknowns < 600 ? 512 : 64)) {
      line = exactLine;
      completions = enumerateCompletions(line, grid, 512, work);
      const unknownCells = [];
      for (let i = 0; i < line.cells.length; i++) if (grid[line.cells[i]] === UNKNOWN) unknownCells.push(line.cells[i]);
      const scored = completions.map((vals) => {
        let agree = 0;
        if (hint) for (let j = 0; j < vals.length; j++) if (vals[j] === hint[unknownCells[j]]) agree++;
        return { vals, agree };
      });
      scored.sort((a, b) => {
        if (a.agree !== b.agree) return b.agree - a.agree;
        for (let j = 0; j < a.vals.length; j++) if (a.vals[j] !== b.vals[j]) return a.vals[j] - b.vals[j];
        return 0;
      });
      completions = scored.map((s) => s.vals);
    } else if (hint) {
      const scored = [];
      for (let ci = 0; ci < candidates.length && ci < 24; ci++) {
        const mc = minCostTable(candidates[ci], grid, hint, work);
        if (mc) scored.push({ line: candidates[ci], mc, minCost: mc[0], u: lineUnknowns[candidates[ci].id] });
        if (work.used > work.cap) throw BUDGET;
      }
      scored.sort((a, b) => a.minCost - b.minCost || b.u - a.u || tieOf(a.line, saltNow) - tieOf(b.line, saltNow));
      const BOUNDS = decisionLevel <= 3 ? [3, 6, 10, 16, 24] : [3, 6, 10];
      for (const bound of BOUNDS) {
        let pick = null;
        let pickKey = Infinity;
        for (const s of scored) {
          if (s.minCost > bound) continue;
          const { list, truncated } = enumerateBounded(s.line, grid, hint, s.mc, bound, 48, work);
          if (truncated || list.length === 0) continue;
          const key = list.length * 1000004 + tieOf(s.line, saltNow);
          if (key < pickKey) { pickKey = key; pick = { s, list }; }
          if (work.used > work.cap) throw BUDGET;
        }
        if (pick) {
          line = pick.s.line;
          completions = pick.list.map((e) => e.vals);
          break;
        }
      }
    }
    if (line && completions && completions.length > 0) {
      const unknownCells = [];
      for (let i = 0; i < line.cells.length; i++) if (grid[line.cells[i]] === UNKNOWN) unknownCells.push(line.cells[i]);
      // Lookahead: try the cheapest completions (one decision level per
      // cell, so conflict analysis stays sound) and keep the one that
      // determines the most cells. Conflicts learn nogoods and disqualify
      // the completion.
      const applyCompletion = (vals) => {
        for (let j = 0; j < vals.length; j++) {
          const idx = unknownCells[j];
          if (grid[idx] !== UNKNOWN) {
            if (grid[idx] !== vals[j]) return false;
            continue;
          }
          newLevel();
          assign(idx, vals[j], null);
          if (!conflict) propagateAll();
          if (conflict) return false;
        }
        return true;
      };
      let bestVals = null;
      let bestLeft = Infinity;
      const lookCount = Math.min(completions.length, 8);
      for (let i = 0; i < lookCount; i++) {
        propagateAll();
        if (conflict) {
          const ok = learnAndBackjump();
          if (!ok) return false;
          return true;
        }
        const savedLevel = decisionLevel;
        const valid = applyCompletion(completions[i]);
        if (conflict) {
          const ok = learnAndBackjump();
          if (!ok) return false;
          if (decisionLevel < savedLevel) return true; // backjumped past us: re-enter main loop
          continue;
        }
        if (!valid) { cancelTo(savedLevel); continue; }
        if (unknowns < bestLeft) { bestLeft = unknowns; bestVals = completions[i]; }
        cancelTo(savedLevel);
        if (work.used > work.cap) throw BUDGET;
      }
      const vals = bestVals ?? completions[0];
      applyCompletion(vals);
      if (conflict) return learnAndBackjump();
      return true;
    }
    // Cell branching: with BP beliefs, branch on the most confident
    // unknown cell in the focus component (activity and probing gains
    // break ties) and take the belief's value — confident cells are
    // right ~99% of the time, so the dive goes deep and propagation
    // strengthens as the grid fills. Without BP, the most active cell
    // (VSIDS) with the probing winner as a strong contender; phase
    // saving picks the value. In the endgame (few unknowns left) the
    // probing winner with the hint value is the most reliable guide.
    let cell = -1;
    let endgame = false;
    if (unknowns < 900 && probeInfo.branchCell >= 0 && grid[probeInfo.branchCell] === UNKNOWN) {
      cell = probeInfo.branchCell;
      endgame = true;
    }
    if (cell < 0 && bpActive) {
      let bestScore = -1;
      for (let i = 0; i < N; i++) {
        if (!inFocus(i)) continue;
        const sc = Math.abs(state.bp.belief[i]) * 8192 + Math.min(S.activity[i], 4095) + (i === probeInfo.branchCell ? 4096 : 0);
        if (sc > bestScore) { bestScore = sc; cell = i; }
      }
    }
    if (cell < 0 && rng() < 0.02) {
      const unknownsList = [];
      for (let i = 0; i < N; i++) if (inFocus(i)) unknownsList.push(i);
      if (unknownsList.length > 0) cell = unknownsList[(rng() * unknownsList.length) | 0];
    }
    if (cell < 0) {
      let cellScore = -1;
      for (let i = 0; i < N; i++) {
        if (!inFocus(i)) continue;
        let sc = S.activity[i];
        if (i === probeInfo.branchCell) sc += probeInfo.branchGainF + probeInfo.branchGainE;
        if (sc > cellScore) { cellScore = sc; cell = i; }
      }
      // Lookahead gains from this phase's probes are a strong branching
      // signal: prefer the probed cell whose weaker side still forces the
      // most, unless activity strongly disagrees.
      let gainCell = -1;
      let gainScore = -1;
      for (const i of probedCells) {
        if (!inFocus(i)) continue;
        const sc = Math.min(gainF[i], gainE[i]) * 100000 + gainF[i] + gainE[i];
        if (sc > gainScore) { gainScore = sc; gainCell = i; }
      }
      if (gainCell >= 0 && Math.min(gainF[gainCell], gainE[gainCell]) >= 3) cell = gainCell;
    }
    if (cell < 0) return true;
    const v = bpActive && state.bp.belief[cell] !== 0 ? state.bp.val[cell]
      : endgame && hint ? hint[cell]
      : (targetPhase[cell] !== UNKNOWN ? targetPhase[cell] : (phase[cell] !== UNKNOWN ? phase[cell] : (hint ? hint[cell] : FILLED)));
    newLevel();
    assign(cell, v, null);
    if (!conflict) propagateAll();
    if (conflict) return learnAndBackjump();
    return true;
  }

  while (true) {
    if (work.used > work.cap) throw BUDGET;
    if (unknowns <= 0) {
      // Final check: every line must actually be satisfied before this
      // grid counts as a solution.
      for (let li = 0; li < L; li++) enqueueLine(li);
      propagateAll();
      if (!conflict) return grid;
      if (!learnAndBackjump()) return null;
      continue;
    }
    // Record the best grid and target phases only for consistent partial
    // assignments (propagation drained, no pending conflict).
    if (!conflict && lineQueueHead >= lineQueue.length) {
      if (unknowns < state.best.unknowns) { state.best.grid = grid.slice(); state.best.unknowns = unknowns; }
      if (unknowns < targetUnknowns) {
        targetUnknowns = unknowns;
        for (let i = 0; i < N; i++) if (grid[i] !== UNKNOWN) targetPhase[i] = grid[i];
      }
    }
    const saltNow = salt * 131 + restartIdx;
    const unkBeforeProbe = unknowns;
    const probeInfo = opts.noProbe
      ? { forcedAny: false, forcedCount: 0, dead: false, branchCell: -1, branchGainF: 0, branchGainE: 0 }
      : probingPhase(saltNow);
    if (probeInfo.dead) return null;
    if (unknowns <= 0) continue;
    if (!conflict && lineQueueHead >= lineQueue.length && unknowns < state.best.unknowns) { state.best.grid = grid.slice(); state.best.unknowns = unknowns; }
    // Probing that learns conflicts but leaves the unknown count where
    // it started is cycling: its forces were undone by its own
    // backjumps. A net decrease earns another probing round, and one
    // grace round is allowed (a phase can learn nogoods that only pay
    // off on the next dive); after that, fall through to branching and
    // restarts, which is how the search escapes the cycle.
    if (probeInfo.forcedAny && unknowns < unkBeforeProbe) { probeStallRounds = 0; continue; }
    if (probeInfo.forcedAny && probeStallRounds < 1) { probeStallRounds++; continue; }
    probeStallRounds = 0;
    if (!opts.noProbe && (unknowns > 600 || unknowns < 900)) {
      const nested = nestedProbingPhase(probeInfo);
      if (nested === 'dead') return null;
      if (nested === 'forced') continue;
    }
    if (!branchDecision(saltNow, probeInfo)) return null;
    // Glucose-style restart: when recent nogoods span many more decision
    // levels than average, the search is wandering — restart and let the
    // learned nogoods guide a fresh dive. Luby caps the interval.
    const sinceRestart = S.conflicts - conflictsAtRestart;
    let doRestart = sinceRestart >= RESTART_CONFLICTS * luby(restartIdx + 1) * 4;
    if (!doRestart && sinceRestart >= 100 && lbdQueue.length >= 50 && lbdCount > 0) {
      let recent = 0;
      for (const v of lbdQueue) recent += v;
      if (recent / lbdQueue.length > 1.2 * (lbdSum / lbdCount)) doRestart = true;
    }
    if (doRestart) {
      cancelTo(0);
      propagateAll();
      if (conflict) {
        if (!learnAndBackjump()) return null;
      }
      restartIdx++;
      conflictsAtRestart = S.conflicts;
      rng = mulberry32((state.seedBase + Math.imul(salt * 131 + restartIdx + 1, 0x9e3779b9)) >>> 0);
      // Refresh beliefs on the post-restart level-0 grid: learned nogoods
      // have forced new cells since the last run, so beliefs sharpen.
      // Recomputing every restart would let BP eat the slice; refresh
      // when the grid has moved materially or every other restart.
      if (bpActive && work.cap - work.used > 25000000 && (restartIdx % 2 === 1 || unknowns < bpUnknownsAtRun * 0.85)) {
        if (runBP(puz, state, grid, work, BP_MAX_ITERS, BP_DAMPING, false, work.used + Math.floor((work.cap - work.used) * 0.3))) bpUnknownsAtRun = unknowns;
      }
    }
  }
}

// Minimum-flip costs for one line under the current complete grid: line.cost
// is the fewest cell flips that would satisfy the clue; Fcost[i]/Ecost[i]
// are the fewest flips with cell i ending FILLED/EMPTY. Fixed cells may not
// flip. Used by local search.
function lineCosts(line, grid, fixed, work) {
  const { cells, onF, onE, accept, nStates, costF, costB, Fcost, Ecost, active, activeLen, lcState, lcFixed } = line;
  const n = cells.length;
  // Incremental recompute: forward rows before the first changed
  // cell keep their values; the backward pass stops once a row
  // reproduces its previous values. The work charge stays the
  // full-recompute charge so budgets and trajectories are
  // unchanged — only the real CPU cost drops.
  let fd = 0;
  if (line.lcValid) {
    fd = n;
    for (let i = 0; i < n; i++) {
      const idx = cells[i];
      if (grid[idx] !== lcState[i] || fixed[idx] !== lcFixed[i]) { fd = i; break; }
    }
    if (fd === n) { work.used += line.lcCharge; return; }
    for (let i = fd + 1; i <= n; i++) {
      const base = i * nStates;
      for (let q = 0; q < activeLen[i]; q++) {
        const s = active[base + q];
        costF[base + s] = INF;
        costB[base + s] = INF;
      }
      activeLen[i] = 0;
    }
  } else {
    for (let i = 0; i <= n; i++) {
      const base = i * nStates;
      for (let q = 0; q < activeLen[i]; q++) {
        const s = active[base + q];
        costF[base + s] = INF;
        costB[base + s] = INF;
      }
    }
    activeLen.fill(0);
    costF[0] = 0;
    active[0] = 0;
    activeLen[0] = 1;
  }
  for (let i = fd; i < n; i++) {
    const idx = cells[i];
    const a = grid[idx];
    const fx = fixed[idx];
    const fi = i * nStates;
    const fj = (i + 1) * nStates;
    const ai = i * nStates;
    const aj = (i + 1) * nStates;
    let nextLen = 0;
    for (let q = 0; q < activeLen[i]; q++) {
      const s = active[ai + q];
      const base = costF[fi + s];
      if (!fx || a === FILLED) {
        const t = onF[s];
        if (t >= 0) {
          const v = base + (a === FILLED ? 0 : 1);
          if (v < costF[fj + t]) { if (costF[fj + t] >= INF) active[aj + nextLen++] = t; costF[fj + t] = v; }
        }
      }
      if (!fx || a === EMPTY) {
        const t = onE[s];
        if (t >= 0) {
          const v = base + (a === EMPTY ? 0 : 1);
          if (v < costF[fj + t]) { if (costF[fj + t] >= INF) active[aj + nextLen++] = t; costF[fj + t] = v; }
        }
      }
    }
    activeLen[i + 1] = nextLen;
  }
  const bn = n * nStates;
  let cost = INF;
  for (let q = 0; q < activeLen[n]; q++) {
    const s = active[bn + q];
    if (accept[s]) { costB[bn + s] = 0; if (costF[bn + s] < cost) cost = costF[bn + s]; }
  }
  let minChangedRow = n;
  for (let i = n - 1; i >= 0; i--) {
    const idx = cells[i];
    const a = grid[idx];
    const fx = fixed[idx];
    const bi = i * nStates;
    const bj = (i + 1) * nStates;
    const ai = i * nStates;
    let rowChanged = i > fd;
    for (let q = 0; q < activeLen[i]; q++) {
      const s = active[ai + q];
      let best = INF;
      if (!fx || a === FILLED) {
        const t = onF[s];
        if (t >= 0 && costB[bj + t] < INF) best = Math.min(best, (a === FILLED ? 0 : 1) + costB[bj + t]);
      }
      if (!fx || a === EMPTY) {
        const t = onE[s];
        if (t >= 0 && costB[bj + t] < INF) best = Math.min(best, (a === EMPTY ? 0 : 1) + costB[bj + t]);
      }
      if (costB[bi + s] !== best) rowChanged = true;
      costB[bi + s] = best;
    }
    if (rowChanged) minChangedRow = i;
    else if (i <= fd) break;
  }
  const feStart = Math.max(0, Math.min(fd, minChangedRow - 1));
  for (let i = feStart; i < n; i++) {
    const idx = cells[i];
    const a = grid[idx];
    const fx = fixed[idx];
    const fi = i * nStates;
    const bj = (i + 1) * nStates;
    const ai = i * nStates;
    let fc = INF;
    let ec = INF;
    for (let q = 0; q < activeLen[i]; q++) {
      const s = active[ai + q];
      const base = costF[fi + s];
      if (!fx || a === FILLED) {
        const t = onF[s];
        if (t >= 0 && costB[bj + t] < INF) fc = Math.min(fc, base + (a === FILLED ? 0 : 1) + costB[bj + t]);
      }
      if (!fx || a === EMPTY) {
        const t = onE[s];
        if (t >= 0 && costB[bj + t] < INF) ec = Math.min(ec, base + (a === EMPTY ? 0 : 1) + costB[bj + t]);
      }
    }
    Fcost[i] = fc;
    Ecost[i] = ec;
  }
  line.cost = cost;
  let sumActive = 0;
  for (let i = 0; i < n; i++) sumActive += activeLen[i];
  line.lcCharge = sumActive * 4 + n * 2;
  work.used += line.lcCharge;
  for (let i = 0; i < n; i++) { lcState[i] = grid[cells[i]]; lcFixed[i] = fixed[cells[i]]; }
  line.lcValid = true;
}

// Change in a line's minimum-flip cost if the cell at position i (currently
// value a) flips.
function flipDelta(line, i, a) {
  const fc = line.Fcost[i];
  const ec = line.Ecost[i];
  const cur = Math.min(fc, ec);
  const nxt = a === FILLED ? Math.min(ec - 1, fc + 1) : Math.min(fc - 1, ec + 1);
  return nxt - cur;
}

// Large-neighbourhood move: replace a whole line by the completion that
// minimises the weighted cost change (the line's own cost drops to zero;
// each changed cell moves its crossing line by that line's exact flip
// delta, and crossing lines are independent because the line meets each
// once). Applies the completion when the weighted delta improves (or
// occasionally when it ties). Returns true when applied.
function repairLine(puz, line, grid, fixed, weights, work, rng) {
  const { cells, onF, onE, accept, nStates, repBuf: costF } = line;
  const n = cells.length;
  const pcF = new Int32Array(n);
  const pcE = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const idx = cells[i];
    const a = grid[idx];
    const cross = line.isRow ? puz.lines[puz.height + i] : puz.lines[i];
    const crossPos = line.isRow ? (idx / puz.width) | 0 : idx % puz.width;
    const d = weights[cross.id] * flipDelta(cross, crossPos, a) * 1000;
    pcF[i] = a === FILLED ? 0 : d + 1;
    pcE[i] = a === EMPTY ? 0 : d + 1;
    if (fixed[idx]) {
      if (a === FILLED) pcE[i] = INF;
      else pcF[i] = INF;
    }
  }
  const parState = new Int32Array((n + 1) * nStates).fill(-1);
  const parVal = new Int8Array((n + 1) * nStates);
  costF.fill(INF);
  costF[0] = 0;
  let visits = 0;
  for (let i = 0; i < n; i++) {
    const fi = i * nStates;
    const fj = (i + 1) * nStates;
    for (let s = 0; s < nStates; s++) {
      const base = costF[fi + s];
      if (base >= INF) continue;
      visits++;
      const tf = onF[s];
      if (tf >= 0 && pcF[i] < INF) {
        const v = base + pcF[i];
        if (v < costF[fj + tf]) { costF[fj + tf] = v; parState[fj + tf] = s; parVal[fj + tf] = FILLED; }
      }
      const te = onE[s];
      if (te >= 0 && pcE[i] < INF) {
        const v = base + pcE[i];
        if (v < costF[fj + te]) { costF[fj + te] = v; parState[fj + te] = s; parVal[fj + te] = EMPTY; }
      }
    }
  }
  work.used += visits * 2 + n * 2;
  const bn = n * nStates;
  let endState = -1;
  let endCost = INF;
  for (let s = 0; s < nStates; s++) {
    if (accept[s] && costF[bn + s] < endCost) { endCost = costF[bn + s]; endState = s; }
  }
  if (endState < 0) return false;
  const vals = new Int8Array(n);
  let s = endState;
  for (let i = n; i >= 1; i--) {
    vals[i - 1] = parVal[i * nStates + s];
    s = parState[i * nStates + s];
  }
  // Exact weighted delta of applying this completion.
  let deltaW = -weights[line.id] * line.cost;
  for (let i = 0; i < n; i++) {
    const idx = cells[i];
    if (vals[i] === grid[idx]) continue;
    const cross = line.isRow ? puz.lines[puz.height + i] : puz.lines[i];
    const crossPos = line.isRow ? (idx / puz.width) | 0 : idx % puz.width;
    deltaW += weights[cross.id] * flipDelta(cross, crossPos, grid[idx]);
  }
  if (deltaW > 0 || (deltaW === 0 && rng() >= 0.25)) return false;
  const touched = [line];
  for (let i = 0; i < n; i++) {
    const idx = cells[i];
    if (vals[i] === grid[idx]) continue;
    grid[idx] = vals[i];
    touched.push(line.isRow ? puz.lines[puz.height + i] : puz.lines[i]);
  }
  for (const l of touched) lineCosts(l, grid, fixed, work);
  return true;
}

// Fill one row with a valid completion respecting fixed cells, choosing
// freely between feasible values with the PRNG (restart diversity).
function constructRow(line, grid, fixed, rng, work) {
  line.fbValid = false; // this rebuilds the shared F/B tables under fixed[] semantics
  const { cells, onF, onE, accept, nStates, F, B, fbActive, fbActiveLen } = line;
  const n = cells.length;
  for (let i = 0; i <= n; i++) {
    const base = i * nStates;
    for (let a = 0; a < fbActiveLen[i]; a++) {
      const s = fbActive[base + a];
      F[base + s] = 0;
      B[base + s] = 0;
    }
  }
  fbActiveLen.fill(0);
  F[0] = 1;
  fbActive[0] = 0;
  fbActiveLen[0] = 1;
  for (let i = 0; i < n; i++) {
    const idx = cells[i];
    const fx = fixed[idx];
    const fj = (i + 1) * nStates;
    const ai = i * nStates;
    const aj = (i + 1) * nStates;
    let nextLen = 0;
    for (let a = 0; a < fbActiveLen[i]; a++) {
      const s = fbActive[ai + a];
      if (!fx || grid[idx] === FILLED) {
        const t = onF[s];
        if (t >= 0 && !F[fj + t]) { F[fj + t] = 1; fbActive[aj + nextLen++] = t; }
      }
      if (!fx || grid[idx] === EMPTY) {
        const t = onE[s];
        if (t >= 0 && !F[fj + t]) { F[fj + t] = 1; fbActive[aj + nextLen++] = t; }
      }
    }
    fbActiveLen[i + 1] = nextLen;
  }
  const bn = n * nStates;
  for (let a = 0; a < fbActiveLen[n]; a++) {
    const s = fbActive[bn + a];
    if (accept[s]) B[bn + s] = 1;
  }
  for (let i = n - 1; i >= 0; i--) {
    const idx = cells[i];
    const fx = fixed[idx];
    const bi = i * nStates;
    const bj = (i + 1) * nStates;
    const ai = i * nStates;
    for (let a = 0; a < fbActiveLen[i]; a++) {
      const s = fbActive[ai + a];
      let v = 0;
      if (!fx || grid[idx] === FILLED) { const t = onF[s]; if (t >= 0 && B[bj + t]) v = 1; }
      if (!v && (!fx || grid[idx] === EMPTY)) { const t = onE[s]; if (t >= 0 && B[bj + t]) v = 1; }
      B[bi + s] = v;
    }
  }
  let cur = [0];
  for (let i = 0; i < n; i++) {
    const idx = cells[i];
    const bj = (i + 1) * nStates;
    let canF = false;
    let canE = false;
    for (const s of cur) {
      const tf = onF[s];
      if (tf >= 0 && F[bj + tf] && B[bj + tf]) canF = true;
      const te = onE[s];
      if (te >= 0 && F[bj + te] && B[bj + te]) canE = true;
    }
    let v;
    if (fixed[idx]) v = grid[idx];
    else if (canF && canE) v = rng() < 0.5 ? FILLED : EMPTY;
    else v = canF ? FILLED : EMPTY;
    grid[idx] = v;
    const next = [];
    const seen = new Set();
    for (const s of cur) {
      const t = v === FILLED ? onF[s] : onE[s];
      if (t >= 0 && B[bj + t] && !seen.has(t)) { seen.add(t); next.push(t); }
    }
    cur = next;
  }
  work.used += (n + 1) * nStates * 2;
}

// Min-conflicts local search over the non-fixed cells, with breakout line
// weights (lines that stay violated gain weight, so the search keeps
// pressure on the hard constraints), a short tabu tenure, walk moves, and
// restarts that alternate fresh constructions with perturbations of the
// best grid seen. Returns a solved grid, or null when the work slice runs
// out. `mcBest` tracks the lowest total-cost grid seen (used as a branching
// hint for exact search).
function minConflicts(puz, baseGrid, fixed, work, seedBase, mcBest, opts = {}) {
  const maxSteps = opts.maxSteps ?? 15000;
  const maxSince = opts.maxSince ?? 1500;
  const freshOnly = opts.freshOnly ?? false;
  const N = puz.width * puz.height;
  const L = puz.lines.length;
  const weights = new Float64Array(L).fill(1);
  // Repair sweep: try whole-line optimal completions on the most-weighted
  // violated lines. Returns true when any repair was applied.
  const repairSweep = (grid, rng, lastFlip, steps) => {
    let improved = false;
    for (let sweep = 0; sweep < 3; sweep++) {
      const order = [];
      for (let li = 0; li < L; li++) if (puz.lines[li].cost > 0) order.push(li);
      order.sort((a, b) => weights[b] * puz.lines[b].cost - weights[a] * puz.lines[a].cost || a - b);
      let applied = 0;
      for (const li of order) {
        if (applied >= 24 || work.used > work.cap) break;
        const line = puz.lines[li];
        const snapshot = [];
        for (let i = 0; i < line.cells.length; i++) snapshot.push(grid[line.cells[i]]);
        if (repairLine(puz, line, grid, fixed, weights, work, rng)) {
          applied++;
          improved = true;
          for (let i = 0; i < line.cells.length; i++) {
            if (grid[line.cells[i]] !== snapshot[i]) lastFlip[line.cells[i]] = steps;
          }
        }
      }
      if (applied === 0) break;
    }
    return improved;
  };
  const totalCost = () => {
    let t = 0;
    for (const line of puz.lines) t += line.cost;
    return t;
  };
  let restart = 0;
  while (work.used <= work.cap) {
    const rng = mulberry32((seedBase + Math.imul(restart + 1, 0x9e3779b9)) >>> 0);
    restart++;
    weights.fill(1);
    const grid = new Int8Array(N);
    if (opts.startGrid && restart === 1) {
      // Polish mode: start from a near-solution (BP majority) and let
      // min-conflicts repair the remaining violated lines.
      grid.set(opts.startGrid);
      for (const line of puz.lines) lineCosts(line, grid, fixed, work);
    } else if (!freshOnly && restart % 3 === 0 && mcBest.grid) {
      // Iterated local search: perturb the best grid seen so far.
      grid.set(mcBest.grid);
      for (const line of puz.lines) lineCosts(line, grid, fixed, work);
      const kicks = 6 + (restart % 5) * 4;
      for (let k = 0; k < kicks; k++) {
        const violated = [];
        for (let li = 0; li < L; li++) if (puz.lines[li].cost > 0) violated.push(li);
        if (violated.length === 0) break;
        const line = puz.lines[violated[(rng() * violated.length) | 0]];
        const free = [];
        for (let i = 0; i < line.cells.length; i++) if (!fixed[line.cells[i]]) free.push(line.cells[i]);
        if (free.length === 0) break;
        const idx = free[(rng() * free.length) | 0];
        grid[idx] = grid[idx] === FILLED ? EMPTY : FILLED;
        lineCosts(puz.lines[(idx / puz.width) | 0], grid, fixed, work);
        lineCosts(puz.lines[puz.height + (idx % puz.width)], grid, fixed, work);
      }
    } else {
      for (let i = 0; i < N; i++) grid[i] = fixed[i] ? baseGrid[i] : UNKNOWN;
      for (let y = 0; y < puz.height; y++) constructRow(puz.lines[y], grid, fixed, rng, work);
      for (const line of puz.lines) lineCosts(line, grid, fixed, work);
    }
    let total = 0;
    for (const line of puz.lines) total += line.cost;
    const lastFlip = new Int32Array(N).fill(-1000000);
    let steps = 0;
    if (repairSweep(grid, rng, lastFlip, steps)) total = totalCost();
    if (total < mcBest.cost) { mcBest.cost = total; mcBest.grid = grid.slice(); }
    if (total === 0) return grid;
    let sinceImprove = 0;
    let sinceWeight = 0;
    let bestThisRun = total;
    let runBestGrid = grid.slice();
    const violated = [];
    while (work.used <= work.cap) {
      violated.length = 0;
      for (let li = 0; li < L; li++) if (puz.lines[li].cost > 0) violated.push(li);
      if (violated.length === 0) return grid;
      // Focus: usually the most-weighted violated line, sometimes random.
      let line;
      if (rng() < 0.6) {
        let bestW = -1;
        for (const li of violated) {
          const w = weights[li] * puz.lines[li].cost;
          if (w > bestW) { bestW = w; line = puz.lines[li]; }
        }
      } else {
        line = puz.lines[violated[(rng() * violated.length) | 0]];
      }
      const cells = line.cells;
      let flipIdx = -1;
      if (rng() < 0.05) {
        const free = [];
        for (let i = 0; i < cells.length; i++) if (!fixed[cells[i]]) free.push(cells[i]);
        if (free.length > 0) flipIdx = free[(rng() * free.length) | 0];
      }
      if (flipIdx < 0) {
        let bestDelta = Infinity;
        let bestLast = Infinity;
        let fallbackIdx = -1;
        let fallbackDelta = Infinity;
        let fallbackLast = Infinity;
        for (let i = 0; i < cells.length; i++) {
          const idx = cells[i];
          if (fixed[idx]) continue;
          const a = grid[idx];
          const cross = line.isRow ? puz.lines[puz.height + i] : puz.lines[i];
          const crossPos = line.isRow ? (idx / puz.width) | 0 : idx % puz.width;
          const delta = weights[line.id] * flipDelta(line, i, a) + weights[cross.id] * flipDelta(cross, crossPos, a);
          const tabu = steps - lastFlip[idx] < 12 && delta >= 0;
          if (!tabu && (delta < bestDelta || (delta === bestDelta && lastFlip[idx] < bestLast))) {
            bestDelta = delta;
            bestLast = lastFlip[idx];
            flipIdx = idx;
          }
          if (delta < fallbackDelta || (delta === fallbackDelta && lastFlip[idx] < fallbackLast)) {
            fallbackDelta = delta;
            fallbackLast = lastFlip[idx];
            fallbackIdx = idx;
          }
        }
        if (flipIdx < 0) flipIdx = fallbackIdx;
      }
      if (flipIdx < 0) break;
      const rowLine = puz.lines[(flipIdx / puz.width) | 0];
      const colLine = puz.lines[puz.height + (flipIdx % puz.width)];
      const oldCosts = rowLine.cost + colLine.cost;
      grid[flipIdx] = grid[flipIdx] === FILLED ? EMPTY : FILLED;
      lineCosts(rowLine, grid, fixed, work);
      lineCosts(colLine, grid, fixed, work);
      total += rowLine.cost + colLine.cost - oldCosts;
      lastFlip[flipIdx] = steps;
      steps++;
      sinceWeight++;
      work.used += cells.length;
      if (total === 0) return grid;
      if (total < bestThisRun) {
        bestThisRun = total;
        runBestGrid = grid.slice();
        sinceImprove = 0;
        sinceWeight = 0;
        if (total < mcBest.cost) { mcBest.cost = total; mcBest.grid = grid.slice(); }
      } else {
        sinceImprove++;
        if (sinceWeight >= 150) {
          sinceWeight = 0;
          for (const li of violated) if (weights[li] < 100) weights[li] += 1;
        }
        if (sinceImprove % 250 === 0 && repairSweep(grid, rng, lastFlip, steps)) {
          total = totalCost();
          if (total === 0) return grid;
          if (total < bestThisRun) {
            bestThisRun = total;
            runBestGrid = grid.slice();
            sinceImprove = 0;
            sinceWeight = 0;
            if (total < mcBest.cost) { mcBest.cost = total; mcBest.grid = grid.slice(); }
          }
        }
      }
      if (sinceImprove > maxSince || steps > maxSteps) break;
    }
    // Keep the best few distinct restart grids: cells they all agree on are
    // strong assumptions for exact search. `fresh` marks restarts built
    // from scratch (not perturbations of the best grid); only fresh grids
    // count as independent evidence.
    if (mcBest.pool) {
      let dup = false;
      for (const p of mcBest.pool) {
        let same = true;
        for (let i = 0; i < N; i++) if (p.grid[i] !== runBestGrid[i]) { same = false; break; }
        if (same) { dup = true; break; }
      }
      if (!dup) {
        mcBest.pool.push({ grid: runBestGrid, cost: bestThisRun, fresh: opts.freshOnly ? true : restart % 3 !== 0 });
        mcBest.pool.sort((a, b) => a.cost - b.cost);
        if (mcBest.pool.length > 12) mcBest.pool.length = 12;
      }
    }
  }
  return null;
}

// Per-puzzle state carried across budget passes: the propagated grid, the
// cells it fixed, the best partial grid seen, and the best local-search
// grid (the search hint).
function newJobState(puz) {
  const N = puz.width * puz.height;
  const grid = new Int8Array(N);
  const work = { used: 0, cap: 1000000000 };
  const all = puz.lines.map((_, i) => i);
  const assigned = propagate(puz, grid, all, work, null);
  const state = {
    grid,
    unknowns: assigned < 0 ? N : N - assigned,
    fixed: new Uint8Array(N),
    best: { grid: grid.slice(), unknowns: assigned < 0 ? N : N - assigned },
    mcBest: { grid: null, cost: Infinity, pool: [] },
    mcUsed: 0,
    search: { nogoods: [], activity: new Float64Array(N), bump: 1, conflicts: 0 },
    // Assumption values CDCL has refuted: refutedMask bit 1 = FILLED
    // refuted, bit 2 = EMPTY refuted; refutedCount tallies refutations.
    // A single refutation is conditional on the other assumptions in
    // force at the time, so decimation only distrusts a value refuted
    // at least twice (or a cell refuted both ways).
    refutedMask: new Uint8Array(N),
    refutedCount: new Uint16Array(N),
    bp: null,
    seedBase: puzzleSeed(puz),
    solvedGrid: null,
    initUsed: work.used,
  };
  if (assigned >= 0) {
    for (let i = 0; i < N; i++) if (grid[i] !== UNKNOWN) state.fixed[i] = 1;
    if (state.unknowns === 0) state.solvedGrid = grid;
  }
  return state;
}

// Cells where the best fresh local-search restart grids all agree: fixing
// them as assumptions shrinks the exact search to the genuinely uncertain
// core. Returns an Int8Array of agreed values (UNKNOWN elsewhere) plus a
// count, or null when there are too few restart grids to trust.
function agreementGrid(state) {
  const pool = state.mcBest.pool;
  if (!pool) return null;
  let fresh = pool.filter((p) => p.fresh);
  if (fresh.length < 4) fresh = pool;
  if (fresh.length < 4) return null;
  const grids = fresh.slice(0, 8).map((p) => p.grid);
  const N = state.grid.length;
  const agree = new Int8Array(N);
  let count = 0;
  const need = Math.ceil(grids.length * 0.75);
  for (let i = 0; i < N; i++) {
    if (state.grid[i] !== UNKNOWN) continue;
    let f = 0;
    for (const g of grids) if (g[i] === FILLED) f++;
    if (f >= need) { agree[i] = FILLED; count++; }
    else if (grids.length - f >= need) { agree[i] = EMPTY; count++; }
  }
  return count > 0 ? { agree, count } : null;
}

// The search hint: the majority grid over the fresh restart pool when one
// exists (more accurate than any single restart), else the best grid seen.
function hintGrid(state) {
  const pool = state.mcBest.pool;
  if (!pool) return state.mcBest.grid;
  let fresh = pool.filter((p) => p.fresh);
  if (fresh.length < 4) fresh = pool;
  if (fresh.length < 4) return state.mcBest.grid;
  const grids = fresh.slice(0, 8).map((p) => p.grid);
  const N = state.grid.length;
  const hint = new Int8Array(N);
  const disagree = new Uint8Array(N);
  const fallback = state.mcBest.grid ?? grids[0];
  for (let i = 0; i < N; i++) {
    let f = 0;
    for (const g of grids) if (g[i] === FILLED) f++;
    hint[i] = f * 2 > grids.length ? FILLED : f * 2 < grids.length ? EMPTY : fallback[i];
    if (f > 0 && f < grids.length) disagree[i] = 1;
  }
  state.disagree = disagree;
  return hint;
}

// Exact repair in local-search space. The best MC grid typically
// violates only a handful of lines (total min-flip cost in the
// single digits or teens), so a solution usually sits a few dozen
// flips away. This DFS branches on completions of a violated line
// (each completion flips a bounded number of its cells), applies
// the flips, and recurses on the lines still violated, under an
// iterative-deepening flip budget. Unlike min-conflicts it
// backtracks instead of wandering, and unlike CDCL on the best
// partial it starts from a complete grid whose violated set is
// tiny, so the branching factor stays small exactly where the
// partial-grid core is still hundreds of cells wide.
function mcExact(puz, state, work) {
  if (!state.mcBest.grid || state.mcBest.cost > (ENDGAME_DEEP ? 48 : 40)) return false;
  const N = puz.width * puz.height;
  const L = puz.lines.length;
  const fixed = new Uint8Array(N);
  const grid = state.mcBest.grid.slice();
  for (let i = 0; i < N; i++) {
    if (state.grid[i] !== UNKNOWN) { fixed[i] = 1; grid[i] = state.grid[i]; }
  }
  for (const line of puz.lines) lineCosts(line, grid, fixed, work);
  let total = 0;
  for (const line of puz.lines) total += line.cost;
  if (total === 0) { state.solvedGrid = grid; return true; }
  if (total > (ENDGAME_DEEP ? 80 : 60)) return false;
  const NODEBUDGET = { nodeBudget: true };
  let nodes = 0;
  const NODE_CAP = ENDGAME_DEEP ? 2000000 : 60000;
  // Visited-state guard: completions can flip a cell back and forth
  // across lines, cycling through grids with the same cost. A grid
  // revisited with no fewer flips spent cannot lead anywhere new.
  const mixC = (c, v) => {
    let h = Math.imul(c + 1, 2654435761) ^ Math.imul(v + 7, 40503);
    h = Math.imul(h ^ (h >>> 13), 2246822519);
    return (h ^ (h >>> 15)) | 0;
  };
  let gridHash = 0;
  for (let i = 0; i < N; i++) gridHash ^= mixC(i, grid[i]);
  const visited = new Map();
  let bestSeenTotal = total;
  let bestSeenGrid = grid.slice();

  // Enumerate completions of a line whose flip count (against the
  // current grid, fixed cells unflippable) is at most K. Returns
  // {list: [flippedCellIndices...], truncated}.
  const enumerateFlips = (line, K, cap) => {
    const { cells, onF, onE, accept, nStates } = line;
    const n = cells.length;
    const INF2 = 1e9;
    const fwd = new Float64Array((n + 1) * nStates).fill(INF2);
    const bwd = new Float64Array((n + 1) * nStates).fill(INF2);
    fwd[0] = 0;
    for (let i = 0; i < n; i++) {
      const idx = cells[i];
      const a = grid[idx];
      const fx = fixed[idx];
      for (let s = 0; s < nStates; s++) {
        const base = fwd[i * nStates + s];
        if (base >= INF2) continue;
        if (!fx || a === FILLED) { const t = onF[s]; if (t >= 0) fwd[(i + 1) * nStates + t] = Math.min(fwd[(i + 1) * nStates + t], base + (a === FILLED ? 0 : 1)); }
        if (!fx || a === EMPTY) { const t = onE[s]; if (t >= 0) fwd[(i + 1) * nStates + t] = Math.min(fwd[(i + 1) * nStates + t], base + (a === EMPTY ? 0 : 1)); }
      }
    }
    for (let s = 0; s < nStates; s++) if (accept[s]) bwd[n * nStates + s] = 0;
    for (let i = n - 1; i >= 0; i--) {
      const idx = cells[i];
      const a = grid[idx];
      const fx = fixed[idx];
      for (let s = 0; s < nStates; s++) {
        let best = INF2;
        if (!fx || a === FILLED) { const t = onF[s]; if (t >= 0 && bwd[(i + 1) * nStates + t] < INF2) best = Math.min(best, (a === FILLED ? 0 : 1) + bwd[(i + 1) * nStates + t]); }
        if (!fx || a === EMPTY) { const t = onE[s]; if (t >= 0 && bwd[(i + 1) * nStates + t] < INF2) best = Math.min(best, (a === EMPTY ? 0 : 1) + bwd[(i + 1) * nStates + t]); }
        bwd[i * nStates + s] = best;
      }
    }
    work.used += n * nStates * 4;
    if (fwd[n * nStates + 0] >= INF2 && bwd[0] >= INF2) return { list: [], truncated: false };
    if (bwd[0] > K) return { list: [], truncated: false };
    const list = [];
    let truncated = false;
    const flips = [];
    const walk = (i, s, used) => {
      if (truncated) return;
      if (used + bwd[i * nStates + s] > K) return;
      if (i === n) {
        if (!accept[s]) return;
        if (list.length >= cap) { truncated = true; return; }
        list.push(flips.slice());
        return;
      }
      const idx = cells[i];
      const a = grid[idx];
      const fx = fixed[idx];
      const tryVal = (v) => {
        const t = v === FILLED ? onF[s] : onE[s];
        if (t < 0) return;
        const add = a === v ? 0 : 1;
        if (add) flips.push(idx);
        walk(i + 1, t, used + add);
        if (add) flips.pop();
      };
      if (fx) tryVal(a);
      else if (a === FILLED) { tryVal(FILLED); tryVal(EMPTY); }
      else { tryVal(EMPTY); tryVal(FILLED); }
    };
    walk(0, 0, 0);
    return { list, truncated };
  };

  const affectedLines = (flips) => {
    const seen = new Set();
    const out = [];
    for (const c of flips) {
      const r = (c / puz.width) | 0;
      const col = puz.height + (c % puz.width);
      if (!seen.has(r)) { seen.add(r); out.push(r); }
      if (!seen.has(col)) { seen.add(col); out.push(col); }
    }
    return out;
  };

  // Line costs are maintained incrementally: a completion flips
  // cells of one line, so each crossing line receives exactly one
  // flip and its exact cost change is flipDelta — no DP recompute
  // per child. Fcost/Ecost tables go stale on flipped lines and
  // refresh lazily when a later flipDelta needs them.
  const dirty = new Uint8Array(L);
  const bestGrid = state.best.grid;
  const belief = state.bp && state.bp.belief ? state.bp.belief : null;
  const dfs = (flipsUsed, F, slack) => {
    if (++nodes > NODE_CAP) throw NODEBUDGET;
    if (work.used > work.cap) throw NODEBUDGET;
    if (total === 0) return true;
    if (total < bestSeenTotal) { bestSeenTotal = total; bestSeenGrid = grid.slice(); }
    const seenAt = visited.get(gridHash);
    if (seenAt !== undefined && seenAt <= flipsUsed) return false;
    visited.set(gridHash, flipsUsed);
    // Each flip lowers the total cost by at most 2 (its row and its
    // column), and any single line needs at least its own cost in
    // flips inside it; together these bound the flips still needed.
    let maxLineCost = 0;
    let pickLine = null;
    for (let li = 0; li < L; li++) {
      const c = puz.lines[li].cost;
      if (c > maxLineCost) { maxLineCost = c; pickLine = puz.lines[li]; }
    }
    if (flipsUsed + Math.max(Math.ceil(total / 2), maxLineCost) > F) return false;
    if (!pickLine) return false;
    // Branch on the violated line whose best weighted completion
    // (exact total-cost delta, best-grid/BP agreement as tie-break)
    // is strongest, and enumerate its completions in weight order
    // via DP. Enumerating by flip count instead truncates before
    // reaching the coordinated multi-flip completions that
    // actually reduce the total: single flips only move the
    // violation around the plateau.
    const lineWeights = (line) => {
      const n = line.cells.length;
      const wF = new Float64Array(n);
      const wE = new Float64Array(n);
      const crossD = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const idx = line.cells[i];
        const a = grid[idx];
        if (fixed[idx]) { wF[i] = a === FILLED ? 0 : 1e12; wE[i] = a === EMPTY ? 0 : 1e12; continue; }
        const cross = line.isRow ? puz.lines[puz.height + (idx % puz.width)] : puz.lines[(idx / puz.width) | 0];
        const crossPos = line.isRow ? (idx / puz.width) | 0 : idx % puz.width;
        if (dirty[cross.id]) { lineCosts(cross, grid, fixed, work); dirty[cross.id] = 0; }
        const d = flipDelta(cross, crossPos, a);
        crossD[i] = d;
        const newVal = a === FILLED ? EMPTY : FILLED;
        let penalty = 0;
        if (bestGrid && bestGrid[idx] !== UNKNOWN && bestGrid[idx] !== newVal) penalty += 8;
        if (belief && (belief[idx] > 0) !== (newVal === FILLED)) penalty += Math.min(Math.abs(belief[idx]), 16) / 4;
        const wFlip = d * 256 + penalty * 4 + 1;
        wF[i] = a === FILLED ? 0 : wFlip;
        wE[i] = a === EMPTY ? 0 : wFlip;
      }
      return { wF, wE, crossD };
    };
    const minWeight = (line, wF, wE) => {
      const { onF, onE, accept, nStates } = line;
      const n = line.cells.length;
      let cur = new Float64Array(nStates).fill(1e18);
      let nxt = new Float64Array(nStates);
      cur[0] = 0;
      for (let i = 0; i < n; i++) {
        nxt.fill(1e18);
        for (let s = 0; s < nStates; s++) {
          const base = cur[s];
          if (base >= 1e17) continue;
          const tF = onF[s];
          if (tF >= 0) nxt[tF] = Math.min(nxt[tF], base + wF[i]);
          const tE = onE[s];
          if (tE >= 0) nxt[tE] = Math.min(nxt[tE], base + wE[i]);
        }
        const tmp = cur;
        cur = nxt;
        nxt = tmp;
      }
      let best = 1e18;
      for (let s = 0; s < nStates; s++) if (accept[s]) best = Math.min(best, cur[s]);
      work.used += n * nStates * 2;
      return best;
    };
    let line = pickLine;
    let lineW = null;
    let bestMinW = Infinity;
    for (let li = 0; li < L; li++) {
      const cand = puz.lines[li];
      if (cand.cost === 0) continue;
      const w = lineWeights(cand);
      const mw = minWeight(cand, w.wF, w.wE) - cand.cost * 256;
      if (mw < bestMinW) { bestMinW = mw; line = cand; lineW = w; }
    }
    if (!lineW) lineW = lineWeights(line);
    const K = Math.min(F - flipsUsed, line.cost + slack);
    const scored = [];
    {
      const { cells, onF, onE, accept, nStates } = line;
      const n = cells.length;
      const { wF, wE, crossD } = lineW;
      const bwd = new Float64Array((n + 1) * nStates).fill(1e18);
      for (let s = 0; s < nStates; s++) if (accept[s]) bwd[n * nStates + s] = 0;
      for (let i = n - 1; i >= 0; i--) {
        for (let s = 0; s < nStates; s++) {
          let best = 1e18;
          const tF = onF[s];
          if (tF >= 0) best = Math.min(best, wF[i] + bwd[(i + 1) * nStates + tF]);
          const tE = onE[s];
          if (tE >= 0) best = Math.min(best, wE[i] + bwd[(i + 1) * nStates + tE]);
          bwd[i * nStates + s] = best;
        }
      }
      work.used += n * nStates * 2;
      const minW = bwd[0];
      if (minW >= 1e17) return false;
      const limit = minW + (ENDGAME_DEEP ? 3072 : 768);
      const flips = [];
      const walk = (i, s, wUsed, flipsUsedHere) => {
        if (scored.length >= (ENDGAME_DEEP ? 2048 : 512)) return;
        if (wUsed + bwd[i * nStates + s] > limit) return;
        if (flipsUsedHere > K) return;
        if (i === n) {
          if (!accept[s]) return;
          let delta = -line.cost;
          const crossDeltas = [];
          for (const c of flips) {
            const pos = line.isRow ? c % puz.width : (c / puz.width) | 0;
            crossDeltas.push(crossD[pos]);
            delta += crossD[pos];
          }
          scored.push({ flips: flips.slice(), delta, crossDeltas, score: wUsed - line.cost * 256 });
          return;
        }
        const idx = cells[i];
        const a = grid[idx];
        const tryVal = (v) => {
          const t = v === FILLED ? onF[s] : onE[s];
          if (t < 0) return;
          const add = a === v ? 0 : 1;
          if (add) flips.push(idx);
          walk(i + 1, t, wUsed + (v === FILLED ? wF[i] : wE[i]), flipsUsedHere + add);
          if (add) flips.pop();
        };
        if (fixed[idx]) tryVal(a);
        else if (a === FILLED) { tryVal(FILLED); tryVal(EMPTY); }
        else { tryVal(EMPTY); tryVal(FILLED); }
      };
      walk(0, 0, 0, 0);
    }
    if (scored.length === 0) return false;
    scored.sort((a, b) => a.score - b.score || (a.flips[0] ?? 0) - (b.flips[0] ?? 0));
    for (const { flips, delta, crossDeltas } of scored) {
      if (flipsUsed + flips.length > F) continue;
      const savedCosts = [[line.id, line.cost]];
      line.cost = 0;
      dirty[line.id] = 1;
      for (let j = 0; j < flips.length; j++) {
        const c = flips[j];
        const cross = line.isRow ? puz.lines[puz.height + (c % puz.width)] : puz.lines[(c / puz.width) | 0];
        savedCosts.push([cross.id, cross.cost]);
        cross.cost += crossDeltas[j];
        dirty[cross.id] = 1;
        gridHash ^= mixC(c, grid[c]);
        grid[c] = grid[c] === FILLED ? EMPTY : FILLED;
        gridHash ^= mixC(c, grid[c]);
      }
      total += delta;
      if (dfs(flipsUsed + flips.length, F, slack)) return true;
      total -= delta;
      for (const c of flips) { gridHash ^= mixC(c, grid[c]); grid[c] = grid[c] === FILLED ? EMPTY : FILLED; gridHash ^= mixC(c, grid[c]); }
      for (const [li, oc] of savedCosts) { puz.lines[li].cost = oc; dirty[li] = 1; }
    }
    return false;
  };

  try {
    // A near-zero-cost MC grid can still sit dozens of flips from
    // every solution, so small-F rounds only wander the plateau;
    // start wide and tighten the per-line slack instead.
    for (const [F, slack] of (ENDGAME_DEEP ? [[480, 80], [320, 50], [160, 30], [160, 14], [96, 14], [240, 40]] : [[160, 30], [160, 14], [96, 14], [240, 40]])) {
      if (F < Math.ceil(total / 2)) continue;
      nodes = 0;
      visited.clear();
      if (dfs(0, F, slack)) {
        const check = grid.slice();
        let ok = false;
        try { ok = propagate(puz, check, puz.lines.map((_, i) => i), work, null) >= 0; } catch (e) { if (e !== BUDGET) throw e; }
        if (ok) { state.solvedGrid = grid; return true; }
        return false;
      }
      if (work.used > work.cap) break;
    }
  } catch (e) {
    if (e !== NODEBUDGET) throw e;
  }
  // Even unsolved, a lower-cost grid found along the way sharpens
  // every hint that reads mcBest.
  if (bestSeenTotal < state.mcBest.cost) {
    state.mcBest.cost = bestSeenTotal;
    state.mcBest.grid = bestSeenGrid;
  }
  return false;
}

// Exact component solve on the best partial grid. The unknowns split
// into independent components (lines with at least two unknowns link
// their cells); each component is attacked with a plain DFS — line
// propagation to a fixed point, branch on the most constrained line's
// completions — with the surrounding assigned cells held fixed. A
// dead-end partial is usually unsatisfiable because a handful of its
// assigned cells are wrong; when the DFS proves the component
// unsatisfiable, the surrounding cells with the strongest refutation
// evidence (nogood incidence, refutation count, disagreement with the
// local-search and BP grids) are freed in growing batches until the
// component solves, then the freed set is minimized. Solving a
// component commits its cells into the best partial and the next
// component is attacked. This closes small dead-end cores that CDCL
// probing cycles on for hundreds of millions of work units: with a
// handful of unknowns left, exhaustive component search plus
// evidence-guided freeing is decisive where nogood learning over
// thousands of assumption levels is not.
function componentSolve(puz, state, work) {
  // The comp-local BP refresh below overwrites state.bp with
  // beliefs conditional on the freed context; restore the outer
  // beliefs afterwards so decimation slices keep the trajectory
  // they were tuned on.
  const savedBp = state.bp;
  const savedBpGrid = state._bpGrid;
  state._outerBelief = savedBp && savedBp.belief ? savedBp.belief : null;
  try {
    return componentSolveInner(puz, state, work);
  } finally {
    state._outerBelief = null;
    if (state.bp !== savedBp) {
      state.bp = savedBp;
      state._bpGrid = savedBpGrid;
    }
  }
}

function componentSolveInner(puz, state, work) {
  const N = puz.width * puz.height;
  const L = puz.lines.length;
  if (!state.best.grid || state.best.unknowns === 0) return false;
  const hint = state.mcBest.grid && state.mcBest.cost <= 24 ? state.mcBest.grid : state.bp ? state.bp.val : null;
  const incidence = new Int32Array(N);
  for (const ng of state.search.nogoods) for (const q of ng.lits) incidence[q >> 1]++;
  const NODEBUDGET = { nodeBudget: true };

  const computeComponents = (grid) => {
    const parent = new Int32Array(N).fill(-1);
    const find = (a) => {
      let r = a;
      while (parent[r] !== r) r = parent[r];
      while (parent[a] !== r) { const n = parent[a]; parent[a] = r; a = n; }
      return r;
    };
    for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) parent[i] = i;
    for (const line of puz.lines) {
      let first = -1;
      let cnt = 0;
      for (let i = 0; i < line.cells.length; i++) if (grid[line.cells[i]] === UNKNOWN) cnt++;
      if (cnt < 2) continue;
      for (let i = 0; i < line.cells.length; i++) {
        const idx = line.cells[i];
        if (grid[idx] !== UNKNOWN) continue;
        if (first < 0) first = idx;
        else {
          const ra = find(first);
          const rb = find(idx);
          if (ra !== rb) parent[rb] = ra;
        }
      }
    }
    const byRoot = new Map();
    for (let i = 0; i < N; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const r = find(i);
      if (!byRoot.has(r)) byRoot.set(r, []);
      byRoot.get(r).push(i);
    }
    return [...byRoot.values()];
  };

  // DFS over one component with a set of freed context cells. Returns
  // {sat:true, grid} | {sat:false} | {budget:true}.
  const testDFS = (base, comp, freed, probe = false, cellBranch = false) => {
    const scratch = base.slice();
    const varMark = new Uint8Array(N);
    for (const c of comp) varMark[c] = 1;
    for (const c of freed) { scratch[c] = UNKNOWN; varMark[c] = 1; }
    const ctxLineIds = [];
    const ctxMark = new Uint8Array(L);
    for (const line of puz.lines) {
      for (let i = 0; i < line.cells.length; i++) {
        if (varMark[line.cells[i]]) { ctxMark[line.id] = 1; ctxLineIds.push(line.id); break; }
      }
    }
    const trail = [];
    // Per-line unknown counts, maintained incrementally on
    // assign/undo so branch selection never rescans the grid.
    const lineU = new Int32Array(L);
    const lineCU = new Int32Array(L);
    const compMark = new Uint8Array(N);
    for (const c of comp) compMark[c] = 1;
    for (const li of ctxLineIds) {
      const line = puz.lines[li];
      let u = 0;
      let cu = 0;
      for (let i = 0; i < line.cells.length; i++) {
        const c = line.cells[i];
        if (scratch[c] === UNKNOWN) { u++; if (compMark[c]) cu++; }
      }
      lineU[li] = u;
      lineCU[li] = cu;
    }
    const bumpU = (c, d) => {
      lineU[(c / puz.width) | 0] += d;
      lineU[puz.height + (c % puz.width)] += d;
      if (compMark[c]) {
        lineCU[(c / puz.width) | 0] += d;
        lineCU[puz.height + (c % puz.width)] += d;
      }
    };
    // Line-result cache keyed by incremental line hashes (the same
    // trick the CDCL propagation uses): DFS revisits near-identical
    // line states constantly, and a cached forced set costs a hash
    // lookup instead of a DP.
    const mixA = (c, v) => Math.imul(c + 1, 2654435761) ^ Math.imul(v + 7, 40503);
    const mixB = (c, v) => Math.imul(c + 101, 2246822519) ^ Math.imul(v + 3, 668265263);
    const lineHashD = new Int32Array(L);
    const lineHash2D = new Int32Array(L);
    const lineCacheD = puz.lines.map(() => new Map());
    for (let i = 0; i < N; i++) {
      if (scratch[i] === UNKNOWN) continue;
      lineHashD[(i / puz.width) | 0] ^= mixA(i, scratch[i]);
      lineHashD[puz.height + (i % puz.width)] ^= mixA(i, scratch[i]);
      lineHash2D[(i / puz.width) | 0] ^= mixB(i, scratch[i]);
      lineHash2D[puz.height + (i % puz.width)] ^= mixB(i, scratch[i]);
    }
    const hashAssign = (c, v) => {
      lineHashD[(c / puz.width) | 0] ^= mixA(c, v);
      lineHashD[puz.height + (c % puz.width)] ^= mixA(c, v);
      lineHash2D[(c / puz.width) | 0] ^= mixB(c, v);
      lineHash2D[puz.height + (c % puz.width)] ^= mixB(c, v);
    };
    // Conflict-core tracking: propagation assignments remember
    // their line mates, branch assignments are marked. On each
    // contradiction, the dependency closure of the contradicting
    // line is walked (capped, breadth-first) and its fixed context
    // cells are recorded as one core. A set of freed cells makes
    // the component satisfiable only if it hits every core, and
    // true blockers — best-partial cells whose wrong values
    // strangle the component — appear across cores from the whole
    // search tree, while bystanders appear only in their own
    // neighborhood, so a greedy hitting set over the cores
    // separates blockers where static evidence and raw frequency
    // cannot.
    const reasonLine = new Int32Array(N).fill(-1);
    const isBranch = new Uint8Array(N);
    const cores = [];
    const coreDepthCount = {};
    // Minimal reason for a forced cell: the smallest subset of its
    // forcing line's assigned cells that still forces it, found by
    // greedy deletion with DP tests (a mate is dropped when the
    // cell stays forced without it). Cached by line pattern, since
    // the same forcing recurs across contradictions.
    state._minReasonCache ??= new Map();
    const minReasonCache = state._minReasonCache;
    const minReason = (c) => {
      const li = reasonLine[c];
      const line = puz.lines[li];
      const n = line.cells.length;
      let sig = li + ':' + c + ':';
      for (let j = 0; j < n; j++) sig += scratch[line.cells[j]] + 1;
      const hit = minReasonCache.get(sig);
      if (hit) return hit;
      const posC = li < puz.height ? c % puz.width : (c / puz.width) | 0;
      const v = scratch[c];
      const notV = v === FILLED ? EMPTY : FILLED;
      let S = [];
      for (let j = 0; j < n; j++) {
        if (j === posC) continue;
        if (scratch[line.cells[j]] !== UNKNOWN) S.push(j);
      }
      const vals = new Int8Array(n);
      const forcedGiven = (set) => {
        vals.fill(UNKNOWN);
        vals[posC] = notV;
        for (const j of set) vals[j] = scratch[line.cells[j]];
        return countLocal(line, vals, 0, work) === 0;
      };
      for (let k = S.length - 1; k >= 0; k--) {
        const trial = S.slice(0, k).concat(S.slice(k + 1));
        if (forcedGiven(trial)) S = trial;
      }
      const reason = S.map((j) => line.cells[j]);
      if (minReasonCache.size > 20000) minReasonCache.clear();
      minReasonCache.set(sig, reason);
      return reason;
    };
    const undo = (mark) => {
      while (trail.length > mark) {
        const c = trail.pop();
        hashAssign(c, scratch[c]);
        scratch[c] = UNKNOWN;
        reasonLine[c] = -1;
        isBranch[c] = 0;
        bumpU(c, 1);
      }
    };
    const dfsPropagate = (seedLines, depth = 0) => {
      const queue = seedLines.slice();
      const inQ = new Set(seedLines);
      for (let head = 0; head < queue.length; head++) {
        const li = queue[head];
        inQ.delete(li);
        const line = puz.lines[li];
        const out = [];
        let ok;
        const cacheHit = lineCacheD[li].get(lineHashD[li]);
        if (cacheHit && cacheHit.h2 === lineHash2D[li]) {
          work.used += 8;
          ok = cacheHit.ok;
          for (const x of cacheHit.out) out.push(x);
        } else {
          ok = solveLineAssignments(line, scratch, out, work);
          const cache = lineCacheD[li];
          if (cache.size >= 128) cache.delete(cache.keys().next().value);
          cache.set(lineHashD[li], { h2: lineHash2D[li], ok, out: out.slice() });
        }
        if (!ok) {
          // Shallow contradictions come from wrong branch choices
          // and their cores point at bystanders; contradictions
          // several decisions deep are the ones that need blockers.
          // Keep a few cores per branch depth so deep cores are
          // not crowded out by the shallow ones found first.
          const depthBucket = Math.min(depth, 12);
          if (cores.length < 8) {
            coreDepthCount[depthBucket] = (coreDepthCount[depthBucket] ?? 0) + 1;
            // Minimize the contradicting line's assigned cells to
            // the subset that already admits no completion, then
            // expand variable cells through their minimal reasons.
            // Without the line minimization, every assigned cell of
            // the line lands in the core and hitting sets collapse
            // onto hub bystanders.
            const n = line.cells.length;
            let S = [];
            for (let j = 0; j < n; j++) if (scratch[line.cells[j]] !== UNKNOWN) S.push(j);
            const vals = new Int8Array(n);
            const noCompletion = (set) => {
              vals.fill(UNKNOWN);
              for (const j of set) vals[j] = scratch[line.cells[j]];
              return countLocal(line, vals, 0, work) === 0;
            };
            for (let k = S.length - 1; k >= 0; k--) {
              const trial = S.slice(0, k).concat(S.slice(k + 1));
              if (noCompletion(trial)) S = trial;
            }
            const stack = S.map((j) => line.cells[j]);
            const seenC = new Set();
            const core = [];
            let visited = 0;
            while (stack.length > 0 && visited < 200) {
              const c = stack.pop();
              if (seenC.has(c)) continue;
              seenC.add(c);
              visited++;
              if (varMark[c]) {
                if (!isBranch[c] && reasonLine[c] >= 0) for (const m of minReason(c)) stack.push(m);
              } else if (state.grid[c] === UNKNOWN) {
                core.push(c);
              }
            }
            if (core.length > 0) {
              const branchPath = [];
              for (const c of trail) if (isBranch[c]) branchPath.push(c, scratch[c]);
              cores.push({ ctx: core, branch: branchPath });
            }
          }
          return false;
        }
        if (out.length === 0) continue;
        for (let f = 0; f < out.length; f += 2) {
          const idx = out[f];
          if (scratch[idx] !== UNKNOWN) continue;
          scratch[idx] = out[f + 1];
          trail.push(idx);
          reasonLine[idx] = li;
          isBranch[idx] = 0;
          bumpU(idx, -1);
          hashAssign(idx, out[f + 1]);
          const rl = (idx / puz.width) | 0;
          const cl = puz.height + (idx % puz.width);
          if (!inQ.has(rl)) { inQ.add(rl); queue.push(rl); }
          if (!inQ.has(cl)) { inQ.add(cl); queue.push(cl); }
        }
        if (work.used > work.cap) throw NODEBUDGET;
      }
      return true;
    };
    let nodes = 0;
    const NODE_CAP = ENDGAME_DEEP ? (probe ? 60000 : 30000) : (probe ? 4000 : 700);
    let attemptSalt = 0;
    const dfs = (seedLines, depth = 0) => {
      if (++nodes > NODE_CAP) throw NODEBUDGET;
      const mark = trail.length;
      if (!dfsPropagate(seedLines, depth)) { undo(mark); return false; }
      // Fail-first branching: among lines with few unknowns left,
      // branch on the one with the fewest completions — it
      // constrains the search most and fails fastest. Lines
      // through component cells go first: freed context cells are
      // mostly forced once the component is assigned, so branching
      // on them early only multiplies the search. Completion
      // counts are evaluated for at most a dozen candidate lines
      // (fewest unknowns first) to bound the per-node cost.
      let branchLine = null;
      let branchCnt = Infinity;
      let branchU = Infinity;
      let anyU = false;
      let anyCU = false;
      const candLines = [];
      for (const li of ctxLineIds) {
        const u = lineU[li];
        if (u === 0) continue;
        anyU = true;
        if (lineCU[li] > 0) anyCU = true;
        if (u <= 5) candLines.push(li);
      }
      if (!anyU) return true; // every context line fully assigned
      candLines.sort((a, b) => lineU[a] - lineU[b] || a - b);
      let counted = 0;
      for (const li of candLines) {
        if (anyCU && lineCU[li] === 0) continue;
        if (counted >= 6) break;
        counted++;
        const cnt = countCompletions(puz.lines[li], scratch, 64, work);
        const u = lineU[li];
        if (cnt < branchCnt || (cnt === branchCnt && u < branchU)) {
          branchCnt = cnt;
          branchU = u;
          branchLine = puz.lines[li];
          if (cnt <= 2) break;
        }
      }
      if (!branchLine) {
        let bestU = Infinity;
        for (const li of ctxLineIds) {
          const u = lineU[li];
          if (u > 0 && (!anyCU || lineCU[li] > 0) && u < bestU) { bestU = u; branchLine = puz.lines[li]; }
        }
        branchCnt = countCompletions(branchLine, scratch, 64, work);
      }
      if (branchCnt === 0) { undo(mark); return false; }
      const cnt = cellBranch && anyCU ? Infinity : branchCnt;
      const uCells = [];
      for (let i = 0; i < branchLine.cells.length; i++) {
        const idx = branchLine.cells[i];
        if (scratch[idx] === UNKNOWN) uCells.push(idx);
      }
      const seedOf = (cells) => {
        const seeds = [];
        const seenS = new Set();
        for (const c of cells) {
          const rl = (c / puz.width) | 0;
          const cl = puz.height + (c % puz.width);
          if (!seenS.has(rl)) { seenS.add(rl); seeds.push(rl); }
          if (!seenS.has(cl)) { seenS.add(cl); seeds.push(cl); }
        }
        return seeds;
      };
      if (cnt <= 64) {
        const comps = enumerateCompletions(branchLine, scratch, 64, work);
        const belief = state.bp && state.bp.belief ? state.bp.belief : null;
        const scoreVals = (cells, vals) => {
          let agree = 0;
          for (let j = 0; j < vals.length; j++) {
            const c = cells[j];
            if (hint && vals[j] === hint[c]) agree += 2;
            if (belief) agree += (vals[j] === FILLED ? belief[c] : -belief[c]) / 16;
          }
          let tie = attemptSalt;
          for (let j = 0; j < vals.length; j++) tie = (Math.imul(tie, 31) + vals[j]) % 1000003;
          // Restart diversity: a small salted perturbation of the
          // score, so later attempts dive differently instead of
          // retracing the first attempt's subtree.
          const noise = attemptSalt === 0 ? 0 : (((tie ^ attemptSalt) % 97) / 24 - 2);
          return { agree: agree + noise, tie };
        };
        const scored = comps.map((vals) => ({ cells: uCells, vals, ...scoreVals(uCells, vals) }));
        // One-flip completions: when the branch line itself holds
        // a wrong context cell, the planted completion is not
        // among its completions and every child contradiction is
        // blocker-free. Enumerating completions that flip one
        // context cell of the line puts the planted path back in
        // the tree; its contradiction cores then name blockers.
        if (probe && depth <= 1) {
          const flipCands = branchLine.cells.filter((c) => scratch[c] !== UNKNOWN && state.grid[c] === UNKNOWN
            && (!belief || (belief[c] > 0) !== (scratch[c] === FILLED) || Math.abs(belief[c]) < 2));
          for (const fc of flipCands) {
            const savedVal = scratch[fc];
            hashAssign(fc, savedVal);
            scratch[fc] = UNKNOWN;
            bumpU(fc, 1);
            const flipCells = [];
            for (const c of branchLine.cells) if (scratch[c] === UNKNOWN) flipCells.push(c);
            const flipComps = enumerateCompletions(branchLine, scratch, 8, work);
            for (const vals of flipComps) {
              const fi = flipCells.indexOf(fc);
              if (fi < 0 || vals[fi] === savedVal) continue;
              scored.push({ cells: flipCells, vals, ...scoreVals(flipCells, vals) });
            }
            scratch[fc] = savedVal;
            hashAssign(fc, savedVal);
            bumpU(fc, -1);
            if (scored.length >= 160) break;
          }
          // Two-flip completions at the root: a branch line with
          // two wrong context cells excludes the planted
          // completion from every one-flip child as well.
          if (depth === 0 && scored.length < 160) {
            const ctxCells = flipCands;
            outer: for (let a = 0; a < ctxCells.length; a++) {
              for (let b = a + 1; b < ctxCells.length; b++) {
                const fa = ctxCells[a];
                const fb = ctxCells[b];
                const va = scratch[fa];
                const vb = scratch[fb];
                hashAssign(fa, va);
                scratch[fa] = UNKNOWN;
                bumpU(fa, 1);
                hashAssign(fb, vb);
                scratch[fb] = UNKNOWN;
                bumpU(fb, 1);
                const flipCells = [];
                for (const c of branchLine.cells) if (scratch[c] === UNKNOWN) flipCells.push(c);
                const flipComps = enumerateCompletions(branchLine, scratch, 4, work);
                for (const vals of flipComps) {
                  const ia = flipCells.indexOf(fa);
                  const ib = flipCells.indexOf(fb);
                  if (ia < 0 || ib < 0 || vals[ia] === va || vals[ib] === vb) continue;
                  scored.push({ cells: flipCells, vals, ...scoreVals(flipCells, vals) });
                }
                scratch[fa] = va;
                hashAssign(fa, va);
                bumpU(fa, -1);
                scratch[fb] = vb;
                hashAssign(fb, vb);
                bumpU(fb, -1);
                if (scored.length >= 160) break outer;
              }
            }
          }
        }
        scored.sort((a, b) => b.agree - a.agree || a.tie - b.tie);
        for (const { cells, vals } of scored.slice(0, 96)) {
          // A flip child reassigns context cells: unassign them
          // first so trail/undo bookkeeping stays uniform, then
          // restore their base values after the child returns.
          const flipCells = [];
          for (const c of cells) {
            if (scratch[c] !== UNKNOWN) flipCells.push(c, scratch[c]);
          }
          for (let t = 0; t < flipCells.length; t += 2) {
            hashAssign(flipCells[t], flipCells[t + 1]);
            scratch[flipCells[t]] = UNKNOWN;
            bumpU(flipCells[t], 1);
          }
          const m2 = trail.length;
          for (let j = 0; j < vals.length; j++) { scratch[cells[j]] = vals[j]; trail.push(cells[j]); isBranch[cells[j]] = 1; bumpU(cells[j], -1); hashAssign(cells[j], vals[j]); }
          if (dfs(seedOf(cells), depth + 1)) return true;
          undo(m2);
          for (let t = 0; t < flipCells.length; t += 2) {
            scratch[flipCells[t]] = flipCells[t + 1];
            hashAssign(flipCells[t], flipCells[t + 1]);
            bumpU(flipCells[t], -1);
          }
        }
        undo(mark);
        return false;
      }
      // Too many completions to enumerate: branch on one variable cell.
      const cell = uCells[0];
      const beliefArr = state.bp && state.bp.belief ? state.bp.belief : null;
      const hv = beliefArr && Math.abs(beliefArr[cell]) >= 3
        ? (beliefArr[cell] > 0 ? FILLED : EMPTY)
        : hint ? hint[cell] : FILLED;
      const seeds = seedOf([cell]);
      for (const v of [hv, hv === FILLED ? EMPTY : FILLED]) {
        const m2 = trail.length;
        scratch[cell] = v;
        trail.push(cell);
        isBranch[cell] = 1;
        bumpU(cell, -1);
        hashAssign(cell, v);
        if (dfs(seeds, depth + 1)) return true;
        undo(m2);
      }
      undo(mark);
      return false;
    };
    // Restarted DFS: a single dive order can spend the whole budget
    // in a bad subtree. Attempts cap nodes and reshuffle completion
    // ties by salt; conflict cores accumulate across attempts, so
    // even an undecided test returns a sharper blocker ranking.
    // A probe test runs one attempt only, so its node count is a
    // comparable proof size across candidate freed sets.
    let totalNodes = 0;
    const maxAttempts = probe ? 1 : 14;
    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      attemptSalt = attempt * 7919;
      nodes = 0;
      try {
        const sat = dfs(ctxLineIds);
        totalNodes += nodes;
        return sat ? { sat: true, grid: scratch, nodes: totalNodes } : { sat: false, cores, nodes: totalNodes };
      } catch (e) {
        totalNodes += nodes;
        if (e !== NODEBUDGET && e !== BUDGET) throw e;
        undo(0);
        if (work.used > work.cap) return { budget: true, cores, nodes: totalNodes };
      }
    }
    return { budget: true, cores, nodes: totalNodes };
  };

  let guard = 0;
  const triedComps = new Set();
  let localBase = null;
  while (work.used < work.cap && guard++ < 16) {
    let base = localBase ?? state.best.grid;
    // On large cores the best partial is often a deep CDCL dive:
    // few unknowns but a coherent wrong region (dozens of
    // blockers). A fresh BP decimation from the proven grid has
    // more unknowns but far fewer wrong cells, which makes the
    // component search and blocker extraction much easier.
    let comps = computeComponents(base);
    if (guard === 1 && comps.length > 0 && Math.min(...comps.map((c) => c.length)) > 150 && state.best.unknowns > 200) {
      const dec = bpDecimateFine(puz, state, work, Math.min(work.cap, work.used + 25000000));
      if (dec) {
        let du = 0;
        for (let i = 0; i < N; i++) if (dec[i] === UNKNOWN) du++;
        if (du > 0 && du < state.best.unknowns * 1.6) {
          base = dec;
          comps = computeComponents(base);
        }
      }
    }
    if (comps.length === 0) break;
    comps.sort((a, b) => a.length - b.length || a[0] - b[0]);
    // Skip components already attempted in this call: a tiny
    // blocked component must not starve the large one behind it.
    let comp = comps.find((c) => !triedComps.has(c[0] + ':' + c.length)) ?? comps[0];
    triedComps.add(comp[0] + ':' + comp.length);
    // Exhaustive component search is decisive on small cores and a
    // budget sink on huge ones; large single components belong to the
    // CDCL slices. Skip when the smallest component is still large,
    // unless the whole remaining core is small. When the whole
    // endgame is small, merge every component into one search:
    // blockers of one component hide in lines through another's
    // cells, and only the merged universe contains them all.
    if (comp.length > 1600 && state.best.unknowns > 1600) return false;
    if (state.best.unknowns <= 200) {
      comp = [];
      for (let i = 0; i < N; i++) if (base[i] === UNKNOWN) comp.push(i);
    }
    const varMark = new Uint8Array(N);
    for (const c of comp) varMark[c] = 1;
    state.compFreed ??= new Set();
    const freeable = [];
    const seenF = new Uint8Array(N);
    for (const line of puz.lines) {
      let touches = false;
      for (let i = 0; i < line.cells.length; i++) if (varMark[line.cells[i]]) { touches = true; break; }
      if (!touches) continue;
      for (let i = 0; i < line.cells.length; i++) {
        const c = line.cells[i];
        if (base[c] !== UNKNOWN && state.grid[c] === UNKNOWN && !varMark[c] && !seenF[c]) {
          seenF[c] = 1;
          freeable.push(c);
        }
      }
    }
    const score = (c) => incidence[c] * 2 + state.refutedCount[c] * 20
      + (hint && hint[c] !== base[c] ? 40 : 0)
      + (state.mcBest.grid && state.mcBest.grid[c] !== base[c] ? 25 : 0);
    freeable.sort((a, b) => score(b) - score(a) || a - b);
    // Freed blockers persist across comp calls and passes: core
    // rounds are cumulative work, and restarting the freed set each
    // slice would re-derive the same cores. Cells stay freed while
    // they remain assigned in the best partial and touch the
    // component; a cell the best partial has since changed is
    // simply no longer freeable and drops out.
    state.compFreed ??= new Set();
    const freed = new Set();
    for (const c of state.compFreed) if (seenF[c]) freed.add(c);
    // Each DFS test gets a sub-budget so one undecided test cannot
    // burn the whole slice: the freeing rounds need several tests,
    // and an undecided test still returns its conflict frequencies.
    // Refresh BP beliefs conditional on the current context with
    // freed blockers unclamped: the stored beliefs were computed
    // against the proven grid alone and are near coin-flips in the
    // core, while conditional beliefs know which surroundings are
    // already fixed. Both the DFS completion ordering and the CDCL
    // branching read these beliefs.
    if (comp.length > 100 && work.used < work.cap) {
      const bpGrid = base.slice();
      for (const c of freed) bpGrid[c] = UNKNOWN;
      state.bp = null;
      runBP(puz, state, bpGrid, work, 14, 0.9, false, Math.min(work.cap, work.used + 8000000));
    }
    // Minimize contradiction cores against their branch paths: a
    // core cell is redundant when the branch assignments plus the
    // remaining core cells still contradict under propagation
    // alone. Raw cores run to dozens of trunk bystanders; minimized
    // cores are the handful of cells the contradiction actually
    // needs, which is what makes hitting-set freeing precise.
    const minimizeCores = (cores) => {
      // Shallow contradictions (few branch decisions) pinpoint
      // blockers; deep-dive cores smear across the whole region.
      // Prefer shallow cores when any exist.
      const shallow = cores.filter((c) => c.branch.length <= 8);
      const chosen = (shallow.length > 0 ? shallow : cores).slice(0, 6);
      const out = [];
      for (const core of chosen) {
        const C = core.ctx.filter((c) => base[c] !== UNKNOWN && state.grid[c] === UNKNOWN && !freed.has(c));
        if (C.length <= 12) { out.push(core); continue; }
        const D = core.branch;
        const testContra = (setC) => {
          const g = base.slice();
          for (const c of freed) g[c] = UNKNOWN;
          for (const c of C) if (!setC.has(c)) g[c] = UNKNOWN;
          for (let t = 0; t < D.length; t += 2) g[D[t]] = D[t + 1];
          const seeds = new Set();
          for (let t = 0; t < D.length; t += 2) { seeds.add((D[t] / puz.width) | 0); seeds.add(puz.height + (D[t] % puz.width)); }
          for (const c of setC) { seeds.add((c / puz.width) | 0); seeds.add(puz.height + (c % puz.width)); }
          try { return propagate(puz, g, [...seeds], work, null) < 0; } catch (e) { if (e !== BUDGET) throw e; return false; }
        };
        const setC = new Set(C);
        if (!testContra(setC)) { out.push(core); continue; }
        for (const c of C) {
          setC.delete(c);
          if (!testContra(setC)) setC.add(c);
          if (work.used >= work.cap) break;
        }
        out.push({ ctx: [...setC], branch: D });
      }
      return out;
    };
    const testCapped = (sub, probe = false) => {
      const saved = work.cap;
      const usedBefore = work.used;
      work.cap = Math.min(saved, work.used + sub);
      const rr = testDFS(base, comp, freed, probe, false);
      work.cap = saved;
      rr._proofWork = work.used - usedBefore;
      return rr;
    };
    const testWith = (freedSet, sub, probe = false) => {
      const saved = work.cap;
      work.cap = Math.min(saved, work.used + sub);
      const rr = testDFS(base, comp, freedSet, probe);
      work.cap = saved;
      return rr;
    };
    let r = testCapped(comp.length <= 500 ? (ENDGAME_DEEP ? 240000000 : 60000000) : (ENDGAME_DEEP ? 100000000 : 25000000));
    if (r.cores && r.cores.length > 0) { r._rawCoreSize = r.cores.reduce((a, x) => a + x.ctx.length, 0); r._allCores = r.cores; r.cores = minimizeCores(r.cores); }
    if (!r.sat && !r.budget) {
      // Cells CDCL already refuted are known blockers: free them
      // before paying for MUS extraction.
      let freedRefuted = 0;
      for (const c of freeable) {
        if (state.refutedCount[c] >= 1 && !freed.has(c)) { freed.add(c); state.compFreed.add(c); freedRefuted++; }
      }
      if (freedRefuted > 0 && work.used < work.cap) {
        r = testCapped(ENDGAME_DEEP ? 100000000 : 25000000);
        if (r.sat) { /* fall through to commit */ }
      }
    }
    if (!r.sat && comp.length <= 60 && work.used < work.cap) {
      // Small components: free the entire touching context and
      // let the DFS re-decide it before spending budget on
      // blocker identification. Identification stalls when every
      // contradiction core is dominated by trunk bystanders, but
      // with all context free the planted assignment is in the
      // search space and belief-guided branching finds it by
      // propagation cascade.
      // Free-all additions stay local to this test: persisting
      // thousands of freed cells would bloat every later DFS.
      for (const c of freeable) freed.add(c);
      // Second ring: wrong cells in the freed cells' other lines
      // become the new blockers once the first ring is free.
      {
        const ring2 = new Set();
        for (const c of freed) {
          const rr = (c / puz.width) | 0;
          const cc = c % puz.width;
          const rowLine = puz.lines[rr];
          const colLine = puz.lines[puz.height + cc];
          for (let j = 0; j < rowLine.cells.length; j++) if (Math.abs(j - cc) <= 16) ring2.add(rowLine.cells[j]);
          for (let j = 0; j < colLine.cells.length; j++) if (Math.abs(j - rr) <= 16) ring2.add(colLine.cells[j]);
        }
        for (const x of ring2) {
          if (base[x] !== UNKNOWN && state.grid[x] === UNKNOWN && !freed.has(x)) freed.add(x);
        }
      }
      r = testCapped(Math.min(ENDGAME_DEEP ? 240000000 : 60000000, Math.floor((work.cap - work.used) * 0.4)));
      if (r.cores && r.cores.length > 0) { r._rawCoreSize = r.cores.reduce((a, x) => a + x.ctx.length, 0); r._allCores = r.cores; r.cores = minimizeCores(r.cores); }
    }
    if (!r.sat && !r.budget && comp.length <= 500 && r.cores && r.cores.length > 0) {
      // Proof-size descent for small components: the DFS decides
      // unsatisfiability quickly, and its proof size is a sensitive
      // blocker detector — freeing a true blocker collapses the
      // proof, freeing a bystander barely moves it. Probe the most
      // suspicious core cells one at a time (single-attempt tests,
      // so node counts are comparable), permanently free the one
      // that shrinks the proof most, and repeat. (MUS extraction
      // below is the fallback for larger components, where proofs
      // are too big to compare.)
      const outerBelief = state._outerBelief;
      const evScore = (c) => {
        let s = incidence[c] * 2 + state.refutedCount[c] * 20;
        if (state.mcBest.grid && state.mcBest.grid[c] !== base[c]) s += 30;
        if (outerBelief && (outerBelief[c] > 0) !== (base[c] === FILLED)) s += Math.min(Math.abs(outerBelief[c]), 20);
        return s;
      };
      let pdRounds = 0;
      while (!r.sat && pdRounds++ < (ENDGAME_DEEP ? 40 : 16)) {
        if (work.used >= work.cap) break;
        const candSet = new Set();
        for (const core of r.cores) for (const c of core.ctx) if (base[c] !== UNKNOWN && state.grid[c] === UNKNOWN && !freed.has(c)) candSet.add(c);
        if (candSet.size === 0) break;
        const candidates = [...candSet].sort((a, b) => evScore(b) - evScore(a) || a - b).slice(0, ENDGAME_DEEP ? 20 : 12);
        const baseCoreSize = r.cores ? r.cores.reduce((a, x) => a + x.ctx.length, 0) : 9999;
        const baseScore = (r.nodes ?? 0) * 1000 + baseCoreSize;
        let bestC = -1;
        let bestNodes = Infinity;
        const improvers = [];
        for (const c of candidates) {
          freed.add(c);
          const rr = testCapped(Math.max(2000000, Math.min(ENDGAME_DEEP ? 60000000 : 15000000, Math.floor(((r._proofWork ?? 5000000) * 0.6)))), true);
          freed.delete(c);
          if (rr.sat) { bestC = c; r = rr; break; }
          let coreSize = 9999;
          if (rr.cores && rr.cores.length > 0) {
            const mc = minimizeCores(rr.cores);
            coreSize = mc.reduce((a, x) => a + x.ctx.length, 0);
          }
          const score = rr.budget ? Infinity : rr.nodes * 1000 + coreSize;
          if (score < bestNodes) { bestNodes = score; bestC = c; }
          if (score < baseScore) improvers.push(c);
          if (work.used >= work.cap) break;
        }
        if (r.sat) {
          freed.add(bestC);
          state.compFreed.add(bestC);
          break;
        }
        if (bestC < 0) break;
        const toFree = improvers.length > 0 ? improvers : [bestC];
        for (const c of toFree) { freed.add(c); state.compFreed.add(c); }
        r = testCapped(ENDGAME_DEEP ? 100000000 : 25000000);
        if (r.cores && r.cores.length > 0) { r._rawCoreSize = r.cores.reduce((a, x) => a + x.ctx.length, 0); r._allCores = r.cores; r.cores = minimizeCores(r.cores); }
        if (r.budget) break;
      }
    }
    if (!r.sat) {
      // MUS extraction: contradiction cores depend on the branch
      // assignments that produced them, so they point at correct
      // cells that merely clash with wrong branches. A minimal
      // unsatisfiable subset of the context itself — context cells
      // that are jointly unsatisfiable with the component free, no
      // branch decisions involved — must contain a true blocker
      // (an all-correct subset would admit the planted grid).
      // Deletion-minimize the touching context with probe tests,
      // free the whole MUS, and repeat: each round breaks one
      // unsatisfiable core, and the freed set converges to a
      // correction set.
      // Universe: freeable cells near the component's cells in
      // their lines, widening while MUS rounds stall. Extraction
      // is ddmin-style chunk deletion: try removing large chunks
      // of the fixed set first, so most tests run with nearly the
      // full context fixed and decide in a handful of nodes —
      // unlike QuickXplain, whose near-empty backgrounds force
      // the DFS to solve the puzzle from scratch.
      const windowUniverse = (W) => {
        const seenT = new Set();
        const out = [];
        for (const c of comp) {
          const rr = (c / puz.width) | 0;
          const cc = c % puz.width;
          const rowLine = puz.lines[rr];
          const colLine = puz.lines[puz.height + cc];
          for (let j = 0; j < rowLine.cells.length; j++) {
            if (Math.abs(j - cc) > W) continue;
            const x = rowLine.cells[j];
            if (seenF[x] && !freed.has(x) && !seenT.has(x)) { seenT.add(x); out.push(x); }
          }
          for (let j = 0; j < colLine.cells.length; j++) {
            if (Math.abs(j - rr) > W) continue;
            const x = colLine.cells[j];
            if (seenF[x] && !freed.has(x) && !seenT.has(x)) { seenT.add(x); out.push(x); }
          }
        }
        return out;
      };
      let musRounds = 0;
      let tier = 0;
      const tiers = [32, 1000];
      while (!r.sat && musRounds++ < 6) {
        if (work.used >= work.cap) break;
        const universe = windowUniverse(tiers[tier]);
        if (universe.length === 0) break;
        const musCap = work.used + Math.floor((work.cap - work.used) / 3);
        const fixedTest = (fixedArr) => {
          const fixedSet = new Set(fixedArr);
          const freedTest = new Set(freed);
          for (const x of universe) if (!fixedSet.has(x)) freedTest.add(x);
          return testWith(freedTest, ENDGAME_DEEP ? 6000000 : 1500000, true);
        };
        let C = universe.slice();
        let n = 2;
        let aborted = false;
        while (C.length >= 2) {
          if (work.used >= musCap) { aborted = true; break; }
          const chunkSize = Math.ceil(C.length / n);
          let reduced = false;
          for (let i = 0; i < C.length; i += chunkSize) {
            const trial = C.slice(0, i).concat(C.slice(i + chunkSize));
            if (trial.length === 0) continue;
            const rr = fixedTest(trial);
            if (!rr.sat && !rr.budget) { C = trial; n = Math.max(n - 1, 2); reduced = true; break; }
            if (work.used >= musCap) { aborted = true; break; }
          }
          if (aborted) break;
          if (!reduced) {
            if (n >= C.length) break;
            n = Math.min(C.length, n * 2);
          }
        }
        if (aborted) break;
        const mus = C;
        // ddmin only replaces C with decided-unsatisfiable trials,
        // but when the initial test itself was undecided the final
        // set may never have been verified: check before freeing.
        const verify = fixedTest(mus);
        if (verify.sat || verify.budget) break;
        for (const c of mus) { freed.add(c); state.compFreed.add(c); }
        const prevUnk = r.nodes;
        r = testCapped(ENDGAME_DEEP ? 100000000 : 25000000);
        if (r.budget) break;
        if (!r.sat && tier < tiers.length - 1 && mus.length <= 2) tier++;
      }
    }
    if (!r.sat) {
      // Hitting-set freeing: static evidence ranks the true
      // blockers poorly (a coherent wrong region fools BP, MC, and
      // nogood incidence alike — freeing the top 768 evidence cells
      // still left a 250-cell component unsatisfiable, while
      // freeing its 45 truly wrong cells solved it instantly), and
      // per-cell relevance is nearly as blunt (almost every context
      // cell constrains its line). The DFS's contradiction cores
      // separate blockers from bystanders: freeing a set of cells
      // can only satisfy the component if it hits every core, and
      // blockers appear in cores across the whole tree. Greedily
      // free the cell covering the most uncovered cores until all
      // cores are hit, then retest; new contradictions refine the
      // next round. Evidence batches are the fallback when a test
      // produces no cores.
      let evIdx = 0;
      let rounds = 0;
      // Reserve the second half of the comp budget for the CDCL
      // fallback below: DFS rounds that burn everything leave the
      // stronger engine nothing to run on.
      const roundsCap = work.used + Math.floor((work.cap - work.used) * 0.35);
      while (!r.sat && rounds++ < 8) {
        if (work.used >= roundsCap) break;
        let added = 0;
        if (r.cores && r.cores.length > 0) {
          // Inverse-size-weighted core frequency, sharpened by
          // disagreement with the proven-grid BP beliefs: trunk
          // bystanders appear in every core but agree with BP,
          // while true blockers are exactly the context cells BP
          // (which never saw them fixed) votes against.
          const score = new Map();
          for (const core of r.cores) {
            const cells = core.ctx.filter((c) => base[c] !== UNKNOWN && state.grid[c] === UNKNOWN && !freed.has(c));
            if (cells.length === 0) continue;
            const w = 1 / cells.length;
            for (const c of cells) score.set(c, (score.get(c) ?? 0) + w);
          }
          const outerBelief = state._outerBelief;
          const ranked = [...score.entries()].map(([c, s]) => {
            let mult = 1;
            if (outerBelief && (outerBelief[c] > 0) !== (base[c] === FILLED)) {
              mult += Math.min(Math.abs(outerBelief[c]), 20) / 4;
            }
            return [c, s * mult + state.refutedCount[c] * 0.05];
          }).sort((a, b) => b[1] - a[1] || a[0] - b[0]);
          for (const [c] of ranked.slice(0, 6)) {
            freed.add(c);
            state.compFreed.add(c);
            added++;
          }
          // BP votes against true blockers with high accuracy on
          // context cells: free every core cell it rejects with
          // real confidence, not just the top few.
          if (outerBelief) {
            let extra = 0;
            for (const [c] of ranked) {
              if (extra >= 24) break;
              if (freed.has(c)) continue;
              if ((outerBelief[c] > 0) !== (base[c] === FILLED) && Math.abs(outerBelief[c]) >= 2) {
                freed.add(c);
                state.compFreed.add(c);
                added++;
                extra++;
              }
            }
          }
        }
        if (added === 0) {
          while (evIdx < freeable.length && added < 96) {
            const c = freeable[evIdx++];
            if (!freed.has(c)) { freed.add(c); state.compFreed.add(c); added++; }
          }
          if (added === 0) break;
        }
        r = testCapped(Math.max(1000000, Math.min(ENDGAME_DEEP ? 100000000 : 25000000, roundsCap - work.used)));
        if (r.cores && r.cores.length > 0) { r._rawCoreSize = r.cores.reduce((a, x) => a + x.ctx.length, 0); r._allCores = r.cores; r.cores = minimizeCores(r.cores); }
      }
      if (!r.sat && work.used < work.cap) {
        // CDCL fallback: on large components the plain DFS cannot
        // decide satisfiability inside its sub-budget, while CDCL
        // learning can — and its assumption refutations name the
        // blockers directly. Run the search with the best partial
        // as assumptions and probing off (probing is what starves
        // the branching on these cores); afterwards, free every
        // touching cell the search refuted and retry the DFS.
        const cdclHint = state.mcBest.grid && state.mcBest.cost <= 24 ? state.mcBest.grid : state.bp ? state.bp.val : hint;
        // Touching context cells become decision variables rather
        // than assumptions: refuting a wrong assumption through
        // thousands of assumption levels is far slower than
        // branching on the cell directly with belief guidance.
        const cdclAssumptions = base.slice();
        for (const c of freeable) cdclAssumptions[c] = UNKNOWN;
        for (const c of freed) cdclAssumptions[c] = UNKNOWN;
        let res = null;
        // Diverse CDCL dives, each with its own sub-budget so the
        // first dive cannot starve the rest: trajectories on
        // these cores are brittle, and a fresh dive with a
        // different salt / probing mode / assumption style often
        // lands where the previous one stalled.
        const cdclAttempts = [
          { salt: 424243 + state.compFreed.size * 131, assumptions: base, opts: { probeWorkCap: 25000000 } },
          { salt: 424243 + state.compFreed.size * 131 + 99991, assumptions: cdclAssumptions, opts: { probeWorkCap: 25000000 } },
          { salt: 424243 + state.compFreed.size * 131 + 199982, assumptions: cdclAssumptions, opts: { noProbe: true } },
        ];
        for (let ai = 0; ai < cdclAttempts.length; ai++) {
          const att = cdclAttempts[ai];
          if (work.used >= work.cap) break;
          const savedCap = work.cap;
          const share = 0.5;
          work.cap = Math.min(savedCap, work.used + Math.max(10000000, Math.floor((savedCap - work.used) * share)));
          try {
            res = search(puz, state, work, cdclHint, att.salt, att.assumptions, true, att.opts);
          } catch (e) {
            if (e !== BUDGET) throw e;
          }
          work.cap = savedCap;
          if (res) { state.solvedGrid = res; return true; }
        }
        let addedRefuted = 0;
        for (const c of freeable) {
          if (state.refutedCount[c] >= 1 && !freed.has(c)) { freed.add(c); state.compFreed.add(c); addedRefuted++; }
        }
        if (addedRefuted > 0 && work.used < work.cap) {
          r = testCapped(ENDGAME_DEEP ? 100000000 : 25000000);
        }
      }
      if (!r.sat) continue;
    }
    // Commit: verify the DFS grid against every line before it
    // becomes the best partial. The DFS only constrains lines
    // touching its variables, so a base partial carrying an
    // inconsistency outside that context would otherwise be
    // committed sight unseen; propagation over all lines either
    // certifies the grid (and assigns any cells it forces) or
    // rejects it without touching the best partial.
    const newGrid = r.grid.slice();
    let ok = false;
    try { ok = propagate(puz, newGrid, puz.lines.map((_, i) => i), work, null) >= 0; } catch (e) { if (e !== BUDGET) throw e; return false; }
    if (!ok) continue;
    let unk = 0;
    for (let i = 0; i < N; i++) if (newGrid[i] === UNKNOWN) unk++;
    let baseUnk = 0;
    for (let i = 0; i < N; i++) if (base[i] === UNKNOWN) baseUnk++;
    if (unk >= baseUnk) continue; // no progress on this component; try the next
    if (unk < state.best.unknowns) {
      state.best.grid = newGrid;
      state.best.unknowns = unk;
      localBase = null;
    } else {
      // Progress on a cleaner decimated base that does not beat
      // the best partial's unknown count: keep it as the comp
      // base for the next component instead of discarding it.
      localBase = newGrid;
    }
    if (unk === 0) { state.solvedGrid = newGrid; return true; }
  }
  return false;
}

// Run one pass of alternating local-search and exact-search slices under a
// work cap. Local search has its own cumulative cap: past it, extra flips
// barely improve the hint, so the budget belongs to exact search.
// Line-completion branching DFS (round 4 endgame attack). Starts
// from the pure-logic core (cells forced by line propagation from
// the empty grid — a correct subset of any solution), fixes the
// most confident BP cells, then branches on whole line completions:
// pick the line with the fewest completions, try them in belief
// order, propagate to a fixed point, recurse. A transposition
// table keyed by an incremental assignment hash prunes revisited
// states. Unlike the component attack it never trusts a dead-end
// best partial: every assignment it makes is either logic-forced,
// BP-confident, or an explicit branch it can undo.
function lineBranchSolve(puz, state, work, salt) {
  const N = puz.width * puz.height;
  const L = puz.lines.length;
  const grid = new Int8Array(N);
  const allLines = puz.lines.map((_, i) => i);
  try {
    if (propagate(puz, grid, allLines, work, null) < 0) return false;
  } catch (e) { if (e !== BUDGET) throw e; return false; }
  // Beliefs for ordering: fresh BP on the logic core.
  let belief = new Float64Array(N);
  {
    const bpState = { bp: null };
    try { if (runBP(puz, bpState, grid, work)) belief = bpState.bp.belief; } catch (e) { if (e !== BUDGET) throw e; }
  }
  // Fix very confident cells, then propagate again; on
  // contradiction fall back to the logic core alone.
  const core = grid.slice();
  let decOk = true;
  for (let i = 0; i < N; i++) {
    if (grid[i] === UNKNOWN && Math.abs(belief[i]) >= 8) grid[i] = belief[i] > 0 ? FILLED : EMPTY;
  }
  try {
    if (propagate(puz, grid, allLines, work, null) < 0) decOk = false;
  } catch (e) { if (e !== BUDGET) throw e; return false; }
  if (!decOk) grid.set(core);
  let unknowns = 0;
  for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) unknowns++;
  const mixH = (c, v) => {
    let h = Math.imul(c + 1, 2654435761) ^ Math.imul(v + 7, 40503);
    h = Math.imul(h ^ (h >>> 13), 2246822519);
    return (h ^ (h >>> 15)) | 0;
  };
  let gHash = 0;
  for (let i = 0; i < N; i++) if (grid[i] !== UNKNOWN) gHash ^= mixH(i, grid[i]);
  const seen = new Map();
  const trail = [];
  const assignCell = (idx, v) => { grid[idx] = v; trail.push(idx); gHash ^= mixH(idx, v); unknowns--; };
  const undoTo = (mark) => {
    while (trail.length > mark) {
      const idx = trail.pop();
      gHash ^= mixH(idx, grid[idx]);
      grid[idx] = UNKNOWN;
      unknowns++;
    }
  };
  let bestUnk = unknowns;
  let bestGrid = grid.slice();
  const enumCompletions = (line, capCount) => {
    if (!computeFB(line, grid, work)) return null;
    const { cells, onF, onE, nStates, F, B } = line;
    const n = cells.length;
    const out = [];
    const cur = [];
    const walk = (i, s) => {
      if (out.length >= capCount) return;
      if (i === n) { out.push(cur.slice()); return; }
      const idx = cells[i];
      const bj = (i + 1) * nStates;
      const tf = onF[s];
      const te = onE[s];
      const canF = tf >= 0 && F[bj + tf] && B[bj + tf];
      const canE = te >= 0 && F[bj + te] && B[bj + te];
      const g = grid[idx];
      if (g === FILLED) { if (canF) walk(i + 1, tf); return; }
      if (g === EMPTY) { if (canE) walk(i + 1, te); return; }
      // Try the belief-preferred value first so the cap keeps the
      // most promising completions when enumeration truncates.
      if (belief[idx] >= 0) {
        if (canF) { cur.push(idx, FILLED); walk(i + 1, tf); cur.pop(); cur.pop(); }
        if (canE) { cur.push(idx, EMPTY); walk(i + 1, te); cur.pop(); cur.pop(); }
      } else {
        if (canE) { cur.push(idx, EMPTY); walk(i + 1, te); cur.pop(); cur.pop(); }
        if (canF) { cur.push(idx, FILLED); walk(i + 1, tf); cur.pop(); cur.pop(); }
      }
    };
    walk(0, 0);
    work.used += n * nStates;
    return out;
  };
  const completionScore = (comp) => {
    let sc = 0;
    for (let j = 0; j < comp.length; j += 2) {
      const idx = comp[j];
      sc += comp[j + 1] === FILLED ? belief[idx] : -belief[idx];
      sc += ((mixH(idx, salt) & 1023) / 1024) * 0.01;
    }
    return sc;
  };
  let nodes = 0;
  const dfs = (depth) => {
    if (unknowns === 0) return true;
    if (work.used > work.cap) throw BUDGET;
    const prevDepth = seen.get(gHash);
    if (prevDepth !== undefined && prevDepth <= depth) return false;
    seen.set(gHash, depth);
    if (unknowns < bestUnk) { bestUnk = unknowns; bestGrid = grid.slice(); }
    nodes++;
    // Branch line: among the 14 lines with the fewest unknowns,
    // the one with the fewest completions (capped count). Counting
    // every line per node costs more than the branching saves.
    let bestLine = null;
    let bestCount = Infinity;
    let bestLineUnk = Infinity;
    const cand = [];
    for (let li = 0; li < L; li++) {
      const line = puz.lines[li];
      let u = 0;
      for (let i = 0; i < line.cells.length; i++) if (grid[line.cells[i]] === UNKNOWN) u++;
      if (u === 0) continue;
      cand.push([u, li]);
    }
    cand.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    for (let ci = 0; ci < Math.min(14, cand.length); ci++) {
      const [u, li] = cand[ci];
      const line = puz.lines[li];
      const cnt = countCompletions(line, grid, 48, work);
      if (cnt === 0) return false;
      if (cnt < bestCount || (cnt === bestCount && u < bestLineUnk)) {
        bestCount = cnt; bestLineUnk = u; bestLine = line;
        if (cnt === 2) break;
      }
    }
    if (!bestLine) return unknowns === 0;
    const comps = enumCompletions(bestLine, 256);
    if (!comps || comps.length === 0) return false;
    comps.sort((a, b) => completionScore(b) - completionScore(a));
    for (const comp of comps) {
      const mark = trail.length;
      for (let j = 0; j < comp.length; j += 2) assignCell(comp[j], comp[j + 1]);
      const changed = [];
      let ok = true;
      try {
        const seed = new Set();
        for (let j = 0; j < comp.length; j += 2) {
          const idx = comp[j];
          seed.add((idx / puz.width) | 0);
          seed.add(puz.height + (idx % puz.width));
        }
        const r = propagate(puz, grid, [...seed], work, changed);
        if (r < 0) ok = false;
        else for (const idx of changed) { trail.push(idx); gHash ^= mixH(idx, grid[idx]); unknowns--; }
      } catch (e) {
        if (e !== BUDGET) throw e;
        undoTo(mark);
        throw e;
      }
      if (ok && dfs(depth + 1)) return true;
      undoTo(mark);
      if (work.used > work.cap) throw BUDGET;
    }
    return false;
  };
  let solved = false;
  try { solved = dfs(0); } catch (e) { if (e !== BUDGET) throw e; }
  if (process.env.NONO_DIAG) console.error('LB nodes=' + nodes + ' bestUnk=' + bestUnk + ' solved=' + solved + ' work=' + work.used);
  if (solved) { state.solvedGrid = grid.slice(); return true; }
  if (bestUnk < state.best.unknowns) {
    state.best.grid = bestGrid;
    state.best.unknowns = bestUnk;
  }
  return false;
}

function runSlices(puz, state, cap, slices) {
  const work = { used: 0, cap };
  let sliceEnd = 0;
  const commitDl0 = () => {
    if (state.dl0Grid) {
      for (let i = 0; i < state.grid.length; i++) {
        if (state.dl0Grid[i] !== UNKNOWN && state.grid[i] === UNKNOWN) {
          state.grid[i] = state.dl0Grid[i];
          state.fixed[i] = 1;
        }
      }
      state.dl0Grid = null;
    }
  };
  for (const s of slices) {
    sliceEnd += Math.floor(cap * s.frac);
    work.cap = Math.min(sliceEnd, cap);
    // A slice that exhausts its budget must not take the remaining
    // slices down with it: BUDGET is caught per slice, the work is
    // still charged, and later slices run with whatever budget their
    // cumulative window still holds.
    try {
      if (s.kind === 'mc') {
        const mcCap = Math.min(work.cap, work.used + Math.max(0, MC_WORK_CAP - state.mcUsed));
        if (work.used >= mcCap) continue;
        work.cap = mcCap;
        const before = work.used;
        const opts = s.mode === 'pool' ? { maxSteps: 1200, maxSince: 400, freshOnly: true } : {};
        const res = minConflicts(puz, state.grid, state.fixed, work, state.seedBase + s.salt * 7919, state.mcBest, opts);
        state.mcUsed += work.used - before;
        if (res) { state.solvedGrid = res; return work.used; }
      } else if (s.kind === 'repair') {
        // Assumption-repair loop: decimate, run a short CDCL burst that
        // refutes some of the wrong fixings (each refutation is recorded
        // in state.refuted), then decimate again without them. Iterating
        // short bursts converges far faster than one long search, which
        // spends its budget re-deriving refutations the next decimation
        // round would have avoided outright. Decimation flavors rotate
        // (coarse BP, BP∩MC consensus, fine endgame, MC consensus) so a
        // basin that fools one source is caught by another.
        const sliceEnd = work.cap;
        let round = 0;
        let stallRounds = 0;
        let bestAtRoundStart = state.best.unknowns;
        while (work.used < sliceEnd && round < 64) {
          try {
            work.cap = Math.min(sliceEnd, work.used + 25000000);
            const flavor = round % 5;
            const dec = flavor === 0
              ? bpDecimate(puz, state, 4, work, false, work.cap, false)
              : flavor === 1
                ? bpDecimateXVal(puz, state, work, work.cap, true)
                : flavor === 2
                  ? bpDecimateFine(puz, state, work, work.cap)
                  : flavor === 3
                    ? (mcDecimate(puz, state, work, work.cap) ?? bpDecimate(puz, state, 2, work, true, work.cap, false))
                    : bpDecimate(puz, state, 3, work, true, work.cap, true);
            if (!dec) break;
            let unk = 0;
            for (let i = 0; i < dec.length; i++) if (dec[i] === UNKNOWN) unk++;
            if (unk === 0) { state.solvedGrid = dec; return work.used; }
            // Near-complete dead ends need longer bursts: refuting a
            // coherent wrong region takes a chain of conflicts, and a
            // short burst stops mid-chain.
            work.cap = Math.min(sliceEnd, work.used + (state.best.unknowns < 80 ? 150000000 : 60000000));
            const hint = state.mcBest.grid && state.mcBest.cost <= 24 ? state.mcBest.grid : state.bp ? state.bp.val : hintGrid(state);
            const res = search(puz, state, work, hint, s.salt + round * 131, dec, true);
            commitDl0();
            if (res) { state.solvedGrid = res; return work.used; }
          } catch (e) {
            commitDl0();
            if (e !== BUDGET) throw e;
          }
          if (state.best.unknowns < bestAtRoundStart) { bestAtRoundStart = state.best.unknowns; stallRounds = 0; }
          else if (++stallRounds >= 6) break;
          round++;
        }
        work.cap = sliceEnd;
      } else if (s.kind === 'mcjump') {
        // Basin jump: long local search from the best MC grid with only
        // proven cells frozen. A near-solution (cost in the teens) often
        // needs a coordinated multi-cell flip that exact search refutes
        // only slowly, while ILS kicks can land it directly.
        if (!state.mcBest.grid || work.used >= work.cap) continue;
        const N = puz.width * puz.height;
        const fixed = new Uint8Array(N);
        for (let i = 0; i < N; i++) if (state.grid[i] !== UNKNOWN) fixed[i] = 1;
        const res = minConflicts(puz, state.mcBest.grid, fixed, work, state.seedBase + s.salt * 104729, state.mcBest, { startGrid: state.mcBest.grid, maxSteps: 80000, maxSince: 1500 });
        if (res) { state.solvedGrid = res; return work.used; }
      } else if (s.kind === 'linebranch') {
        if (work.used < work.cap && lineBranchSolve(puz, state, work, s.salt)) return work.used;
      } else if (s.kind === 'comp') {
        // Exact component solve on the best partial: decisive on the
        // small dead-end cores the other slices cycle on. It borrows
        // budget from later slices (their cumulative windows simply
        // shrink): a component test that stops mid-proof wastes
        // everything it spent, while the slices after it are weaker
        // tools for exactly the states comp is built for. Outside
        // the endgame it only diverts budget from the CDCL slices
        // that build the endgame, so there it falls back to a plain
        // search slice.
        if (state.best.unknowns > 1600) {
          const hint = state.mcBest.grid && state.mcBest.cost <= 24 ? state.mcBest.grid : state.bp ? state.bp.val : hintGrid(state);
          if (work.used < work.cap) {
            const res = search(puz, state, work, hint, s.salt, null, false);
            commitDl0();
            if (res) { state.solvedGrid = res; return work.used; }
          }
        } else {
          work.cap = Math.min(cap, Math.max(work.cap, work.used + (ENDGAME_DEEP ? 350000000 : 200000000)));
          if (work.used < work.cap && componentSolve(puz, state, work)) return work.used;
        }
      } else if (s.kind === 'mcexact') {
        // Exact repair around the best local-search grid: branching
        // on completions of its few violated lines. Borrows like
        // comp when the MC grid is close (low cost), since the DFS
        // needs thousands of nodes to decide. With a poor MC grid
        // it cannot win, so fall back to a plain search slice.
        if (!state.mcBest.grid || state.mcBest.cost > (ENDGAME_DEEP ? 40 : 24)) {
          const hint = state.mcBest.grid && state.mcBest.cost <= 24 ? state.mcBest.grid : state.bp ? state.bp.val : hintGrid(state);
          if (work.used < work.cap) {
            const res = search(puz, state, work, hint, s.salt, null, false);
            commitDl0();
            if (res) { state.solvedGrid = res; return work.used; }
          }
        } else {
          if (state.mcBest.cost <= (ENDGAME_DEEP ? 24 : 16)) {
            work.cap = Math.min(cap, Math.max(work.cap, work.used + (ENDGAME_DEEP ? 250000000 : 90000000)));
          }
          if (work.used < work.cap && mcExact(puz, state, work)) return work.used;
        }
      } else if (s.kind === 'mcpolish') {
        // Freeze the cells BP is sure about and let local search repair
        // the ambiguous tail: on cores where exact search thrashes, a
        // handful of flips often closes the last violated lines. A cell
        // is frozen only when independent evidence agrees: BP confidence
        // alone is wrong on dozens of core cells, and freezing a wrong
        // cell makes cost 0 unreachable. When local search already holds
        // a near-solution, polish that grid instead of the BP majority.
        if (work.used >= work.cap) continue;
        const N = puz.width * puz.height;
        const base = new Int8Array(N);
        const fixed = new Uint8Array(N);
        const ag = agreementGrid(state);
        if (state.mcBest.grid && state.mcBest.cost <= 24) {
          for (let i = 0; i < N; i++) {
            if (state.grid[i] !== UNKNOWN) { base[i] = state.grid[i]; fixed[i] = 1; }
            else {
              base[i] = state.mcBest.grid[i];
              if (ag && ag.agree[i] === state.mcBest.grid[i]) fixed[i] = 1;
            }
          }
        } else {
          if (!state.bp) continue;
          hintGrid(state); // populates state.disagree when a pool exists
          for (let i = 0; i < N; i++) {
            if (state.grid[i] !== UNKNOWN) { base[i] = state.grid[i]; fixed[i] = 1; }
            else {
              base[i] = state.bp.val[i];
              const poolAgrees = !state.disagree || !state.disagree[i];
              if (Math.abs(state.bp.belief[i]) >= 5 && poolAgrees) fixed[i] = 1;
            }
          }
        }
        const res = minConflicts(puz, base, fixed, work, state.seedBase + s.salt * 7919, state.mcBest, { startGrid: base, maxSteps: 20000, maxSince: 2500 });
        if (res) { state.solvedGrid = res; return work.used; }
      } else {
        if (work.used >= work.cap) continue;
        let assumptions = null;
        if (s.kind === 'bp' || s.kind === 'decimate' || s.kind === 'bpagree' || s.kind === 'mcdec') {
          // BP decimation first: fix the confident cells and propagate. The
          // decimated grid becomes refutable assumptions for CDCL, so the
          // rare wrong fixings are learned away instead of poisoning the
          // slice. Decimation gets at most ~45% of the slice's remaining
          // budget so the cleanup search always has room to run. When
          // decimation itself contradicts, fall back to the raw confident
          // cells as assumptions. The 'decimate' kind uses the fine
          // endgame decimation (small batches, belief refresh per batch);
          // 'bpagree' requires local-search consensus on top of BP
          // confidence; 'mcdec' decimates from that consensus alone.
          // Cells refuted in earlier rounds stay out of every variant.
          const decCap = work.used + Math.floor((work.cap - work.used) * (s.kind === 'decimate' || s.kind === 'mcdec' ? 0.55 : 0.45));
          const dec = s.kind === 'decimate'
            ? bpDecimateFine(puz, state, work, decCap)
            : s.kind === 'mcdec'
              ? mcDecimate(puz, state, work, decCap)
              : bpDecimate(puz, state, s.threshold ?? 4, work, s.fromBest ?? false, decCap, s.kind === 'bpagree');
          if (dec) {
            assumptions = dec;
            let unk = 0;
            for (let i = 0; i < dec.length; i++) if (dec[i] === UNKNOWN) unk++;
            if (unk === 0) { state.solvedGrid = dec; return work.used; }
          } else if (state.bp) {
            assumptions = new Int8Array(state.grid.length);
            for (let i = 0; i < assumptions.length; i++) {
              if (state.grid[i] === UNKNOWN && !refutedSuspect(state, i, state.bp.val[i]) && Math.abs(state.bp.belief[i]) >= (s.threshold ?? 4)) assumptions[i] = state.bp.val[i];
            }
          }
        } else if (s.kind === 'assume') {
          const ag = agreementGrid(state);
          if (ag) assumptions = ag.agree;
        } else if (s.kind === 'region' && state.best.grid) {
          // A near-complete best partial can be a dead end: a coherent
          // wrong region that propagation cannot see. Free exactly the
          // cells where independent evidence (local-search consensus or
          // strong BP belief) disagrees with the partial, keep the
          // agreed bulk as assumptions, and let search re-decide the
          // disputed region with nogoods guiding it. Beliefs are
          // refreshed on the proven grid first: beliefs left over from
          // a decimation run are conditioned on that run's fixings and
          // would ratify the very region under suspicion.
          try { runBP(puz, state, state.grid, work, BP_MAX_ITERS, BP_DAMPING, true); } catch (e) { if (e !== BUDGET) throw e; }
          assumptions = state.best.grid.slice();
          for (let i = 0; i < assumptions.length; i++) {
            if (state.grid[i] !== UNKNOWN || assumptions[i] === UNKNOWN) continue;
            if (state.mcBest.grid && state.mcBest.grid[i] !== assumptions[i]) assumptions[i] = UNKNOWN;
            else if (state.bp && state.bp.val[i] !== assumptions[i] && Math.abs(state.bp.belief[i]) >= 3) assumptions[i] = UNKNOWN;
          }
        } else if (s.kind === 'drop' && state.best.grid) {
          // Free the best partial's most nogood-implicated cells: cells
          // that keep appearing in learned nogoods are where its wrong
          // region lives, by direct refutation evidence rather than by
          // disagreement with another heuristic grid. The agreed bulk
          // stays as assumptions; search re-decides the implicated set.
          assumptions = state.best.grid.slice();
          const incidence = new Int32Array(assumptions.length);
          for (const ng of state.search.nogoods) {
            for (const q of ng.lits) incidence[q >> 1]++;
          }
          const cand = [];
          for (let i = 0; i < assumptions.length; i++) {
            if (state.grid[i] === UNKNOWN && assumptions[i] !== UNKNOWN && incidence[i] > 0) cand.push(i);
          }
          cand.sort((a, b) => incidence[b] - incidence[a] || a - b);
          const dropN = Math.min(cand.length, 220);
          for (let k = 0; k < dropN; k++) assumptions[cand[k]] = UNKNOWN;
        } else if (s.kind === 'best' && state.best.grid) {
          // Fix the most-determined consistent partial assignment found so
          // far and spend the whole slice on its remaining core.
          assumptions = state.best.grid;
        }
        // A near-zero-cost local-search grid is a sharper phase hint than
        // raw BP beliefs; otherwise BP beliefs win.
        const hint = state.mcBest.grid && state.mcBest.cost <= 24 ? state.mcBest.grid : state.bp ? state.bp.val : hintGrid(state);
        if (work.used < work.cap) {
          const res = search(puz, state, work, hint, s.salt, assumptions, s.kind === 'best' || s.kind === 'assume' || s.kind === 'bp' || s.kind === 'decimate' || s.kind === 'bpagree' || s.kind === 'mcdec' || s.kind === 'region' || s.kind === 'drop');
          commitDl0();
          if (res) { state.solvedGrid = res; return work.used; }
        }
      }
    } catch (e) {
      commitDl0();
      if (e !== BUDGET) throw e;
    }
  }
  return work.used;
}

function gridText(puz, grid) {
  const rows = [];
  for (let y = 0; y < puz.height; y++) {
    let row = '';
    for (let x = 0; x < puz.width; x++) row += grid[y * puz.width + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

function main() {
  const ids = readdirSync(INPUT_DIR).sort();
  const jobs = [];
  for (const id of ids) {
    let puz = null;
    try {
      puz = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
      if (!Number.isFinite(puz.width) || !Number.isFinite(puz.height) || puz.width <= 0 || puz.height <= 0) puz = null;
    } catch {
      puz = null;
    }
    if (!puz) continue;
    jobs.push({ id, puz });
    // Placeholder first: a well-formed answer exists whatever happens later.
    try {
      mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
      const blank = Array.from({ length: puz.height }, () => '.'.repeat(puz.width)).join('\n') + '\n';
      writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), blank);
    } catch { /* the solve below retries the write */ }
  }
  // Smallest puzzles first: quick wins land before any hard puzzle can
  // spend the shared budget.
  const order = [...jobs].sort((a, b) =>
    (a.puz.width * a.puz.height) - (b.puz.width * b.puz.height) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  let globalUsed = 0;
  for (const job of order) {
    try {
      buildLines(job.puz);
      job.state = newJobState(job.puz);
      globalUsed += job.state.initUsed;
    } catch { job.state = null; }
  }
  const writeOut = (job) => {
    try {
      mkdirSync(join(OUTPUT_DIR, job.id), { recursive: true });
      writeFileSync(join(OUTPUT_DIR, job.id, 'solution.txt'), gridText(job.puz, job.state.solvedGrid ?? job.state.best.grid));
    } catch { /* placeholder already written */ }
  };
  // Pass 1: every puzzle gets a modest area-scaled cap. Easy puzzles finish
  // here for almost nothing; hard ones keep their state for later passes.
  // Large puzzles get a BP-led recipe instead: local-search hints alone
  // barely dent a 60-70 grid, while BP decimation collapses most of it,
  // so the strong tool runs first and the cap stays low enough to leave
  // the later passes real budget.
  const PASS1 = [
    { kind: 'mc', mode: 'pool', frac: 0.2, salt: 0 },
    { kind: 'assume', frac: 0.3, salt: 0 },
    { kind: 'mc', mode: 'pool', frac: 0.1, salt: 1 },
    { kind: 'dfs', frac: 0.4, salt: 1 },
  ];
  const PASS1_LARGE = [
    { kind: 'mc', mode: 'pool', frac: 0.15, salt: 0 },
    { kind: 'bp', threshold: 4, frac: 0.36, salt: 1 },
    { kind: 'mcpolish', frac: 0.08, salt: 2 },
    { kind: 'mcexact', frac: 0.1, salt: 5 },
    { kind: 'bp', threshold: 2, fromBest: true, frac: 0.16, salt: 3 },
    { kind: 'dfs', frac: 0.15, salt: 4 },
  ];
  const PASS1_LARGE_CAP = 80000000;
  for (const job of order) {
    if (!job.state || job.state.solvedGrid) continue;
    const area = job.puz.width * job.puz.height;
    const large = area >= 3000;
    const cap = Math.min(large ? PASS1_LARGE_CAP : PASS1_PER_AREA * area, PASS1_MAX, PHASE1_CAP - globalUsed);
    if (cap <= 0) break;
    try {
      const used1 = runSlices(job.puz, job.state, cap, large ? PASS1_LARGE : PASS1);
      globalUsed += used1;
      job.spent = used1;
    } catch { /* keep the best grid found so far */ }
    writeOut(job);
  }
  // Later passes: leftover budget is concentrated on the unsolved puzzles
  // that made the most progress (fewest unknowns left per cell), since a
  // puzzle near completion is the cheapest next point. Each pass uses a
  // fresh salt so the search explores differently.
  for (let pass = 2; pass <= 11; pass++) {
    let unsolved = order.filter((job) => job.state && !job.state.solvedGrid);
    if (unsolved.length === 0) break;
    // Pass 8 is a diversity pass for large puzzles only: it runs the
    // v2-style recipe (coarse BP decimation + assume/best/dfs) with
    // fresh salts on the state passes 1-7 built, funded solely by
    // the cap headroom above PHASE1_CAP.
    if (pass === 8) {
      unsolved = unsolved.filter((job) => job.puz.width * job.puz.height >= 3000);
      if (unsolved.length === 0) continue;
    }
    if (pass === 9) {
      LINE_CACHE_CAP = 512;
      ENDGAME_DEEP = true;
      // Pre-round: refresh MC grids so ordering reflects true
      // distance to a solution.
      for (const job of unsolved) {
        if (PASS9_CAP - globalUsed <= 0) break;
        try {
          const used = runSlices(job.puz, job.state, 8000000, [{ kind: 'mcpolish', frac: 1, salt: 88 }]);
          globalUsed += used;
          job.spent = (job.spent || 0) + used;
        } catch { /* keep best */ }
        if (job.state.solvedGrid) writeOut(job);
      }
      unsolved = unsolved.filter((job) => !job.state.solvedGrid);
      if (unsolved.length === 0) break;
    }
    // The 40-50 band is the cheapest next point after the small puzzles:
    // give it first claim on pass-2 budget before the 60-70 band.
    if (pass === 2) {
      const mid = unsolved.filter((job) => job.puz.width * job.puz.height < 3000);
      if (mid.length > 0) unsolved = mid;
    }
    const remaining = (pass >= 9 ? PASS9_CAP : pass === 8 ? GLOBAL_WORK_CAP : PHASE1_CAP) - globalUsed;
    if (remaining <= 0) { if (pass === 8) continue; break; }
    unsolved.sort((a, b) => {
      if (pass >= 9) {
        const mcA = a.state.mcBest && a.state.mcBest.grid ? a.state.mcBest.cost : Infinity;
        const mcB = b.state.mcBest && b.state.mcBest.grid ? b.state.mcBest.cost : Infinity;
        if (mcA !== mcB) return mcA - mcB;
      }
      return a.state.best.unknowns - b.state.best.unknowns ||
        (b.puz.width * b.puz.height) - (a.puz.width * a.puz.height) ||
        (a.id < b.id ? -1 : 1);
    });
    // Concentrate on the puzzle closest to done: hard puzzles have
    // sharp budget thresholds (a core collapses only after enough
    // contiguous decimation/search work), so spreading a pass evenly
    // leaves every puzzle just short, while funding the leader to
    // completion banks a point and frees its share for the next.
    const weights = unsolved.map((_, i) => pass >= 9 ? [1, 0.4, 0.25, 0.12][i] ?? 0.06 : Math.pow(pass === 7 ? 1.0 : pass >= 3 ? 0.55 : 0.7, i));
    const wSum = weights.reduce((x, y) => x + y, 0);
    // Each pass spends only part of what remains, so the repair passes
    // always get funded: pass 2's long searches are what produce the
    // refutations and clean beliefs the later passes exploit, and
    // letting pass 2 consume everything starves exactly that loop.
    // Three funded passes beat five starved ones: the repair loop
    // needs contiguous budget to iterate.
    // When a stalled large puzzle will get a replay after pass 8,
    // hold back 40% of the pass-8 budget for it.
    const replayPending = pass === 8 && unsolved.some((job) => (job.stallCount || 0) >= 2 && job.puz.width * job.puz.height >= 3000);
    const replayPending9 = pass >= 9 && unsolved.some((job) => (job.stallCount || 0) >= 1);
    const passBudget = pass >= 9 ? Math.floor(remaining * (pass === 9 ? 0.45 : pass === 10 ? 0.6 : replayPending9 ? 0.7 : 1)) : pass === 8 && replayPending ? Math.floor(remaining * 0.6) : pass >= 7 ? remaining : Math.floor(remaining * (pass === 2 ? 0.38 : pass === 3 ? 0.5 : pass === 4 ? 0.55 : pass === 5 ? 0.6 : 0.7));
    // Pass 2 collapses the bulk with coarse decimation; later passes
    // fight over a stubborn core, where fewer and bigger slices win:
    // fine decimation and the cleanup search each need real budget, and
    // splitting a small pass cap seven ways starves both.
    const slices = pass >= 9 ? [
      { kind: 'repair', frac: 0.25, salt: 401 + (pass - 9) * 131 },
      { kind: 'comp', frac: 0.2, salt: 477 + (pass - 9) * 131 },
      { kind: 'mcexact', frac: 0.25, salt: 701 + (pass - 9) * 131 },
      { kind: 'region', frac: 0.15, salt: 702 + (pass - 9) * 131 },
      { kind: 'best', frac: 0.15, salt: 639 + (pass - 9) * 131 },
    ] : pass === 8 ? [
      { kind: 'bp', threshold: 4, frac: 0.2, salt: pass },
      { kind: 'bp', threshold: 4, fromBest: true, frac: 0.2, salt: pass + 40 },
      { kind: 'bp', threshold: 2, frac: 0.14, salt: pass + 20 },
      { kind: 'mcpolish', frac: 0.08, salt: pass + 60 },
      { kind: 'assume', frac: 0.13, salt: pass },
      { kind: 'best', frac: 0.15, salt: pass },
      { kind: 'dfs', frac: 0.1, salt: pass + 10 },
    ] : pass === 2 ? [
      { kind: 'bp', threshold: 4, frac: 0.3, salt: pass },
      { kind: 'bp', threshold: 4, fromBest: true, frac: 0.26, salt: pass + 40 },
      { kind: 'comp', frac: 0.16, salt: pass * 53 },
      { kind: 'mcexact', frac: 0.12, salt: pass * 61 },
      { kind: 'dfs', frac: 0.16, salt: pass + 10 },
    ] : [
      // Later passes run the assumption-repair loop: short decimate /
      // refute bursts that exclude every cell earlier searches refuted,
      // so each round's assumption set is cleaner than the last. The
      // region slice re-decides the disputed cells of a dead-end best
      // partial, and mcjump tries to flip a near-solution home.
      { kind: 'repair', frac: 0.26, salt: pass * 17 },
      { kind: 'comp', frac: 0.26, salt: pass * 53 },
      { kind: 'mcexact', frac: 0.2, salt: pass * 61 },
      { kind: 'best', frac: 0.16, salt: pass * 71 },
      { kind: 'region', frac: 0.05, salt: pass * 31 },
      { kind: 'mcpolish', frac: 0.07, salt: pass + 60 },
    ];
    for (let i = 0; i < unsolved.length; i++) {
      const job = unsolved[i];
      const left = (pass >= 9 ? PASS9_CAP : pass === 8 ? GLOBAL_WORK_CAP : PHASE1_CAP) - globalUsed;
      if (left <= 0) break;
      let cap = Math.min(left, Math.floor((passBudget * weights[i]) / wSum));
      if (cap <= 0) continue;
      // Pass 8 phase A (v2-style) gets up to 380M per puzzle;
      // anything beyond that is reserved for the replay phase.
      if (pass === 8) cap = Math.min(cap, 380000000);
      // A puzzle that has already burned >700M work and still
      // holds a large core is grinding: cap its passes 5-7 so the
      // budget survives for the pass-8 replay. Near-solved puzzles
      // (few unknowns left) are exempt — they are close, and the
      // repair passes finish them.
      if (pass >= 5 && pass <= 7 && (job.spent || 0) > 350000000 && job.state.best.unknowns > 120) cap = Math.min(cap, 25000000);
      if (pass >= 9) {
        const mcC = job.state.mcBest && job.state.mcBest.grid ? job.state.mcBest.cost : Infinity;
        if (mcC > 40 && job.state.best.unknowns > 1000) cap = Math.min(cap, 20000000);
        else if (pass > 9 && (job.p9progress || 0) <= 0 && mcC > 16) cap = Math.min(cap, 10000000);
        else if (pass > 9 && job.p9prevUnk !== undefined && job.state.best.unknowns >= job.p9prevUnk && mcC > 16) cap = Math.min(cap, 15000000);
        job.p9prevUnk = job.state.best.unknowns;
        job.p9mcBefore = mcC;
      }
      const bestBefore = job.state.best.unknowns;
      try {
        const used = runSlices(job.puz, job.state, cap, slices);
        globalUsed += used;
        job.spent = (job.spent || 0) + used;
      } catch { /* keep the best grid found so far */ }
      if (pass >= 9) {
        const mcAfter = job.state.mcBest && job.state.mcBest.grid ? job.state.mcBest.cost : Infinity;
        job.p9progress = (bestBefore - job.state.best.unknowns) + Math.max(0, (job.p9mcBefore === Infinity || job.p9mcBefore === undefined ? 0 : job.p9mcBefore) - (mcAfter === Infinity ? 0 : mcAfter));
      }
      job.stalled = !job.state.solvedGrid && job.state.best.unknowns >= bestBefore;
      job.stallCount = !job.state.solvedGrid && (bestBefore - job.state.best.unknowns) < Math.max(8, Math.floor(job.puz.width * job.puz.height * 0.01)) ? (job.stallCount || 0) + 1 : 0;
      writeOut(job);
    }
    if (pass === 8) {
      // Replay phase: stalled large puzzles still unsolved after
      // the v2-style pass get a fresh-state replay — coarse BP
      // decimation with a large contiguous window collapses
      // puzzles whose best partial is a dead end the repair loop
      // and the v2-style slices both cycle on. Funded by the
      // cap headroom above PHASE1_CAP plus whatever the
      // cumulative-spend cap saved in passes 5-7.
      const eligible = unsolved.filter((job) => job.state && !job.state.solvedGrid && (job.stallCount || 0) >= 2 && job.puz.width * job.puz.height >= 3000);
      eligible.sort((a, b) => a.state.best.unknowns - b.state.best.unknowns || (a.id < b.id ? -1 : 1));
      const eWeights = eligible.map((_, i) => Math.pow(0.6, i));
      const eSum = eWeights.reduce((x, y) => x + y, 0);
      for (let i = 0; i < eligible.length; i++) {
        const job = eligible[i];
        const leftNow = GLOBAL_WORK_CAP - globalUsed;
        if (leftNow <= 0) break;
        const replayCap = Math.min(leftNow, 420000000, Math.floor((leftNow * eWeights[i]) / eSum) + 200000000);
        let fresh = null;
        try { fresh = newJobState(job.puz); } catch { fresh = null; }
        if (!fresh) continue;
        globalUsed += fresh.initUsed;
        let used = 0;
        try {
          used += runSlices(job.puz, fresh, Math.min(80000000, Math.floor(replayCap * 0.24)), PASS1_LARGE);
          if (!fresh.solvedGrid) used += runSlices(job.puz, fresh, replayCap - used, [
            { kind: 'bp', threshold: 4, frac: 0.5, salt: 8 },
            { kind: 'bp', threshold: 4, fromBest: true, frac: 0.3, salt: 48 },
            { kind: 'comp', frac: 0.1, salt: 424 },
            { kind: 'dfs', frac: 0.1, salt: 18 },
          ]);
        } catch { /* keep the original state */ }
        globalUsed += used;
        if (fresh.solvedGrid) {
          job.state.solvedGrid = fresh.solvedGrid;
          job.state.best = fresh.best;
          writeOut(job);
        }
      }
    }
    if (pass === 11) {
      // Pass-9 replay: stalled puzzles get a fresh-state replay
      // funded by the remaining pass-9 budget, split evenly.
      const eligible9 = unsolved.filter((job) => job.state && !job.state.solvedGrid && (job.stallCount || 0) >= 1 && !((job.state.mcBest && job.state.mcBest.grid ? job.state.mcBest.cost : Infinity) > 40 && job.state.best.unknowns > 1000));
      eligible9.sort((a, b) => ((a.state.mcBest && a.state.mcBest.grid ? a.state.mcBest.cost : Infinity) - (b.state.mcBest && b.state.mcBest.grid ? b.state.mcBest.cost : Infinity)) || a.state.best.unknowns - b.state.best.unknowns || (a.id < b.id ? -1 : 1));
      for (let replayRound9 = 0; replayRound9 < 2; replayRound9++) {
        for (let i = 0; i < eligible9.length; i++) {
          const job = eligible9[i];
          if (job.state.solvedGrid) continue;
          const leftNow = PASS9_CAP - globalUsed;
          if (leftNow <= 0) break;
          const replayCap = Math.min(leftNow, 300000000, Math.floor(leftNow / (eligible9.length - i)));
          let fresh = null;
          try { fresh = newJobState(job.puz); } catch { fresh = null; }
          if (!fresh) continue;
          globalUsed += fresh.initUsed;
          let used = 0;
          try {
            used += runSlices(job.puz, fresh, Math.min(80000000, Math.floor(replayCap * 0.24)), PASS1_LARGE);
            if (!fresh.solvedGrid) used += runSlices(job.puz, fresh, replayCap - used, [
              { kind: 'bp', threshold: 4, frac: 0.4, salt: 21 + replayRound9 * 13 },
              { kind: 'bp', threshold: 4, fromBest: true, frac: 0.25, salt: 61 + replayRound9 * 13 },
              { kind: 'comp', frac: 0.15, salt: 437 + replayRound9 * 13 },
              { kind: 'best', frac: 0.1, salt: 51 + replayRound9 * 13 },
              { kind: 'dfs', frac: 0.1, salt: 31 + replayRound9 * 13 },
            ]);
          } catch { /* keep the original state */ }
          globalUsed += used;
          if (fresh.solvedGrid) {
            job.state.solvedGrid = fresh.solvedGrid;
            job.state.best = fresh.best;
            writeOut(job);
          }
        }
        if (PASS9_CAP - globalUsed < 40000000) break;
      }
    }
  }
}

main();
