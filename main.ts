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
const GLOBAL_WORK_CAP = 1650000000;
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
    cost: 0,
    id: 0,
    isRow: true,
    fbState: new Int8Array(n),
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
    for (let a = 0; a < fbActiveLen[i]; a++) {
      const s = fbActive[ai + a];
      visits++;
      if (c !== EMPTY) {
        const t = onF[s];
        if (t >= 0 && !F[fj + t]) { F[fj + t] = 1; fbActive[aj + nextLen++] = t; }
      }
      if (c !== FILLED) {
        const t = onE[s];
        if (t >= 0 && !F[fj + t]) { F[fj + t] = 1; fbActive[aj + nextLen++] = t; }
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
    for (let a = 0; a < fbActiveLen[i]; a++) {
      const s = fbActive[ai + a];
      visits++;
      let v = 0;
      if (c !== EMPTY) { const t = onF[s]; if (t >= 0 && F[bj + t] && B[bj + t]) v = 1; }
      if (!v && c !== FILLED) { const t = onE[s]; if (t >= 0 && F[bj + t] && B[bj + t]) v = 1; }
      if (B[bi + s] !== v) rowChanged = true;
      B[bi + s] = v;
    }
    // Rows before the first change whose values stabilized cannot affect
    // earlier rows (they read only this row's values).
    if (!rowChanged) break;
  }
  for (let i = 0; i < n; i++) line.fbState[i] = grid[cells[i]];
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
  const { cells, onF, onE, nStates, F, B, fbActive, fbActiveLen } = line;
  const n = cells.length;
  let assigned = 0;
  for (let i = 0; i < n; i++) {
    const idx = cells[i];
    if (grid[idx] !== UNKNOWN) continue;
    const ai = i * nStates;
    const bj = (i + 1) * nStates;
    let canF = false;
    let canE = false;
    for (let a = 0; a < fbActiveLen[i]; a++) {
      const s = fbActive[ai + a];
      const tf = onF[s];
      if (tf >= 0 && F[bj + tf] && B[bj + tf]) canF = true;
      const te = onE[s];
      if (te >= 0 && F[bj + te] && B[bj + te]) canE = true;
      if (canF && canE) break;
    }
    if (canF && !canE) { grid[idx] = FILLED; changed.push(idx); assigned++; }
    else if (canE && !canF) { grid[idx] = EMPTY; changed.push(idx); assigned++; }
    else if (!canF && !canE) return -1;
  }
  return assigned;
}

// Number of completions of a line consistent with the grid, capped at
// cap + 1 (enough to decide whether enumerating them is worthwhile).
function countCompletions(line, grid, cap, work) {
  const { cells, onF, onE, accept, nStates } = line;
  const n = cells.length;
  let cur = new Float64Array(nStates);
  let nxt = new Float64Array(nStates);
  cur[0] = 1;
  for (let i = 0; i < n; i++) {
    nxt.fill(0);
    const c = grid[cells[i]];
    for (let s = 0; s < nStates; s++) {
      const ways = cur[s];
      if (ways === 0) continue;
      if (c !== EMPTY) { const t = onF[s]; if (t >= 0) nxt[t] = Math.min(cap + 1, nxt[t] + ways); }
      if (c !== FILLED) { const t = onE[s]; if (t >= 0) nxt[t] = Math.min(cap + 1, nxt[t] + ways); }
    }
    const tmp = cur;
    cur = nxt;
    nxt = tmp;
  }
  let total = 0;
  for (let s = 0; s < nStates; s++) if (accept[s]) total = Math.min(cap + 1, total + cur[s]);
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
  F.fill(0);
  B.fill(0);
  F[0] = 1;
  for (let i = 0; i < n; i++) {
    const idx = cells[i];
    const c = grid[idx];
    const a = odds[idx];
    const fi = i * nStates;
    const fj = (i + 1) * nStates;
    let sum = 0;
    for (let s = 0; s < nStates; s++) {
      const v = F[fi + s];
      if (v === 0) continue;
      if (c !== EMPTY) { const t = onF[s]; if (t >= 0) F[fj + t] += v * a; }
      if (c !== FILLED) { const t = onE[s]; if (t >= 0) F[fj + t] += v; }
    }
    for (let s = 0; s < nStates; s++) sum += F[fj + s];
    if (sum === 0) return false;
    for (let s = 0; s < nStates; s++) F[fj + s] /= sum;
  }
  for (let s = 0; s < nStates; s++) if (accept[s]) B[n * nStates + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const idx = cells[i];
    const c = grid[idx];
    const a = odds[idx];
    const bi = i * nStates;
    const bj = (i + 1) * nStates;
    let sum = 0;
    for (let s = 0; s < nStates; s++) {
      let v = 0;
      if (c !== EMPTY) { const t = onF[s]; if (t >= 0) v += a * B[bj + t]; }
      if (c !== FILLED) { const t = onE[s]; if (t >= 0) v += B[bj + t]; }
      B[bi + s] = v;
      sum += v;
    }
    if (sum === 0) return false;
    for (let s = 0; s < nStates; s++) B[bi + s] /= sum;
  }
  for (let i = 0; i < n; i++) {
    const idx = cells[i];
    if (grid[idx] !== UNKNOWN) continue;
    const a = odds[idx];
    const fi = i * nStates;
    const bj = (i + 1) * nStates;
    let wF = 0;
    let wE = 0;
    for (let s = 0; s < nStates; s++) {
      const v = F[fi + s];
      if (v === 0) continue;
      const tf = onF[s];
      if (tf >= 0) wF += v * a * B[bj + tf];
      const te = onE[s];
      if (te >= 0) wE += v * B[bj + te];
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
function runBP(puz, state, grid, work, maxIters = BP_MAX_ITERS) {
  const N = puz.width * puz.height;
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
      scratch: { F: new Float64Array((maxN + 1) * maxStates), B: new Float64Array((maxN + 1) * maxStates) },
      runs: 0,
    };
  }
  const bp = state.bp;
  const { rowMsg, colMsg, odds, tmp, scratch } = bp;
  for (let iter = 0; iter < maxIters; iter++) {
    let maxDelta = 0;
    for (let i = 0; i < N; i++) odds[i] = Math.exp(Math.max(-20, Math.min(20, colMsg[i])));
    for (const line of puz.lines) {
      if (!line.isRow) continue;
      if (!bpLineMessages(line, grid, odds, tmp, scratch, work)) return false;
    }
    for (let i = 0; i < N; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const nv = (1 - BP_DAMPING) * rowMsg[i] + BP_DAMPING * tmp[i];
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
      const nv = (1 - BP_DAMPING) * colMsg[i] + BP_DAMPING * tmp[i];
      const d = Math.abs(nv - colMsg[i]);
      if (d > maxDelta) maxDelta = d;
      colMsg[i] = nv;
    }
    if (work.used > work.cap) throw BUDGET;
    if (maxDelta < 0.02 && iter >= 3) break;
  }
  for (let i = 0; i < N; i++) {
    bp.belief[i] = bpQuant(rowMsg[i] + colMsg[i]);
    bp.val[i] = bp.belief[i] > 0 ? FILLED : EMPTY;
  }
  bp.runs++;
  return true;
}

// BP decimation: fix confident cells in batches (most confident first),
// propagating after each batch. A batch that contradicts is rolled back
// and its cells marked suspect — CDCL branches on those instead of
// trusting them. Starts from the most-determined consistent partial
// available, so slices deepen cumulatively. Returns the decimated grid
// (a consistent partial), or null when BP itself contradicts.
function bpDecimate(puz, state, threshold, work, fromBest = false) {
  const N = puz.width * puz.height;
  // Two starts, alternated across slices: the clean proven base (safe —
  // assumptions carry only BP-chosen cells) and the deepest consistent
  // partial (deeper, but its search-chosen cells can be wrong and the
  // cleanup search must refute them). Each wins on different instances.
  let grid = (fromBest && state.best.unknowns < state.unknowns ? state.best.grid : state.grid).slice();
  const all = puz.lines.map((_, i) => i);
  const suspect = new Uint8Array(N);
  const countUnk = () => { let u = 0; for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) u++; return u; };
  for (let round = 0; round < 10; round++) {
    // Later rounds warm-start from the previous messages, so a few
    // iterations re-converge beliefs on the deepened grid.
    if (!runBP(puz, state, grid, work, round === 0 ? BP_MAX_ITERS : 6)) return null;
    const cand = [];
    for (let i = 0; i < N; i++) {
      if (grid[i] === UNKNOWN && !suspect[i] && Math.abs(state.bp.belief[i]) >= threshold) cand.push(i);
    }
    if (cand.length === 0) break;
    cand.sort((a, b) => Math.abs(state.bp.belief[b]) - Math.abs(state.bp.belief[a]) || a - b);
    let fixedThisRound = 0;
    const BATCH = 250;
    for (let s = 0; s < cand.length; s += BATCH) {
      const batch = cand.slice(s, s + BATCH);
      const snapshot = grid.slice();
      for (const i of batch) grid[i] = state.bp.val[i];
      const r = propagate(puz, grid, all, work, null);
      if (r < 0) {
        grid = snapshot;
        for (const i of batch) suspect[i] = 1;
        continue;
      }
      fixedThisRound += batch.length;
      const unk = countUnk();
      if (unk < state.best.unknowns) { state.best.grid = grid.slice(); state.best.unknowns = unk; }
      if (unk === 0) return grid;
      if (work.used > work.cap) throw BUDGET;
    }
    if (fixedThisRound === 0) break;
    if (work.used > work.cap) throw BUDGET;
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
    const ai = i * nStates;
    const bj = (i + 1) * nStates;
    let canF = false;
    let canE = false;
    for (let a = 0; a < fbActiveLen[i]; a++) {
      const s = fbActive[ai + a];
      const tf = onF[s];
      if (tf >= 0 && F[bj + tf] && B[bj + tf]) canF = true;
      const te = onE[s];
      if (te >= 0 && F[bj + te] && B[bj + te]) canE = true;
      if (canF && canE) break;
    }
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
function search(puz, state, work, hint, salt, assumptions, assumptionsAsDecisions = false) {
  try {
    const r = searchImpl(puz, state, work, hint, salt, assumptions, assumptionsAsDecisions);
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

function searchImpl(puz, state, work, hint, salt, assumptions, assumptionsAsDecisions = false) {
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
      if (lits.length === 1) { conflict = { seed: lits.slice() }; work.used += wcost; return; }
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
      if (litTrue(other)) { conflict = { seed: lits.slice() }; work.used += wcost; return; }
      // Unit: force `other` false.
      const oc = other >> 1;
      const reason = [];
      for (const q of lits) if (q !== other) reason.push(q);
      wcost += lits.length;
      assign(oc, (other & 1) ? EMPTY : FILLED, reason);
      if (conflict) { work.used += wcost; return; }
    }
    work.used += wcost;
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
        if (cache.size >= 64) cache.delete(cache.keys().next().value);
        cache.set(hash, { h2: lineHash2[li], forced, contra });
      }
      if (contra) {
        const seed = [];
        for (let i = 0; i < line.cells.length; i++) {
          const idx = line.cells[i];
          if (grid[idx] !== UNKNOWN) seed.push(litId(idx, grid[idx]));
        }
        conflict = { seed };
        return;
      }
      if (forced.length === 0) continue;
      // Reason for each forced cell: the line-mates assigned before this
      // solve (they jointly force every cell this solve assigns).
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

  function cancelTo(level) {
    // levelStart[k] is the trail length when level k began, so cancelling
    // to `level` pops back to the start of level + 1 — assignments made at
    // `level` itself (including level-0 assertions after a backjump) stay.
    const target = level >= decisionLevel ? tCell.length : levelStart[level + 1];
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
        return null;
      }
      p = tCell[idx];
      idx--;
      seen[p] = 0;
      pathC--;
      if (pathC <= 0) break;
      reasonLits = tReason[trailPos[p]];
      if (reasonLits === null) break; // p is a decision: it is the UIP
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
    if (learnt.length <= 2 || learnt.length > 24) return learnt;
    minGen++;
    const gen = minGen;
    for (const q of learnt) minInStamp[q >> 1] = gen;
    let calls = 0;
    const redundant = (cell, depth) => {
      work.used += 8;
      if (++calls > 300) return false;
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
    S.conflicts++;
    S.bump *= 1.05;
    if (S.bump > 1e100) {
      for (let i = 0; i < N; i++) S.activity[i] *= 1e-100;
      S.bump = 1;
    }
    const res = analyze(conflict.seed);
    conflict = null;
    if (!res) return false;
    const { assertCell } = res;
    const lits = minimizeLearnt(res.lits);
    // Watch the asserting literal and the highest-level other literal;
    // backjump to that literal's level.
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
    cancelTo(backjumpLevel);
    // Asserting the negation of an assumption means the assumptions are
    // jointly unsatisfiable: keep the nogood, end the slice.
    if (assumptionCells[assertCell]) return false;
    // Assert the negation of the UIP literal.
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
    // Most-confident assumptions first, grouped into a few decision
    // levels by confidence tier: one level per assumption would make
    // every learned nogood span dozens of levels (high LBD, pruned),
    // while tiered levels keep nogoods compact and assertable.
    if (state.bp) order.sort((a, b) => Math.abs(state.bp.belief[b]) - Math.abs(state.bp.belief[a]) || S.activity[b] - S.activity[a] || a - b);
    else order.sort((a, b) => S.activity[b] - S.activity[a] || a - b);
    let curTier = Infinity;
    for (const i of order) {
      if (grid[i] !== UNKNOWN) continue;
      const tier = state.bp ? Math.floor(Math.abs(state.bp.belief[i]) / 3) : 0;
      if (tier !== curTier) { newLevel(); curTier = tier; }
      assign(i, assumptions[i], null);
      if (!conflict) propagateAll();
      if (conflict) {
        if (!learnAndBackjump()) return null;
      }
      if (work.used > work.cap) throw BUDGET;
    }
  } else if (assumptions) {
    for (let i = 0; i < N; i++) {
      if (assumptions[i] === UNKNOWN) continue;
      if (grid[i] !== UNKNOWN) {
        if (grid[i] !== assumptions[i]) return null;
        continue;
      }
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
  if (unknowns < state.best.unknowns) { state.best.grid = grid.slice(); state.best.unknowns = unknowns; }
  entryUnknowns = unknowns;

  // BP guidance for hard cores: beliefs recomputed here and at restarts
  // drive branching, probing order, and phase saving. Small puzzles keep
  // the plain v1 behavior (propagation and probing already finish them).
  let bpActive = false;
  let bpUnknownsAtRun = Infinity;
  if (entryUnknowns > 250) {
    if (runBP(puz, state, grid, work)) {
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
    const phaseWorkCap = unknowns < 300 ? Infinity : entryUnknowns < 2500 ? 8000000 : 4000000;
    const probeCap = decisionLevel === 0 || unknowns < 300 ? 2000 : (unknowns > 2500 ? 400 : unknowns > 1200 ? 700 : 1400);
    for (let pass = 0; pass < 8; pass++) {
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
        // Intersection forcing: each forced cell becomes its own decision
        // level (one decision per level keeps conflict analysis sound).
        const inE = new Map();
        for (let t = 0; t < implied[1].length; t += 2) inE.set(implied[1][t], implied[1][t + 1]);
        let forcedHere = false;
        for (let t = 0; t < implied[0].length; t += 2) {
          const idx = implied[0][t];
          if (inE.get(idx) === implied[0][t + 1] && grid[idx] === UNKNOWN) {
            newLevel();
            assign(idx, implied[0][t + 1], null);
            if (probeBaseLevel === 0 && level0Clean) probeProven.push(idx, implied[0][t + 1]);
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
      if (candidates.length >= 6) break;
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
        const miniCap = Math.min(order.length, 40);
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
          if (work.used - phaseWork0 > 24000000) break;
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
        if (work.used - phaseWork0 > 24000000) return 'none';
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
    if (unknowns < 400 && probeInfo.branchCell >= 0 && grid[probeInfo.branchCell] === UNKNOWN) {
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
    const probeInfo = probingPhase(saltNow);
    if (probeInfo.dead) return null;
    if (unknowns <= 0) continue;
    if (!conflict && lineQueueHead >= lineQueue.length && unknowns < state.best.unknowns) { state.best.grid = grid.slice(); state.best.unknowns = unknowns; }
    if (probeInfo.forcedAny) continue;
    if (unknowns > 600) {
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
      if (bpActive && (restartIdx % 2 === 1 || unknowns < bpUnknownsAtRun * 0.85)) {
        if (runBP(puz, state, grid, work)) bpUnknownsAtRun = unknowns;
      }
    }
  }
}

// Minimum-flip costs for one line under the current complete grid: line.cost
// is the fewest cell flips that would satisfy the clue; Fcost[i]/Ecost[i]
// are the fewest flips with cell i ending FILLED/EMPTY. Fixed cells may not
// flip. Used by local search.
function lineCosts(line, grid, fixed, work) {
  const { cells, onF, onE, accept, nStates, costF, costB, Fcost, Ecost, active, activeLen } = line;
  const n = cells.length;
  // Clear only the entries the previous call set (tracked by the active
  // lists); filling both tables would cost more than the DP itself.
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
  let visits = 0;
  for (let i = 0; i < n; i++) {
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
      visits++;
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
  for (let i = n - 1; i >= 0; i--) {
    const idx = cells[i];
    const a = grid[idx];
    const fx = fixed[idx];
    const bi = i * nStates;
    const bj = (i + 1) * nStates;
    const ai = i * nStates;
    for (let q = 0; q < activeLen[i]; q++) {
      const s = active[ai + q];
      visits++;
      let best = INF;
      if (!fx || a === FILLED) {
        const t = onF[s];
        if (t >= 0 && costB[bj + t] < INF) best = Math.min(best, (a === FILLED ? 0 : 1) + costB[bj + t]);
      }
      if (!fx || a === EMPTY) {
        const t = onE[s];
        if (t >= 0 && costB[bj + t] < INF) best = Math.min(best, (a === EMPTY ? 0 : 1) + costB[bj + t]);
      }
      costB[bi + s] = best;
    }
  }
  for (let i = 0; i < n; i++) {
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
  work.used += visits * 2 + n * 2;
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

// Run one pass of alternating local-search and exact-search slices under a
// work cap. Local search has its own cumulative cap: past it, extra flips
// barely improve the hint, so the budget belongs to exact search.
function runSlices(puz, state, cap, slices) {
  const work = { used: 0, cap };
  let sliceEnd = 0;
  for (const s of slices) {
    sliceEnd += Math.floor(cap * s.frac);
    work.cap = Math.min(sliceEnd, cap);
    if (s.kind === 'mc') {
      const mcCap = Math.min(work.cap, work.used + Math.max(0, MC_WORK_CAP - state.mcUsed));
      if (work.used >= mcCap) continue;
      work.cap = mcCap;
      const before = work.used;
      const opts = s.mode === 'pool' ? { maxSteps: 1200, maxSince: 400, freshOnly: true } : {};
      const res = minConflicts(puz, state.grid, state.fixed, work, state.seedBase + s.salt * 7919, state.mcBest, opts);
      state.mcUsed += work.used - before;
      if (res) { state.solvedGrid = res; return work.used; }
    } else if (s.kind === 'mcpolish') {
      // Freeze the cells BP is sure about and let local search repair
      // the ambiguous tail: on cores where exact search thrashes, a
      // handful of flips often closes the last violated lines.
      if (!state.bp || work.used >= work.cap) continue;
      const N = puz.width * puz.height;
      const base = new Int8Array(N);
      const fixed = new Uint8Array(N);
      for (let i = 0; i < N; i++) {
        if (state.grid[i] !== UNKNOWN) { base[i] = state.grid[i]; fixed[i] = 1; }
        else {
          base[i] = state.bp.val[i];
          if (Math.abs(state.bp.belief[i]) >= 5) fixed[i] = 1;
        }
      }
      const res = minConflicts(puz, base, fixed, work, state.seedBase + s.salt * 7919, state.mcBest, { startGrid: base, maxSteps: 20000, maxSince: 2500 });
      if (res) { state.solvedGrid = res; return work.used; }
    } else {
      if (work.used >= work.cap) continue;
      let assumptions = null;
      if (s.kind === 'bp') {
        // BP decimation first: fix the confident cells and propagate. The
        // decimated grid becomes refutable assumptions for CDCL, so the
        // rare wrong fixings are learned away instead of poisoning the
        // slice. When decimation itself contradicts, fall back to the
        // raw confident cells as assumptions.
        const dec = bpDecimate(puz, state, s.threshold ?? 4, work, s.fromBest ?? false);
        if (dec) {
          assumptions = dec;
          let unk = 0;
          for (let i = 0; i < dec.length; i++) if (dec[i] === UNKNOWN) unk++;
          if (unk === 0) { state.solvedGrid = dec; return work.used; }
        } else if (state.bp) {
          assumptions = new Int8Array(state.grid.length);
          for (let i = 0; i < assumptions.length; i++) {
            if (state.grid[i] === UNKNOWN && Math.abs(state.bp.belief[i]) >= (s.threshold ?? 4)) assumptions[i] = state.bp.val[i];
          }
        }
      } else if (s.kind === 'assume') {
        const ag = agreementGrid(state);
        if (ag) assumptions = ag.agree;
      } else if (s.kind === 'best' && state.best.grid) {
        // Fix the most-determined consistent partial assignment found so
        // far and spend the whole slice on its remaining core.
        assumptions = state.best.grid;
      }
      // A near-zero-cost local-search grid is a sharper phase hint than
      // raw BP beliefs; otherwise BP beliefs win.
      const hint = state.mcBest.grid && state.mcBest.cost <= 24 ? state.mcBest.grid : state.bp ? state.bp.val : hintGrid(state);
      try {
        const res = search(puz, state, work, hint, s.salt, assumptions, s.kind === 'best' || s.kind === 'assume' || s.kind === 'bp');
        if (state.dl0Grid) {
          for (let i = 0; i < state.grid.length; i++) {
            if (state.dl0Grid[i] !== UNKNOWN && state.grid[i] === UNKNOWN) {
              state.grid[i] = state.dl0Grid[i];
              state.fixed[i] = 1;
            }
          }
          state.dl0Grid = null;
        }
        if (res) { state.solvedGrid = res; return work.used; }
      } catch (e) {
        if (state.dl0Grid) {
          for (let i = 0; i < state.grid.length; i++) {
            if (state.dl0Grid[i] !== UNKNOWN && state.grid[i] === UNKNOWN) {
              state.grid[i] = state.dl0Grid[i];
              state.fixed[i] = 1;
            }
          }
          state.dl0Grid = null;
        }
        if (e !== BUDGET) throw e;
      }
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
  const PASS1 = [
    { kind: 'mc', mode: 'pool', frac: 0.2, salt: 0 },
    { kind: 'assume', frac: 0.3, salt: 0 },
    { kind: 'mc', mode: 'pool', frac: 0.1, salt: 1 },
    { kind: 'dfs', frac: 0.4, salt: 1 },
  ];
  for (const job of order) {
    if (!job.state || job.state.solvedGrid) continue;
    const area = job.puz.width * job.puz.height;
    const cap = Math.min(PASS1_PER_AREA * area, PASS1_MAX, GLOBAL_WORK_CAP - globalUsed);
    if (cap <= 0) break;
    try {
      globalUsed += runSlices(job.puz, job.state, cap, PASS1);
    } catch { /* keep the best grid found so far */ }
    writeOut(job);
  }
  // Later passes: leftover budget is concentrated on the unsolved puzzles
  // that made the most progress (fewest unknowns left per cell), since a
  // puzzle near completion is the cheapest next point. Each pass uses a
  // fresh salt so the search explores differently.
  for (let pass = 2; pass <= 6; pass++) {
    let unsolved = order.filter((job) => job.state && !job.state.solvedGrid);
    if (unsolved.length === 0) break;
    // The 40-50 band is the cheapest next point after the small puzzles:
    // give it first claim on pass-2 budget before the 60-70 band.
    if (pass === 2) {
      const mid = unsolved.filter((job) => job.puz.width * job.puz.height < 3000);
      if (mid.length > 0) unsolved = mid;
    }
    const remaining = GLOBAL_WORK_CAP - globalUsed;
    if (remaining <= 0) break;
    unsolved.sort((a, b) => {
      return a.state.best.unknowns - b.state.best.unknowns ||
        (b.puz.width * b.puz.height) - (a.puz.width * a.puz.height) ||
        (a.id < b.id ? -1 : 1);
    });
    const weights = unsolved.map((_, i) => Math.pow(0.75, i));
    const wSum = weights.reduce((x, y) => x + y, 0);
    const slices = [
      { kind: 'bp', threshold: 4, frac: 0.2, salt: pass },
      { kind: 'bp', threshold: 4, fromBest: true, frac: 0.2, salt: pass + 40 },
      { kind: 'bp', threshold: 2, frac: 0.14, salt: pass + 20 },
      { kind: 'mcpolish', frac: 0.08, salt: pass + 60 },
      { kind: 'assume', frac: 0.13, salt: pass },
      { kind: 'best', frac: 0.15, salt: pass },
      { kind: 'dfs', frac: 0.1, salt: pass + 10 },
    ];
    for (let i = 0; i < unsolved.length; i++) {
      const job = unsolved[i];
      const left = GLOBAL_WORK_CAP - globalUsed;
      if (left <= 0) break;
      const cap = Math.min(left, Math.floor((remaining * weights[i]) / wSum));
      if (cap <= 0) continue;
      try {
        globalUsed += runSlices(job.puz, job.state, cap, slices);
      } catch { /* keep the best grid found so far */ }
      writeOut(job);
    }
  }
}

main();
