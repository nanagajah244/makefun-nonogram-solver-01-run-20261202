// Nonogram solver: exact DP line solving, propagation with dirty lines,
// full probing at every search node, and depth-first search.
// One run answers every puzzle in the input dir. Deterministic: all
// budgets are counted in work (nodes / probe trials), never wall-clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0; // unknown
const F = 1; // filled
const E = 2; // empty

type Puzzle = { w: number; h: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { w, h, rows, cols };
}

// ---- exact line solver (allocation-free via reused scratch) ------------
// `line` holds U/F/E cells, `clue` the block lengths. Writes into `out` the
// value every consistent placement agrees on (U where they disagree).
// Returns false when no placement is consistent with the known cells.
const MAXL = 256;
const MAXK = 128;
const preE = new Int32Array(MAXL + 1);
const preF = new Int32Array(MAXL + 1);
const fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const bwd = new Uint8Array((MAXK + 1) * (MAXL + 2));
const canE = new Uint8Array(MAXL);
const fill = new Int32Array(MAXL + 1);

function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  // The scratch tables are shared across calls and line lengths. The DP
  // reads two edge entries it never writes (fwd[j][0] for j >= 1 and
  // bwd[j][L] for j < k); reset just those so no stale value from another
  // length leaks in. (A full fill(0) here costs 66 KB of memset per call.)
  const W = L + 1;
  const W2 = L + 2;
  for (let j = 1; j <= k; j++) fwd[j * W] = 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === E ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === F ? 1 : 0);
  }

  // fwd[j*(L+1)+i]: blocks 0..j-1 fit inside [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = preF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[base + i - 1] && line[i - 1] !== F) ok = 1; // cell i-1 empty
      else {
        const s = i - len; // block j-1 ends at i
        if (s >= 0 && preE[i] - preE[s] === 0) {
          if (j === 1) ok = fwd[s];
          else if (s >= 1 && line[s - 1] !== F && fwd[prev + s - 1]) ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W + L]) return false;

  // bwd[j*(L+2)+i]: blocks j..k-1 fit inside [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = preF[L] - preF[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== F && bwd[base + i + 1]) ok = 1; // cell i empty
      else {
        const e = i + len; // block j starts at i
        if (e <= L && preE[e] - preE[i] === 0) {
          if (j === k - 1) ok = bwd[k * W2 + e];
          else if (e < L && line[e] !== F && bwd[next + e + 1]) ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }

  // A cell can be empty iff some split of the blocks leaves it out.
  for (let c = 0; c < L; c++) {
    canE[c] = 0;
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] && bwd[j * W2 + c + 1]) { canE[c] = 1; break; }
    }
  }
  // A cell can be filled iff some consistent block placement covers it.
  for (let c = 0; c <= L; c++) fill[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (preE[s + len] - preE[s] !== 0) continue;
      const left = j === 0 ? !!fwd[s] : (s >= 1 && line[s - 1] !== F && !!fwd[j * W + s - 1]);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? !!bwd[k * W2 + e] : (e < L && line[e] !== F && !!bwd[(j + 1) * W2 + e + 1]);
      if (!right) continue;
      fill[s]++;
      fill[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fill[c];
    const canF = run > 0;
    const canEmpty = canE[c] === 1;
    if (!canF && !canEmpty) return false;
    out[c] = canF && canEmpty ? U : canF ? F : E;
  }
  return true;
}

// ---- grid helpers ------------------------------------------------------
function lineClue(cells: ArrayLike<number>): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === F) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function verify(p: Puzzle, g: Int8Array): boolean {
  const { w, h } = p;
  for (let y = 0; y < h; y++) {
    if (!sameClue(lineClue(g.subarray(y * w, (y + 1) * w)), p.rows[y])) return false;
  }
  const col = new Int8Array(h);
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) col[y] = g[y * w + x];
    if (!sameClue(lineClue(col), p.cols[x])) return false;
  }
  return true;
}

function countUnknown(g: Int8Array): number {
  let n = 0;
  for (let i = 0; i < g.length; i++) if (g[i] === U) n++;
  return n;
}

// ---- propagation to a fixed point --------------------------------------
// Re-solves only the dirty lines (all of them when no dirty set is
// given). A changed cell marks its crossing line dirty. Sequential use
// only, so the dirty sets and line buffers are reused scratch.
type Status = 'solved' | 'stuck' | 'contra';
const propRowDirty = new Uint8Array(MAXL);
const propColDirty = new Uint8Array(MAXL);
const propRowBuf = new Int8Array(MAXL);
const propRowOut = new Int8Array(MAXL);
const propColBuf = new Int8Array(MAXL);
const propColOut = new Int8Array(MAXL);

function propagate(p: Puzzle, g: Int8Array, dirtyRows?: Uint8Array, dirtyCols?: Uint8Array): Status {
  const { w, h } = p;
  const rowDirty = propRowDirty;
  const colDirty = propColDirty;
  for (let y = 0; y < h; y++) rowDirty[y] = dirtyRows ? dirtyRows[y] : 1;
  for (let x = 0; x < w; x++) colDirty[x] = dirtyCols ? dirtyCols[x] : 1;
  const rowBuf = propRowBuf;
  const rowOut = propRowOut;
  const colBuf = propColBuf;
  const colOut = propColOut;
  for (;;) {
    let moved = false;
    for (let y = 0; y < h; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < w; x++) { rowBuf[x] = g[y * w + x]; if (rowBuf[x] === U) unk++; }
      if (!unk) continue;
      // The shared buffers are MAXL long; pass views of the true length.
      if (!solveLine(rowBuf.subarray(0, w), p.rows[y], rowOut.subarray(0, w))) return 'contra';
      for (let x = 0; x < w; x++) {
        if (rowOut[x] !== rowBuf[x]) { g[y * w + x] = rowOut[x]; colDirty[x] = 1; moved = true; }
      }
    }
    for (let x = 0; x < w; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < h; y++) { colBuf[y] = g[y * w + x]; if (colBuf[y] === U) unk++; }
      if (!unk) continue;
      if (!solveLine(colBuf.subarray(0, h), p.cols[x], colOut.subarray(0, h))) return 'contra';
      for (let y = 0; y < h; y++) {
        if (colOut[y] !== colBuf[y]) { g[y * w + x] = colOut[y]; rowDirty[y] = 1; moved = true; }
      }
    }
    if (!moved) {
      for (let i = 0; i < g.length; i++) if (g[i] === U) return 'stuck';
      return verify(p, g) ? 'solved' : 'contra';
    }
  }
}

// ---- probing -----------------------------------------------------------
// One trial: the grid with one cell set to a value, propagated from just
// that cell's row and column. Trials are counted against a shared work
// budget so probing can never run away.
const trialRowDirty = new Uint8Array(MAXL);
const trialColDirty = new Uint8Array(MAXL);

function trial(p: Puzzle, g: Int8Array, cell: number, value: number, budget: { work: number }): { grid: Int8Array; status: Status } {
  const { w, h } = p;
  const copy = g.slice();
  copy[cell] = value;
  for (let y = 0; y < h; y++) trialRowDirty[y] = 0;
  for (let x = 0; x < w; x++) trialColDirty[x] = 0;
  trialRowDirty[(cell / w) | 0] = 1;
  trialColDirty[cell % w] = 1;
  budget.work--;
  const status = propagate(p, copy, trialRowDirty, trialColDirty);
  return { grid: copy, status };
}

// Try every unknown cell both ways: a value that contradicts is ruled
// out (the whole propagated other trial is adopted), and cells both
// trials agree on are kept. Repeats until a full pass moves nothing or
// the work budget runs out. Returns the settle status of the grid.
function probe(p: Puzzle, g: Int8Array, budget: { work: number }, floor: number): Status {
  let status = propagate(p, g);
  if (status !== 'stuck') return status;
  for (let moved = true; moved && budget.work > floor;) {
    moved = false;
    for (let cell = 0; cell < g.length && budget.work > floor; cell++) {
      if (g[cell] !== U) continue;
      const a = trial(p, g, cell, F, budget);
      if (a.status === 'solved') { g.set(a.grid); return 'solved'; }
      if (budget.work <= floor) return 'stuck';
      const b = trial(p, g, cell, E, budget);
      if (b.status === 'solved') { g.set(b.grid); return 'solved'; }
      if (a.status === 'contra' && b.status === 'contra') return 'contra';
      let changed = false;
      if (a.status === 'contra') { g.set(b.grid); changed = true; }
      else if (b.status === 'contra') { g.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < g.length; i++) {
          if (g[i] === U && a.grid[i] !== U && a.grid[i] === b.grid[i]) { g[i] = a.grid[i]; changed = true; }
        }
        if (changed) {
          // Re-propagate from the newly set cells.
          const s = propagate(p, g);
          if (s !== 'stuck') return s;
        }
      }
      if (changed) moved = true;
    }
  }
  return countUnknown(g) === 0 ? (verify(p, g) ? 'solved' : 'contra') : 'stuck';
}

// ---- depth-first search ------------------------------------------------
// At each node: probe, then branch on the first unknown cell of the line
// (row or column) with the fewest unknown cells. Budgets are counted
// work, never time.
function branchCell(p: Puzzle, g: Int8Array): number {
  const { w, h } = p;
  let best = -1;
  let bestN = Infinity;
  for (let y = 0; y < h; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < w; x++) {
      if (g[y * w + x] === U) { n++; if (first < 0) first = y * w + x; }
    }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  for (let x = 0; x < w; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < h; y++) {
      if (g[y * w + x] === U) { n++; if (first < 0) first = y * w + x; }
    }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  return best;
}

function search(p: Puzzle, g: Int8Array, budget: { work: number }, floor: number): Int8Array | null {
  const status = probe(p, g, budget, floor);
  if (status === 'solved') return g;
  if (status === 'contra') return null;
  if (budget.work <= floor) return null;
  const cell = branchCell(p, g);
  if (cell < 0) return null;
  for (const v of [F, E]) {
    if (budget.work <= floor) return null;
    const next = g.slice();
    next[cell] = v;
    const found = search(p, next, budget, floor);
    if (found) return found;
  }
  return null;
}

// ---- per-puzzle driver --------------------------------------------------
function solvePuzzle(p: Puzzle, budget: { work: number }, floor: number): Int8Array {
  const g = new Int8Array(p.w * p.h);
  const s = propagate(p, g);
  if (s === 'solved') return g;
  if (s === 'contra') return g; // no solution exists; still answer in format
  const found = search(p, g, budget, floor);
  if (found) return found;
  // Fallback: best partial grid, unknowns written empty (still in format).
  return g;
}

function gridText(p: Puzzle, g: Int8Array): string {
  let out = '';
  for (let y = 0; y < p.h; y++) {
    for (let x = 0; x < p.w; x++) out += g[y * p.w + x] === F ? '#' : '.';
    out += '\n';
  }
  return out;
}

// ---- main ---------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles: { id: string; p: Puzzle }[] = ids.map((id) => ({
  id,
  p: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
}));
// Small puzzles first: cheap points banked before the big searches.
puzzles.sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h);
// One deterministic work budget for the whole run, spent as probe trials.
// Per-puzzle caps keep the four big puzzles from eating the run; the
// global cap bounds total wall time (about 0.1 ms per trial locally).
const budget = { work: 120000 };
for (const { id, p } of puzzles) {
  const cells = p.w * p.h;
  const cap = Math.min(60000, 6000 + cells * 8);
  // This puzzle may spend at most `cap` work; the floor reserves the rest.
  const floor = Math.max(0, budget.work - cap);
  const g = solvePuzzle(p, budget, floor);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, g));
}
