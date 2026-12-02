// Nonogram solver — original work, written for make.fun competition
// nonogram-solver-01-run-20261202.
//
// Approach:
//  * Exact line solving by dynamic programming: for every row and column we
//    compute, with a forward table (blocks placed from the left) and a
//    backward table (blocks placed from the right), which cells can be
//    filled and which can be empty in *some* placement consistent with the
//    cells already known. A cell forced in every placement is fixed.
//  * Propagation to a fixed point over all rows and columns (work queue:
//    only lines touched by a newly fixed cell are re-solved).
//  * Depth-first search with backtracking when propagation stalls: branch on
//    an unknown cell of the line with the fewest unknowns left, filled
//    first, then empty. Fixed iteration order everywhere.
//  * The search budget is counted in *work* (line solves), never in wall
//    clock time, so two runs on the same input write byte-identical output.
//
// No dependencies, no network, no clock reads, no randomness.

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
const INSTANCES = 10;

// Thrown to unwind the search to the restart loop in solve().
const RESTART: unique symbol = Symbol("restart");

// Global work budget shared by the whole set: counted in line solves.
// Deliberately generous for the practice set, still far inside 60 s.
const WORK_LIMIT = 800000;
// Per-puzzle cap, so one hard puzzle cannot starve the other nine.
const PUZZLE_WORK_LIMIT = 120000;

interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split("\n");
  const head = lines[0].trim().split(/\s+/);
  const w = Number(head[0]);
  const h = Number(head[1]);
  const clue = (l: string): number[] => {
    const t = l.trim();
    return t === "0" || t === "" ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y] ?? "0"));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x] ?? "0"));
  return { w, h, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solver by DP. cells: length n, values UNKNOWN/FILLED/EMPTY.
// out: length n, 0 = not forced, FILLED/EMPTY = forced. Returns false when
// the line has no placement consistent with the known cells.
// ---------------------------------------------------------------------------
class LineDP {
  private pre: Uint8Array;
  private suf: Uint8Array;
  private fPref: Int32Array;
  private ePref: Int32Array;
  private canF: Uint8Array;
  private canE: Uint8Array;
  private fwd: Float64Array;
  private bwd: Float64Array;
  private fillCnt: Float64Array;

  constructor(maxN: number, maxK: number) {
    this.pre = new Uint8Array((maxK + 1) * (maxN + 1));
    this.suf = new Uint8Array((maxK + 1) * (maxN + 1));
    this.fPref = new Int32Array(maxN + 1);
    this.ePref = new Int32Array(maxN + 1);
    this.canF = new Uint8Array(maxN);
    this.canE = new Uint8Array(maxN);
    this.fwd = new Float64Array((maxK + 1) * (maxN + 1));
    this.bwd = new Float64Array((maxK + 1) * (maxN + 1));
    this.fillCnt = new Float64Array(maxN);
  }

  solve(cells: Int8Array, n: number, clue: number[], out: Int8Array): boolean {
    const k = clue.length;
    const W = n + 1;
    const { pre, suf, fPref, ePref, canF, canE } = this;
    fPref[0] = 0;
    ePref[0] = 0;
    for (let i = 0; i < n; i++) {
      fPref[i + 1] = fPref[i] + (cells[i] === FILLED ? 1 : 0);
      ePref[i + 1] = ePref[i] + (cells[i] === EMPTY ? 1 : 0);
    }
    // Forward table: pre[j][p] = blocks 0..j-1 fit in cells [0, p).
    for (let p = 0; p <= n; p++) pre[p] = fPref[p] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const b = clue[j - 1];
      const row = j * W;
      const prow = (j - 1) * W;
      pre[row] = 0;
      for (let p = 1; p <= n; p++) {
        let v = 0;
        if (pre[row + p - 1] === 1 && cells[p - 1] !== FILLED) {
          v = 1; // cell p-1 is a gap
        } else {
          const s = p - b;
          if (s >= 0 && ePref[s + b] - ePref[s] === 0) {
            // block j-1 occupies [s, s+b)
            if (j - 1 === 0) {
              if (fPref[s] === 0) v = 1;
            } else if (s > 0 && pre[prow + s - 1] === 1 && cells[s - 1] !== FILLED) {
              v = 1;
            }
          }
        }
        pre[row + p] = v;
      }
    }
    if (pre[k * W + n] === 0) return false;
    // Backward table: suf[j][p] = blocks j..k-1 fit in cells [p, n).
    const krow = k * W;
    for (let p = 0; p <= n; p++) suf[krow + p] = fPref[n] - fPref[p] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const b = clue[j];
      const row = j * W;
      const nrow = (j + 1) * W;
      suf[row + n] = 0;
      for (let p = n - 1; p >= 0; p--) {
        let v = 0;
        if (cells[p] !== FILLED && suf[row + p + 1] === 1) {
          v = 1; // cell p is a gap
        } else if (p + b <= n && ePref[p + b] - ePref[p] === 0) {
          // block j occupies [p, p+b)
          if (j + 1 === k) {
            if (fPref[n] - fPref[p + b] === 0) v = 1;
          } else if (p + b < n && cells[p + b] !== FILLED && suf[nrow + p + b + 1] === 1) {
            v = 1;
          }
        }
        suf[row + p] = v;
      }
    }
    // Which cells can be empty: some split j has the first j blocks before
    // the cell and the rest after it.
    for (let i = 0; i < n; i++) {
      canE[i] = 0;
      if (cells[i] !== FILLED) {
        for (let j = 0; j <= k; j++) {
          if (pre[j * W + i] === 1 && suf[j * W + i + 1] === 1) {
            canE[i] = 1;
            break;
          }
        }
      }
    }
    // Which cells can be filled: some block j placed at s covers the cell.
    canF.fill(0, 0, n);
    for (let j = 0; j < k; j++) {
      const b = clue[j];
      for (let s = 0; s + b <= n; s++) {
        if (ePref[s + b] - ePref[s] !== 0) continue;
        let preOK: boolean;
        if (j === 0) {
          preOK = fPref[s] === 0;
        } else {
          preOK = s > 0 && pre[j * W + s - 1] === 1 && cells[s - 1] !== FILLED;
        }
        if (!preOK) continue;
        const e = s + b;
        let sufOK: boolean;
        if (j + 1 === k) {
          sufOK = fPref[n] - fPref[e] === 0;
        } else {
          sufOK = e < n && cells[e] !== FILLED && suf[(j + 1) * W + e + 1] === 1;
        }
        if (!sufOK) continue;
        for (let i = s; i < e; i++) canF[i] = 1;
      }
    }
    for (let i = 0; i < n; i++) {
      if (canF[i] === 0 && canE[i] === 0) return false;
      out[i] =
        canF[i] === 1 && canE[i] === 0
          ? FILLED
          : canE[i] === 1 && canF[i] === 0
            ? EMPTY
            : 0;
    }
    return true;
  }

  // Placement counts for marginals: fills fillCnt[i] with the number of
  // placements of the line (consistent with the known cells) in which cell
  // i is filled, and returns the total number of placements (0 if none).
  // Counts are Float64 (exact enough for a search heuristic at these sizes).
  marginals(cells: Int8Array, n: number, clue: number[]): number {
    const k = clue.length;
    const W = n + 1;
    const { fwd, bwd, fPref, ePref, fillCnt } = this;
    fPref[0] = 0;
    ePref[0] = 0;
    for (let i = 0; i < n; i++) {
      fPref[i + 1] = fPref[i] + (cells[i] === FILLED ? 1 : 0);
      ePref[i + 1] = ePref[i] + (cells[i] === EMPTY ? 1 : 0);
    }
    // Forward counts: fwd[j][p] = ways for blocks 0..j-1 in [0, p).
    for (let p = 0; p <= n; p++) fwd[p] = fPref[p] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const b = clue[j - 1];
      const row = j * W;
      const prow = (j - 1) * W;
      fwd[row] = 0;
      for (let p = 1; p <= n; p++) {
        let v = 0;
        if (cells[p - 1] !== FILLED) v += fwd[row + p - 1];
        const s = p - b;
        if (s >= 0 && ePref[s + b] - ePref[s] === 0) {
          if (j - 1 === 0) {
            if (fPref[s] === 0) v += 1;
          } else if (s > 0 && cells[s - 1] !== FILLED) {
            v += fwd[prow + s - 1];
          }
        }
        fwd[row + p] = v;
      }
    }
    const total = fwd[k * W + n];
    if (total === 0) return 0;
    // Backward counts: bwd[j][p] = ways for blocks j..k-1 in [p, n).
    const krow = k * W;
    for (let p = 0; p <= n; p++) bwd[krow + p] = fPref[n] - fPref[p] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const b = clue[j];
      const row = j * W;
      const nrow = (j + 1) * W;
      bwd[row + n] = 0;
      for (let p = n - 1; p >= 0; p--) {
        let v = 0;
        if (cells[p] !== FILLED) v += bwd[row + p + 1];
        if (p + b <= n && ePref[p + b] - ePref[p] === 0) {
          if (j + 1 === k) {
            if (fPref[n] - fPref[p + b] === 0) v += 1;
          } else if (p + b < n && cells[p + b] !== FILLED) {
            v += bwd[nrow + p + b + 1];
          }
        }
        bwd[row + p] = v;
      }
    }
    fillCnt.fill(0, 0, n);
    for (let j = 0; j < k; j++) {
      const b = clue[j];
      for (let s = 0; s + b <= n; s++) {
        if (ePref[s + b] - ePref[s] !== 0) continue;
        let pre: number;
        if (j === 0) {
          pre = fPref[s] === 0 ? 1 : 0;
        } else {
          pre = s > 0 && cells[s - 1] !== FILLED ? fwd[j * W + s - 1] : 0;
        }
        if (pre === 0) continue;
        const e = s + b;
        let suf: number;
        if (j + 1 === k) {
          suf = fPref[n] - fPref[e] === 0 ? 1 : 0;
        } else {
          suf = e < n && cells[e] !== FILLED ? bwd[(j + 1) * W + e + 1] : 0;
        }
        if (suf === 0) continue;
        const wgt = pre * suf;
        for (let i = s; i < e; i++) fillCnt[i] += wgt;
      }
    }
    return total;
  }

  // The per-cell filled counts written by the last marginals() call.
  fillCounts(): Float64Array {
    return this.fillCnt;
  }
}

// ---------------------------------------------------------------------------
// Whole-puzzle solver: queue propagation + DFS.
// ---------------------------------------------------------------------------
class PuzzleSolver {
  private w: number;
  private h: number;
  private rows: number[][];
  private cols: number[][];
  private dp: LineDP;
  private line: Int8Array;
  private forced: Int8Array;
  private work: { used: number };
  private limit = WORK_LIMIT;
  aborted = false;
  nodes = 0;
  // VSIDS-style activity: cells in lines that contradict get bumped, so
  // the search focuses on the conflict region. Restarts (by conflict
  // count, never by clock) keep it deterministic.
  private activity: Float64Array;
  private bump = 1;
  private runConflicts = 0;
  private runLimit = 200;
  private runIndex = 0;

  constructor(p: Puzzle, work: { used: number }) {
    this.w = p.w;
    this.h = p.h;
    this.rows = p.rows;
    this.cols = p.cols;
    const maxN = Math.max(p.w, p.h);
    let maxK = 0;
    for (const c of p.rows) maxK = Math.max(maxK, c.length);
    for (const c of p.cols) maxK = Math.max(maxK, c.length);
    this.dp = new LineDP(maxN, maxK);
    this.line = new Int8Array(maxN);
    this.forced = new Int8Array(maxN);
    this.work = work;
    this.activity = new Float64Array(p.w * p.h);
  }

  // A line just contradicted: bump the activity of its unknown cells so
  // the search branches there next, and count the conflict for restarts.
  private noteConflict(grid: Int8Array, lineIdx: number, isRow: boolean): void {
    if (this.aborted) return;
    this.runConflicts++;
    this.bump *= 1.02;
    const { w, h } = this;
    if (isRow) {
      const base = lineIdx * w;
      for (let x = 0; x < w; x++) {
        if (grid[base + x] === UNKNOWN) this.activity[base + x] += this.bump;
      }
    } else {
      for (let y = 0; y < h; y++) {
        if (grid[y * w + lineIdx] === UNKNOWN) this.activity[y * w + lineIdx] += this.bump;
      }
    }
    if (this.bump > 1e6) {
      for (let i = 0; i < this.activity.length; i++) this.activity[i] *= 1e-6;
      this.bump *= 1e-6;
    }
  }

  // Propagate on grid (mutated in place). Returns false on contradiction.
  // seedIds: line ids to start from (rows 0..h-1, columns h..h+w-1); null
  // seeds every line. A newly fixed cell re-queues the perpendicular line.
  private propagate(grid: Int8Array, seedIds: Int32Array | null): boolean {
    const { w, h } = this;
    const total = w + h;
    const inQueue = new Uint8Array(total);
    // One re-queue per cell fixed (each cell is fixed once), plus the
    // initial sweep: this bound can never overflow.
    const queue = new Int32Array(w * h + total + 64);
    let qh = 0;
    let qt = 0;
    if (seedIds === null) {
      for (let i = 0; i < total; i++) {
        queue[qt++] = i;
        inQueue[i] = 1;
      }
    } else {
      for (let t = 0; t < seedIds.length; t++) {
        const i = seedIds[t];
        if (inQueue[i] === 0) {
          queue[qt++] = i;
          inQueue[i] = 1;
        }
      }
    }
    while (qh < qt) {
      const id = queue[qh++];
      inQueue[id] = 0;
      if (this.work.used >= this.limit) {
        this.aborted = true;
        return false;
      }
      this.work.used++;
      if (id < h) {
        // Row id.
        const y = id;
        const base = y * w;
        for (let x = 0; x < w; x++) this.line[x] = grid[base + x];
        if (!this.dp.solve(this.line, w, this.rows[y], this.forced)) {
          this.noteConflict(grid, y, true);
          return false;
        }
        for (let x = 0; x < w; x++) {
          const f = this.forced[x];
          if (f !== 0 && grid[base + x] === UNKNOWN) {
            grid[base + x] = f;
            const colId = h + x;
            if (inQueue[colId] === 0) {
              queue[qt++] = colId;
              inQueue[colId] = 1;
            }
          }
        }
      } else {
        // Column id - h.
        const x = id - h;
        for (let y = 0; y < h; y++) this.line[y] = grid[y * w + x];
        if (!this.dp.solve(this.line, h, this.cols[x], this.forced)) {
          this.noteConflict(grid, x, false);
          return false;
        }
        for (let y = 0; y < h; y++) {
          const f = this.forced[y];
          if (f !== 0 && grid[y * w + x] === UNKNOWN) {
            grid[y * w + x] = f;
            if (inQueue[y] === 0) {
              queue[qt++] = y;
              inQueue[y] = 1;
            }
          }
        }
      }
    }
    return true;
  }

  private countUnknown(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  // Pick the unknown cell on the line (row or column) with the fewest
  // unknown cells left; ties broken by row-major order (fixed).
  private pickCell(grid: Int8Array): number {
    const { w, h } = this;
    let bestLine = -1;
    let bestCount = Number.MAX_SAFE_INTEGER;
    let bestIsRow = true;
    for (let y = 0; y < h; y++) {
      let c = 0;
      const base = y * w;
      for (let x = 0; x < w; x++) if (grid[base + x] === UNKNOWN) c++;
      if (c > 0 && c < bestCount) {
        bestCount = c;
        bestLine = y;
        bestIsRow = true;
      }
    }
    for (let x = 0; x < w; x++) {
      let c = 0;
      for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) c++;
      if (c > 0 && c < bestCount) {
        bestCount = c;
        bestLine = x;
        bestIsRow = false;
      }
    }
    if (bestLine < 0) return -1;
    if (bestIsRow) {
      const base = bestLine * w;
      for (let x = 0; x < w; x++) if (grid[base + x] === UNKNOWN) return base + x;
    } else {
      for (let y = 0; y < h; y++) if (grid[y * w + bestLine] === UNKNOWN) return y * w + bestLine;
    }
    return -1;
  }

  // Probing: for each unknown cell (row-major order), tentatively set it
  // to filled and to empty and propagate on a copy. If one value
  // contradicts, the other is forced in the real grid and propagation
  // resumes from there. Repeats until a full pass forces nothing.
  // Returns false on contradiction (caller backtracks) or work exhaustion.
  private probe(grid: Int8Array): boolean {
    const { w, h } = this;
    for (;;) {
      let forcedAny = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const y = (cell / w) | 0;
        const x = cell - y * w;
        const seed = new Int32Array(2);
        seed[0] = y;
        seed[1] = h + x;
        let t = grid.slice();
        t[cell] = FILLED;
        if (!this.propagate(t, seed)) {
          if (this.aborted) return false;
          grid[cell] = EMPTY;
          if (!this.propagate(grid, seed)) return false;
          if (this.aborted) return false;
          forcedAny = true;
          continue;
        }
        t = grid.slice();
        t[cell] = EMPTY;
        if (!this.propagate(t, seed)) {
          if (this.aborted) return false;
          grid[cell] = FILLED;
          if (!this.propagate(grid, seed)) return false;
          if (this.aborted) return false;
          forcedAny = true;
          continue;
        }
      }
      if (!forcedAny) return true;
    }
  }

  // Pick the branch cell by activity (VSIDS-style): the unknown cell
  // whose line contradicted most recently, seeded by root marginal
  // certainty. The value order comes from that cell's row+column
  // marginals. Returns null when the work budget runs out mid-computation.
  private pickBranchCell(grid: Int8Array): { cell: number; first: number } | null {
    const { w, h } = this;
    let bestCell = -1;
    let bestAct = -1;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN && this.activity[i] > bestAct) {
        bestAct = this.activity[i];
        bestCell = i;
      }
    }
    if (bestCell < 0) return { cell: -1, first: FILLED };
    const y = (bestCell / w) | 0;
    const x = bestCell - y * w;
    for (let xx = 0; xx < w; xx++) this.line[xx] = grid[y * w + xx];
    const totR = this.dp.marginals(this.line, w, this.rows[y]);
    this.work.used += 2;
    let pR = 0.5;
    if (totR > 0) pR = this.dp.fillCounts()[x] / totR;
    for (let yy = 0; yy < h; yy++) this.line[yy] = grid[yy * w + x];
    const totC = this.dp.marginals(this.line, h, this.cols[x]);
    this.work.used += 2;
    let pC = 0.5;
    if (totC > 0) pC = this.dp.fillCounts()[y] / totC;
    if (this.work.used >= this.limit) this.aborted = true;
    if (this.aborted) return null;
    const p = (pR + pC) / 2;
    return { cell: bestCell, first: p >= 0.5 ? FILLED : EMPTY };
  }

  private search(grid: Int8Array, seedIds: Int32Array | null, depth: number): Int8Array | null {
    this.nodes++;
    if (!this.propagate(grid, seedIds)) return null;
    if (this.aborted) return null;
    if (this.runConflicts >= this.runLimit) throw RESTART;
    if (this.pickCell(grid) < 0) return grid;
    // Full probing at shallow depths, first run only: it is the strongest
    // cheap inference, and it pays for itself by collapsing the tree below.
    if (depth <= 2 && this.runIndex === 0) {
      if (!this.probe(grid)) return null;
      if (this.aborted) return null;
      if (this.runConflicts >= this.runLimit) throw RESTART;
      if (this.pickCell(grid) < 0) return grid;
    }
    const pb = this.pickBranchCell(grid);
    if (pb === null || this.aborted) return null;
    if (pb.cell < 0) return grid;
    const y = Math.floor(pb.cell / this.w);
    const x = pb.cell - y * this.w;
    const seed = new Int32Array([y, this.h + x]);
    const second = pb.first === FILLED ? EMPTY : FILLED;
    const order = [pb.first, second];
    for (let i = 0; i < 2; i++) {
      const next = grid.slice();
      next[pb.cell] = order[i];
      const r = this.search(next, seed, depth + 1);
      if (r !== null) return r;
      if (this.aborted) return null;
    }
    return null;
  }

  // Seed activity from the root marginals: a cell's certainty is how far
  // its filled probability (row and column combined) sits from 1/2.
  private initActivity(grid: Int8Array): void {
    const { w, h } = this;
    for (let y = 0; y < h; y++) {
      const base = y * w;
      for (let x = 0; x < w; x++) this.line[x] = grid[base + x];
      const tot = this.dp.marginals(this.line, w, this.rows[y]);
      if (tot > 0) {
        const fc = this.dp.fillCounts();
        for (let x = 0; x < w; x++) this.activity[base + x] += Math.abs(fc[x] / tot - 0.5);
      }
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) this.line[y] = grid[y * w + x];
      const tot = this.dp.marginals(this.line, h, this.cols[x]);
      if (tot > 0) {
        const fc = this.dp.fillCounts();
        for (let y = 0; y < h; y++) this.activity[y * w + x] += Math.abs(fc[y] / tot - 0.5);
      }
    }
  }

  solve(): Int8Array {
    this.limit = Math.min(WORK_LIMIT, this.work.used + PUZZLE_WORK_LIMIT);
    // rootGrid accumulates the root propagation and the first run's probe;
    // later attempts start from a copy of it, and it is the fallback grid.
    const rootGrid = new Int8Array(this.w * this.h);
    this.initActivity(rootGrid);
    this.runLimit = 200;
    let solved: Int8Array | null = null;
    for (let attempt = 0; attempt < 60; attempt++) {
      this.runConflicts = 0;
      this.runIndex = attempt;
      try {
        solved = this.search(attempt === 0 ? rootGrid : rootGrid.slice(), null, 0);
        break;
      } catch (e) {
        if (e !== RESTART) throw e;
        if (this.aborted) break;
        this.runLimit = Math.floor(this.runLimit * 1.5) + 1;
      }
    }
    if (solved !== null) return solved;
    // Search failed or budget ran out: return the root-propagated partial
    // grid with unknowns guessed empty, so the answer is still well-formed.
    for (let i = 0; i < rootGrid.length; i++) if (rootGrid[i] === UNKNOWN) rootGrid[i] = EMPTY;
    return rootGrid;
  }
}

function idOf(k: number): string {
  return "i" + String(k + 1).padStart(3, "0");
}

function main(): void {
  const work = { used: 0 };
  for (let k = 0; k < INSTANCES; k++) {
    const id = idOf(k);
    const inPath = join(INPUT_DIR, id, "puzzle.txt");
    const outDir = join(OUTPUT_DIR, id);
    let text: string;
    try {
      text = readFileSync(inPath, "utf8");
    } catch {
      continue;
    }
    const puzzle = parsePuzzle(text);
    const solver = new PuzzleSolver(puzzle, work);
    const grid = solver.solve();
    const lines: string[] = [];
    for (let y = 0; y < puzzle.h; y++) {
      let row = "";
      const base = y * puzzle.w;
      for (let x = 0; x < puzzle.w; x++) row += grid[base + x] === FILLED ? "#" : ".";
      lines.push(row);
    }
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, "solution.txt"), lines.join("\n") + "\n", "utf8");
  }
}

main();
