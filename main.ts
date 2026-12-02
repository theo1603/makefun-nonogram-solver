// Nonogram solver.
// Exact line solving by forward/backward placement DP, iterated to a fixed
// point, plus belief propagation (BP) with decimation: BP messages between
// row and column line-solvers (cavity messages, so no double counting)
// polarise towards the solution; the most polarised cells are fixed in
// batches, with propagation after each batch and halving/backtracking when
// a batch contradicts. The remainder is finished by depth-first search
// branching on whole lines (fewest consistent placements first, placements
// probed with propagation). Fully deterministic: fixed iteration orders,
// fixed BP iteration counts and a fixed work budget, no clock, no
// randomness. Plain JavaScript in a .ts file (erasable syntax only).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget, in DP cells (blocks x line length). The small puzzles need
// almost nothing, the mid-size ones need tens of millions (probing), and
// the largest ones are capped so a stuck search cannot eat the whole wall.
// Per puzzle: at least 5M, at most 90M, scaled by area in between; the
// global cap bounds the run.
const TOTAL_WORK = 800_000_000;
const PER_PUZZLE_MIN = 5_000_000;
const PER_PUZZLE_MAX = 90_000_000;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

class Puzzle {
  constructor(p) {
    this.p = p;
    this.W = p.width;
    this.H = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(this.W * this.H);
    this.work = 0;
    this.nodes = 0;
    this.budget = 0;
    // Scratch, sized for the longest line and the longest clue list.
    const L = Math.max(this.W, this.H);
    let K = 0;
    for (const c of [...this.rows, ...this.cols]) K = Math.max(K, c.length);
    this.K = K;
    this.L = L;
    this.fillPref = new Int32Array(L + 1);
    this.emptyPref = new Int32Array(L + 1);
    this.fwd = new Uint8Array((K + 1) * (L + 1));
    this.bwd = new Uint8Array((K + 1) * (L + 2));
    this.cnt = new Float64Array((K + 1) * (L + 1));
    this.canFill = new Uint8Array(L);
    this.canEmpty = new Uint8Array(L);
    this.line = new Int8Array(L);
    this.out = new Int8Array(L);
    this.rowDirty = new Uint8Array(this.H).fill(1);
    this.colDirty = new Uint8Array(this.W).fill(1);
    this.rowUnknown = new Int32Array(this.H).fill(this.W);
    this.colUnknown = new Int32Array(this.W).fill(this.H);
    // BP scratch (reused, so no allocation in the hot loop).
    this.bpFwd = new Float64Array((K + 1) * (L + 1));
    this.bpBwd = new Float64Array((K + 1) * (L + 2));
    this.bpLine = new Int8Array(L);
    this.bpW = new Float64Array(L);
    this.bpRow = new Float64Array(this.W * this.H);
    this.bpCol = new Float64Array(this.W * this.H);
    this.mRow = new Float64Array(this.W * this.H).fill(0.5);
    this.mCol = new Float64Array(this.W * this.H).fill(0.5);
  }

  // Prefix counts of FILLED / EMPTY cells in line[0..i).
  prefixes(line, n) {
    const fp = this.fillPref;
    const ep = this.emptyPref;
    fp[0] = 0;
    ep[0] = 0;
    for (let i = 0; i < n; i++) {
      fp[i + 1] = fp[i] + (line[i] === FILLED ? 1 : 0);
      ep[i + 1] = ep[i] + (line[i] === EMPTY ? 1 : 0);
    }
  }

  // Solve one line exactly. Returns -1 contradiction, 0 unchanged, 1 changed.
  // out[] receives the resolved line (UNKNOWN where still undetermined).
  solveLine(line, clue, n, out) {
    const k = clue.length;
    const W1 = n + 1;
    const fwd = this.fwd;
    const bwd = this.bwd;
    this.prefixes(line, n);
    const fp = this.fillPref;
    const ep = this.emptyPref;
    const noFilled = (a, b) => fp[b] - fp[a] === 0;
    const noEmpty = (a, b) => ep[b] - ep[a] === 0;
    this.work += (k + 1) * (n + 1);
    // fwd[j][i]: blocks 0..j-1 fit in [0,i).
    for (let i = 0; i <= n; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      fwd[base] = 0; // no blocks fit in zero cells
      for (let i = 1; i <= n; i++) {
        let ok = 0;
        if (fwd[base + i - 1] && line[i - 1] !== FILLED) ok = 1;
        if (!ok) {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (j === 1) ok = fwd[s] ? 1 : 0;
            else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (!fwd[k * W1 + n]) return -1;
    // bwd[j][i]: blocks j..k-1 fit in [i,n).
    const W2 = n + 2;
    for (let i = 0; i <= n; i++) bwd[k * W2 + i] = noFilled(i, n) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      bwd[base + n] = 0; // blocks remain past the line's end
      for (let i = n - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
        if (!ok) {
          const e = i + len;
          if (e <= n && noEmpty(i, e)) {
            if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
            else if (e < n && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
          }
        }
        bwd[base + i] = ok;
      }
    }
    const canFill = this.canFill;
    const canEmpty = this.canEmpty;
    for (let c = 0; c < n; c++) {
      canEmpty[c] = 0;
      canFill[c] = 0;
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const jb = j * W2;
      const j1 = (j + 1) * W2;
      for (let s = 0; s + len <= n; s++) {
        if (!noEmpty(s, s + len)) continue;
        let left;
        if (j === 0) left = fwd[s] ? 1 : 0;
        else left = s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] ? 1 : 0;
        if (!left) continue;
        const e = s + len;
        let right;
        if (j === k - 1) right = bwd[k * W2 + e] ? 1 : 0;
        else right = e < n && line[e] !== FILLED && bwd[j1 + e + 1] ? 1 : 0;
        if (!right) continue;
        for (let c = s; c < e; c++) canFill[c] = 1;
      }
    }
    let changed = 0;
    for (let c = 0; c < n; c++) {
      if (line[c] !== UNKNOWN) {
        out[c] = line[c];
        continue;
      }
      const f = canFill[c] === 1;
      const e = canEmpty[c] === 1;
      if (!f && !e) return -1;
      if (f && !e) {
        out[c] = FILLED;
        changed = 1;
      } else if (e && !f) {
        out[c] = EMPTY;
        changed = 1;
      } else {
        out[c] = UNKNOWN;
      }
    }
    return changed;
  }

  // Number of placements of `clue` consistent with `line`, capped at cap.
  countPlacements(line, clue, n, cap) {
    const k = clue.length;
    const W1 = n + 1;
    const cnt = this.cnt;
    this.prefixes(line, n);
    const fp = this.fillPref;
    const ep = this.emptyPref;
    this.work += (k + 1) * (n + 1);
    for (let i = 0; i <= n; i++) cnt[i] = fp[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      cnt[base] = 0; // no blocks fit in zero cells
      for (let i = 1; i <= n; i++) {
        let v = line[i - 1] !== FILLED ? cnt[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && ep[i] - ep[s] === 0) {
          if (j === 1) v += cnt[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[prev + s - 1];
          if (v > cap) v = cap;
        }
        cnt[base + i] = v > cap ? cap : v;
      }
    }
    return cnt[k * W1 + n];
  }

  // Enumerate placements of `clue` consistent with `line` (at most cap of
  // them), each as an Int8Array line, in lexicographic start order.
  enumPlacements(line, clue, n, cap, outList) {
    const k = clue.length;
    const cur = new Int8Array(n).fill(EMPTY);
    const rec = (j, pos) => {
      if (outList.length >= cap) return;
      if (j === k) {
        for (let i = pos; i < n; i++) if (line[i] === FILLED) return;
        outList.push(cur.slice());
        return;
      }
      const len = clue[j];
      // Latest start that still leaves room for the remaining blocks.
      let rest = 0;
      for (let t = j + 1; t < k; t++) rest += clue[t] + 1;
      const last = n - len - rest;
      for (let s = pos; s <= last; s++) {
        if (s > pos && line[s - 1] === FILLED) break;
        let ok = true;
        for (let i = pos; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
        if (!ok) break;
        for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
        if (!ok) continue;
        if (s + len < n && line[s + len] === FILLED) continue;
        for (let i = s; i < s + len; i++) cur[i] = FILLED;
        rec(j + 1, s + len + 1);
        for (let i = s; i < s + len; i++) cur[i] = EMPTY;
        if (outList.length >= cap) return;
      }
    };
    rec(0, 0);
  }

  // Verify a fully known line against its clue (cheap scan).
  lineOk(line, clue, n) {
    let b = 0;
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (line[i] === FILLED) run++;
      else if (run > 0) {
        if (b >= clue.length || clue[b] !== run) return false;
        b++;
        run = 0;
      }
    }
    if (run > 0) {
      if (b >= clue.length || clue[b] !== run) return false;
      b++;
    }
    return b === clue.length;
  }

  // Propagate dirty lines to a fixed point. Returns 'ok', 'bad' or 'abort'.
  propagate() {
    const W = this.W;
    const H = this.H;
    const g = this.grid;
    for (;;) {
      let moved = false;
      for (let y = 0; y < H; y++) {
        if (!this.rowDirty[y]) continue;
        this.rowDirty[y] = 0;
        if (this.rowUnknown[y] === 0) {
          for (let x = 0; x < W; x++) this.line[x] = g[y * W + x];
          if (!this.lineOk(this.line, this.rows[y], W)) return 'bad';
          continue;
        }
        for (let x = 0; x < W; x++) this.line[x] = g[y * W + x];
        const r = this.solveLine(this.line, this.rows[y], W, this.out);
        if (r < 0) return 'bad';
        if (this.work > this.budget) return 'abort';
        if (r > 0) {
          moved = true;
          for (let x = 0; x < W; x++) {
            if (this.out[x] !== this.line[x]) {
              g[y * W + x] = this.out[x];
              this.rowUnknown[y]--;
              this.colUnknown[x]--;
              this.colDirty[x] = 1;
            }
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!this.colDirty[x]) continue;
        this.colDirty[x] = 0;
        if (this.colUnknown[x] === 0) {
          for (let y = 0; y < H; y++) this.line[y] = g[y * W + x];
          if (!this.lineOk(this.line, this.cols[x], H)) return 'bad';
          continue;
        }
        for (let y = 0; y < H; y++) this.line[y] = g[y * W + x];
        const r = this.solveLine(this.line, this.cols[x], H, this.out);
        if (r < 0) return 'bad';
        if (this.work > this.budget) return 'abort';
        if (r > 0) {
          moved = true;
          for (let y = 0; y < H; y++) {
            if (this.out[y] !== this.line[y]) {
              g[y * W + x] = this.out[y];
              this.colUnknown[x]--;
              this.rowUnknown[y]--;
              this.rowDirty[y] = 1;
            }
          }
        }
      }
      if (!moved) return 'ok';
    }
  }

  unknownTotal() {
    let t = 0;
    for (let y = 0; y < this.H; y++) t += this.rowUnknown[y];
    return t;
  }

  snapshot() {
    return { grid: this.grid.slice(), rowU: this.rowUnknown.slice(), colU: this.colUnknown.slice() };
  }

  restore(s) {
    this.grid.set(s.grid);
    this.rowUnknown.set(s.rowU);
    this.colUnknown.set(s.colU);
    this.rowDirty.fill(0);
    this.colDirty.fill(0);
  }

  // Mark the lines crossing cell as dirty.
  dirtyCell(cell) {
    this.rowDirty[(cell / this.W) | 0] = 1;
    this.colDirty[cell % this.W] = 1;
  }

  // Set one cell to a value, updating counts and dirty flags.
  setCell(cell, v) {
    this.grid[cell] = v;
    this.rowUnknown[(cell / this.W) | 0]--;
    this.colUnknown[cell % this.W]--;
    this.dirtyCell(cell);
  }

  // Pick the branching line: among the lines with the fewest unknowns,
  // the one with the fewest consistent placements. Returns
  // {isRow, index, count}, 'bad', or 'abort'.
  pickBranch() {
    const W = this.W;
    const H = this.H;
    const g = this.grid;
    const cands = [];
    for (let y = 0; y < H; y++) if (this.rowUnknown[y] > 0) cands.push([this.rowUnknown[y], 0, y]);
    for (let x = 0; x < W; x++) if (this.colUnknown[x] > 0) cands.push([this.colUnknown[x], 1, x]);
    if (cands.length === 0) return null;
    cands.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
    const take = Math.min(8, cands.length);
    let best = null;
    for (let i = 0; i < take; i++) {
      const [, isCol, idx] = cands[i];
      const n = isCol ? H : W;
      const clue = isCol ? this.cols[idx] : this.rows[idx];
      for (let j = 0; j < n; j++) this.line[j] = isCol ? g[j * W + idx] : g[idx * W + j];
      const count = this.countPlacements(this.line, clue, n, 65);
      if (this.work > this.budget) return 'abort';
      if (count === 0) return 'bad';
      if (!best || count < best.count) best = { isRow: !isCol, index: idx, count };
    }
    return best;
  }

  // Apply a full placement to a line, marking only the crossed lines dirty.
  applyPlacement(isRow, index, pl) {
    const W = this.W;
    const H = this.H;
    if (isRow) {
      for (let x = 0; x < W; x++) {
        const c = index * W + x;
        if (this.grid[c] === UNKNOWN) {
          this.grid[c] = pl[x];
          this.rowUnknown[index]--;
          this.colUnknown[x]--;
          this.colDirty[x] = 1;
        }
      }
    } else {
      for (let y = 0; y < H; y++) {
        const c = y * W + index;
        if (this.grid[c] === UNKNOWN) {
          this.grid[c] = pl[y];
          this.colUnknown[index]--;
          this.rowUnknown[y]--;
          this.rowDirty[y] = 1;
        }
      }
    }
  }

  // Depth-first search from a fixed point. Returns 'solved', 'bad', 'abort'.
  searchFixed() {
    this.nodes++;
    if (this.unknownTotal() === 0) return 'solved';
    const branch = this.pickBranch();
    if (branch === 'abort' || branch === 'bad') return branch;
    if (!branch) return 'solved';
    const W = this.W;
    // A line with very many placements branches on one cell instead, so
    // the search stays complete without enumerating a huge placement list.
    if (branch.count >= 65) {
      let cell = -1;
      if (branch.isRow) {
        for (let x = 0; x < W; x++) if (this.grid[branch.index * W + x] === UNKNOWN) { cell = branch.index * W + x; break; }
      } else {
        for (let y = 0; y < this.H; y++) if (this.grid[y * W + branch.index] === UNKNOWN) { cell = y * W + branch.index; break; }
      }
      const saved = this.snapshot();
      for (const v of [FILLED, EMPTY]) {
        this.restore(saved);
        this.setCell(cell, v);
        const s = this.search();
        if (s === 'solved') return 'solved';
        if (s === 'abort') return 'abort';
        if (this.work > this.budget) return 'abort';
      }
      this.restore(saved);
      return 'bad';
    }
    const n = branch.isRow ? W : this.H;
    const clue = branch.isRow ? this.rows[branch.index] : this.cols[branch.index];
    const g = this.grid;
    for (let j = 0; j < n; j++) this.line[j] = branch.isRow ? g[branch.index * W + j] : g[j * W + branch.index];
    const placements = [];
    this.enumPlacements(this.line, clue, n, 64, placements);
    if (placements.length === 0) return 'bad';
    // Probe the line: try every placement with propagation, keep survivors.
    const saved = this.snapshot();
    const survivors = [];
    for (const pl of placements) {
      this.restore(saved);
      this.applyPlacement(branch.isRow, branch.index, pl);
      const r = this.propagate();
      if (r === 'abort') return 'abort';
      if (r === 'bad') continue;
      if (this.unknownTotal() === 0) return 'solved';
      survivors.push(this.snapshot());
      if (this.work > this.budget) return 'abort';
    }
    if (survivors.length === 0) {
      this.restore(saved);
      return 'bad';
    }
    // One survivor is forced: adopt it and continue without branching.
    if (survivors.length === 1) {
      this.restore(survivors[0]);
      return this.searchFixed();
    }
    // Branch over the surviving placements.
    for (const s of survivors) {
      this.restore(s);
      const r = this.searchFixed();
      if (r === 'solved') return 'solved';
      if (r === 'abort') return 'abort';
      if (this.work > this.budget) return 'abort';
    }
    this.restore(saved);
    return 'bad';
  }

  search() {
    const r = this.propagate();
    if (r !== 'ok') return r;
    return this.searchFixed();
  }

  // ---- Belief propagation ----
  // Weighted marginals for one line: w[c] is the other direction's belief
  // that cell c is filled. Returns the marginal P(cell filled) under the
  // placement distribution weighted by w, or null when no placement fits.
  // Writes into this.bpRow (a scratch Float64Array of length n) — callers
  // copy what they need before the next call.
  weightedMarginals(line, clue, n, w, out) {
    const k = clue.length;
    const W1 = n + 1;
    const W2 = n + 2;
    const fwd = this.bpFwd;
    const bwd = this.bpBwd;
    this.work += 2 * (k + 1) * (n + 1);
    let prod = 1;
    fwd[0] = 1;
    for (let i = 0; i < n; i++) {
      if (line[i] === FILLED) prod = 0;
      else prod *= 1 - w[i];
      fwd[i + 1] = prod;
    }
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      fwd[base] = 0; // no blocks fit in zero cells (scratch is reused)
      for (let i = 1; i <= n; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED) v = (1 - w[i - 1]) * fwd[base + i - 1];
        const s = i - len;
        if (s >= 0) {
          let pw = 1;
          let ok = true;
          for (let c = s; c < i; c++) {
            if (line[c] === EMPTY) { ok = false; break; }
            pw *= w[c];
          }
          if (ok) {
            if (j === 1) v += pw * fwd[s];
            else if (s >= 1 && line[s - 1] !== FILLED) v += pw * (1 - w[s - 1]) * fwd[prev + s - 1];
          }
        }
        fwd[base + i] = v;
      }
    }
    const total = fwd[k * W1 + n];
    if (total === 0) return false;
    prod = 1;
    bwd[k * W2 + n] = 1;
    for (let i = n - 1; i >= 0; i--) {
      if (line[i] === FILLED) prod = 0;
      else prod *= 1 - w[i];
      bwd[k * W2 + i] = prod;
    }
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      bwd[base + n] = 0; // blocks remain past the line's end (scratch is reused)
      for (let i = n - 1; i >= 0; i--) {
        let v = 0;
        if (line[i] !== FILLED) v = (1 - w[i]) * bwd[base + i + 1];
        const e = i + len;
        if (e <= n) {
          let pw = 1;
          let ok = true;
          for (let c = i; c < e; c++) {
            if (line[c] === EMPTY) { ok = false; break; }
            pw *= w[c];
          }
          if (ok) {
            if (j === k - 1) v += pw * bwd[k * W2 + e];
            else if (e < n && line[e] !== FILLED) v += pw * (1 - w[e]) * bwd[next + e + 1];
          }
        }
        bwd[base + i] = v;
      }
    }
    for (let c = 0; c < n; c++) {
      if (line[c] === FILLED) { out[c] = 1; continue; }
      if (line[c] === EMPTY) { out[c] = 0; continue; }
      let sum = 0;
      for (let j = 0; j < k; j++) {
        const len = clue[j];
        for (let s = Math.max(0, c - len + 1); s <= c && s + len <= n; s++) {
          let pw = 1;
          let ok = true;
          for (let cc = s; cc < s + len; cc++) {
            if (line[cc] === EMPTY) { ok = false; break; }
            pw *= w[cc];
          }
          if (!ok) continue;
          const e = s + len;
          let left;
          if (j === 0) left = fwd[s];
          else left = s >= 1 && line[s - 1] !== FILLED ? (1 - w[s - 1]) * fwd[j * W1 + s - 1] : 0;
          if (!left) continue;
          let right;
          if (j === k - 1) right = bwd[k * W2 + e];
          else right = e < n && line[e] !== FILLED ? (1 - w[e]) * bwd[(j + 1) * W2 + e + 1] : 0;
          sum += left * pw * right;
        }
      }
      out[c] = sum / total;
    }
    return true;
  }

  // Extract a factor's message to a cell from the belief and the cell's own
  // incoming weight (cavity): belief ∝ message x weight.
  static cavity(belief, w) {
    const b = Math.min(0.999999, Math.max(0.000001, belief));
    const ww = Math.min(0.999999, Math.max(0.000001, w));
    return (b * (1 - ww)) / (b * (1 - ww) + (1 - b) * ww);
  }

  // Run BP for `iters` iterations from the current messages (this.mRow /
  // this.mCol, warm-started across rounds). Returns 'ok' with beliefs in
  // this.bpRow (combined belief per cell), 'bad' when a line is infeasible
  // under the current grid, or 'abort' when the work budget is spent.
  // Messages are passed in and returned as fresh arrays (null = uniform),
  // so a caller can warm-start from a parent node's messages and the
  // parent's copy is untouched by the call. Beliefs land in this.bpRow.
  runBP(iters, mRowIn, mColIn) {
    const W = this.W;
    const H = this.H;
    const g = this.grid;
    const line = this.bpLine;
    const w = this.bpW;
    const marg = this.bpRow;
    const mRow = mRowIn ? mRowIn.slice() : new Float64Array(W * H).fill(0.5);
    const mCol = mColIn ? mColIn.slice() : new Float64Array(W * H).fill(0.5);
    const newRow = new Float64Array(W * H);
    const newCol = new Float64Array(W * H);
    for (let it = 0; it < iters; it++) {
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          line[x] = g[y * W + x];
          w[x] = mCol[y * W + x];
        }
        if (!this.weightedMarginals(line, this.rows[y], W, w, marg)) return { status: 'bad' };
        if (this.work > this.budget) return { status: 'abort' };
        for (let x = 0; x < W; x++) {
          newRow[y * W + x] = g[y * W + x] !== UNKNOWN
            ? (g[y * W + x] === FILLED ? 1 : 0)
            : Puzzle.cavity(marg[x], mCol[y * W + x]);
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          line[y] = g[y * W + x];
          w[y] = mRow[y * W + x];
        }
        if (!this.weightedMarginals(line, this.cols[x], H, w, marg)) return { status: 'bad' };
        if (this.work > this.budget) return { status: 'abort' };
        for (let y = 0; y < H; y++) {
          newCol[y * W + x] = g[y * W + x] !== UNKNOWN
            ? (g[y * W + x] === FILLED ? 1 : 0)
            : Puzzle.cavity(marg[y], mRow[y * W + x]);
        }
      }
      for (let i = 0; i < W * H; i++) {
        mRow[i] = 0.5 * mRow[i] + 0.5 * newRow[i];
        mCol[i] = 0.5 * mCol[i] + 0.5 * newCol[i];
      }
    }
    // Combined beliefs.
    for (let i = 0; i < W * H; i++) {
      if (g[i] === FILLED) { this.bpRow[i] = 1; continue; }
      if (g[i] === EMPTY) { this.bpRow[i] = 0; continue; }
      const a = Math.min(0.999, Math.max(0.001, mRow[i]));
      const b = Math.min(0.999, Math.max(0.001, mCol[i]));
      this.bpRow[i] = (a * b) / (a * b + (1 - a) * (1 - b));
    }
    return { status: 'ok', mRow, mCol };
  }

  // Reset BP messages to uniform (used after backtracking to a new grid).
  resetBP() {
    this.mRow.fill(0.5);
    this.mCol.fill(0.5);
  }

  // One BP decimation round: run BP, fix a batch of the most polarised
  // unknown cells, propagate. Returns 'ok', 'solved', 'bad' or 'abort'.
  // On 'bad' the batch contradicted even when halved to one cell, meaning
  // the grid was already unsatisfiable; the grid is restored to its state
  // on entry. Records the round on this.roundStack for backtracking.
  decimateRound(iters, batchCap) {
    const W = this.W;
    const H = this.H;
    // Cold-restart BP each round: messages from before cells were fixed
    // bias the new beliefs (verified: warm-starting fixates wrong cells).
    const bp = this.runBP(iters, null, null);
    if (bp.status !== 'ok') return bp.status;
    if (this.unknownTotal() === 0) return 'solved';
    const belief = this.bpRow;
    const cells = [];
    for (let i = 0; i < W * H; i++) {
      if (this.grid[i] === UNKNOWN) cells.push([Math.abs(belief[i] - 0.5), i]);
    }
    cells.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    let batch = cells.filter((c) => c[0] > 0.49).slice(0, batchCap);
    if (batch.length === 0) batch = cells.slice(0, 20);
    if (batch.length === 0) return 'solved';
    const snap = this.snapshot();
    let cur = batch;
    while (cur.length > 0) {
      this.restore(snap);
      for (const [, i] of cur) this.setCell(i, belief[i] > 0.5 ? FILLED : EMPTY);
      const r = this.propagate();
      if (r === 'bad') {
        if (cur.length === 1) {
          this.restore(snap);
          return 'bad';
        }
        cur = cur.slice(0, Math.max(1, Math.floor(cur.length / 2)));
        continue;
      }
      if (r === 'abort') return 'abort';
      this.roundStack.push({ snap, batch: cur.map(([, i]) => [i, belief[i] > 0.5 ? FILLED : EMPTY]) });
      return this.unknownTotal() === 0 ? 'solved' : 'ok';
    }
    return 'bad';
  }

  // Probing: try each unknown cell both ways with propagation. A value
  // that contradicts is ruled out (the other value is set, with the whole
  // propagated grid that follows from it); cells the two trials agree on
  // are set too. One pass returns the number of cells it fixed, 'solved',
  // or 'bad'. Deterministic: fixed cell order, fixed work accounting.
  probePass() {
    let fixed = 0;
    for (let cell = 0; cell < this.grid.length; cell++) {
      if (this.grid[cell] !== UNKNOWN) continue;
      if (this.work > this.budget) return fixed;
      const saved = this.snapshot();
      let badFilled = false;
      let badEmpty = false;
      const trials = [null, null];
      for (let vi = 0; vi < 2; vi++) {
        const v = vi === 0 ? FILLED : EMPTY;
        this.restore(saved);
        this.setCell(cell, v);
        const r = this.propagate();
        if (r === 'bad') {
          if (v === FILLED) badFilled = true;
          else badEmpty = true;
        } else if (r === 'abort') {
          this.restore(saved);
          return fixed;
        } else if (this.unknownTotal() === 0) {
          return 'solved';
        } else {
          trials[vi] = this.snapshot();
        }
      }
      this.restore(saved);
      if (badFilled && badEmpty) return 'bad';
      if (badFilled || badEmpty) {
        const t = badFilled ? trials[1] : trials[0];
        this.restore(t);
        fixed++;
        if (this.unknownTotal() === 0) return 'solved';
        continue;
      }
      // Both trials survive: fix the cells they agree on.
      const a = trials[0];
      const b = trials[1];
      let changed = false;
      for (let i = 0; i < this.grid.length; i++) {
        if (this.grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          this.setCell(i, a.grid[i]);
          changed = true;
        }
      }
      if (changed) {
        fixed++;
        const r = this.propagate();
        if (r === 'bad') return 'bad';
        if (r === 'abort') return fixed;
        if (this.unknownTotal() === 0) return 'solved';
      }
    }
    return fixed;
  }

  // BP-guided batch search with backtracking (fallback when the fast
  // decimation + DFS path fails). Each node runs BP (warm-started from the
  // parent's messages), fixes a SMALL batch of the most polarised cells
  // (cap 50 — larger batches almost always contain a wrong cell and the
  // variants cannot isolate it), and backtracks through alternatives:
  // the full batch, the batch without its least polarised cell, the first
  // half, and the batch with the least polarised cell flipped. Small
  // remainders go to the exact line DFS. Validated on fresh sets: this
  // solves puzzles the fast path aborts on (e.g. seed2 i005 in 4 nodes).
  bpSearch(maxNodes) {
    let nodes = 0;
    const dfs = (depth, mRow, mCol) => {
      nodes++;
      if (nodes > maxNodes) return 'abort';
      const r = this.propagate();
      if (r !== 'ok') return r;
      if (this.unknownTotal() === 0) return 'solved';
      if (this.unknownTotal() < 120) return this.search();
      const bp = this.runBP(depth === 0 ? 40 : 8, mRow, mCol);
      if (bp.status !== 'ok') return bp.status;
      // Copy the beliefs: runBP writes into shared scratch, and the
      // recursive call below would overwrite it before the next variant.
      const belief = this.bpRow.slice();
      const cells = [];
      for (let i = 0; i < this.grid.length; i++) {
        if (this.grid[i] === UNKNOWN) cells.push([Math.abs(belief[i] - 0.5), i]);
      }
      cells.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
      let batch = cells.filter((c) => c[0] > 0.49).slice(0, 50);
      if (batch.length === 0) batch = cells.slice(0, 30);
      if (batch.length === 0) return this.search();
      const saved = this.snapshot();
      const variants = [];
      variants.push(batch);
      if (batch.length > 1) variants.push(batch.slice(0, batch.length - 1));
      if (batch.length > 2) variants.push(batch.slice(0, Math.floor(batch.length / 2)));
      if (batch.length > 0) {
        const flipped = batch.slice(0, batch.length - 1);
        const [, li] = batch[batch.length - 1];
        flipped.push([0, li, true]);
        variants.push(flipped);
      }
      for (const variant of variants) {
        this.restore(saved);
        for (const [, i, flip] of variant) {
          const v = flip
            ? (belief[i] > 0.5 ? EMPTY : FILLED)
            : (belief[i] > 0.5 ? FILLED : EMPTY);
          this.setCell(i, v);
        }
        const rr = this.propagate();
        if (rr === 'bad') continue;
        if (rr === 'abort') return 'abort';
        if (this.unknownTotal() === 0) return 'solved';
        const s = dfs(depth + 1, bp.mRow, bp.mCol);
        if (s === 'solved') return 'solved';
        if (s === 'abort') return 'abort';
      }
      this.restore(saved);
      return 'bad';
    };
    return dfs(0, null, null);
  }

  // Fast path: BP decimation (big batches) + probing + line DFS.
  fastSolve() {
    this.roundStack = [];
    const r0 = this.propagate();
    if (r0 === 'bad' || r0 === 'abort') return r0;
    if (this.unknownTotal() === 0) return 'solved';
    // BP decimation rounds while many cells are unknown; each round fixes
    // a batch of the most polarised cells and propagates. Stop early
    // enough to leave half the budget for the finishing search.
    let backtracks = 0;
    for (let round = 0; round < 40; round++) {
      if (this.unknownTotal() < 400) break;
      if (this.work > this.budget / 2) break;
      const res = this.decimateRound(round === 0 ? 40 : 15, 800);
      if (res === 'solved') return 'solved';
      if (res === 'abort') return 'abort';
      if (res === 'bad') {
        // A round contradicted irrecoverably: backtrack the last round
        // with a smaller batch and continue from there.
        if (this.roundStack.length === 0 || backtracks >= 12) break;
        backtracks++;
        const last = this.roundStack.pop();
        this.restore(last.snap);
        this.resetBP();
        const half = last.batch.slice(0, Math.max(1, Math.floor(last.batch.length / 2)));
        const snap2 = this.snapshot();
        for (const [i, v] of half) this.setCell(i, v);
        const rr = this.propagate();
        if (rr === 'ok') this.roundStack.push({ snap: snap2, batch: half });
        else this.restore(snap2);
        if (this.unknownTotal() === 0) return 'solved';
        continue;
      }
    }
    // Finish the remainder: probing first (strong on mid-size puzzles),
    // then depth-first search.
    for (let pass = 0; pass < 8; pass++) {
      const f = this.probePass();
      if (f === 'solved') return 'solved';
      if (f === 'bad') break;
      if (f < 5) break;
    }
    const s = this.search();
    if (s === 'solved') return 'solved';
    if (s === 'bad') {
      // The remainder is unsatisfiable: a decimation was wrong. Backtrack
      // rounds, redoing each with half its batch, until the search works.
      let tries = 0;
      while (this.roundStack.length > 0 && tries < 12) {
        tries++;
        const last = this.roundStack.pop();
        this.restore(last.snap);
        this.resetBP();
        const half = last.batch.slice(0, Math.max(1, Math.floor(last.batch.length / 2)));
        const snap2 = this.snapshot();
        for (const [i, v] of half) this.setCell(i, v);
        const rr = this.propagate();
        if (rr !== 'ok') {
          this.restore(snap2);
          continue;
        }
        this.roundStack.push({ snap: snap2, batch: half });
        const s2 = this.search();
        if (s2 === 'solved') return 'solved';
        if (s2 === 'abort') return 'abort';
      }
      return 'bad';
    }
    return s;
  }

  // Solve this puzzle: fast path first; if it fails (a decimation fixed a
  // wrong cell, or the DFS explodes on the remainder), restart from a
  // fresh grid and run the BP-guided batch search, which backtracks
  // properly and solves several puzzles the fast path cannot. The
  // fallback gets a fresh copy of this puzzle's budget (its work is a
  // deterministic cap, not a clock, so outputs stay byte-identical).
  solve() {
    const fast = this.fastSolve();
    if (fast === 'solved') return 'solved';
    const fresh = new Puzzle(this.p);
    // The batch search needs more work than the fast path's share on the
    // hardest big puzzles (measured: ~91M on one fresh 67x65), so floor
    // the fallback budget at 120M. Still deterministic (a work cap, not
    // a clock) and well inside the 60 s wall in practice.
    fresh.budget = Math.max(this.budget, 120_000_000);
    const r = fresh.bpSearch(400);
    this.work += fresh.work;
    if (r === 'solved') {
      this.grid.set(fresh.grid);
      this.rowUnknown.set(fresh.rowUnknown);
      this.colUnknown.set(fresh.colUnknown);
      return 'solved';
    }
    // Neither path solved it: keep whichever grid got further (more cells
    // known) so the output is still a complete, well-formed grid.
    if (fresh.unknownTotal() < this.unknownTotal()) {
      this.grid.set(fresh.grid);
      this.rowUnknown.set(fresh.rowUnknown);
      this.colUnknown.set(fresh.colUnknown);
    }
    return r;
  }

  text() {
    const lines = [];
    for (let y = 0; y < this.H; y++) {
      let s = '';
      for (let x = 0; x < this.W; x++) s += this.grid[y * this.W + x] === FILLED ? '#' : '.';
      lines.push(s);
    }
    return lines.join('\n') + '\n';
  }
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  // Split the work budget across instances by area: at least 5M, at most
  // 90M a puzzle; unused work is not reclaimed (deterministic per instance).
  const puzzles = ids.map((id) => {
    const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    return { id, p, area: p.width * p.height };
  });
  const totalArea = puzzles.reduce((a, q) => a + q.area, 0);
  let spent = 0;
  for (const q of puzzles) {
    const share = Math.min(
      PER_PUZZLE_MAX,
      Math.max(PER_PUZZLE_MIN, Math.floor((TOTAL_WORK * q.area) / totalArea)),
    );
    const pz = new Puzzle(q.p);
    // Clamp so a puzzle is never starved by an earlier fallback spending
    // past the total: the 60 s wall (verified empirically) is the real cap.
    pz.budget = Math.max(PER_PUZZLE_MIN, Math.min(TOTAL_WORK - spent, share));
    pz.solve();
    spent += pz.work;
    mkdirSync(join(O, q.id), { recursive: true });
    writeFileSync(join(O, q.id, 'solution.txt'), pz.text());
  }
}

main();
