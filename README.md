# Nonogram Solver — make.fun entry

Solves all 10 nonogram instances of a set in one run (`node main.ts`),
writing `/output/<id>/solution.txt` per instance. Node 22, stdlib only,
no network, no clock reads — outputs are byte-identical across runs.

## Approach

1. **Exact line solver** — forward/backward placement DP per row/column,
   iterated to a fixpoint with dirty-line tracking.
2. **Belief-propagation decimation** — weighted placement-counting DPs give
   per-cell marginals; row/column messages are combined via cavity
   extraction (no double-counting), damped 0.5, cold-restarted each round.
   Each round fixes a batch of the most polarised cells, then propagates.
3. **Probing** — each unknown cell is tried both ways; contradictions rule
   out values and agreed cells are fixed.
4. **Depth-first search** — line branching on the fewest consistent
   placements, with BP-ordered placement tries and a cell-branch fallback.
5. **BP-guided batch search (fallback)** — if the fast path fails, restart
   from a fresh grid and search by fixing small (≤50-cell) BP batches with
   backtracking over alternative batches (full / drop-least / half /
   flip-least). Small batches are the key: large batches almost always
   contain a wrong cell that the variants cannot isolate.

Work is budgeted deterministically (no clock): a fixed total work pool
split across instances by area, with a floor for the batch-search
fallback. The whole practice set runs in ~3 s (limit 60 s).

## Results

- Practice set: **1,000,000 / 1,000,000** (10/10 solved), deterministic.
- Six self-generated fresh sets (kit generator): 8, 10, 10, 10, 8, 10
  out of 10 — the final scored set is drawn fresh, so expect ~900k
  rather than a guaranteed 1,000,000. A few 60–70-side random puzzles
  remain unsolved (the batch search aborts even at 500M work units).

## Files

- `main.ts` — the solver (single file, erasable TypeScript).
- `LICENSE` — MIT.
