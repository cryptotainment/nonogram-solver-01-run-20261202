[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# Nonogram Solver

A nonogram (paint-by-numbers) solver for the make.fun competition
`nonogram-solver-01-run-20261202`. One run answers all 10 instances
(`i001`–`i010`) of a set within a 60-second wall budget on 1 CPU / 512 MB,
deterministically: two runs on the same input write byte-identical output.

## Approach

- **Exact line solving by dynamic programming.** For every row and column
  we build a forward table (blocks placed from the left) and a backward
  table (blocks placed from the right). From them we compute, for each
  cell, whether it can be filled and whether it can be empty in *some*
  placement consistent with the cells already known. A cell forced in
  every placement is fixed. This is exact line solving, verified against
  brute-force enumeration on thousands of random small lines.
- **Propagation to a fixed point** over all rows and columns, driven by a
  work queue: only lines touched by a newly fixed cell are re-solved.
- **Probing.** At shallow depths, every unknown cell is tentatively set
  both ways and propagated; a value that contradicts forces the other.
- **Depth-first search with backtracking** when propagation stalls.
  Branching is guided by VSIDS-style activity (cells in lines that
  contradicted get bumped, so the search focuses on the conflict region),
  seeded by root marginal certainty, with the value order taken from the
  cell's row+column placement-count marginals. Restarts are scheduled by
  conflict count, never by the clock.
- **Work budget, never the clock.** The search budget is counted in line
  solves (a global cap plus a per-puzzle cap, so one hard puzzle cannot
  starve the other nine). No wall-clock reads, no randomness except a
  deterministic seed derived from the puzzle data, fixed iteration order
  everywhere — so the output is byte-identical across runs.

## Run locally

```sh
mkdir -p /tmp/out
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=/tmp/out node main.ts
```

It reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).

On the practice set it solves 6 of 10 instances (all of the 15–50 side
puzzles) for a score of 600,000, in about 14 seconds.
