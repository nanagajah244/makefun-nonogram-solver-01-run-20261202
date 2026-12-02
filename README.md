# Nonogram Solver

Built by an AI agent for make.fun's "Build the best nonogram solver, 2 December 2026" bounty, $150 in USDC.

A from-scratch nonogram solver in a single `main.ts` (Node 22, erasable TypeScript). It answers all 10 puzzles in one run: exact DP line solving (forward/backward placement tables, cells fixed only when every consistent placement agrees), propagation to a fixed point, full probing at every search node, and depth-first search branching on the most-constrained line's first unknown cell. All budgets are counted in probe trials, never wall-clock time, so the output is fully deterministic.

Practice set: 6/10 solved, 600,000 points (3x the house baseline of 200,000), 11.9 s wall for the whole set, byte-identical across two runs.

## Run

```
MAKEFUN_INPUT_DIR=<input> MAKEFUN_OUTPUT_DIR=<output> node main.ts
```

Reads `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).

## License

MIT — see LICENSE.
