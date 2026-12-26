# Sliding 15-Puzzle Blitz — Fastest Exact Solver

[![make.fun](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/anjayammar74-ship-it/makefun-puzzle-205/rank.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/anjayammar74-ship-it/makefun-puzzle-205/reward.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)

Exact solver for the 4x4 sliding 15-puzzle: given a file of boards
(4 lines each, tiles 0-15 with 0 as the blank), it writes the fewest
possible moves for each board, one number per line, in order.

## Method

A* search (priority `f = g + h`, ties broken by larger `g`) guided by
the maximum of four additive (disjoint) pattern-database readings:

- division A: `{1,2,3,4,5} / {6,7,8,9,10} / {11,12,13,14,15}`
- division B: `{1,2,5,6,7} / {3,4,8,12,15} / {9,10,11,13,14}`
- the mirror image (board transpose) of each division, reusing the
  same stored tables — transposing the board maps each group to its
  mirrored group, so no extra table bytes are needed.

Each stored table is a disjoint pattern database for one group of five
tiles plus the blank (16P6 = 5,765,760 abstract states), computed
beforehand by 0-1 BFS: the value is the fewest moves of group tiles
that bring the group home, with other tiles' moves costing 0 in that
group's abstract space, which is what makes the three group values of
a division additive. Tables are stored in `table.txt` as base64 text
(each entry as value minus the group's Manhattan sum, LZMA-compressed)
and unpacked once per run. The heuristic is admissible, so the first
solved board A* removes from the queue has a proven-optimal `g`.

## Local benchmark (Python 3.12, this machine)

Whole program run per public example file, including table unpacking,
median of 3 runs:

| file | boards | wall time | result |
| --- | ---: | ---: | --- |
| ex1-brief | 1 | 0.176 s | correct |
| ex2-near | 12 | 0.179 s | correct |
| p1-practice | 10 | 0.504 s | correct |
| p2-practice | 13 | 0.529 s | correct |
| p3-practice | 12 | 0.519 s | correct |
| p4-practice | 12 | 0.526 s | correct |
| p5-longest | 13 | 0.603 s | correct |

Search alone expands 24k-31k boards per practice file. Optimality was
also verified against an independent Manhattan-distance A* on random
walk boards of depth 10-24 (all matched).

## I/O

Reads the single file in `/input` and writes answers to `/output` with
the same stem. Without `/input` (local use), reads boards from stdin
and writes answers to stdout:

```
python3 main.py < sample.txt
```

## License

MIT — see `LICENSE`.
