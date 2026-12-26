# Puzzle Agents

One Python file plays both sides of the ÖzüX puzzle competition. It builds puzzles from a seed and solves puzzles supplied by other teams under a time limit.

![Queens solution](demo.gif)

Queens, seed 7. The animation reveals the solved board row by row. The search can visit cells in a different order.

| Puzzle | How the solver narrows the search |
| --- | --- |
| Queens | Filter candidate cells using row, column and region matchings, then branch on constrained choices. |
| Tango | Enumerate legal line patterns and propagate constraints between intersecting lines. |
| Slitherlink | Restrict edge choices using corner and vertex constraints while constructing a loop. |

## Run the competition check

Copy `takim_adi.py` into the root of the Puzzle Agents Hackathon starter repository, alongside `core/`, `games/` and `agents_examples/`. The file uses the competition interfaces and inherits from the supplied baseline solver.

```sh
python arena/check_submission.py --generator takim_adi:MyGenerator --solver takim_adi:MySolver
```

The local checker accepted the generator and reported 9/9 solves on the supplied pool and 9/9 on the generated pool. Competitive scoring depends on unseen puzzles from other teams.
