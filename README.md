# Puzzle Agents

One Python file plays both sides of the ÖzüX puzzle competition. It builds puzzles from a seed and solves puzzles supplied by other teams under a time limit.

## Interactive demo

Open the competition framework root and make it available on PYTHONPATH. Run `python demo.py` in this repository and open [Queens](http://127.0.0.1:8782/). Choose a seed, generate a board and use the slider to inspect the solver's answer. The demo stays outside the single-file submission. The framework is not redistributed.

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

## Architecture

~~~mermaid
flowchart TD
    Seed[Game, difficulty and seed] --> Gen[MyGenerator]
    Gen --> Puzzle[Puzzle]
    Opponent[Other teams] --> Puzzle
    Puzzle --> S[MySolver]
    S --> Q[Queens matching and search]
    S --> T[Tango line patterns]
    S --> L[Slitherlink edge constraints]
    Q --> R[SolveResult]
    T --> R
    L --> R
~~~

## License

[MIT](LICENSE) for the author’s original contributions only. This permission applies only to original material owned by Vagif Ismayilov. It does not cover other contributors' work, third-party code, competition frameworks, datasets, models, artwork or external services. Their respective terms continue to apply.
