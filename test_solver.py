"""Exercise the submitted code without distributing the competition engine."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

with patch.dict(sys.modules, {
    "core.base": SimpleNamespace(BaseGeneratorAgent=object, BaseSolverAgent=object,
                                 SolveResult=SimpleNamespace),
    "agents_examples.baseline": SimpleNamespace(BaselineSolver=object),
}):
    from takim_adi import MyGenerator, MySolver


class SolverTests(unittest.TestCase):
    def test_repeatable_and_solvable(self):
        for game in ("queens", "tango", "slitherlink"):
            with self.subTest(game=game):
                puzzle, _ = MyGenerator().generate(game, "easy", 7)
                self.assertEqual(puzzle, MyGenerator().generate(game, "easy", 7)[0])
                result = MySolver().solve(puzzle, 5)
                self.assertTrue(result.solved)
                if game == "queens":
                    cells = result.solution
                    n = puzzle["size"][0]
                    self.assertEqual(len(cells), n)
                    self.assertEqual(len({x for x, y in cells}), n)
                    self.assertEqual(len({y for x, y in cells}), n)
                    self.assertEqual(len({puzzle["regions"][x][y] for x, y in cells}), n)
                    for a, b in zip(sorted(cells), sorted(cells)[1:]):
                        self.assertGreater(abs(a[1] - b[1]), 1)
