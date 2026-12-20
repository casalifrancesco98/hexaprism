import itertools
import math
import random
import unittest

from hexaprism import bounded, choose
from hexaprism.bounded import Centre
from hexaprism.choices import LETTERS, View, softmax


class EngineTests(unittest.TestCase):
    def test_vote_shortcuts_exhaustive(self):
        for n in range(2, 6):
            opts = tuple(LETTERS[:n])
            for seq in itertools.product(range(n), repeat=n):

                def run(early):
                    a = iter(seq)
                    return bounded(lambda q, v: LETTERS[next(a)], "q", opts, early=early)

                short, full = run(True), run(False)
                unshifted = [(p + i) % n for i, p in enumerate(seq)]
                winner = max(range(n), key=unshifted.count)
                self.assertEqual(full.index, winner)
                self.assertEqual(full.index, short.index)
                self.assertLessEqual(short.used, n)

    def test_probabilities_randomized(self):
        rng = random.Random(137)
        for n in range(2, 9):
            opts = tuple(LETTERS[:n])
            for _ in range(200):
                logits = [[rng.uniform(-800.0, 800.0) for i in opts] for _ in opts]

                def run(early):
                    it = iter(logits)
                    return bounded(lambda q, v: next(it), "q", opts, early=early)

                a, b = run(True), run(False)
                self.assertEqual(a.index, b.index)
                self.assertLessEqual(a.margin_lower_bound, b.margin_lower_bound + 1e-12)

    def test_saved_one(self):
        d = bounded(lambda q, x: "ABCD"[x.index("y")], "q", list("wxyz"))
        self.assertEqual((d.index, d.saved, d.used), (2, 1, 3))
        self.assertGreater(d.margin_lower_bound, 0)

    def test_tie_is_not_early(self):
        z = iter("ADAD")
        a = bounded(lambda q, x: next(z), "q", list("abcd"))
        self.assertEqual(a.used, 4)
        self.assertTrue(a.tied)

    def test_soft_rounding_boundary(self):
        a = Centre(("a", "b", "c", "d"))
        for k in range(3):
            # Two votes and one opposing vote leave a catchable lead.
            z = (100.0, -100.0, -100.0, -100.0) if k < 2 else (-100.0, 100.0, -100.0, -100.0)
            self.assertIsNone(a.add(View(k, z, 0, "logit", 0)))

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            Centre(tuple("abcd")).add(View(1, (1.0, 0.0, 0.0, 0.0), 0, "vote", 0))

    def test_alignment(self):
        a = choose(
            lambda q, opts: [7 if x == "target" else 1 for x in opts],
            "q",
            ["first", "second", "target"],
        )
        self.assertEqual(a.label, "C")
        self.assertEqual(a.calls, 3)
        self.assertEqual(a.agreement, 1)

    def test_adaptive(self):
        d = choose(lambda q, x: "ABC"[x.index("b")], "q", list("abc"), strategy="adaptive")
        self.assertEqual(d.calls, 2)
        d = choose(lambda q, x: "A", "q", list("abcd"), strategy="adaptive")
        self.assertEqual(d.calls, 4)

    def test_cyclic_invariance(self):
        for fn in (choose, bounded):
            for shift in range(4):
                opts = list("DBCA")
                order = opts[shift:] + opts[:shift]
                x = fn(lambda q, v: [3.0, 1.0, 0.0, 0.0], "q", order)
                self.assertEqual(x.answer, "A")
                self.assertTrue(x.tied)

    def test_softmax_permutation_invariance(self):
        for logits in ((3.0, 1.0, 0.0, 0.0), (0.0, -36.8, -36.8, -790.0)):
            expected = softmax(logits)
            for order in itertools.permutations(range(len(logits))):
                rotated = softmax(tuple(logits[i] for i in order))
                self.assertEqual(rotated, tuple(expected[i] for i in order))

    def test_bad_inputs(self):
        for opts in ([], ["1"], ["1", " 1 "], ["", "x"], "AB", list("123456789")):
            with self.assertRaises(ValueError):
                choose(lambda q, v: "A", "q", opts)
        for z in ("", "E", "AA", "A or B", [1.0], [math.nan, 0.0], [0, math.inf]):
            with self.assertRaises(ValueError):
                choose(lambda q, v: z, "q", ["x", "y"])

    def test_mixed_formats(self):
        it = iter(["A", [1.0, 2.0]])
        with self.assertRaises(ValueError):
            choose(lambda q, v: next(it), "q", list("12"))
