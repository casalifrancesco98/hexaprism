import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from hexaprism import Calibration, Field, Reject, checked, fit, strict_object
from hexaprism.app import cases
from hexaprism.calibration import key
from hexaprism.evidence import confirmed, status


class CheckedTests(unittest.TestCase):
    def test_repair(self):
        g = Mock(side_effect=["not json", '{"x":3}'])
        c = checked(g, "s", "u", strict_object)
        self.assertEqual(c.value, {"x": 3})
        self.assertEqual(c.attempts, 2)
        self.assertIn("Validation failed", g.call_args.args[1])

    def test_no_bad_fallback(self):
        c = checked(lambda s, p: "bad", "s", "u", strict_object, max_attempts=3)
        self.assertFalse(c.accepted)
        self.assertIsNone(c.value)
        self.assertEqual(len(c.failures), 3)

    def test_strict_json(self):
        for v in ['{"a":1,"a":2}', "[]", '{"x":NaN}', '{"x":Infinity}', "{} and text"]:
            with self.assertRaises(Reject):
                strict_object(v)

    def test_failures_surfaced(self):
        with self.assertRaises(RuntimeError):
            checked(Mock(side_effect=RuntimeError()), "s", "u", strict_object)
        with self.assertRaises(ValueError):
            checked(Mock(), "s", "u", strict_object, max_attempts=0)

    def test_line_scope(self):
        f = Field("K10 | active FF-5566\nK1 | old KM-2211 | active RR-0099", "K1")
        self.assertEqual(status(f).value, {"line": 2, "value": "RR-0099"})
        with self.assertRaises(Reject):
            f.validate('{"value":"FF-5566"}')
        self.assertFalse(confirmed(f, lambda s, u: '{"value":"KM-2211"}').accepted)
        self.assertTrue(confirmed(f, lambda s, u: '{"value":"RR-0099"}').accepted)

    def test_outside_contract(self):
        for s in [
            "K1 | not active AA-0001",
            "K2 | AA-0001",
            "K1 | obsolete AA-0001",
            "K1 | active AA-0001 | old AA-0001",
            "K1 | active AA-0001\nK1 | active AA-0001",
            "K1 | active AA-0001 | blocked",
        ]:
            f = Field(s, "K1")
            g = Mock()
            self.assertFalse(confirmed(f, g).accepted)
            g.assert_not_called()

    def test_profile(self):
        a = fit([(0.1, False), (0.9, True)] * 20, "id")
        self.assertLess(a.predict(0.3, "id"), a.predict(0.8, "id"))
        with self.assertRaises(ValueError):
            a.predict(0.6, "other")
        with self.assertRaises(ValueError):
            a.predict(-0.1, "id")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test.json"
            a.save(p)
            self.assertEqual(a, Calibration.load(p))
            with self.assertRaises(FileExistsError):
                a.save(p)

    def test_no_overlap(self):
        profile = fit([(0.2, False), (0.9, True)], "id", [key("A B"), key("other")])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "items.jsonl"
            line = '{"question":"a   B","options":["1","2"],"gold":"B"}\n'
            path.write_text(line)
            with self.assertRaises(ValueError):
                cases(path, profile)
            path.write_text(line * 2)
            with self.assertRaises(ValueError):
                cases(path)

    def test_constant_support(self):
        fit1 = fit([(1.0, True)] * 5, "m")
        self.assertLess(fit1.predict(1.0, "m"), 1)
        self.assertGreater(fit1.predict(1.0, "m"), 0.90)
