import json
import unittest
from decimal import Decimal

from scripts.cost_sensitivity import SOURCE, render, scenarios, threshold


def sample(gross, cost, n=1):
    return dict(n=n, gross_pnl=gross, cost=cost, pnl=gross - cost)


class CostSensitivityTests(unittest.TestCase):
    def test_book_endpoints_and_monotonicity(self):
        books = json.loads(SOURCE.read_bytes(), parse_float=Decimal)["books"]
        for book in ("account", "shadow"):
            row = books[book]
            values, fraction = scenarios(row)
            self.assertEqual(values[0], row["gross_pnl"])
            self.assertEqual(values[100], row["pnl"])
            self.assertEqual(values[200], row["pnl"] - row["cost"])
            self.assertEqual(list(values.values()), sorted(values.values(), reverse=True))
            self.assertIsNone(fraction)
            self.assertEqual(threshold(values, fraction), "Impossible")
        self.assertEqual(values[50], Decimal("-2786.965"))

    def test_break_even(self):
        values, fraction = scenarios(sample(3, 4))
        self.assertEqual(fraction, Decimal("0.75"))
        self.assertEqual(values[75], 0)
        self.assertEqual(threshold(values, fraction), "75.00% (cut 25.00%)")
        self.assertEqual(scenarios(sample(0, 4))[1], 0)
        self.assertEqual(scenarios(sample(6, 4))[1], Decimal("1.5"))

    def test_zero_cost_and_empty(self):
        for gross, label in [(0, "Always flat"), (1, "Always positive"), (-1, "Impossible")]:
            values, fraction = scenarios(sample(gross, 0))
            self.assertEqual(set(values.values()), {gross})
            self.assertEqual(threshold(values, fraction), label)
        self.assertEqual(threshold(*scenarios(sample(0, 0, n=0))), "N/A")

    def test_invalid_aggregates(self):
        for row in [sample(1, -1), sample(1, 1, 0), sample(0, 0, -1),
                    sample(float("inf"), 1), dict(sample(2, 1), pnl=0)]:
            with self.assertRaises(ValueError):
                scenarios(row)

    def test_snapshot_and_report(self):
        raw = SOURCE.read_bytes()
        with self.assertRaisesRegex(ValueError, "November audit changed"):
            render(raw + b" ")
        report = render(raw)
        self.assertIn("1.07% (cut 98.93%)", report)
        self.assertIn("| shadow 4h | 1 |", report)
        self.assertIn("| shadow SHORT | 251 |", report)
        self.assertEqual(report.encode(), (SOURCE.parents[1] / "cost-sensitivity.md").read_bytes())
