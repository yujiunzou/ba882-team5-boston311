import sys
import json
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "functions/ml-train-model"),
)

from topk_metrics import evaluate_topk


class TopKMetricsTests(unittest.TestCase):

    def setUp(self):
        self.keys = [
            f"case-{i:03d}"
            for i in range(100)
        ]

        self.labels = np.zeros(100, dtype=int)
        self.labels[:8] = 1
        self.labels[50:62] = 1

        self.scores = np.linspace(1, 0, 100)

    def evaluate(self):
        return evaluate_topk(
            self.labels,
            self.scores,
            self.keys,
        )

    def test_known_metrics(self):
        result = self.evaluate()

        self.assertEqual(result["topk_total_cases"], 100)
        self.assertEqual(result["topk_total_overdue"], 20)

        for pct, selected, found in [
            (5, 5, 5),
            (10, 10, 8),
            (20, 20, 8),
        ]:
            with self.subTest(pct=pct):
                self.assertEqual(
                    result[f"top_{pct}_selected_cases"],
                    selected,
                )
                self.assertEqual(
                    result[f"top_{pct}_true_positives"],
                    found,
                )

                self.assertAlmostEqual(
                    result[f"precision_at_{pct}pct"],
                    found / selected,
                )

                self.assertAlmostEqual(
                    result[f"recall_at_{pct}pct"],
                    found / 20,
                )

                self.assertAlmostEqual(
                    result[f"lift_at_{pct}pct"],
                    (found / selected) / 0.20,
                )

    def test_tie_breaking(self):
        result = evaluate_topk(
            [0, 0, 0, 1],
            [0.8, 0.8, 0.8, 0.8],
            ["d", "c", "b", "a"],
        )

        self.assertEqual(
            result["top_5_true_positives"], 1
        )

    def test_row_order_independence(self):
        order = np.random.default_rng(42).permutation(100)

        shuffled = evaluate_topk(
            self.labels[order],
            self.scores[order],
            [self.keys[i] for i in order],
        )

        self.assertEqual(shuffled, self.evaluate())

    def test_ceiling_rule(self):
        result = evaluate_topk(
            [1, 0, 0],
            [0.9, 0.8, 0.7],
            ["a", "b", "c"],
        )

        for pct in [5, 10, 20]:
            self.assertEqual(
                result[f"top_{pct}_selected_cases"], 1
            )

    def test_invalid_inputs(self):
        invalid_cases = [
            ([], [], []),
            ([1, 0], [0.8], ["a", "b"]),
            ([1, 0], [0.8, 0.2], ["a", "a"]),
            ([1, 0], [0.8, 0.2], ["a", None]),
            ([1, 0], [0.8, 0.2], ["a", ""]),
            ([2, 0], [0.8, 0.2], ["a", "b"]),
            ([1, 0], [float("nan"), 0.2], ["a", "b"]),
            ([1, 0], [float("inf"), 0.2], ["a", "b"]),
            ([1, 0], [1.2, 0.2], ["a", "b"]),
            ([1, 0], [-0.1, 0.2], ["a", "b"]),
            ([0, 0], [0.8, 0.2], ["a", "b"]),
        ]

        for y, p, keys in invalid_cases:
            with self.subTest(y=y, p=p, keys=keys):
                with self.assertRaises(ValueError):
                    evaluate_topk(y, p, keys)

    def test_json_compatibility(self):
        metrics = self.evaluate()

        self.assertEqual(
            json.loads(
                json.dumps(metrics, allow_nan=False)
            ),
            metrics,
        )


if __name__ == "__main__":
    unittest.main()
