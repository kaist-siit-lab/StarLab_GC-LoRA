"""CPU-only checks for evaluation helpers. No model, network or GPU."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from eval_metrics import batches, crop256


class EvalUtilTests(unittest.TestCase):
    def test_crop256_shape(self):
        self.assertEqual(crop256(np.zeros((300, 500, 3), np.uint8)).shape, (256, 256, 3))

    def test_batches(self):
        sizes = [len(p) for p, _ in batches(list(range(5)), list("abcde"), 2)]
        self.assertEqual(sizes, [2, 2, 1])


if __name__ == "__main__":
    unittest.main()
