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


if __name__ == "__main__":
    unittest.main()
