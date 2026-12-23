"""Prompt loading and result summary checks. No model, network or GPU."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sg_utils import load_prompts


class PromptTests(unittest.TestCase):
    def test_load_prompts_skips_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.txt"
            path.write_text("a\n\nb\n")
            self.assertEqual(load_prompts(path), ["a", "b"])

    def test_summarize_results_writes_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "cfg7.5-alpha0.5" / "pickapic"
            run.mkdir(parents=True)
            (run / "metrics.json").write_text(json.dumps({"pick": 1.0}))
            subprocess.run([sys.executable, str(ROOT / "scripts/summarize_results.py"), tmp],
                           check=True, stdout=subprocess.DEVNULL)
            self.assertTrue((Path(tmp) / "summary.csv").is_file())


if __name__ == "__main__":
    unittest.main()
