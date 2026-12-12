"""Standard-library-only package/CLI/syntax verification; does not train."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify_manifest", action="store_true")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    count_py = count_sh = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(root).parts):
            continue
        if path.suffix == ".py":
            compile(path.read_bytes(), str(path), "exec")
            count_py += 1
        if path.suffix == ".sh":
            subprocess.run(["bash", "-n", str(path)], check=True)
            count_sh += 1
    config = json.loads((root / "configs/train_lora.json").read_text())
    assert config["max_train_steps"] == 75000
    assert config["replace_ratio"] == 0.2
    assert config["patch_size"] == 2
    assert config["min_alpha"] == 0.25
    assert config["embedding_dim"] == 512
    assert config["lora_rank"] == 128
    prompts = [line.strip() for line in (root / "pickapic_test_unique_prompts.txt").read_text().splitlines() if line.strip()]
    assert len(prompts) == 499
    reference = root / "eval_refs/sd-diffusion-gft-7.5/samples"
    if reference.is_dir():
        saved_prompts = json.loads((reference / "prompts.json").read_text())
        assert len(saved_prompts) == len(list(reference.glob("*.png"))) == 499
        for i, prompt in enumerate(prompts):
            assert prompt == saved_prompts[str(i)], f"Reference prompt mismatch at {i}"
            assert (reference / f"{i:06d}.png").is_file()
    for script in ["train_wds.py", "sample_sg_lora.py", "eval_metrics.py", "data_processing/prepare_metadata.py"]:
        subprocess.run([sys.executable, script, "--help"], cwd=root, check=True, stdout=subprocess.DEVNULL)
    if args.verify_manifest:
        for line in (root / "MANIFEST.sha256").read_text().splitlines():
            digest, relative = line.split("  ", 1)
            assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == digest, relative
    print(f"PASS: {count_py} Python files, {count_sh} shell files, CLI help, 75k/0.2 settings, 499 prompts")


if __name__ == "__main__":
    main()
