"""Cache the frozen base model; does not instantiate a model or use a GPU."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/train_lora.json")
    args = p.parse_args()
    config = json.loads(Path(args.config).read_text())
    from huggingface_hub import snapshot_download
    path = snapshot_download(config["model_id"], revision=config["revision"], allow_patterns=[
        "model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/config.json",
        "text_encoder/model.safetensors", "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
        "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
    ])
    print(path)
    print('For reproducibility, record this snapshot commit in configs/train_lora.json revision.')


if __name__ == "__main__":
    main()
