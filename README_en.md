# GC-LoRA: SD1.5 beta + alpha Guidance LoRA

This code attaches a **LoRA (rank 128)** and a **learnable dual-guidance projection** to the SD1.5 UNet
and trains GFT (beta) and self-guidance (alpha) jointly.

- Default base model: `sd-legacy/stable-diffusion-v1-5`. The VAE, text encoder, and original UNet parameters are frozen.
- Condition: `concat(emb(1/beta - 1), emb(1/alpha - 1))`, 1024 dimensions in total.
- Training: beta is sampled from `[0.0001, 1)` and alpha from `[0.25, 1)`.
- Aux input: **2×2 latent patches are replaced with probability 0.2**. Selected positions are fully replaced with the predicted x0.
- Termination: **75,000 successful optimizer updates**. The final `checkpoint-75000` is actually saved.
- Evaluation: cfg=7.5, alpha=0.8/0.5/0.25, COCO-30k + PickAPic-499, 7 metrics in total.

## Getting Started

```bash
cd StarLab_GC-LoRA
bash scripts/setup_env.sh
source .venv/bin/activate
python scripts/download_base.py

# If you do not have the data yet, follow the data preparation steps in SETUP.md first.
export TRAIN_SHARDS='/absolute/path/laion_wds/*.tar'
bash train.sh

bash scripts/prepare_eval.sh
bash eval.sh
```

See [SETUP.md](SETUP.md) for installation, data, training, and resuming, and [README_eval_en.md](README_eval_en.md) for evaluation.
The scope of code checks is recorded in [docs/VALIDATION.md](docs/VALIDATION.md).
The training objective is explained in [docs/METHOD.md](docs/METHOD.md).

## Repository Structure

| Path | Role |
|---|---|
| `requirements*.txt`, `scripts/setup_env.sh` | Python/CUDA/Python package installation |
| `data_processing/` | LAION filtering → parquet → WebDataset tar |
| `configs/train_lora.json`, `train.sh` | 75k training defaults and torchrun launch |
| `train_wds.py` | beta+alpha LoRA training, EMA, checkpointing/resuming |
| `sg_utils.py` | Shared condition embedding, patch replace, UNet construction |
| `sample_sg_lora.py` | Dual-guidance image generation with a saved LoRA |
| `eval.sh`, `eval_metrics.py` | Two evaluation tracks and metric saving |
| `coco_eval/cleanfid/` | FID code based on a modified CleanFID |
| `eval_refs/` | (Not included) 499 GFT comparison images, excluded due to size. See README_eval_en.md |
| `tests/`, `scripts/validate_bundle.py` | Small CPU logic tests and static package checks |
| `docs/PROVENANCE.md` | Code provenance and changes from the original |

Training data, SD1.5/GFT model weights, trained LoRAs, real COCO images,
and evaluation model weights are not included in the repository. Installation/download scripts and evaluation prompts are included.

## Acknowledgements

This work was supported by Institute of Information & Communications Technology Planning & Evaluation (IITP) grant funded by the Korea government (MSIT) (RS-2024-00439020, Developing Sustainable, Real-Time Generative AI for Multimodal Interaction, SW Starlab).
