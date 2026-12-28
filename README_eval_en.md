# Evaluation — beta + alpha SG LoRA

We use two evaluation tracks (COCO-30k and PickAPic). The default checkpoint is `checkpoint-75000/ema_lora`,
which has completed **exactly 75,000 updates**. `eval.sh` also checks the step in `training_state.json`.

```bash
bash scripts/prepare_eval.sh
bash eval.sh
```

| Track | Data | Metrics |
|---|---|---|
| COCO | First 30,000 of the included COCO captions | FID, CLIP cosine score, Aesthetic |
| PickAPic | All **499** included prompts | PickScore, HPSv2 v2.1, ImageReward |
| GFT comparison (optional) | 499 pairs of PickAPic generated images and GFT images (not included) | HPSv2 win rate |

The "PickAPic-500" in the original document is actually 499 prompts / 499 reference PNGs.
This code generates only 499 images and checks that every image pair exists.

## Settings

- cfg=7.5 → **beta=1/7.5**.
- alpha ∈ {0.8, 0.5, 0.25}. Pass alpha itself to `--alpha`.
- DPM-Solver++ multistep, solver order 2, 50 denoising steps, seed=10.
- Noise for each sample index is generated with `seed + index`.
- The default generation dtype is float32, prioritizing numerical stability.
- The VAE/text encoder/tokenizer are loaded from SD1.5 in the saved training config.
- LoRA and cond_proj are loaded together and merged, then a custom denoise loop is run.

Both training and inference use `sg_utils.dual_condition`.
`concat(emb(cfg-1), emb(1/alpha-1))` is passed to `timestep_cond` at every denoising step.
It is not replaced with the single guidance embedding of a standard pipeline. There is one UNet forward per step.
No aux patch is created at inference. alpha controls the SG effect internalized during training.

```bash
# Select checkpoint/adapter
CHECKPOINT=workdir/your-run/checkpoint-75000 ADAPTER_TYPE=unet_lora bash eval.sh

# Control the amount of work
TRACK=pickapic ALPHAS='0.5' SAMPLE_BATCH=4 METRIC_BATCH=8 bash eval.sh

# Generate samples directly from a specific adapter (intermediate checkpoints also work)
python sample_sg_lora.py \
  --adapter_path workdir/your-run/checkpoint-50000/ema_lora \
  --anno_path pickapic_test_unique_prompts.txt --num_samples 499 \
  --guidance_scale 7.5 --alpha 0.5 --output_dir results/custom
```

## Required Evaluation Data/Models

`scripts/prepare_eval.sh` downloads COCO val2014 and the aesthetic predictor weights.
CLIP/OpenCLIP, PickScore, HPSv2, ImageReward, and Inception weights are downloaded the first time each metric is computed.
An internet connection is therefore required for the first evaluation. In offline environments, prepare the cache in advance.

The 499 GFT reference PNGs (`eval_refs/sd-diffusion-gft-7.5/samples/`) are not included due to size,
and `winrate` is excluded from the default metrics in `eval.sh`. All other metrics work without these images.
If you need the win rate against GFT, generate the 499 prompts in `pickapic_test_unique_prompts.txt` with the GFT model
at CFG 7.5, place them in that folder as `000000.png`-style files with a `prompts.json`, and add `winrate` to `--metrics`.
The prompt at index 0 corresponds to the first non-empty line of the PickAPic file.
Terms of use for external models/data follow their original distributors.

## Metric Definitions and Outputs

- FID: Uses a modified CleanFID. Real and generated images are center-cropped,
  resized to 256×256 with Lanczos, and compared using `clean` Inception features.
- CLIP: Keeps the original settings of OpenCLIP `ViT-g-14`, `laion2b_s12b_b42k`, 256 crop/resize,
  and the `A photo depicts ` prefix. The value is the mean cosine similarity, not multiplied by 100.
- Aesthetic: Normalizes OpenAI CLIP ViT-L/14 features and applies the same MLP predictor as the original.
- PickScore: Mean and median of the normalized similarity × exp(logit_scale) of `yuvalkirstain/PickScore_v1`.
- HPSv2: Mean of v2.1 scores.
- ImageReward: Mean of `ImageReward-v1.0` scores.
- HPS win rate: `(ours_wins + 0.5 * ties) / 499 * 100`. Missing pairs are not silently excluded.

The TensorFlow-based precision/recall and patch-FID from the previous code are not among these 7 metrics.
Because library versions and the generation seed policy have been cleaned up, we do not claim bit-identical results with past runs.

Results are saved to `results/.../cfg7.5-alpha0.5/{coco,pickapic}/metrics.json`.
After a full run, `summary.csv` and a Markdown table with the same contents, `summary.md`, are written. Missing metrics are not filled with 0.
Images are saved as `samples/000000.png`, and generation settings and the prompt list are saved in `generation.json`.
`--resume_samples` resumes generating missing images only when the model weight hash and generation settings match.

The default full evaluation generates 3 alphas × (COCO 30,000 + PickAPic 499) = **91,497 images**.
Choose `TRACK` and `ALPHAS` with runtime and disk usage in mind.
