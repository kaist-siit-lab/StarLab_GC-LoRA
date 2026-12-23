"""Generate with a saved dual-guidance LoRA using one UNet forward per step."""
import argparse
import hashlib
import json
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter_path", required=True)
    p.add_argument("--anno_path")
    p.add_argument("--prompt", help="Generate one prompt instead of --anno_path")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--guidance_scale", type=float, default=7.5, help="CFG scale; beta = 1 / cfg")
    p.add_argument("--alpha", type=float, default=0.5, help="Training alpha itself, NOT 1/alpha-1")
    p.add_argument("--num_samples", type=int, default=30000)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume_samples", action="store_true")
    p.add_argument("--model_id", help="Relocated copy of the SAME frozen SD1.5 base")
    p.add_argument("--unet_source", help="Relocated copy of the SAME optional GFT base")
    args = p.parse_args()
    if not (args.prompt or args.anno_path):
        p.error("Pass --prompt or --anno_path")
    return args


def main():
    args = parse_args()
    import torch
    from diffusers import AutoencoderKL, DPMSolverMultistepScheduler
    from peft import PeftModel
    from PIL import Image
    from transformers import CLIPTextModel, CLIPTokenizer
    from sg_utils import build_unet, dual_condition, load_prompts

    adapter = Path(args.adapter_path)
    config = json.loads((adapter / "sg_config.json").read_text())
    if args.guidance_scale < 1 or not config["min_alpha"] <= args.alpha <= 1:
        raise ValueError(f"cfg must be >=1 and alpha in [{config['min_alpha']}, 1]")
    if 1 / args.guidance_scale < config["min_beta"]:
        raise ValueError("cfg is outside the trained beta range")
    if min(args.batch_size, args.num_samples, args.num_inference_steps) < 1:
        raise ValueError("batch_size, num_samples and num_inference_steps must be positive")
    prompts = [args.prompt] if args.prompt else load_prompts(args.anno_path)[:args.num_samples]
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    samples = out / "samples"
    samples.mkdir(exist_ok=True)
    model_id = args.model_id or config["model_id"]
    unet_source = args.unet_source or config["unet_source"]
    digest = hashlib.sha256()
    with (adapter / "adapter_model.safetensors").open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    manifest = {"adapter_sha256": digest.hexdigest(), "training_config": config,
                "model_id": model_id, "unet_source": unet_source,
                "cfg": args.guidance_scale, "beta": 1 / args.guidance_scale,
                "alpha": args.alpha, "seed": args.seed, "num_inference_steps": args.num_inference_steps,
                "dtype": args.dtype, "batch_size": args.batch_size, "prompts": prompts}
    manifest_path = out / "generation.json"
    if manifest_path.exists():
        if not args.resume_samples or json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Output exists. Use a new directory or --resume_samples with identical settings")
    elif list(samples.glob("*.png")):
        raise ValueError("Existing images have no matching generation.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    expected = {f"{i:06d}.png" for i in range(len(prompts))}
    if {p.name for p in samples.glob("*.png")} - expected:
        raise ValueError("Unexpected PNG indices in output directory")
    remaining = [i for i in range(len(prompts)) if not (samples / f"{i:06d}.png").exists()]
    if not remaining:
        print(f"All {len(prompts)} images already present")
        return
    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    pretrained = {"revision": config["revision"]} if config["revision"] else {}
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer", **pretrained)
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", **pretrained)
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", **pretrained)
    scheduler = DPMSolverMultistepScheduler.from_pretrained(
        model_id, subfolder="scheduler", algorithm_type="dpmsolver++", solver_order=2, **pretrained)
    base = build_unet(model_id, config["embedding_dim"], config["revision"],
                      unet_source, config["unet_subfolder"])
    unet = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    if unet.config.time_cond_proj_dim != 2 * config["embedding_dim"]:
        raise ValueError("Saved UNet does not have dual beta/alpha conditioning")
    for model in (unet, text_encoder, vae):
        model.requires_grad_(False).eval().to(device=device, dtype=dtype)
    height = config["resolution"] // 8
    with torch.inference_mode():
        for start in range(0, len(remaining), args.batch_size):
            indices = remaining[start:start + args.batch_size]
            batch_prompts = [prompts[i] for i in indices]
            ids = tokenizer(batch_prompts, padding="max_length", truncation=True,
                            max_length=tokenizer.model_max_length, return_tensors="pt").input_ids.to(device)
            text = text_encoder(ids, return_dict=False)[0]
            # Per-index seeds avoid reusing identical noise on different ranks/batches.
            latents = torch.stack([torch.randn((unet.config.in_channels, height, height),
                                   generator=torch.Generator().manual_seed(args.seed + i)) for i in indices])
            latents = latents.to(device=device, dtype=dtype) * scheduler.init_noise_sigma
            beta = torch.full((len(indices),), 1 / args.guidance_scale, device=device)
            alpha = torch.full_like(beta, args.alpha)
            condition = dual_condition(beta, alpha, config["embedding_dim"]).to(dtype)
            scheduler.set_timesteps(args.num_inference_steps, device=device)
            for timestep in scheduler.timesteps:
                inputs = scheduler.scale_model_input(latents, timestep)
                noise = unet(inputs, timestep, timestep_cond=condition,
                             encoder_hidden_states=text, return_dict=False)[0]
                latents = scheduler.step(noise, timestep, latents, return_dict=False)[0]
            images = vae.decode(latents / vae.config.scaling_factor, return_dict=False)[0]
            images = (images.float() / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
            for i, array in zip(indices, images):
                temporary = samples / f"{i:06d}.png.tmp"
                Image.fromarray((array * 255).round().astype("uint8")).save(temporary, format="PNG")
                temporary.replace(samples / f"{i:06d}.png")
            print(f"Generated {min(start + args.batch_size, len(remaining))}/{len(remaining)} remaining images", flush=True)
    (samples / "prompts.json").write_text(json.dumps(prompts, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
