"""SD1.5 LoRA + trainable cond_proj, with BOTH beta and alpha guidance.

The SG objective and patch replacement follow the supplied LoRA trainer.
The stream is resampled indefinitely and stops at max_train_steps successful
optimizer updates. A short dataset never turns 75k into a one-epoch run.
"""
import argparse
import json
import os
from pathlib import Path


HELP = {
    "model_id": "Hugging Face id or local path of the base SD1.5 model",
    "output_dir": "Directory for checkpoints",
    "max_train_steps": "Number of successful optimizer updates (default 75000)",
    "checkpointing_steps": "Save a checkpoint every N updates",
    "batch_size": "Micro-batch size per GPU",
    "gradient_accumulation_steps": "Micro-batches accumulated per optimizer update",
    "lora_rank": "LoRA rank",
    "lora_alpha": "LoRA scaling factor, not the SG alpha",
    "embedding_dim": "Embedding size of each of beta and alpha (cond_proj input is twice this)",
    "patch_size": "Latent patch size for aux replacement",
    "learning_rate": "Learning rate of LoRA and cond_proj",
    "min_beta": "Lower bound of beta, sampled from [min_beta, 1)",
    "min_alpha": "Lower bound of SG alpha, sampled from [min_alpha, 1)",
    "replace_ratio": "Probability of replacing each 2x2 latent patch with the predicted x0",
    "ema_decay": "EMA decay of LoRA and cond_proj",
}


def parse_args():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default="configs/train_lora.json")
    known, _ = pre.parse_known_args()
    defaults = json.loads(Path(known.config).read_text())
    parser = argparse.ArgumentParser(
        parents=[pre], description=__doc__,
        epilog="SG alpha, lora_alpha and the scheduler's alpha_bar are three different values.")
    parser.add_argument("--train_shards_path_or_url", required=True,
                        help="Quoted brace/glob pattern; separate shard sets with ::")
    parser.add_argument("--resume_from_checkpoint")
    for name in ["model_id", "revision", "unet_source", "unet_subfolder", "output_dir"]:
        parser.add_argument("--" + name, help=HELP.get(name))
    for name in ["max_train_steps", "checkpointing_steps", "resolution", "batch_size",
                 "gradient_accumulation_steps", "lr_warmup_steps", "lora_rank", "lora_alpha",
                 "embedding_dim", "patch_size", "num_workers", "seed"]:
        parser.add_argument("--" + name, type=int, help=HELP.get(name))
    for name in ["learning_rate", "lora_dropout", "min_beta", "min_alpha", "replace_ratio", "ema_decay"]:
        aliases = ["--" + name, "--mixup_ratio"] if name == "replace_ratio" else ["--" + name]
        parser.add_argument(*aliases, dest=name, type=float, help=HELP.get(name))
    parser.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"])
    parser.add_argument("--report_to", choices=["none", "wandb"])
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction)
    parser.set_defaults(**defaults)
    args = parser.parse_args()
    for key in ["max_train_steps", "checkpointing_steps", "batch_size", "gradient_accumulation_steps",
                "lora_rank", "lora_alpha", "patch_size"]:
        if getattr(args, key) < 1:
            parser.error(f"{key} must be positive")
    if not 0 < args.min_beta < 1 or not 0 < args.min_alpha < 1:
        parser.error("min_beta and min_alpha must be in (0, 1)")
    if not 0 <= args.replace_ratio <= 1 or not 0 <= args.ema_decay < 1:
        parser.error("replace_ratio must be in [0,1], ema_decay in [0,1)")
    if args.resolution % (8 * args.patch_size):
        parser.error("resolution must be divisible by 8 * patch_size")
    return args


def resolve_shards(pattern):
    import glob
    from braceexpand import braceexpand
    shards = []
    for group in pattern.split("::"):
        for item in braceexpand(group):
            if "://" in item:
                shards.append(item)
            else:
                matches = sorted(glob.glob(item))
                if not matches:
                    raise FileNotFoundError(f"No shard matches {item}")
                shards.extend(matches)
    if not shards:
        raise ValueError("Empty shard list")
    return list(dict.fromkeys(shards))


def main():
    args = parse_args()
    import torch
    import torch.nn.functional as F
    import webdataset as wds
    from accelerate import Accelerator
    from accelerate.utils import GradientAccumulationPlugin, set_seed
    from diffusers import AutoencoderKL, DDPMScheduler
    from diffusers.optimization import get_scheduler
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from torch.utils.data import DataLoader
    from torchvision import transforms
    from transformers import CLIPTextModel, CLIPTokenizer
    from sg_utils import TrainableEMA, build_unet, dual_condition, predict_x0, replace_patches

    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        gradient_accumulation_plugin=GradientAccumulationPlugin(
            num_steps=args.gradient_accumulation_steps, sync_with_dataloader=False),
        log_with=None if args.report_to == "none" else args.report_to,
    )
    if accelerator.device.type != "cuda":
        raise RuntimeError("Training requires a CUDA GPU")
    # Same adapter initialization on all ranks; reseed the data/noise stream later.
    set_seed(args.seed)
    output = Path(args.output_dir)
    if accelerator.is_main_process:
        if not args.resume_from_checkpoint and (output / "training_config.json").exists():
            raise FileExistsError(f"Existing run at {output}; resume it or choose another output_dir")
        output.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()
    if args.resume_from_checkpoint:
        resume = Path(args.resume_from_checkpoint)
        metadata = json.loads((resume / "training_state.json").read_text())
        old_args = json.loads((resume / "training_config.json").read_text())
        # Changing these would reconstruct a different frozen base or objective.
        for key in ["model_id", "revision", "unet_source", "unet_subfolder", "lora_rank", "lora_alpha",
                    "lora_dropout", "embedding_dim", "min_beta", "min_alpha", "replace_ratio", "patch_size",
                    "learning_rate", "lr_warmup_steps", "max_train_steps", "ema_decay",
                    "batch_size", "gradient_accumulation_steps", "mixed_precision", "train_shards_path_or_url"]:
            if old_args[key] != getattr(args, key):
                raise ValueError(f"Resume configuration mismatch for {key}")
        if metadata["world_size"] != accelerator.num_processes:
            raise ValueError("Resume requires the original GPU/process count")
    pretrained = {"revision": args.revision} if args.revision else {}
    tokenizer = CLIPTokenizer.from_pretrained(args.model_id, subfolder="tokenizer", **pretrained)
    text_encoder = CLIPTextModel.from_pretrained(args.model_id, subfolder="text_encoder", **pretrained)
    vae = AutoencoderKL.from_pretrained(args.model_id, subfolder="vae", **pretrained)
    scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler", **pretrained)
    if scheduler.config.prediction_type != "epsilon":
        raise ValueError("This SG loss requires an epsilon-prediction SD1.5 model")
    unet = build_unet(args.model_id, args.embedding_dim, args.revision,
                      args.unet_source, args.unet_subfolder)
    unet = get_peft_model(unet, LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=["to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2"],
        modules_to_save=["time_embedding.cond_proj"], bias="none",
    ))
    if args.gradient_checkpointing:
        unet.get_base_model().enable_gradient_checkpointing()
    trainable = [p for p in unet.parameters() if p.requires_grad]
    bad = [n for n, p in unet.named_parameters() if p.requires_grad and
           "lora_" not in n and "modules_to_save" not in n]
    if bad or not trainable:
        raise RuntimeError(f"Unexpected trainable parameter set: {bad}")
    accelerator.print(f"Trainable parameters: {sum(p.numel() for p in trainable):,}")
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, betas=(0.9, 0.999), weight_decay=0.01)
    lr_scheduler = get_scheduler("constant_with_warmup", optimizer=optimizer,
                                 num_warmup_steps=args.lr_warmup_steps)
    unet, optimizer = accelerator.prepare(unet, optimizer)
    raw_unet = accelerator.unwrap_model(unet)
    ema = TrainableEMA(raw_unet, args.ema_decay)
    accelerator.register_for_checkpointing(lr_scheduler, ema)
    weight_dtype = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.mixed_precision]
    for frozen in (vae, text_encoder):
        frozen.requires_grad_(False).eval().to(accelerator.device, dtype=weight_dtype)

    def write_adapter(folder):
        raw_unet.save_pretrained(folder, safe_serialization=True)
        (Path(folder) / "sg_config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
        raw_unet.get_base_model().save_config(folder)

    def save_hook(models, weights, folder):
        if accelerator.is_main_process:
            write_adapter(Path(folder) / "unet_lora")
            with ema.average_parameters(raw_unet):
                write_adapter(Path(folder) / "ema_lora")
            (Path(folder) / "training_config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
        # Accelerate saves optimizer/scaler/RNG separately; omit the frozen UNet.
        weights.clear()

    def load_hook(models, folder):
        while models:
            model = accelerator.unwrap_model(models.pop())
            state = load_file(str(Path(folder) / "unet_lora" / "adapter_model.safetensors"))
            result = set_peft_model_state_dict(model, state)
            if result.unexpected_keys:
                raise RuntimeError(f"Unexpected adapter keys: {result.unexpected_keys}")

    accelerator.register_save_state_pre_hook(save_hook)
    accelerator.register_load_state_pre_hook(load_hook)
    set_seed(args.seed, device_specific=True)
    global_step = 0
    if args.resume_from_checkpoint:
        accelerator.load_state(args.resume_from_checkpoint)
        global_step = metadata["global_step"]
    if global_step >= args.max_train_steps:
        accelerator.print(f"Already complete at step {global_step}")
        return
    if accelerator.is_main_process:
        (output / "training_config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    accelerator.init_trackers("sd15-sg-lora", config=vars(args))

    transform = transforms.Compose([
        transforms.Resize(args.resolution, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(args.resolution), transforms.ToTensor(), transforms.Normalize([0.5], [0.5]),
    ])

    def preprocess(sample):
        image, annotation = sample
        caption = annotation.get("caption", annotation.get("text", ""))
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError("Each WDS sample needs a nonempty JSON caption")
        return transform(image.convert("RGB")), caption

    # Each DDP rank independently resamples from all shards, with replacement.
    # Do not additionally shard this loader through accelerator.prepare().
    dataset = wds.WebDataset(resolve_shards(args.train_shards_path_or_url), resampled=True,
                             shardshuffle=False, nodesplitter=None, workersplitter=None)
    dataset = dataset.shuffle(1000).decode("pil").to_tuple("jpg;png;jpeg", "json").map(preprocess)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers,
                        drop_last=True, pin_memory=True, persistent_workers=args.num_workers > 0)
    batches = iter(loader)
    accelerator.print(f"Training to {args.max_train_steps} optimizer updates; "
                      f"beta=[{args.min_beta},1], alpha=[{args.min_alpha},1], "
                      f"patch replacement probability={args.replace_ratio}; "
                      f"effective batch={args.batch_size * args.gradient_accumulation_steps * accelerator.num_processes}")
    log_loss = torch.zeros((), device=accelerator.device)
    optimizer.zero_grad()

    def checkpoint_run(step):
        final = output / f"checkpoint-{step}"
        temporary = output / f"checkpoint-{step}.incomplete"
        # All ranks finish the existence check before any rank creates the dir.
        occupied = torch.tensor(int(final.exists() or temporary.exists()), device=accelerator.device)
        if accelerator.reduce(occupied, reduction="sum").item():
            raise FileExistsError(f"Checkpoint already exists: {final} or {temporary}")
        accelerator.save_state(str(temporary))
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            (temporary / "training_state.json").write_text(json.dumps({
                "global_step": step, "world_size": accelerator.num_processes,
                "stream_position_restored": False,
            }, indent=2) + "\n")
            temporary.rename(final)
        accelerator.wait_for_everyone()

    while global_step < args.max_train_steps:
        pixels, captions = next(batches)
        pixels = pixels.to(accelerator.device, dtype=weight_dtype, non_blocking=True)
        b = pixels.shape[0]
        with accelerator.accumulate(unet):
            with torch.no_grad(), accelerator.autocast():
                latents = vae.encode(pixels).latent_dist.sample() * vae.config.scaling_factor
                ids = tokenizer(list(captions), padding="max_length", truncation=True,
                                max_length=tokenizer.model_max_length, return_tensors="pt").input_ids
                empty_ids = tokenizer([""] * b, padding="max_length", truncation=True,
                                      max_length=tokenizer.model_max_length, return_tensors="pt").input_ids
                text = text_encoder(ids.to(accelerator.device), return_dict=False)[0]
                empty = text_encoder(empty_ids.to(accelerator.device), return_dict=False)[0]
                noise = torch.randn_like(latents)
                times = torch.randint(scheduler.config.num_train_timesteps, (b,), device=latents.device).long()
                noisy = scheduler.add_noise(latents, noise, times)
                beta = torch.rand(b, device=latents.device) * (1 - args.min_beta) + args.min_beta
                alpha = torch.rand(b, device=latents.device) * (1 - args.min_alpha) + args.min_alpha
                raw_unet.eval()
                uncond = raw_unet(noisy, times, encoder_hidden_states=empty, return_dict=False)[0].float()
                x0 = predict_x0(noisy, uncond, times, scheduler)
                limit = 1.0 / vae.config.scaling_factor
                auxiliary_latents, replace_mask = replace_patches(
                    latents, x0.clamp(-limit, limit), args.patch_size, args.replace_ratio)
                # SAME noise and timestep, as in the original SG objective.
                noisy_aux = scheduler.add_noise(auxiliary_latents, noise, times)
                aux_condition = dual_condition(beta, torch.ones_like(alpha), args.embedding_dim)
                auxiliary = raw_unet(noisy_aux, times, timestep_cond=aux_condition,
                                     encoder_hidden_states=text, return_dict=False)[0].float()
            unet.train()
            if args.gradient_checkpointing:
                # Keep gradient flow through a frozen conv_in with LoRA checkpointing.
                noisy.requires_grad_(True)
            with accelerator.autocast():
                condition = dual_condition(beta, alpha, args.embedding_dim)
                predicted = unet(noisy, times, timestep_cond=condition,
                                 encoder_hidden_states=text, return_dict=False)[0].float()
                beta4, alpha4 = beta[:, None, None, None], alpha[:, None, None, None]
                interpolated = beta4 * (alpha4 * predicted + (1 - alpha4) * auxiliary.detach())
                interpolated = interpolated + (1 - beta4) * uncond.detach()
                loss = F.mse_loss(interpolated, noise.float())
            log_loss += loss.detach() / args.gradient_accumulation_steps
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            successful_update = accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped
            if successful_update:
                lr_scheduler.step()
            optimizer.zero_grad()
        if accelerator.sync_gradients:
            if successful_update:
                global_step += 1
                ema.update(raw_unet)
                metrics = {"loss": accelerator.reduce(log_loss, reduction="mean").item(),
                           "lr": lr_scheduler.get_last_lr()[0],
                           "replace_fraction_last_microbatch": replace_mask.float().mean().item()}
                accelerator.log(metrics, step=global_step)
                if global_step == 1 or global_step % 100 == 0:
                    accelerator.print(f"step {global_step}/{args.max_train_steps}: {metrics}")
                if accelerator.is_main_process:
                    with (output / "train_log.jsonl").open("a") as f:
                        f.write(json.dumps({"step": global_step, **metrics}) + "\n")
                if global_step % args.checkpointing_steps == 0 or global_step == args.max_train_steps:
                    checkpoint_run(global_step)
            log_loss.zero_()
    accelerator.end_training()


if __name__ == "__main__":
    main()
