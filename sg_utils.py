"""Shared beta/alpha conditioning, patch replacement, and UNet construction.

Adapted from the lab's internal SD1.5 LoRA training script.
Training and sampling import the SAME embedding and architecture code.
"""
import json
import math
from contextlib import contextmanager
from pathlib import Path

import torch


def guidance_scale_embedding(w: torch.Tensor, embedding_dim: int = 512) -> torch.Tensor:
    """Sinusoidal embedding of guidance values w (scaled by 1000), shape (B, embedding_dim)."""
    if embedding_dim < 4 or embedding_dim % 2:
        raise ValueError("embedding_dim must be even and >= 4")
    w = w.float() * 1000.0
    half = embedding_dim // 2
    frequencies = torch.exp(torch.arange(half, device=w.device).float()
                            * (-math.log(10000.0) / (half - 1)))
    phases = w[:, None] * frequencies[None, :]
    return torch.cat([phases.sin(), phases.cos()], dim=1)


def dual_condition(beta: torch.Tensor, alpha: torch.Tensor, embedding_dim: int = 512) -> torch.Tensor:
    """Concatenate embeddings of 1/beta - 1 and 1/alpha - 1 into a (B, 2 * embedding_dim) condition."""
    if torch.any(beta <= 0) or torch.any(alpha <= 0):
        raise ValueError("beta and alpha must be positive")
    return torch.cat([guidance_scale_embedding(beta.reciprocal() - 1, embedding_dim),
                      guidance_scale_embedding(alpha.reciprocal() - 1, embedding_dim)], dim=1)


def replace_patches(latents: torch.Tensor, predicted_x0: torch.Tensor, patch_size: int = 2,
                    replace_ratio: float = 0.2) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace each latent patch with probability p; no pixel/latent averaging.

    p=0.2 means an EXPECTED 20% of spatial patches, independently per image.
    The actual fraction varies by batch. All channels share the spatial mask.
    """
    if latents.shape != predicted_x0.shape or latents.ndim != 4:
        raise ValueError("Expected two identically shaped BCHW tensors")
    b, _, h, w = latents.shape
    if patch_size < 1 or h % patch_size or w % patch_size:
        raise ValueError("Latent height/width must be divisible by patch_size")
    if not 0 <= replace_ratio <= 1:
        raise ValueError("replace_ratio must be in [0, 1]")
    mask = torch.rand(b, 1, h // patch_size, w // patch_size,
                      device=latents.device) < replace_ratio
    mask = mask.repeat_interleave(patch_size, 2).repeat_interleave(patch_size, 3)
    return torch.where(mask, predicted_x0.to(latents.dtype), latents), mask


def predict_x0(noisy_latents: torch.Tensor, noise_prediction: torch.Tensor,
               timesteps: torch.Tensor, scheduler) -> torch.Tensor:
    """Recover x0 from noisy latents and a noise prediction using the scheduler's alphas_cumprod."""
    cumulative = scheduler.alphas_cumprod.to(noisy_latents.device, dtype=torch.float32)
    a = cumulative[timesteps].reshape(-1, 1, 1, 1)
    return (noisy_latents.float() - (1 - a).sqrt() * noise_prediction.float()) / a.sqrt()


def build_unet(model_id: str, embedding_dim: int = 512, revision: str | None = None,
               unet_source: str | None = None, unet_subfolder: str | None = None):
    """Stock SD1.5 by default; optionally preserve a GFT UNet's first 512 cols."""
    from diffusers import UNet2DConditionModel
    source = unet_source or model_id
    subfolder = unet_subfolder if unet_source else "unet"
    kwargs = {"torch_dtype": torch.float32}
    if subfolder:
        kwargs["subfolder"] = subfolder
    if revision and not unet_source:
        kwargs["revision"] = revision
    unet = UNet2DConditionModel.from_pretrained(source, **kwargs)
    old = unet.time_embedding.cond_proj
    width = 2 * embedding_dim
    new = torch.nn.Linear(width, unet.time_embedding.linear_1.in_features, bias=False)
    torch.nn.init.zeros_(new.weight)
    if old is not None:
        if old.in_features not in (embedding_dim, width):
            raise ValueError(f"Unsupported existing cond_proj width: {old.in_features}")
        with torch.no_grad():
            new.weight[:, :old.in_features].copy_(old.weight)
    unet.time_embedding.cond_proj = new
    unet.register_to_config(time_cond_proj_dim=width)
    return unet


class TrainableEMA:
    """EMA of LoRA and modules_to_save only, without a second frozen UNet."""
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {n: p.detach().float().clone() for n, p in model.named_parameters()
                       if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].lerp_(p.detach().float(), 1 - self.decay)

    def state_dict(self):
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state):
        if set(state["shadow"]) != set(self.shadow):
            raise ValueError("EMA parameters differ from this model")
        self.decay = state["decay"]
        for n, value in state["shadow"].items():
            self.shadow[n].copy_(value)

    @contextmanager
    def average_parameters(self, model):
        parameters = dict(model.named_parameters())
        backup = {n: parameters[n].detach().clone() for n in self.shadow}
        try:
            with torch.no_grad():
                for n, value in self.shadow.items():
                    parameters[n].copy_(value)
            yield
        finally:
            with torch.no_grad():
                for n, value in backup.items():
                    parameters[n].copy_(value)


def load_prompts(path: str | Path) -> list[str]:
    """Load non-empty prompts from a .txt file, a .jsonl file (caption field) or a trusted .pkl file."""
    path = Path(path)
    if path.suffix == ".pkl":
        # Only load trusted caption files (the bundled COCO file is from DMD2).
        import pickle
        with path.open("rb") as f:
            prompts = pickle.load(f)
    elif path.suffix == ".jsonl":
        prompts = [json.loads(line)["caption"] for line in path.read_text().splitlines() if line.strip()]
    else:
        prompts = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not prompts or any(not isinstance(p, str) for p in prompts):
        raise ValueError("Prompt file must contain nonempty string prompts")
    return prompts
