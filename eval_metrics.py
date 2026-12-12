"""File-based evaluation: FID, CLIP, aesthetic, PickScore, HPS, ImageReward, win rate.

Images are opened per batch instead of loading COCO-30k into a giant array.
FID and CLIP preprocessing follow the supplied full-FT evaluation bundle.
"""
import argparse
import gc
import json
from pathlib import Path


def crop256(array):
    import numpy as np
    from PIL import Image
    from torchvision.transforms.functional import center_crop
    image = Image.fromarray(array).convert("RGB")
    return np.asarray(center_crop(image, min(image.size)).resize((256, 256), Image.Resampling.LANCZOS))


def pil_image(path, crop=False):
    from PIL import Image
    import numpy as np
    with Image.open(path) as image:
        image = image.convert("RGB")
        return Image.fromarray(crop256(np.asarray(image))) if crop else image.copy()


def batches(paths, prompts, size):
    for start in range(0, len(paths), size):
        yield paths[start:start + size], prompts[start:start + size]


def fid_score(paths, ref_dir, device, batch_size):
    from coco_eval.cleanfid import fid
    from coco_eval.cleanfid.features import build_feature_extractor
    if not ref_dir or not Path(ref_dir).is_dir():
        raise ValueError("FID requires the COCO val2014 reference directory")
    model = build_feature_extractor("clean", device, use_dataparallel=False)
    kwargs = dict(model=model, num_workers=0, batch_size=batch_size, device=device,
                  mode="clean", custom_image_tranform=crop256)
    fake = fid.get_files_features([str(p) for p in paths], **kwargs)
    real = fid.get_folder_features(str(ref_dir), **kwargs)
    return float(fid.fid_from_feats(fake, real))


def clip_score(paths, prompts, device, batch_size):
    import torch
    import clip
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-g-14", pretrained="laion2b_s12b_b42k")
    model = model.eval().to(device).float()
    values = []
    for files, captions in batches(paths, prompts, batch_size):
        images = torch.stack([preprocess(pil_image(p, crop=True)) for p in files]).to(device)
        tokens = clip.tokenize(captions, truncate=True).to(device)
        prefix = clip.tokenize("A photo depicts ")[:, 1:4].to(device).expand(len(captions), -1)
        tokens = torch.cat([tokens[:, :1], prefix, tokens[:, 1:]], dim=1)[:, :77]
        tokens[:, -1] = torch.where(tokens[:, -1] > 0, 49407, tokens[:, -1])
        similarity = torch.nn.functional.cosine_similarity(model.encode_image(images), model.encode_text(tokens), dim=1)
        values.extend(similarity.cpu().tolist())
    return sum(values) / len(values)


def aesthetic_score(paths, device, batch_size, weights):
    import torch
    import clip
    from torch import nn
    model = nn.Module()
    model.layers = nn.Sequential(nn.Linear(768, 1024), nn.Dropout(0.2), nn.Linear(1024, 128),
                                 nn.Dropout(0.2), nn.Linear(128, 64), nn.Dropout(0.1),
                                 nn.Linear(64, 16), nn.Linear(16, 1))
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval().to(device)
    encoder, preprocess = clip.load("ViT-L/14", device=device)
    encoder.eval()
    values = []
    for files, _ in batches(paths, paths, batch_size):
        images = torch.stack([preprocess(pil_image(p, crop=True)) for p in files]).to(device)
        embedding = torch.nn.functional.normalize(encoder.encode_image(images).float(), dim=-1)
        values.extend(model.layers(embedding).flatten().cpu().tolist())
    return sum(values) / len(values)


def pick_score(paths, prompts, device, batch_size):
    import torch
    import numpy as np
    from transformers import AutoProcessor, CLIPModel
    processor = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    model = CLIPModel.from_pretrained("yuvalkirstain/PickScore_v1").eval().to(device)
    values = []
    for files, captions in batches(paths, prompts, batch_size):
        inputs = processor(images=[pil_image(p) for p in files], text=captions, padding=True,
                           truncation=True, max_length=77, return_tensors="pt").to(device)
        images = torch.nn.functional.normalize(model.get_image_features(pixel_values=inputs["pixel_values"]), dim=-1)
        text = torch.nn.functional.normalize(model.get_text_features(input_ids=inputs["input_ids"],
                                             attention_mask=inputs["attention_mask"]), dim=-1)
        values.extend(((images * text).sum(-1) * model.logit_scale.exp()).cpu().tolist())
    return {"pick_score": float(np.mean(values)), "pick_score_median": float(np.median(values))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image_dir", required=True)
    p.add_argument("--anno_path", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--metrics", nargs="+", choices=["fid", "clip", "aesthetic", "pick", "hps", "reward", "winrate"], required=True)
    p.add_argument("--num_samples", type=int, default=30000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ref_dir")
    p.add_argument("--gft_dir", default="eval_refs/sd-diffusion-gft-7.5/samples")
    p.add_argument("--aesthetic_weights", default="assets/sac+logos+ava1-l14-linearMSE.pth")
    args = p.parse_args()
    import torch
    from sg_utils import load_prompts
    prompts = load_prompts(args.anno_path)[:args.num_samples]
    if min(args.num_samples, args.batch_size) < 1:
        raise ValueError("num_samples and batch_size must be positive")
    paths = [Path(args.image_dir) / f"{i:06d}.png" for i in range(len(prompts))]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} generated images; first: {missing[0]}")
    stats = {"num_samples": len(paths), "requested_metrics": args.metrics,
             "fid_preprocessing": "center crop + Lanczos 256; bundled CleanFID clean mode",
             "clip_model": "ViT-g-14/laion2b_s12b_b42k", "clip_prompt_prefix": "A photo depicts "}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        output.write_text(json.dumps(stats, indent=2) + "\n")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with torch.inference_mode():
        for metric in [m for m in args.metrics if m not in ("hps", "winrate")]:
            print(f"Computing {metric} on {len(paths)} images", flush=True)
            if metric == "fid":
                stats["fid"] = fid_score(paths, args.ref_dir, args.device, args.batch_size)
            elif metric == "clip":
                stats["clip_score"] = clip_score(paths, prompts, args.device, args.batch_size)
            elif metric == "aesthetic":
                stats["aesthetic_score"] = aesthetic_score(paths, args.device, args.batch_size, args.aesthetic_weights)
            elif metric == "pick":
                stats.update(pick_score(paths, prompts, args.device, args.batch_size))
            elif metric == "reward":
                import ImageReward as RM
                model = RM.load("ImageReward-v1.0", device=args.device)
                scores = [float(model.score(prompt, str(path))) for path, prompt in zip(paths, prompts)]
                stats["image_reward"] = sum(scores) / len(scores)
                del model
            save()
        if "hps" in args.metrics or "winrate" in args.metrics:
            import hpsv2
            ours = [float(hpsv2.score(str(path), prompt, hps_version="v2.1")[0])
                    for path, prompt in zip(paths, prompts)]
            stats["hpsv2"] = sum(ours) / len(ours)
            if "winrate" in args.metrics:
                refs = [Path(args.gft_dir) / path.name for path in paths]
                if not all(path.is_file() for path in refs):
                    raise FileNotFoundError("Missing GFT reference images; win rate requires ALL paired images")
                baseline = [float(hpsv2.score(str(path), prompt, hps_version="v2.1")[0])
                            for path, prompt in zip(refs, prompts)]
                wins = sum(a > b for a, b in zip(ours, baseline))
                ties = sum(a == b for a, b in zip(ours, baseline))
                stats.update(hps_win_rate_percent=100 * (wins + 0.5 * ties) / len(ours),
                             hps_win_pairs=len(ours), hps_wins=wins, hps_ties=ties,
                             gft_hpsv2=sum(baseline) / len(baseline))
            save()
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
