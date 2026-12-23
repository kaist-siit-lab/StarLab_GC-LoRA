"""Check imports, CUDA and versions only; no model download or training."""
import importlib
import importlib.metadata
import sys


def main():
    print("Python:", sys.version)
    for package, module in [("torch", "torch"), ("torchvision", "torchvision"),
                            ("diffusers", "diffusers"), ("peft", "peft"),
                            ("transformers", "transformers"), ("accelerate", "accelerate"),
                            ("webdataset", "webdataset"), ("datasets", "datasets"),
                            ("open-clip-torch", "open_clip"), ("image-reward", "ImageReward"),
                            ("hpsv2", "hpsv2"), ("clip", "clip")]:
        imported = importlib.import_module(module)
        print(package, importlib.metadata.version(package), imported.__file__)
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from peft import LoraConfig, PeftModel
    from transformers import CLIPTextModel, CLIPTokenizer
    import torch
    print("CUDA:", torch.cuda.is_available(), "GPU count:", torch.cuda.device_count())
    if not torch.cuda.is_available():
        raise SystemExit("Imports passed, but training requires a CUDA-enabled PyTorch and NVIDIA driver")
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {p.name}, {p.total_memory / 2**30:.1f} GiB")
    print("bf16 supported:", torch.cuda.is_bf16_supported())


if __name__ == "__main__":
    main()
