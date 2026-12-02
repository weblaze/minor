"""Where the time of a bridge step through G-Diff goes, and whether float16 changes what the bridge learns.

One chunk of latents (the plug-in's grad_chunk) is pushed through the three stages of a bridge step:
  sampler   grad_steps Heun steps of the G-Diff network (15 evaluations at 8 steps)
  decoder   the autoencoder's decoder (SD VAE or own)
  reader    DINOv2 on the images (as in S3's feature and structure terms)
Each stage is timed forward and forward + backward, in float32 and under float16 autocast, after warm-up.

Fidelity of float16 (the bridge only sees gradients with respect to the latents): for the same latents and the
same loss (DINOv2 features projected on fixed random directions), the cosine and relative norm of the float16
gradient against the float32 gradient, per latent, and the largest pixel difference of the images. Also with
gradient checkpointing as the plug-in uses it.

Usage:
  python methods/diffusion/profile_plugin.py --gdiff <run>/generator.pt [--chunk 8] [--repeats 3]
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from abstraction.generators.diffusion import DiffusionGenerator
from abstraction.models.diffusion import flow_sample
from abstraction.pipeline.features import build_dino
from abstraction.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def timed(fn, repeats):
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gdiff", required=True)
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default="runs/profile_gdiff_plugin.json")
    args = parser.parse_args()
    device = torch.device("cuda")
    config = load_config(str(ROOT / "s3" / "config.yaml"))
    gen = DiffusionGenerator.load(args.gdiff, config, device)
    dino = build_dino(config, device, False)
    for p in dino.parameters():
        p.requires_grad = False
    torch.manual_seed(0)
    z0 = torch.randn(args.chunk, *gen.latent_shape, device=device)
    with torch.no_grad():
        latents = flow_sample(gen.model, z0, gen.grad_steps) * gen.std + gen.mean
        images = gen.autoencoder.decode(latents)
    directions = F.normalize(torch.randn(dino(images).shape[1], 16, device=device), dim=0)

    def stage(name, half, backward):
        def run():
            with torch.autocast("cuda", torch.float16, enabled=half):
                if name == "sampler":
                    x = z0.clone().requires_grad_(backward)
                    out = flow_sample(gen.model, x, gen.grad_steps)
                elif name == "decoder":
                    x = latents.clone().requires_grad_(backward)
                    out = gen.autoencoder.decode(x)
                else:
                    x = images.clone().requires_grad_(backward)
                    out = dino(x)
                if backward:
                    out.float().square().mean().backward()
        return run

    result = {"chunk": args.chunk, "grad_steps": gen.grad_steps, "gpu": torch.cuda.get_device_name(0), "seconds": {}}
    for name in ("sampler", "decoder", "reader"):
        for half in (False, True):
            for backward in (False, True):
                key = f"{name}_{'fp16' if half else 'fp32'}_{'fwd_bwd' if backward else 'fwd'}"
                with torch.set_grad_enabled(backward):
                    result["seconds"][key] = timed(stage(name, half, backward), args.repeats)
                print(key, round(result["seconds"][key], 3), flush=True)
    torch.cuda.reset_peak_memory_stats()

    def gradient(half):
        z = z0.clone().requires_grad_(True)
        with torch.autocast("cuda", torch.float16, enabled=half):
            out = gen.decode(z)
            loss = (dino(out).float() @ directions).sum()
        loss.backward()
        return z.grad.float(), out.detach().float()

    g32, x32 = gradient(False)
    g16, x16 = gradient(True)
    cos = F.cosine_similarity(g32.flatten(1), g16.flatten(1), dim=1)
    ratio = g16.flatten(1).norm(dim=1) / g32.flatten(1).norm(dim=1)
    result["fidelity"] = {
        "grad_cosine_min": float(cos.min()), "grad_cosine_mean": float(cos.mean()),
        "grad_norm_ratio_min": float(ratio.min()), "grad_norm_ratio_max": float(ratio.max()),
        "grad_nonfinite_fp16": int((~torch.isfinite(g16)).sum()),
        "image_max_abs_diff": float((x32 - x16).abs().max()), "image_mean_abs_diff": float((x32 - x16).abs().mean()),
    }
    result["peak_memory_gb_checkpointed_fp16"] = torch.cuda.max_memory_allocated() / 2 ** 30
    print(json.dumps(result, indent=2))
    Path(args.out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
