"""Check of the G-Diff plug-in on every visible GPU against one GPU: same images and gradients, and the time of each.

One batch of starting noises is decoded without gradients (the run's sample steps) and with gradients (grad steps,
checkpointed chunks; loss = mean square of the images), once with the plug-in on cuda:0 alone and once spread over
all visible GPUs. Prints the largest differences and the seconds of each; writes nothing.

Usage:
  python methods/diffusion/check_devices.py --generator-path <G-Diff run>/generator.pt --batch 32
"""
import argparse
import json
import time

import torch

from abstraction.generators.diffusion import DiffusionGenerator


def timed(fn):
    torch.cuda.synchronize()
    start = time.time()
    out = fn()
    torch.cuda.synchronize()
    return out, time.time() - start


def run(generator, z):
    images, t_sample = timed(lambda: generator.decode(z).detach())
    zg = z.clone().requires_grad_()

    def step():
        generator.decode(zg).square().mean().backward()
        return zg.grad.detach()
    grad, t_grad = timed(step)
    return images, grad, t_sample, t_grad


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generator-path", required=True)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    n = torch.cuda.device_count()
    device = torch.device("cuda:0")
    every = [f"cuda:{i}" for i in range(n)]
    chunks = {"grad_chunk": 8, "grad_checkpoint": True}
    one = DiffusionGenerator.load(args.generator_path, {"diffusion_generator": {"devices": ["cuda:0"], **chunks}}, device)
    many = DiffusionGenerator.load(args.generator_path, {"diffusion_generator": {"devices": every, **chunks}}, device)
    z = torch.randn(args.batch, *one.latent_shape, generator=torch.Generator().manual_seed(0)).to(device)
    run(one, z[:8])
    a = run(one, z)
    b = run(many, z)
    print(json.dumps({"gpus": n, "batch": args.batch,
                      "image_max_diff": (a[0] - b[0]).abs().max().item(),
                      "grad_max_diff": (a[1] - b[1]).abs().max().item(), "grad_mean_abs": a[1].abs().mean().item(),
                      "seconds_one_gpu": {"sample": a[2], "grad": a[3]},
                      "seconds_all_gpus": {"sample": b[2], "grad": b[3]}}, indent=1))


if __name__ == "__main__":
    main()
