"""G-Diff: unconditional latent diffusion model of abstract art (128 px), trained by flow matching.

The training images (and their horizontal mirrors) are encoded once by a frozen autoencoder, the Stable Diffusion
VAE (`abstraction/encoders/sd_vae.py`) or the own autoencoder trained on the art collection only
(`methods/diffusion/train_autoencoder.py`, `--autoencoder <run>/autoencoder.pt`), both 4 x 16 x 16 latents at
128 px, and the latents are standardised per channel with training statistics. A UNet (`abstraction/models/diffusion.py`) predicts the
velocity of the straight path x_t = (1 - t) x_0 + t e between a latent x_0 and Gaussian noise e (rectified flow,
Liu et al. 2022; Lipman et al. 2022); t is drawn from a logit-normal distribution (Esser et al. 2024). Sampling
integrates the ODE from t = 1 to t = 0 with Heun's method, so a noise tensor gives exactly one image. An
exponential moving average of the weights is the model that is saved and evaluated.

Every `eval_every` steps: Frechet and kernel distance (DINOv2 features) of `n_eval_samples` decoded samples
against the test split of the art collection; repetition (twin share, as in methods/q1/evaluate.py, on as many
samples as there are test paintings); copying (share of samples whose nearest training painting has DINOv2
cosine above 0.9 and 0.95; the test paintings give the reference); and a sample grid. At the start the
autoencoder's reconstructions of the test paintings give the lowest FD this generator can reach.

Drawer (`--condition dinov2`, picker to drawer): the UNet is conditioned on the DINOv2 feature of the painting
(unit length; of the mirror for mirrored latents), the space in which the pickers F1 and S2 describe what a track
should look like (`methods/diffusion/draw.py` draws their descriptions). During training the condition is
perturbed by Gaussian noise of norm about `cond_noise` and renormalised, so the model learns to draw near a
description rather than to reproduce one painting, and it is replaced by the empty condition with probability
`cond_dropout` for classifier-free guidance (`guidance`). The evaluation draws one image per test painting from
that painting's feature: besides the scores above, the DINOv2 cosine of each image to its condition, and to the
condition of another test painting as reference.

Usage:
  python methods/diffusion/train_diffusion.py --seed 0 [--channels 128] [--batch-size 128] [--hours 9] [--amp]
  python methods/diffusion/train_diffusion.py --seed 0 --autoencoder runs/autoencoder_seed0_<time>/autoencoder.pt
  python methods/diffusion/train_diffusion.py --seed 0 --condition dinov2 --tag drawer
  python methods/diffusion/train_diffusion.py --smoke [--condition dinov2]
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from abstraction.data.datasets import ImageDataset
from abstraction.encoders.dino import DinoFeatures
from abstraction.encoders.own_autoencoder import OwnAutoencoder
from abstraction.encoders.sd_vae import SDVAE
from abstraction.metrics.distribution import frechet_distance, kernel_distance
from abstraction.models.diffusion import LatentUNet, flow_sample
from abstraction.utils.config import load_config
from abstraction.utils.runlog import RunLog, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gan"))
from train_gan import SyntheticImages, features_of  # noqa: E402

CONFIG_PATH = Path(__file__).with_name("config.yaml")


@torch.no_grad()
def sample(model, noise, steps, cond=None, guidance=1.0):
    return flow_sample(model, noise, steps, cond, guidance)


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def twin_share(x, thresholds=(0.8, 0.9)):
    sim = unit(x) @ unit(x).T
    np.fill_diagonal(sim, -1)
    nearest = sim.max(axis=1)
    return {str(t): float(np.mean(nearest > t)) for t in thresholds}


def copy_share(x, train, thresholds=(0.9, 0.95)):
    nearest = (unit(x) @ unit(train).T).max(axis=1)
    return {str(t): float(np.mean(nearest > t)) for t in thresholds}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--tag", default=None, help="appended to the run directory name")
    parser.add_argument("--autoencoder", default=None,
                        help="sd-vae-ft-mse (default) or the autoencoder.pt of methods/diffusion/train_autoencoder.py")
    parser.add_argument("--channels", type=int, default=None, help="overrides diffusion.base_channels")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--hours", type=float, default=None, help="stop after this much wall-clock time")
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--n-eval", type=int, default=None, help="overrides diffusion.n_eval_samples")
    parser.add_argument("--sample-steps", type=int, default=None, help="overrides diffusion.sample_steps (Heun steps)")
    parser.add_argument("--condition", choices=("none", "dinov2"), default="none",
                        help="dinov2: the drawer, conditioned on the DINOv2 feature of the painting")
    parser.add_argument("--amp", action="store_true", help="mixed precision (float16) for the UNet and the SD VAE decoder")
    parser.add_argument("--resume", default=None,
                        help="checkpoint.pt of an earlier run; continues from its step with its networks and optimiser")
    parser.add_argument("--smoke", action="store_true",
                        help="synthetic images, randomly initialised autoencoder and DINOv2, few steps; checks the code path only")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.seed is not None:
        config["system"]["seed"] = args.seed
    if args.tag:
        config["system"]["tag"] = args.tag
    hp = config["diffusion"]
    if args.autoencoder:
        hp["autoencoder"] = args.autoencoder
    for key, name in (("channels", "base_channels"), ("batch_size", "batch_size"), ("eval_every", "eval_every"),
                      ("n_eval", "n_eval_samples"), ("sample_steps", "sample_steps")):
        if getattr(args, key):
            hp[name] = getattr(args, key)
    seed = config["system"]["seed"]
    steps = args.steps or (40 if args.smoke else hp["steps"])
    eval_every = 20 if args.smoke else hp["eval_every"]
    n_eval = 64 if args.smoke else hp["n_eval_samples"]
    if args.smoke:
        hp = {**hp, "batch_size": 16, "base_channels": 32, "blocks": 1, "sample_steps": 4}
    device = torch.device(config["system"]["device"] if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    conditional = args.condition != "none"
    config["run"] = {"steps": steps, "hours": args.hours, "amp": args.amp, "resume": args.resume,
                     "condition": args.condition}
    name = "diffusion" + ("_drawer" if conditional else "") + ("_smoke" if args.smoke else "")
    log = RunLog(config["paths"]["runs_dir"], name, config, seed)
    amp = args.amp and device.type == "cuda"

    size = config["image_size"]
    if args.smoke:
        train_set, test_set = SyntheticImages(256, size, 0), SyntheticImages(96, size, 1)
        dino = DinoFeatures(config["dino"]["size"], config["dino"]["pooling"], pretrained=False, depth=2).to(device)
    else:
        split = dict(val_percent=config["split"]["val_percent"], test_percent=config["split"]["test_percent"])
        train_set = ImageDataset(config["paths"]["abstract_art"], size=size, train=False, split="train", **split)
        test_set = ImageDataset(config["paths"]["abstract_art"], size=size, train=False, split="test", **split)
        dino = DinoFeatures(config["dino"]["size"], config["dino"]["pooling"]).to(device)
    if hp["autoencoder"] == "sd-vae-ft-mse":
        autoencoder = SDVAE(pretrained=not args.smoke).to(device)
    else:
        autoencoder = OwnAutoencoder(hp["autoencoder"], device).to(device)

    latents, train_batches, conds = [], [], []
    for x in DataLoader(train_set, batch_size=32):
        x = x.to(device)
        train_batches.append(x.cpu())
        latents.append(autoencoder.encode(x))
        if conditional:
            conds.append(features_of(dino, [x], device))
        if hp["flip"]:
            latents.append(autoencoder.encode(x.flip(3)))
            if conditional:
                conds.append(features_of(dino, [x.flip(3)], device))
    latents = torch.cat(latents).float()
    conds = F.normalize(torch.from_numpy(np.concatenate(conds)), dim=1).to(device) if conditional else None
    mean, std = latents.mean(dim=(0, 2, 3), keepdim=True), latents.std(dim=(0, 2, 3), keepdim=True)
    latents = (latents - mean) / std
    latent_shape = tuple(latents.shape[1:])
    train_features = features_of(dino, train_batches, device)
    test_batches = [x for x in DataLoader(test_set, batch_size=32)]
    test_features = features_of(dino, test_batches, device)
    test_conds = F.normalize(torch.from_numpy(test_features), dim=1).to(device) if conditional else None

    def decode(z):
        # the own autoencoder was trained in float32 and float16 could not be tested on the laptop; it decodes in float32
        with torch.autocast(device.type, enabled=amp and isinstance(autoencoder, SDVAE)):
            return autoencoder.decode(z * std + mean).float()

    with torch.no_grad():
        recon = features_of(dino, (decode((autoencoder.encode(x.to(device)) - mean) / std) for x in test_batches), device)
    log.log(split="reference", step=0, frechet_distance_reconstruction=frechet_distance(recon, test_features),
            twin_share_test_art=twin_share(test_features), copy_share_test_art=copy_share(test_features, train_features))

    cond_dim = conds.shape[1] if conditional else 0
    model = LatentUNet(latent_shape[0], hp["base_channels"], tuple(hp["mults"]), hp["blocks"], hp["heads"],
                       hp["dropout"], cond_dim).to(device)
    average = copy.deepcopy(model).eval()
    for p in average.parameters():
        p.requires_grad = False
    optimiser = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    scaler = torch.amp.GradScaler(enabled=amp)
    log.save_json("data.json", {"n_train": len(train_set), "n_train_latents": len(latents), "n_test": len(test_set),
                                "latent_shape": latent_shape, "parameters": sum(p.numel() for p in model.parameters())})
    fixed = torch.randn(64, *latent_shape, generator=torch.Generator().manual_seed(seed)).to(device)
    parts = {"model": model, "average": average, "optimiser": optimiser, "scaler": scaler}
    first_step = 0
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        for name, part in parts.items():
            if state[name] or name != "scaler":
                part.load_state_dict(state[name])
        first_step = state["step"]

    def generate(noise, cond=None):
        with torch.autocast(device.type, enabled=amp):
            z = sample(average, noise, hp["sample_steps"], cond, hp["guidance"] if cond is not None else 1.0).float()
        return decode(z)

    def condition_of(i, n):
        return test_conds[torch.arange(i, i + n, device=device) % len(test_conds)] if conditional else None

    def evaluate(step):
        g = torch.Generator().manual_seed(1000 + seed)
        batches = (generate(torch.randn(min(64, n_eval - i), *latent_shape, generator=g).to(device),
                            condition_of(i, min(64, n_eval - i)))
                   for i in range(0, n_eval, 64))
        feats = features_of(dino, batches, device)
        kid, kid_std = kernel_distance(feats, test_features, subset_size=min(1000, len(feats), len(test_features)),
                                       seed=seed)
        extra = {}
        if conditional:
            drawn = F.normalize(torch.from_numpy(feats), dim=1).to(device)
            asked = condition_of(0, len(feats))
            other = asked[torch.randperm(len(asked), generator=torch.Generator().manual_seed(seed)).to(device)]
            extra = {"condition_cosine": float((drawn * asked).sum(1).mean()),
                     "condition_cosine_other": float((drawn * other).sum(1).mean())}
        log.log(split="eval", step=step, frechet_distance=frechet_distance(feats, test_features),
                kernel_distance=kid, kernel_distance_std=kid_std, twin_share=twin_share(feats[:len(test_features)]),
                copy_share=copy_share(feats, train_features), **extra)
        save_image(generate(fixed, condition_of(0, len(fixed))) * 0.5 + 0.5, log.dir / f"samples_{step:06d}.png",
                   nrow=8)
        torch.save({"model": average.state_dict(), "latent_shape": latent_shape, "base_channels": hp["base_channels"],
                    "mults": list(hp["mults"]), "blocks": hp["blocks"], "heads": hp["heads"],
                    "latent_mean": mean.cpu(), "latent_std": std.cpu(), "autoencoder": hp["autoencoder"],
                    "sample_steps": hp["sample_steps"], "cond_dim": cond_dim, "condition": args.condition,
                    "guidance": hp["guidance"] if conditional else 1.0, "dino": dict(config["dino"]),
                    "step": step, "seed": seed}, log.dir / "generator.pt")
        torch.save({**{name: part.state_dict() for name, part in parts.items()}, "step": step}, log.dir / "checkpoint.pt")

    start, step, done = time.time(), first_step, False
    while not done:
        for index in torch.randperm(len(latents), device=device).split(hp["batch_size"]):
            if len(index) < hp["batch_size"]:
                continue
            x0 = latents[index]
            noise = torch.randn_like(x0)
            t = torch.sigmoid(torch.randn(len(x0), device=device))
            xt = (1 - t.view(-1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1) * noise
            c = None
            if conditional:
                c = conds[index]
                c = F.normalize(c + hp["cond_noise"] * torch.randn_like(c) / c.shape[1] ** 0.5, dim=1)
                c = c * (torch.rand(len(c), 1, device=device) >= hp["cond_dropout"])
            with torch.autocast(device.type, enabled=amp):
                v = model(xt, t, c)
            loss = F.mse_loss(v.float(), noise - x0)
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(model.parameters(), hp["grad_clip"])
            scaler.step(optimiser)
            scaler.update()
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss at step {step}")
            with torch.no_grad():
                decay = min(hp["ema"], (1 + step) / (10 + step))
                for a, p in zip(average.parameters(), model.parameters()):
                    a.lerp_(p, 1 - decay)

            if step % hp["log_every"] == 0:
                log.log(split="train", step=step, loss=loss)
            step += 1
            out_of_time = args.hours is not None and time.time() - start > args.hours * 3600
            if step % eval_every == 0 or step == steps or out_of_time:
                evaluate(step)
            if step == steps or out_of_time:
                done = True
                break
    print(f"run directory: {log.dir}")


if __name__ == "__main__":
    main()
