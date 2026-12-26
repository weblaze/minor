"""Stage B of S1: train the mapping M from audio codes to image latents.

  L = L_dist + lambda_struct * L_struct + mu_cycle * L_cycle

  L_dist    sliced Wasserstein distance between mapped latents and latents of real art
  L_struct  1 - Pearson(D_a, D_v); D_a: cosine distances between the audio codes of a batch,
            D_v: cosine distances between the DINOv2 features of the decoded images
  L_cycle   mean squared error of an inverse network that predicts the audio code from the latent

Variants:
  s1        L_dist + lambda * L_struct
  s0        L_dist + mu * L_cycle                  (objective of the 2025 version)
  s1_cycle  L_dist + lambda * L_struct + mu * L_cycle
  shuffled  as s1, but D_a is computed after permuting the tracks of the batch,
            so the structure term carries no information about the input
  s0_shuffled  as s0, but the cycle target is the code of another track of the batch,
            so the cycle term carries no information about the input (control of s0)

--w-div adds the no-repeat penalty of S3 (methods/s3/common.TwinPenalty) on the DINOv2 features of the images.

A batch holds one window from each of `batch_size` distinct tracks. The VAE and
DINOv2 are frozen. The checkpoint of the last step is kept; no checkpoint
selection is performed.

Usage:
  python methods/s1/train_mapper.py --vae runs/<vae run>/vae.pt --variant s1 --seed 0
"""
import importlib.util
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from abstraction.losses.distribution import sliced_wasserstein
from abstraction.losses.structure import distance_correlation_loss, pairwise_distances
from abstraction.generators import load_generator
from abstraction.models.mapper import Mapper
from abstraction.pipeline.cli import setup, step_done
from abstraction.pipeline.data import art_dataset, sample_windows
from abstraction.pipeline.features import build_dino
from abstraction.utils.resume import load_checkpoint, save_checkpoint, to_cpu
from abstraction.utils.runlog import RunLog, set_seed

from common import base_parser, build_mapper, code_dim, encode_images, generate, latent_dim, run_name
from data import load_codes

_spec = importlib.util.spec_from_file_location("s3_common", Path(__file__).parents[1] / "s3" / "common.py")
_s3_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_s3_common)
TwinPenalty = _s3_common.TwinPenalty

VARIANTS = {
    "s1": (True, False, False),
    "s0": (False, True, False),
    "s1_cycle": (True, True, False),
    "shuffled": (True, False, True),
    "s0_shuffled": (False, True, True),
}


def main():
    parser = base_parser(__doc__, generator=True)
    parser.add_argument("--vae", required=True)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="s1")
    parser.add_argument("--lambda-struct", type=float, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None, help="overrides mapper.batch_size")
    parser.add_argument("--w-div", type=float, default=0.0, help="no-repeat penalty (methods/s3/common.TwinPenalty)")
    parser.add_argument("--div-margin", type=float, default=0.8)
    parser.add_argument("--div-bank", type=int, default=1024)
    parser.add_argument("--hours", type=float, default=None, help="stop and save a checkpoint this many hours after the start")
    parser.add_argument("--resume", default=None, help="checkpoint.pt of an earlier session of this run")
    parser.add_argument("--checkpoint-every", type=int, default=None,
                        help="steps between checkpoint.pt saves (default: every validation); also saved at the end")
    args = parser.parse_args()
    started = time.time()
    config, device = setup(args)
    hp = config["mapper"]
    if args.lambda_struct is not None:
        hp["lambda_struct"] = args.lambda_struct
    if args.batch is not None:
        hp["batch_size"] = args.batch
    seed = config["system"]["seed"]
    steps = args.steps or (30 if args.smoke else hp["steps"])
    use_struct, use_cycle, shuffle = VARIANTS[args.variant]
    set_seed(seed)
    config["run"] = {"variant": args.variant, "vae": str(args.vae), "steps": steps,
                     "code": config["audio_code"]["variant"], "generator": args.generator, "resumed_from": args.resume,
                     "w_div": args.w_div, "div_margin": args.div_margin, "div_bank": args.div_bank}
    log = RunLog(config["paths"]["runs_dir"], run_name(f"mapper_{args.variant}", args.smoke), config, seed)

    generator = load_generator(args.generator, args.vae, config, device)
    latent_std = generator.latent_scale
    dino = build_dino(config, device, args.smoke)
    _, train_codes = load_codes(config, "train", args.smoke)
    _, val_codes = load_codes(config, "val", args.smoke)
    train_codes = torch.from_numpy(train_codes).to(device)
    val_codes = torch.from_numpy(val_codes).to(device)
    code_mean = train_codes.mean(dim=(0, 1))
    code_std = train_codes.std(dim=(0, 1)) + 1e-6

    train_art, val_art = art_dataset(config, "train", False, args.smoke), art_dataset(config, "val", False, args.smoke)
    if generator.has_encoder:
        real = encode_images(generator, train_art, device) / latent_std
        real_val = encode_images(generator, val_art, device) / latent_std
    else:
        prior = torch.Generator().manual_seed(seed)
        real = generator.prior_sample(len(train_art), prior).flatten(1) / latent_std
        real_val = generator.prior_sample(len(val_art), prior).flatten(1) / latent_std
    real, real_val = real.to(device), real_val.to(device)

    mapper = build_mapper(config, generator).to(device)
    inverse = Mapper(latent_dim(generator), code_dim(config), hp["hidden"], hp["depth"]).to(device) if use_cycle else None
    params = list(mapper.parameters()) + (list(inverse.parameters()) if use_cycle else [])
    optimiser = torch.optim.AdamW(params, lr=hp["lr"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))
    use_amp = hp["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    batch_size = min(hp["batch_size"], train_codes.shape[0])
    twin = TwinPenalty(args.div_bank, args.div_margin) if args.w_div > 0 else None
    sampler = torch.Generator().manual_seed(seed)
    log.save_json("data.json", {"n_train_tracks": train_codes.shape[0], "n_val_tracks": val_codes.shape[0],
                                "n_real_latents": real.shape[0], "latent_std": latent_std,
                                "batch_size": batch_size})

    def losses(codes, real_latents, permute, twin=None):
        """Returns the three loss terms and the twin penalty (zero without `twin`); a term that the variant does
        not use is still computed when `permute` is None (validation), so that all variants report all terms."""
        evaluate_all = permute is None
        with torch.autocast(device.type, enabled=use_amp):
            images, z = generate(mapper, generator, codes, code_mean, code_std)
            needs_features = use_struct or evaluate_all or twin is not None
            features = dino(images).float() if needs_features else None
        z = z.float()
        l_dist = sliced_wasserstein(z, real_latents, hp["swd_projections"])
        l_struct = torch.zeros((), device=device)
        if features is not None:
            source = codes[permute] if permute is not None and shuffle else codes
            l_struct = distance_correlation_loss(pairwise_distances(source), pairwise_distances(features))
        l_cycle = torch.zeros((), device=device)
        if use_cycle:
            target = codes[permute] if permute is not None and shuffle else codes
            l_cycle = F.mse_loss(inverse(z.flatten(1)), (target - code_mean) / code_std)
        l_twin, twin_rate = twin(features) if twin is not None else (torch.zeros((), device=device), 0.0)
        return l_dist, l_struct, l_cycle, l_twin, twin_rate

    def validate():
        mapper.eval()
        g = torch.Generator().manual_seed(0)
        totals = torch.zeros(3)
        n_batches = max(1, val_codes.shape[0] // batch_size)
        with torch.no_grad():
            for _ in range(n_batches):
                codes = sample_windows(val_codes, batch_size, g)
                index = torch.randint(real_val.shape[0], (hp["real_batch_size"],), generator=g)
                terms = losses(codes, real_val[index.to(device)], None)[:3]
                step_done(device)
                totals += torch.stack(terms).cpu()
        mapper.train()
        return (totals / n_batches).tolist()

    modules = {"mapper": mapper} | ({"inverse": inverse} if use_cycle else {})

    def save(at):
        save_checkpoint(log.dir / "checkpoint.pt", at, modules, optimiser, scheduler, {"sampler": sampler},
                        scaler=scaler.state_dict(), twin_bank=twin.bank if twin is not None else None)

    start = 0
    if args.resume:
        start, extra = load_checkpoint(args.resume, modules, optimiser, scheduler, {"sampler": sampler}, device)
        scaler.load_state_dict(extra["scaler"])
        if twin is not None:
            twin.bank = extra.get("twin_bank")
        print(f"resumed from {args.resume} at step {start}", flush=True)
    every = args.checkpoint_every or hp["val_every"]
    step = start - 1
    for step in range(start, steps):
        codes = sample_windows(train_codes, batch_size, sampler)
        index = torch.randint(real.shape[0], (hp["real_batch_size"],), generator=sampler)
        permute = torch.randperm(codes.shape[0], generator=sampler).to(device)
        l_dist, l_struct, l_cycle, l_twin, twin_rate = losses(codes, real[index.to(device)], permute, twin)
        loss = l_dist + args.w_div * l_twin
        if use_struct:
            loss = loss + hp["lambda_struct"] * l_struct
        if use_cycle:
            loss = loss + hp["mu_cycle"] * l_cycle
        optimiser.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimiser)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optimiser)
        scaler.update()
        scheduler.step()
        step_done(device)
        if step % 20 == 0:
            log.log(split="train", step=step, loss=loss, l_dist=l_dist, l_struct=l_struct, l_cycle=l_cycle,
                    **({"twin": l_twin, "twin_rate": twin_rate} if twin is not None else {}))
        if (step + 1) % hp["val_every"] == 0 or step + 1 == steps:
            v_dist, v_struct, v_cycle = validate()
            log.log(split="val", step=step + 1, l_dist=v_dist, l_struct=v_struct, l_cycle=v_cycle)
        if (step + 1) % every == 0:
            save(step + 1)
        if args.hours and time.time() - started > args.hours * 3600:
            print(f"time limit reached at step {step + 1}", flush=True)
            break

    save(step + 1)
    torch.save({"model": to_cpu(mapper.state_dict()), "code_mean": code_mean.cpu(), "code_std": code_std.cpu(),
                "variant": args.variant, "seed": seed, "steps": step + 1,
                "code": config["audio_code"]["variant"]}, log.dir / "mapper.pt")
    print(f"run directory: {log.dir}")


if __name__ == "__main__":
    main()
