"""Stage B of Q1: train the mapping M from audio codes to image latents.

  L = w_feat * L_feat + w_lat * L_lat + w_global * L_global + w_local * L_local

  L_feat    sliced Wasserstein distance between DINOv2 features of the generated images
            and DINOv2 features of real training art
  L_lat     sliced Wasserstein distance between mapped latents and samples of the
            aggregate posterior of real training art (mu + sigma * eps)
  L_global  1 - Pearson(D_a, D_v); D_a: cosine distances between the audio codes of a batch,
            D_v: cosine distances between the DINOv2 features of the generated images
  L_local   KL divergence between the row-wise neighbour distributions
            softmax(-D / (mean(D) * temperature)) of D_a and D_v

With --clu-k K (soft B-cluster, abstraction/losses/cluster.py) L_feat is the per-group version: each audio group's
images against its paired group of training art; the global term is still logged as feat_global.

Variants:
  q1         all four terms
  no_local   w_local = 0
  no_global  w_global = 0
  no_feat    w_feat = 0
  shuffled   as q1, but D_a is computed after permuting the tracks of the batch,
             so the structure terms carry no information about the input

A batch holds one window from each of `batch_size` distinct tracks. The audio-code
transform is fitted on training tracks and stored in the checkpoint. The VAE and
DINOv2 are frozen. The checkpoint of the last step is kept; no checkpoint selection
is performed.

The script stops if gate.json next to the VAE checkpoint is missing or reports
passed = false. --ignore-gate overrides this and is recorded in the run config.

Usage:
  python methods/q1/train_mapper.py --vae runs/<vae run>/vae.pt --variant q1 --seed 0
"""
import importlib.util
import math
import time
from pathlib import Path

import torch

from abstraction.data.codes import apply_code_transform, fit_code_transform, transform_to_state
from abstraction.generators import GENERATORS, load_generator
from abstraction.losses.cluster import GroupPrior
from abstraction.losses.distribution import sliced_wasserstein
from abstraction.losses.structure import distance_correlation_loss, neighbour_kl_loss, pairwise_distances
from abstraction.pipeline.cli import setup, step_done
from abstraction.pipeline.data import art_dataset, load_layers, sample_windows
from abstraction.pipeline.features import build_dino, features_of_dataset
from abstraction.utils.resume import load_checkpoint, save_checkpoint, to_cpu
from abstraction.utils.runlog import RunLog, set_seed

from common import base_parser, build_mapper, code_statistics, encode_images, gate_passed, generate, run_name

_spec = importlib.util.spec_from_file_location("s3_common", Path(__file__).resolve().parents[1] / "s3" / "common.py")
_s3_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_s3_common)
TwinPenalty = _s3_common.TwinPenalty

TERMS = ("feat", "lat", "global", "local")
VARIANTS = {
    "q1": {},
    "no_local": {"local": 0.0},
    "no_global": {"global": 0.0},
    "no_feat": {"feat": 0.0},
    "shuffled": {},
}


def main():
    parser = base_parser(__doc__, generator=True)
    parser.add_argument("--vae", required=True)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="q1")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--ignore-gate", action="store_true")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--w-div", type=float, default=0.0, help="repetition penalty (s3 common.TwinPenalty)")
    parser.add_argument("--div-margin", type=float, default=0.8)
    parser.add_argument("--div-bank", type=int, default=1024)
    parser.add_argument("--hours", type=float, default=None, help="stop and save a checkpoint this many hours after the start")
    parser.add_argument("--clu-k", type=int, default=0, help="soft B-cluster with this many groups (0: off)")
    parser.add_argument("--clu-random-pairing", action="store_true", help="control: random pairing of the groups")
    parser.add_argument("--resume", default=None, help="checkpoint.pt of an earlier session of this run")
    parser.add_argument("--checkpoint-every", type=int, default=None,
                        help="steps between checkpoint.pt saves (default: every validation); also saved at the end")
    args = parser.parse_args()
    started = time.time()
    config, device = setup(args)
    hp = config["mapper"]
    seed = config["system"]["seed"]
    steps = args.steps or (30 if args.smoke else hp["steps"])
    weights = {term: hp[f"w_{term}"] for term in TERMS}
    weights.update(VARIANTS[args.variant])
    shuffle = args.variant == "shuffled"

    gate = gate_passed(args.vae) if GENERATORS[args.generator].has_encoder else "not applicable"
    if gate not in (True, "not applicable") and not args.ignore_gate:
        state = "missing" if gate is None else "failed"
        raise SystemExit(f"gate.json next to {args.vae} is {state}; run gate.py or pass --ignore-gate")
    set_seed(seed)
    config["run"] = {"variant": args.variant, "vae": str(args.vae), "steps": steps, "weights": weights,
                     "gate_passed": gate, "ignore_gate": args.ignore_gate, "generator": args.generator,
                     "batch": args.batch, "w_div": args.w_div, "div_margin": args.div_margin, "div_bank": args.div_bank,
                     "clu_k": args.clu_k, "clu_random_pairing": args.clu_random_pairing, "resumed_from": args.resume}
    log = RunLog(config["paths"]["runs_dir"], run_name(f"mapper_{args.variant}", args.smoke), config, seed)

    image_generator = load_generator(args.generator, args.vae, config, device)
    dino = build_dino(config, device, args.smoke)

    _, layers, splits = load_layers(config, args.smoke)
    transform = fit_code_transform(layers[splits == "train"], config["audio_code"]["variant"],
                                   config["audio_code"]["whiten_dim"])
    train_codes = torch.from_numpy(apply_code_transform(layers[splits == "train"], transform)).to(device)
    val_codes = torch.from_numpy(apply_code_transform(layers[splits == "val"], transform)).to(device)
    del layers
    code_mean, code_std = code_statistics(train_codes)

    art = {}
    for split in ("train", "val"):
        dataset = art_dataset(config, split, False, args.smoke)
        if image_generator.has_encoder:
            mu, logvar = encode_images(image_generator, dataset, device)
        else:
            mu = torch.zeros(len(dataset), math.prod(image_generator.latent_shape))
            logvar = torch.zeros_like(mu)
        art[split] = (mu.to(device), logvar.to(device), features_of_dataset(dino, dataset, device).to(device))

    prior_groups = None
    if args.clu_k:
        track_means = ((train_codes - code_mean) / code_std).mean(1)
        prior_groups = GroupPrior(track_means.cpu().numpy(), art["train"][2].cpu().numpy(), args.clu_k, seed, device,
                                  args.clu_random_pairing)
        log.save_json("groups.json", prior_groups.summary())

    mapper = build_mapper(config, train_codes.shape[-1], image_generator).to(device)
    optimiser = torch.optim.AdamW(mapper.parameters(), lr=hp["lr"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))
    batch_size = min(args.batch or hp["batch_size"], train_codes.shape[0], 32 if args.smoke else hp["batch_size"])
    twin = TwinPenalty(args.div_bank, args.div_margin) if args.w_div > 0 else None
    sampler = torch.Generator().manual_seed(seed)
    log.save_json("data.json", {"n_train_tracks": train_codes.shape[0], "n_val_tracks": val_codes.shape[0],
                                "n_train_art": art["train"][0].shape[0], "n_val_art": art["val"][0].shape[0],
                                "code_dim": train_codes.shape[-1], "batch_size": batch_size})

    def losses(codes, split, generator, permute=None, twin=None):
        mu, logvar, real_features = art[split]
        index = torch.randint(mu.shape[0], (hp["real_batch_size"],), generator=generator).to(device)
        noise = torch.randn(len(index), *mu.shape[1:], generator=generator).to(device)
        real_latents = (mu[index] + (0.5 * logvar[index]).exp() * noise).flatten(1)
        images, z = generate(mapper, image_generator, codes, code_mean, code_std)
        features = dino(images)
        source = codes if permute is None else codes[permute]
        d_audio, d_image = pairwise_distances(source), pairwise_distances(features)
        terms = {
            "feat": sliced_wasserstein(features, real_features[index], hp["swd_projections"]),
            "lat": sliced_wasserstein(z.flatten(1), real_latents, hp["swd_projections"]),
            "global": distance_correlation_loss(d_audio, d_image),
            "local": neighbour_kl_loss(d_audio, d_image, hp["local_temperature"]),
        }
        if prior_groups is not None:
            terms["feat_global"] = terms["feat"]
            terms["feat"] = prior_groups.loss((source - code_mean) / code_std, features.float(), art["train"][2],
                                              hp["real_batch_size"], hp["swd_projections"], generator)
        if twin is not None:
            terms["twin"], terms["twin_rate"] = twin(features)
        return terms

    def validate():
        mapper.eval()
        g = torch.Generator().manual_seed(0)
        totals = {term: 0.0 for term in TERMS}
        n_batches = max(1, val_codes.shape[0] // batch_size)
        with torch.no_grad():
            for _ in range(n_batches):
                terms = losses(sample_windows(val_codes, batch_size, g), "val", g)
                step_done(device)
                for term in TERMS:
                    totals[term] += terms[term].item() / n_batches
        mapper.train()
        return totals

    modules = {"mapper": mapper}

    def save(at):
        save_checkpoint(log.dir / "checkpoint.pt", at, modules, optimiser, scheduler, {"sampler": sampler},
                        twin_bank=twin.bank if twin is not None else None)

    start = 0
    if args.resume:
        start, extra = load_checkpoint(args.resume, modules, optimiser, scheduler, {"sampler": sampler}, device)
        if twin is not None:
            twin.bank = extra["twin_bank"]
        print(f"resumed from {args.resume} at step {start}", flush=True)
    every = args.checkpoint_every or hp["val_every"]
    step = start - 1
    for step in range(start, steps):
        codes = sample_windows(train_codes, batch_size, sampler)
        permute = torch.randperm(codes.shape[0], generator=sampler).to(device) if shuffle else None
        terms = losses(codes, "train", sampler, permute, twin)
        loss = sum(weights[term] * terms[term] for term in TERMS)
        if twin is not None:
            loss = loss + args.w_div * terms["twin"]
        # On a TPU reading the loss runs the graph early, so it is only checked every 100 steps there.
        if (device.type != "xla" or step % 100 == 0) and not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at step {step}: {[(k, v.item()) for k, v in terms.items()]}")
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.0)
        optimiser.step()
        scheduler.step()
        step_done(device)
        if step % 20 == 0:
            extra = {"l_twin": terms["twin"], "twin_rate": terms["twin_rate"]} if twin is not None else {}
            log.log(split="train", step=step, loss=loss, **{f"l_{term}": terms[term] for term in TERMS}, **extra)
        if (step + 1) % hp["val_every"] == 0 or step + 1 == steps:
            log.log(split="val", step=step + 1, **{f"l_{term}": value for term, value in validate().items()})
        if (step + 1) % every == 0:
            save(step + 1)
        if args.hours and time.time() - started > args.hours * 3600:
            print(f"time limit reached at step {step + 1}", flush=True)
            break

    save(step + 1)
    torch.save({"model": to_cpu(mapper.state_dict()), "code_mean": code_mean.cpu(), "code_std": code_std.cpu(),
                "code_transform": transform_to_state(transform), "variant": args.variant, "seed": seed,
                "steps": step + 1}, log.dir / "mapper.pt")
    print(f"run directory: {log.dir}")


if __name__ == "__main__":
    main()
