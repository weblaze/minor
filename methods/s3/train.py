"""S3: train a mapper M (audio code -> generator latent) and a reader R together, so that the track can be
identified from its image alone. The generator (G-GAN by default) and DINOv2 are frozen.

  L = L_info + w_lat * L_lat + w_feat * L_feat  [+ w_struct * L_struct]

  L_info    symmetric InfoNCE between R(DINOv2(aug(G(M(a))))) and the audio side of R, over the batch
  L_lat     sliced Wasserstein distance between M(a) and samples of the generator prior
  L_feat    sliced Wasserstein distance between DINOv2 features of the (unaugmented) images and of real art
  L_struct  the S1 structure term (s3_struct only)

With --clu-k K (soft B-cluster, abstraction/losses/cluster.py) L_feat is the per-group version: each audio group's
images against its paired art group; the global term is still logged as feat_global.

Variants:
  s3         as above
  s3_noaug   no augmentation before DINOv2
  s3_struct  plus the S1 structure term
  shuffled   each image is paired with the code of another track of the batch (new permutation every step),
             so L_info carries no information about the input; with --w-struct it also gets the structure term,
             which compares each track's own code with its own image and so does not depend on the pairing
             (the matching control for s3_struct)
  random_m   M stays at its random initialisation; only R is trained

Writes mapper.pt in the format of methods/s1 (so methods/s1/evaluate.py scores structure, realism and
images) and reader.pt for methods/s3/identify.py.

Usage:
  python methods/s3/train.py --vae <gan run>/generator.pt --variant s3 --seed 0 [--hours 9]
"""
import math
import time

import torch

from abstraction.generators import load_generator
from abstraction.losses.cluster import GroupPrior
from abstraction.losses.distribution import sliced_wasserstein
from abstraction.losses.structure import distance_correlation_loss, pairwise_distances
from abstraction.pipeline.cli import setup, step_done
from abstraction.pipeline.data import art_dataset, sample_windows
from abstraction.pipeline.features import build_dino, features_of_dataset
from abstraction.utils.resume import load_checkpoint, save_checkpoint, to_cpu
from abstraction.utils.runlog import RunLog, set_seed

from common import Reader, TwinPenalty, augment, base_parser, build_mapper, code_dim, generate, info_nce, load_codes, run_name

VARIANTS = ("s3", "s3_noaug", "s3_struct", "shuffled", "random_m")


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--vae", required=True, help="generator checkpoint")
    parser.add_argument("--variant", choices=VARIANTS, default="s3")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--hours", type=float, default=None, help="stop and save this many hours after the start")
    parser.add_argument("--w-struct", type=float, default=None, help="weight of the structure term (s3_struct)")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--w-div", type=float, default=0.0, help="repetition penalty (common.TwinPenalty)")
    parser.add_argument("--div-margin", type=float, default=0.8)
    parser.add_argument("--div-bank", type=int, default=1024)
    parser.add_argument("--clu-k", type=int, default=0, help="soft B-cluster with this many groups (0: off)")
    parser.add_argument("--clu-random-pairing", action="store_true", help="control: random pairing of the groups")
    parser.add_argument("--resume", default=None, help="checkpoint.pt of an earlier session of this run")
    parser.add_argument("--checkpoint-every", type=int, default=None,
                        help="steps between checkpoint.pt saves (default: every validation); also saved at the end")
    args = parser.parse_args()
    started = time.time()
    config, device = setup(args)
    hp, s3 = config["mapper"], config["s3"]
    if args.w_struct is not None:
        s3["w_struct"] = args.w_struct
    seed = config["system"]["seed"]
    steps = args.steps or (30 if args.smoke else hp["steps"])
    use_aug = args.variant != "s3_noaug"
    set_seed(seed)
    config["run"] = {"variant": args.variant, "vae": str(args.vae), "steps": steps,
                     "code": config["audio_code"]["variant"], "generator": args.generator,
                     "batch": args.batch, "w_div": args.w_div, "div_margin": args.div_margin, "div_bank": args.div_bank,
                     "clu_k": args.clu_k, "clu_random_pairing": args.clu_random_pairing, "resumed_from": args.resume}
    log = RunLog(config["paths"]["runs_dir"], run_name(f"train_{args.variant}", args.smoke), config, seed)

    generator = load_generator(args.generator, args.vae, config, device)
    dino = build_dino(config, device, args.smoke)
    _, train_codes = load_codes(config, "train", args.smoke)
    _, val_codes = load_codes(config, "val", args.smoke)
    train_codes = torch.from_numpy(train_codes).to(device)
    val_codes = torch.from_numpy(val_codes).to(device)
    code_mean = train_codes.mean(dim=(0, 1))
    code_std = train_codes.std(dim=(0, 1)) + 1e-6

    prior = torch.Generator().manual_seed(seed)
    real_latents = (generator.prior_sample(20000 if not args.smoke else 512, prior).flatten(1)
                    / generator.latent_scale).to(device)
    real_features = features_of_dataset(dino, art_dataset(config, "train", False, args.smoke), device).to(device)
    prior_groups = None
    if args.clu_k:
        track_means = ((train_codes - code_mean) / code_std).mean(1)
        prior_groups = GroupPrior(track_means.cpu().numpy(), real_features.cpu().numpy(), args.clu_k, seed, device,
                                  args.clu_random_pairing)
        log.save_json("groups.json", prior_groups.summary())

    mapper = build_mapper(config, generator).to(device)
    reader = Reader(code_dim(config), s3["embed_dim"], s3["reader_hidden"]).to(device)
    groups = [{"params": list(reader.parameters()), "lr": s3["reader_lr"]}]
    if args.variant != "random_m":
        groups.append({"params": list(mapper.parameters()), "lr": hp["lr"]})
    else:
        mapper.requires_grad_(False)
    params = [p for g in groups for p in g["params"]]
    optimiser = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))
    batch_size = min(args.batch or hp["batch_size"], train_codes.shape[0])
    twin = TwinPenalty(args.div_bank, args.div_margin) if args.w_div > 0 else None
    sampler = torch.Generator().manual_seed(seed)

    def losses(codes, g, permute, twin=None):
        normed = (codes - code_mean) / code_std
        images, z = generate(mapper, generator, codes, code_mean, code_std)
        z = z.float().flatten(1)
        clean = dino(images).float()
        seen = dino(augment(images, s3["aug"], g)).float() if use_aug else clean
        audio = normed[permute] if permute is not None else normed
        image_embed, audio_embed = reader.embed_images(seen), reader.embed_audio(audio)
        index = torch.randint(real_latents.shape[0], (hp["real_batch_size"],), generator=g).to(device)
        feat_index = torch.randint(real_features.shape[0], (hp["real_batch_size"],), generator=g).to(device)
        terms = {
            "info": info_nce(image_embed, audio_embed, s3["temperature"]),
            "lat": sliced_wasserstein(z, real_latents[index], hp["swd_projections"]),
            "feat": sliced_wasserstein(clean, real_features[feat_index], hp["swd_projections"]),
            "struct": distance_correlation_loss(pairwise_distances(codes), pairwise_distances(clean)),
        }
        if prior_groups is not None:
            terms["feat_global"] = terms["feat"]
            terms["feat"] = prior_groups.loss(audio, clean, real_features, hp["real_batch_size"],
                                              hp["swd_projections"], g)
        if twin is not None:
            terms["twin"], terms["twin_rate"] = twin(clean)
        top1 = (image_embed @ audio_embed.T).argmax(1).eq(torch.arange(len(codes), device=device)).float().mean()
        return terms, top1

    def total(terms):
        loss = terms["info"]
        if args.variant != "random_m":
            loss = loss + s3["w_lat"] * terms["lat"] + s3["w_feat"] * terms["feat"]
        if args.variant == "s3_struct" or (args.variant == "shuffled" and args.w_struct is not None):
            loss = loss + s3["w_struct"] * terms["struct"]
        if "twin" in terms:
            loss = loss + args.w_div * terms["twin"]
        return loss

    def validate():
        mapper.eval(), reader.eval()
        g = torch.Generator().manual_seed(0)
        n_batches = max(1, val_codes.shape[0] // batch_size)
        sums = {}
        with torch.no_grad():
            for _ in range(n_batches):
                terms, top1 = losses(sample_windows(val_codes, batch_size, g), g, None)
                step_done(device)
                for key, value in {**terms, "top1": top1}.items():
                    sums[key] = sums.get(key, 0.0) + float(value) / n_batches
        mapper.train(), reader.train()
        return sums

    modules = {"mapper": mapper, "reader": reader}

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
        permute = torch.randperm(len(codes), generator=sampler).to(device) if args.variant == "shuffled" else None
        terms, top1 = losses(codes, sampler, permute, twin)
        loss = total(terms)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimiser.step()
        scheduler.step()
        step_done(device)
        if step % 20 == 0:
            log.log(split="train", step=step, loss=loss, top1=top1, **{f"l_{k}": v for k, v in terms.items()})
        if (step + 1) % hp["val_every"] == 0 or step + 1 == steps:
            log.log(split="val", step=step + 1, **validate())
        if (step + 1) % every == 0:
            save(step + 1)
        if args.hours and time.time() - started > args.hours * 3600:
            print(f"time limit reached at step {step + 1}", flush=True)
            break

    save(step + 1)

    torch.save({"model": to_cpu(mapper.state_dict()), "code_mean": code_mean.cpu(), "code_std": code_std.cpu(),
                "variant": args.variant, "seed": seed, "steps": step + 1,
                "code": config["audio_code"]["variant"]}, log.dir / "mapper.pt")
    torch.save({"model": to_cpu(reader.state_dict()), "embed_dim": s3["embed_dim"], "hidden": s3["reader_hidden"]},
               log.dir / "reader.pt")
    print(f"run directory: {log.dir}")


if __name__ == "__main__":
    main()
