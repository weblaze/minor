"""Own autoencoder for G-Diff: a spatial VAE (3 x 128 x 128 -> 4 x 16 x 16, `abstraction/models/spatial_vae.py`)
trained on the training split of the art collection only, as the text-free alternative to the Stable Diffusion
VAE. Trained as the first stage of a latent diffusion model (Rombach et al. 2022), for reconstruction and not for
sampling from its prior: L1 + perceptual loss + a small KL weight, and from `adv_start` on a patch discriminator
(hinge loss, spectral norm) whose weight is balanced against the reconstruction terms by the ratio of their
gradient norms at the last decoder layer (Esser et al. 2021).

Perceptual loss: squared distance between unit-normalised token features of the input and of the reconstruction
in blocks 3, 6, 9 and 12 of frozen DINO v1 ViT-B/16 (self-supervised). DINOv2, the evaluation encoder, and
label-supervised networks (as in LPIPS) are not used. DINO v1 is also the fresh reader of S3; a drawing system on
this autoencoder needs a second reader.

Every `eval_every` steps: L1 and Frechet distance (DINOv2) of the reconstructions of the test paintings (the
Stable Diffusion VAE gives FD 84.3), and a grid of test paintings over their reconstructions.

Usage:
  python methods/diffusion/train_autoencoder.py --seed 0 [--hours 9] [--batch-size 16]
  python methods/diffusion/train_autoencoder.py --smoke
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from abstraction.data.datasets import ImageDataset
from abstraction.encoders.dino import DinoFeatures
from abstraction.metrics.distribution import frechet_distance
from abstraction.models.spatial_vae import SpatialVAE
from abstraction.utils.config import load_config
from abstraction.utils.runlog import RunLog, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gan"))
from train_gan import SyntheticImages, features_of  # noqa: E402

CONFIG_PATH = Path(__file__).with_name("config.yaml")


class DinoV1Perceptual(nn.Module):
    def __init__(self, size=112, blocks=(3, 6, 9, 12), pretrained=True):
        super().__init__()
        from transformers import ViTConfig, ViTModel
        if pretrained:
            self.net = ViTModel.from_pretrained("facebook/dino-vitb16", add_pooling_layer=False, revision="refs/pr/1")
        else:
            blocks = (1, 2)
            self.net = ViTModel(ViTConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                                          intermediate_size=128, patch_size=16, image_size=224), add_pooling_layer=False)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))
        self.size, self.blocks = size, blocks

    def train(self, mode=True):
        return super().train(False)

    def features(self, x):
        x = F.interpolate(x * 0.5 + 0.5, size=(self.size, self.size), mode="bilinear", align_corners=False)
        hidden = self.net(pixel_values=(x - self.mean) / self.std, output_hidden_states=True,
                          interpolate_pos_encoding=True).hidden_states
        return [F.normalize(hidden[b], dim=-1) for b in self.blocks]

    def forward(self, x, y):
        with torch.no_grad():
            target = self.features(y)
        return sum((a - b).pow(2).sum(-1).mean() for a, b in zip(self.features(x), target)) / len(target)


class PatchDiscriminator(nn.Module):
    """PatchGAN (Isola et al. 2017): 128 px -> 14 x 14 logits. norm="batch" is the VQGAN discriminator (batch norm
    on the inner layers, weights from N(0, 0.02)); norm="spectral" (spectral norm on every layer) is the version of
    batch 15, whose critic never learned (hinge loss 2.0 throughout)."""

    def __init__(self, ch=64, layers=3, norm="batch"):
        super().__init__()
        sn = nn.utils.spectral_norm if norm == "spectral" else (lambda m: m)
        seq, width = [sn(nn.Conv2d(3, ch, 4, 2, 1)), nn.LeakyReLU(0.2)], ch
        for i in range(1, layers + 1):
            nxt = ch * min(2 ** i, 8)
            conv = nn.Conv2d(width, nxt, 4, 2 if i < layers else 1, 1, bias=norm != "batch")
            seq += [sn(conv)] + ([nn.BatchNorm2d(nxt)] if norm == "batch" else []) + [nn.LeakyReLU(0.2)]
            width = nxt
        seq.append(sn(nn.Conv2d(width, 1, 4, 1, 1)))
        self.net = nn.Sequential(*seq)
        if norm == "batch":
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.normal_(m.weight, 0.0, 0.02)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.normal_(m.weight, 1.0, 0.02)
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--tag", default=None, help="appended to the run directory name")
    parser.add_argument("--channels", type=int, default=None, help="overrides autoencoder.base_channels")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--hours", type=float, default=None, help="stop after this much wall-clock time")
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--adv-start", type=int, default=None, help="overrides autoencoder.adv_start")
    parser.add_argument("--amp", action="store_true",
                        help="mixed precision (float16) in training; evaluation stays in float32")
    parser.add_argument("--resume", default=None,
                        help="checkpoint.pt of an earlier run; continues from its step with its networks and optimisers")
    parser.add_argument("--smoke", action="store_true",
                        help="synthetic images, randomly initialised feature networks, few steps; checks the code path only")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.seed is not None:
        config["system"]["seed"] = args.seed
    if args.tag:
        config["system"]["tag"] = args.tag
    hp = config["autoencoder"]
    for key, name in (("channels", "base_channels"), ("batch_size", "batch_size"), ("eval_every", "eval_every"),
                      ("adv_start", "adv_start")):
        if getattr(args, key) is not None:
            hp[name] = getattr(args, key)
    seed = config["system"]["seed"]
    steps = args.steps or (40 if args.smoke else hp["steps"])
    eval_every = 20 if args.smoke else hp["eval_every"]
    if args.smoke:
        hp = {**hp, "batch_size": 4, "base_channels": 32, "blocks": 1, "adv_start": 20}
    device = torch.device(config["system"]["device"] if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    amp = args.amp and device.type == "cuda"
    config["run"] = {"steps": steps, "hours": args.hours, "amp": amp, "resume": args.resume}
    log = RunLog(config["paths"]["runs_dir"], "autoencoder" + ("_smoke" if args.smoke else ""), config, seed)

    size = config["image_size"]
    if args.smoke:
        train_set, test_set = SyntheticImages(64, size, 0), SyntheticImages(32, size, 1)
        dino = DinoFeatures(config["dino"]["size"], config["dino"]["pooling"], pretrained=False, depth=2).to(device)
    else:
        split = dict(val_percent=config["split"]["val_percent"], test_percent=config["split"]["test_percent"])
        train_set = ImageDataset(config["paths"]["abstract_art"], size=size, train=False, split="train", **split)
        test_set = ImageDataset(config["paths"]["abstract_art"], size=size, train=False, split="test", **split)
        dino = DinoFeatures(config["dino"]["size"], config["dino"]["pooling"]).to(device)
    images = torch.cat([(x * 127.5 + 127.5).round().to(torch.uint8) for x in DataLoader(train_set, batch_size=64)])
    test_batches = list(DataLoader(test_set, batch_size=32))
    test_features = features_of(dino, test_batches, device)
    shown = torch.cat(test_batches)[:8].to(device)

    model = SpatialVAE(hp["latent_channels"], hp["base_channels"], hp["blocks"]).to(device)
    perceptual = DinoV1Perceptual(pretrained=not args.smoke).to(device)
    discriminator = PatchDiscriminator(hp["disc_channels"], norm=hp.get("disc_norm", "batch")).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], betas=tuple(hp["betas"]))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=hp["lr"], betas=tuple(hp["betas"]))
    last_layer = model.decoder[-2].weight
    log.save_json("data.json", {"n_train": len(train_set), "n_test": len(test_set),
                                "parameters": sum(p.numel() for p in model.parameters()),
                                "discriminator_parameters": sum(p.numel() for p in discriminator.parameters())})
    scaler, scaler_d = torch.amp.GradScaler(enabled=amp), torch.amp.GradScaler(enabled=amp)
    parts = {"model": model, "discriminator": discriminator, "opt": opt, "opt_d": opt_d,
             "scaler": scaler, "scaler_d": scaler_d}
    first_step = 0
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        for name, part in parts.items():
            if state.get(name) or not name.startswith("scaler"):
                part.load_state_dict(state[name])
        first_step = state["step"]

    @torch.no_grad()
    def evaluate(step):
        model.eval()
        recon = [model.decode(model.encode(x.to(device))[0]).clamp(-1, 1) for x in test_batches]
        l1 = sum(F.l1_loss(r, x.to(device), reduction="sum").item() for r, x in zip(recon, test_batches))
        l1 /= sum(x.numel() for x in test_batches)
        log.log(split="eval", step=step, l1_test=l1,
                frechet_distance_reconstruction=frechet_distance(features_of(dino, recon, device), test_features))
        save_image(torch.cat([shown, model.decode(model.encode(shown)[0]).clamp(-1, 1)]) * 0.5 + 0.5,
                   log.dir / f"reconstructions_{step:06d}.png", nrow=8)
        torch.save({"model": model.state_dict(), "latent_channels": hp["latent_channels"],
                    "base_channels": hp["base_channels"], "blocks": hp["blocks"], "step": step, "seed": seed},
                   log.dir / "autoencoder.pt")
        torch.save({**{name: part.state_dict() for name, part in parts.items()}, "step": step}, log.dir / "checkpoint.pt")
        model.train()

    start, step, done = time.time(), first_step, False
    while not done:
        for index in torch.randperm(len(images)).split(hp["batch_size"]):
            if len(index) < hp["batch_size"]:
                continue
            x = images[index].to(device).float() / 127.5 - 1
            flip = torch.rand(len(x), device=device) < 0.5
            x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
            with torch.autocast(device.type, enabled=amp):
                mu, logvar = model.encode(x)
                recon = model.decode(mu + torch.randn_like(mu) * (0.5 * logvar).exp())
                perc = perceptual(recon, x).float()
            mu, logvar, recon = mu.float(), logvar.float(), recon.float()
            l1 = (recon - x).abs().mean()
            kl = 0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar).sum(dim=(1, 2, 3)).mean()
            rec = l1 + hp["perceptual_weight"] * perc
            loss = rec + hp["kl_weight"] * kl
            adversarial = step >= hp["adv_start"]
            if adversarial:
                with torch.autocast(device.type, enabled=amp):
                    gan = -discriminator(recon).float().mean()
                # both gradients carry the same loss scale, so their ratio is unaffected by it
                g_rec = torch.autograd.grad(scaler.scale(rec), last_layer, retain_graph=True)[0]
                g_gan = torch.autograd.grad(scaler.scale(gan), last_layer, retain_graph=True)[0]
                ratio = g_rec.norm() / (g_gan.norm() + 1e-4 * scaler.get_scale())
                weight = torch.nan_to_num(ratio, nan=0.0).clamp(max=1e4).detach()
                loss = loss + hp["adv_weight"] * weight * gan
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if adversarial:
                with torch.autocast(device.type, enabled=amp):
                    real, fake = discriminator(x).float(), discriminator(recon.detach()).float()
                d_loss = F.relu(1 - real).mean() + F.relu(1 + fake).mean()
                opt_d.zero_grad(set_to_none=True)
                scaler_d.scale(d_loss).backward()
                scaler_d.step(opt_d)
                scaler_d.update()
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss at step {step}")
            if step % hp["log_every"] == 0:
                extra = {"gan": gan, "adv_weight": weight, "loss_d": d_loss} if adversarial else {}
                log.log(split="train", step=step, l1=l1, perceptual=perc, kl=kl, **extra)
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
