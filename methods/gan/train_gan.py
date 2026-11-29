"""G-GAN: unconditional generator of abstract art (128 px, vector latent).

Generator: latent vector -> 4 x 4 feature map -> five residual upsampling blocks -> image in [-1, 1].
Discriminator: residual downsampling blocks, sum pooling; spectral normalisation or an R1 penalty
(every `r1_every` steps). Hinge loss, or with `--loss rpgan` the relativistic pairing loss of R3GAN
(arXiv 2501.05441): D: softplus(D(fake) - D(real)), G: softplus(D(real) - D(fake)), on paired real and
generated images, normally with R1 and R2 (`--r2`, the same gradient penalty on generated images). The training images are held in memory. Differentiable augmentation
(colour, translation, cutout) is applied to real and generated images before the discriminator.
An exponential moving average of the generator weights is kept and is the model that is saved
and evaluated.

Every `eval_every` steps: Frechet and kernel distance (DINOv2 features) of `n_eval_samples`
samples of the averaged generator against the test split of the art collection, and a sample
grid. The run stops at `gan.steps` or when `--hours` of wall-clock time have passed.

Usage:
  python methods/gan/train_gan.py --seed 0 [--channels 64] [--hours 9] [--no-spectral-norm --r1 10]
  python methods/gan/train_gan.py --seed 0 --no-spectral-norm --loss rpgan --r1 10 --r2 10
  python methods/gan/train_gan.py --seed 0 --arch style --no-spectral-norm --loss rpgan --r1 10 --r2 10
  python methods/gan/train_gan.py --seed 0 --disc projected          (hinge, spectral norm in the heads, no R1)
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.utils import save_image

from abstraction.data.datasets import ImageDataset
from abstraction.encoders.dino import DinoFeatures
from abstraction.models.gan import build_generator
from abstraction.metrics.distribution import frechet_distance, kernel_distance
from abstraction.utils.config import load_config
from abstraction.utils.runlog import RunLog, set_seed

CONFIG_PATH = Path(__file__).with_name("config.yaml")


class DownBlock(nn.Module):
    def __init__(self, a, b, wrap, first=False, down=True):
        super().__init__()
        self.conv1, self.conv2 = wrap(nn.Conv2d(a, b, 3, padding=1)), wrap(nn.Conv2d(b, b, 3, padding=1))
        self.skip = wrap(nn.Conv2d(a, b, 1))
        self.first, self.down = first, down

    def forward(self, x):
        h = self.conv2(F.relu(self.conv1(x if self.first else F.relu(x))))
        skip = self.skip(x)
        if self.down:
            h, skip = F.avg_pool2d(h, 2), F.avg_pool2d(skip, 2)
        return h + skip


class Discriminator(nn.Module):
    def __init__(self, ch, spectral_norm=True):
        super().__init__()
        wrap = nn.utils.spectral_norm if spectral_norm else (lambda m: m)
        widths = [3, ch, ch * 2, ch * 4, ch * 8, ch * 8]
        blocks = [DownBlock(a, b, wrap, first=i == 0) for i, (a, b) in enumerate(zip(widths[:-1], widths[1:]))]
        blocks.append(DownBlock(widths[-1], widths[-1], wrap, down=False))
        self.features = nn.Sequential(*blocks)
        self.out = wrap(nn.Linear(widths[-1], 1))

    def forward(self, x):
        return self.out(F.relu(self.features(x)).sum(dim=(2, 3))).squeeze(1)


class MinibatchStd(nn.Module):
    def __init__(self, group=4):
        super().__init__()
        self.group = group

    def forward(self, x):
        n, c, h, w = x.shape
        g = self.group if n % self.group == 0 else 1
        y = x.float().view(g, -1, c, h, w)
        y = (y - y.mean(dim=0)).pow(2).mean(dim=0).add(1e-8).sqrt().mean(dim=(1, 2, 3))
        return torch.cat([x, y.view(-1, 1, 1, 1).repeat(g, 1, h, w).to(x.dtype)], dim=1)


class ProjectedDiscriminator(nn.Module):
    """Projected GAN discriminator (Sauer et al., arXiv 2111.01007) on a frozen self-supervised feature network,
    DINO v1 ViT-B/16 in place of the paper's label-supervised EfficientNet. The token maps of four blocks each pass
    a fixed random 1 x 1 projection and a small trainable convolutional head; the output is the logit maps of all
    heads, flattened. Each head also sees a minibatch standard deviation channel, so that it can detect repeated
    images in a batch. The frozen network is not stored in checkpoints. DINOv2, the evaluation encoder, is not used.
    `pretrained=False` builds a small random ViT for smoke runs."""

    def __init__(self, size=224, blocks=(3, 6, 9, 12), proj=256, spectral_norm=True, pretrained=True):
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
        dim, g = self.net.config.hidden_size, torch.Generator().manual_seed(0)
        self.register_buffer("projections", torch.randn(len(blocks), proj, dim, generator=g) / dim ** 0.5)
        wrap = nn.utils.spectral_norm if spectral_norm else (lambda m: m)
        self.heads = nn.ModuleList([nn.Sequential(
            MinibatchStd(), wrap(nn.Conv2d(proj + 1, proj, 3, padding=1)), nn.LeakyReLU(0.2),
            wrap(nn.Conv2d(proj, proj, 4, stride=2, padding=1)), nn.LeakyReLU(0.2),
            wrap(nn.Conv2d(proj, 1, 1))) for _ in blocks])
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))
        self.size, self.blocks = size, blocks

    def train(self, mode=True):
        super().train(mode)
        self.net.eval()
        return self

    def state_dict(self, *args, **kwargs):
        return {k: v for k, v in super().state_dict(*args, **kwargs).items() if not k.startswith("net.")}

    def load_state_dict(self, state, strict=True):
        result = super().load_state_dict(state, strict=False)
        if strict and (result.unexpected_keys or any(not k.startswith("net.") for k in result.missing_keys)):
            raise RuntimeError(f"state mismatch: {result}")
        return result

    def forward(self, x):
        x = F.interpolate(x * 0.5 + 0.5, size=(self.size, self.size), mode="bilinear", align_corners=False)
        hidden = self.net(pixel_values=(x - self.mean) / self.std, output_hidden_states=True,
                          interpolate_pos_encoding=True).hidden_states
        n, side = len(x), self.size // 16
        outs = []
        for b, proj, head in zip(self.blocks, self.projections, self.heads):
            tokens = hidden[b][:, 1:] @ proj.T.to(hidden[b].dtype)
            outs.append(head(tokens.transpose(1, 2).reshape(n, -1, side, side)).flatten(1))
        return torch.cat(outs, dim=1)


def augment(x, policy):
    """Differentiable augmentation (Zhao et al. 2020): colour, translation by up to 1/8, cutout of 1/2."""
    if "color" in policy:
        x = x + (torch.rand(len(x), 1, 1, 1, device=x.device) - 0.5)
        mean = x.mean(dim=1, keepdim=True)
        x = (x - mean) * (torch.rand(len(x), 1, 1, 1, device=x.device) * 2) + mean
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) * (torch.rand(len(x), 1, 1, 1, device=x.device) + 0.5) + mean
    n, _, h, w = x.shape
    if "translation" in policy:
        sx = torch.randint(-(w // 8), w // 8 + 1, (n, 1, 1), device=x.device)
        sy = torch.randint(-(h // 8), h // 8 + 1, (n, 1, 1), device=x.device)
        gy, gx = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij")
        gx = (gx.unsqueeze(0) + sx).clamp(-1, w) + 1
        gy = (gy.unsqueeze(0) + sy).clamp(-1, h) + 1
        padded = F.pad(x, (1, 1, 1, 1))
        x = padded[torch.arange(n, device=x.device).view(n, 1, 1), :, gy, gx].permute(0, 3, 1, 2)
    if "cutout" in policy:
        ch, cw = h // 2, w // 2
        oy = torch.randint(0, h + (1 - ch % 2), (n, 1, 1), device=x.device)
        ox = torch.randint(0, w + (1 - cw % 2), (n, 1, 1), device=x.device)
        gy, gx = torch.meshgrid(torch.arange(ch, device=x.device), torch.arange(cw, device=x.device), indexing="ij")
        gy = (gy.unsqueeze(0) + oy - ch // 2).clamp(0, h - 1)
        gx = (gx.unsqueeze(0) + ox - cw // 2).clamp(0, w - 1)
        mask = torch.ones(n, h, w, device=x.device)
        mask[torch.arange(n, device=x.device).view(n, 1, 1), gy, gx] = 0
        x = x * mask.unsqueeze(1)
    return x


class SyntheticImages(Dataset):
    """Random low-frequency colour fields. For smoke runs only."""

    def __init__(self, n, size, seed):
        g = torch.Generator().manual_seed(seed)
        low = torch.rand(n, 3, 4, 4, generator=g) * 2 - 1
        self.images = F.interpolate(low, size=(size, size), mode="bicubic").clamp(-1, 1)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx]


@torch.no_grad()
def features_of(dino, batches, device):
    return torch.cat([dino(x.to(device)).float().cpu() for x in batches]).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--tag", default=None, help="appended to the run directory name")
    parser.add_argument("--channels", type=int, default=None, help="overrides gan.base_channels")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--hours", type=float, default=None, help="stop after this much wall-clock time")
    parser.add_argument("--r1", type=float, default=None, help="overrides gan.r1_weight")
    parser.add_argument("--loss", choices=("hinge", "rpgan"), default=None, help="overrides gan.loss")
    parser.add_argument("--r2", type=float, default=None, help="overrides gan.r2_weight (penalty on generated images)")
    parser.add_argument("--no-spectral-norm", action="store_true", help="discriminator without spectral normalisation")
    parser.add_argument("--arch", choices=("resnet", "style"), default=None,
                        help="generator: residual (default) or StyleGAN2-style with a mapping network")
    parser.add_argument("--mapping-layers", type=int, default=None, help="overrides gan.mapping_layers (style only)")
    parser.add_argument("--disc", choices=("resnet", "projected"), default=None,
                        help="discriminator: residual (default) or projected on frozen DINO v1")
    parser.add_argument("--proj-size", type=int, default=None,
                        help="overrides gan.proj_size, the input size of DINO v1 in the projected discriminator")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--amp", action="store_true",
                        help="mixed precision (float16) for the forward passes; the R1 penalty steps stay in float32")
    parser.add_argument("--resume", default=None,
                        help="checkpoint.pt of an earlier run; continues from its step with its networks and optimisers")
    parser.add_argument("--smoke", action="store_true",
                        help="synthetic images, randomly initialised DINOv2, few steps; checks the code path only")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.seed is not None:
        config["system"]["seed"] = args.seed
    if args.tag:
        config["system"]["tag"] = args.tag
    hp = config["gan"]
    if args.channels:
        hp["base_channels"] = args.channels
    if args.r1 is not None:
        hp["r1_weight"] = args.r1
    hp.setdefault("loss", "hinge")
    hp.setdefault("r2_weight", 0.0)
    if args.loss:
        hp["loss"] = args.loss
    if args.r2 is not None:
        hp["r2_weight"] = args.r2
    hp.setdefault("arch", "resnet")
    hp.setdefault("mapping_layers", 4)
    hp.setdefault("mapping_lr_mult", 1.0)
    hp.setdefault("disc", "resnet")
    hp.setdefault("proj_size", 224)
    for key in ("arch", "mapping_layers", "disc", "proj_size"):
        if getattr(args, key) is not None:
            hp[key] = getattr(args, key)
    if args.no_spectral_norm:
        hp["spectral_norm"] = False
    if args.batch_size:
        hp["batch_size"] = args.batch_size
    if args.eval_every:
        hp["eval_every"] = args.eval_every
    seed = config["system"]["seed"]
    steps = args.steps or (40 if args.smoke else hp["steps"])
    eval_every = 20 if args.smoke else hp["eval_every"]
    n_eval = 64 if args.smoke else hp["n_eval_samples"]
    device = torch.device(config["system"]["device"] if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    config["run"] = {"steps": steps, "hours": args.hours, "amp": args.amp, "resume": args.resume}
    log = RunLog(config["paths"]["runs_dir"], "gan" + ("_smoke" if args.smoke else ""), config, seed)

    size = config["image_size"]
    if args.smoke:
        train_set, test_set = SyntheticImages(256, size, 0), SyntheticImages(96, size, 1)
        dino = DinoFeatures(config["dino"]["size"], config["dino"]["pooling"], pretrained=False, depth=2).to(device)
        hp = {**hp, "batch_size": 16, "base_channels": 16}
    else:
        split = dict(val_percent=config["split"]["val_percent"], test_percent=config["split"]["test_percent"])
        train_set = ImageDataset(config["paths"]["abstract_art"], size=size, train=False, split="train", **split)
        test_set = ImageDataset(config["paths"]["abstract_art"], size=size, train=False, split="test", **split)
        dino = DinoFeatures(config["dino"]["size"], config["dino"]["pooling"]).to(device)
    workers = 0 if sys.platform == "win32" else 4
    images = torch.cat([(x * 127.5 + 127.5).round().to(torch.uint8)
                        for x in DataLoader(train_set, batch_size=64, num_workers=workers)]).to(device)
    test_features = features_of(dino, DataLoader(test_set, batch_size=64), device)

    generator = build_generator(hp["latent_dim"], hp["base_channels"], hp["arch"], hp["mapping_layers"]).to(device)
    if hp["disc"] == "projected":
        discriminator = ProjectedDiscriminator(hp["proj_size"], spectral_norm=hp["spectral_norm"],
                                               pretrained=not args.smoke).to(device)
    else:
        discriminator = Discriminator(hp["base_channels"], hp["spectral_norm"]).to(device)
    average = copy.deepcopy(generator).eval()
    for p in average.parameters():
        p.requires_grad = False
    mapping = [p for n, p in generator.named_parameters() if n.startswith("mapping.")]
    rest = [p for n, p in generator.named_parameters() if not n.startswith("mapping.")]
    groups = [{"params": rest}] + ([{"params": mapping, "lr": hp["lr"] * hp["mapping_lr_mult"]}] if mapping else [])
    opt_g = torch.optim.Adam(groups, lr=hp["lr"], betas=tuple(hp["betas"]))
    opt_d = torch.optim.Adam([p for p in discriminator.parameters() if p.requires_grad], lr=hp["lr"],
                             betas=tuple(hp["betas"]))
    log.save_json("data.json", {"n_train": len(train_set), "n_test": len(test_set),
                                "generator_parameters": sum(p.numel() for p in generator.parameters()),
                                "discriminator_parameters": sum(p.numel() for p in discriminator.parameters())})
    fixed = torch.randn(64, hp["latent_dim"], generator=torch.Generator().manual_seed(seed)).to(device)
    policy = hp["augment"]
    amp = args.amp and device.type == "cuda"
    scaler_d, scaler_g = torch.amp.GradScaler(enabled=amp), torch.amp.GradScaler(enabled=amp)
    parts = {"generator": generator, "discriminator": discriminator, "average": average, "opt_g": opt_g,
             "opt_d": opt_d, "scaler_g": scaler_g, "scaler_d": scaler_d}
    first_step = 0
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        for name, part in parts.items():
            part.load_state_dict(state[name])
        first_step = state["step"]

    def evaluate(step):
        g = torch.Generator().manual_seed(1000 + seed)
        batches = (average(torch.randn(min(64, n_eval - i), hp["latent_dim"], generator=g).to(device))
                   for i in range(0, n_eval, 64))
        feats = features_of(dino, batches, device)
        kid, kid_std = kernel_distance(feats, test_features, subset_size=min(1000, len(feats), len(test_features)),
                                       seed=seed)
        log.log(split="eval", step=step, frechet_distance=frechet_distance(feats, test_features),
                kernel_distance=kid, kernel_distance_std=kid_std)
        with torch.no_grad():
            save_image(average(fixed) * 0.5 + 0.5, log.dir / f"samples_{step:06d}.png", nrow=8)
        torch.save({"model": average.state_dict(), "latent_dim": hp["latent_dim"], "base_channels": hp["base_channels"],
                    "arch": hp["arch"], "mapping_layers": hp["mapping_layers"], "step": step, "seed": seed},
                   log.dir / "generator.pt")
        torch.save({**{name: part.state_dict() for name, part in parts.items()}, "step": step},
                   log.dir / "checkpoint.pt")

    start, step, done = time.time(), first_step, False
    r1_every = hp["r1_every"]
    while not done:
        for index in torch.randperm(len(images), device=device).split(hp["batch_size"]):
            if len(index) < hp["batch_size"]:
                continue
            real = images[index].float() / 127.5 - 1
            flip = torch.rand(len(real), device=device) < 0.5
            real = torch.where(flip.view(-1, 1, 1, 1), real.flip(3), real)
            z = torch.randn(len(real), hp["latent_dim"], device=device)
            penalise = (hp["r1_weight"] > 0 or hp["r2_weight"] > 0) and step % r1_every == 0
            with torch.autocast(device.type, enabled=amp):
                fake = generator(z)
            real_in, fake_in = augment(real, policy), augment(fake.detach().float(), policy)
            if penalise:
                real_in.requires_grad_(hp["r1_weight"] > 0)
                fake_in.requires_grad_(hp["r2_weight"] > 0)
            with torch.autocast(device.type, enabled=amp and not penalise):
                d_real = discriminator(real_in)
                d_fake = discriminator(fake_in)
                if hp["loss"] == "rpgan":
                    loss_d = F.softplus(d_fake.float() - d_real.float()).mean()
                else:
                    loss_d = F.relu(1 - d_real.float()).mean() + F.relu(1 + d_fake.float()).mean()
            if penalise:
                for weight, out, inp in ((hp["r1_weight"], d_real, real_in), (hp["r2_weight"], d_fake, fake_in)):
                    if weight > 0:
                        grad = torch.autograd.grad(out.sum(), inp, create_graph=True)[0]
                        loss_d = loss_d + 0.5 * weight * r1_every * grad.pow(2).sum(dim=(1, 2, 3)).mean()
            opt_d.zero_grad(set_to_none=True)
            scaler_d.scale(loss_d).backward()
            scaler_d.step(opt_d)
            scaler_d.update()

            with torch.autocast(device.type, enabled=amp):
                g_fake = discriminator(augment(fake.float(), policy)).float()
                if hp["loss"] == "rpgan":
                    with torch.no_grad():
                        g_real = discriminator(real_in.detach()).float()
                    loss_g = F.softplus(g_real - g_fake).mean()
                else:
                    loss_g = -g_fake.mean()
            opt_g.zero_grad(set_to_none=True)
            scaler_g.scale(loss_g).backward()
            scaler_g.step(opt_g)
            scaler_g.update()
            if not (torch.isfinite(loss_d) and torch.isfinite(loss_g)):
                raise SystemExit(f"non-finite loss at step {step}: loss_d {loss_d.item()}, loss_g {loss_g.item()}")
            with torch.no_grad():
                decay = min(hp["ema"], (1 + step) / (10 + step))
                for a, p in zip(average.parameters(), generator.parameters()):
                    a.lerp_(p, 1 - decay)
                for a, b in zip(average.buffers(), generator.buffers()):
                    a.copy_(b)

            if step % hp["log_every"] == 0:
                log.log(split="train", step=step, loss_d=loss_d, loss_g=loss_g, d_real=d_real.mean(),
                        d_fake=d_fake.mean())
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
