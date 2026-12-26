"""Denoising network for latent diffusion: a small UNet in the style of ADM (Dhariwal and Nichol 2021) with
scale-shift time conditioning, self-attention below the input resolution and zero-initialised output layers.
float16 (`--amp`) gives NaN on the laptop's GTX 1650 (cuDNN convolutions), not on the Kaggle T4.
Unconditional, or conditioned on a vector (`cond_dim`, the picker-to-drawer model: a DINOv2 feature) added to the
time embedding; a zero vector is the empty condition. The flow-matching objective lives in
`methods/diffusion/train_diffusion.py`; `flow_sample` integrates the learned ODE."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * 1000 * freqs[None]
    return torch.cat([args.cos(), args.sin()], dim=1)


def zero(module):
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


class ResBlock(nn.Module):
    def __init__(self, a, b, emb_dim, dropout):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(32, a), nn.Conv2d(a, b, 3, padding=1)
        self.emb = nn.Linear(emb_dim, 2 * b)
        self.norm2, self.dropout, self.conv2 = nn.GroupNorm(32, b), nn.Dropout(dropout), zero(nn.Conv2d(b, b, 3, padding=1))
        self.skip = nn.Conv2d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        return self.skip(x) + self.conv2(self.dropout(F.silu(h)))


class Attention(nn.Module):
    def __init__(self, ch, heads):
        super().__init__()
        self.norm, self.qkv, self.out, self.heads = nn.GroupNorm(32, ch), nn.Conv2d(ch, 3 * ch, 1), zero(nn.Conv2d(ch, ch, 1)), heads

    def forward(self, x, emb=None):
        n, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(n, 3, self.heads, c // self.heads, h * w).transpose(-1, -2).unbind(1)
        y = F.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(n, c, h, w)
        return x + self.out(y)


class LatentUNet(nn.Module):
    """Levels of widths ch * mults; `blocks` residual blocks per level; attention on every level but the first
    and in the middle. With a 16 x 16 input and mults (1, 2, 2) the levels are 16, 8 and 4."""

    def __init__(self, in_ch=4, ch=128, mults=(1, 2, 2), blocks=2, heads=4, dropout=0.0, cond_dim=0):
        super().__init__()
        emb_dim = 4 * ch
        self.ch, self.cond_dim = ch, cond_dim
        self.time = nn.Sequential(nn.Linear(ch, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        if cond_dim:
            self.cond = nn.Sequential(nn.Linear(cond_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.conv_in = nn.Conv2d(in_ch, ch, 3, padding=1)
        self.down, skips, width = nn.ModuleList(), [ch], ch
        for level, mult in enumerate(mults):
            for _ in range(blocks):
                layers = [ResBlock(width, ch * mult, emb_dim, dropout)]
                width = ch * mult
                if level > 0:
                    layers.append(Attention(width, heads))
                self.down.append(nn.ModuleList(layers))
                skips.append(width)
            if level < len(mults) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(width, width, 3, stride=2, padding=1)]))
                skips.append(width)
        self.mid = nn.ModuleList([ResBlock(width, width, emb_dim, dropout), Attention(width, heads),
                                  ResBlock(width, width, emb_dim, dropout)])
        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(mults))):
            for i in range(blocks + 1):
                layers = [ResBlock(width + skips.pop(), ch * mult, emb_dim, dropout)]
                width = ch * mult
                if level > 0:
                    layers.append(Attention(width, heads))
                if level > 0 and i == blocks:
                    layers.append(nn.Upsample(scale_factor=2, mode="nearest"))
                    layers.append(nn.Conv2d(width, width, 3, padding=1))
                self.up.append(nn.ModuleList(layers))
        self.out = nn.Sequential(nn.GroupNorm(32, width), nn.SiLU(), zero(nn.Conv2d(width, in_ch, 3, padding=1)))

    @staticmethod
    def _run(layers, h, emb):
        for layer in layers:
            h = layer(h, emb) if isinstance(layer, (ResBlock, Attention)) else layer(h)
        return h

    def forward(self, x, t, cond=None):
        emb = self.time(timestep_embedding(t, self.ch))
        if self.cond_dim:
            emb = emb + self.cond(cond if cond is not None else x.new_zeros(len(x), self.cond_dim))
        h = self.conv_in(x)
        skips = [h]
        for layers in self.down:
            h = self._run(layers, h, emb)
            skips.append(h)
        h = self._run(self.mid, h, emb)
        for layers in self.up:
            h = self._run(layers, torch.cat([h, skips.pop()], dim=1), emb)
        return self.out(h)


def flow_sample(model, noise, steps, cond=None, guidance=1.0, t_start=1.0):
    """Heun integration of dx/dt = v(x, t) from t = 1 (noise) to t = 0 (data) on a uniform grid; 2 * steps - 1
    network evaluations. Differentiable in `noise`. With a condition and guidance w != 1 the velocity is
    v(x, t, empty) + w (v(x, t, cond) - v(x, t, empty)) (classifier-free guidance, Ho and Salimans 2022)."""
    def velocity(x, t):
        t = t.expand(len(x))
        if cond is None or guidance == 1.0:
            return model(x, t, cond)
        v_cond, v_empty = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([cond, torch.zeros_like(cond)])).chunk(2)
        return v_empty + guidance * (v_cond - v_empty)

    x, ts = noise, torch.linspace(t_start, 0, steps + 1, device=noise.device)
    for i, (t, t_next) in enumerate(zip(ts[:-1], ts[1:])):
        v = velocity(x, t)
        x_euler = x + (t_next - t) * v
        if i + 1 < steps:
            x = x + (t_next - t) * 0.5 * (v + velocity(x_euler, t_next))
        else:
            x = x_euler
    return x
