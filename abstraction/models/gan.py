"""Generator networks of G-GAN (methods/gan/train_gan.py): the residual `Generator` and the StyleGAN2-style
`StyleGenerator` (`--arch style`).

Moved unchanged from methods/gan/train_gan.py, so that bridges can load a trained generator through
abstraction.generators.GANGenerator. Parameter names are those of the checkpoints written before the move.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FrozenBatchNorm2d(nn.Module):
    """Evaluation-mode BatchNorm2d as a fixed per-channel scale and shift. Same output as the BatchNorm2d it
    replaces; used on the TPU, where the backward of an evaluation-mode batch norm fails under torch_xla."""

    def __init__(self, norm):
        super().__init__()
        scale = norm.weight.detach() * torch.rsqrt(norm.running_var + norm.eps)
        self.register_buffer("scale", scale.view(1, -1, 1, 1))
        self.register_buffer("shift", (norm.bias.detach() - norm.running_mean * scale).view(1, -1, 1, 1))

    def forward(self, x):
        return x * self.scale + self.shift


def freeze_batchnorm(module):
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, FrozenBatchNorm2d(child))
        else:
            freeze_batchnorm(child)
    return module


class UpBlock(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.norm1, self.conv1 = nn.BatchNorm2d(a), nn.Conv2d(a, b, 3, padding=1)
        self.norm2, self.conv2 = nn.BatchNorm2d(b), nn.Conv2d(b, b, 3, padding=1)
        self.skip = nn.Conv2d(a, b, 1)

    def forward(self, x):
        h = self.conv1(F.interpolate(F.relu(self.norm1(x)), scale_factor=2, mode="nearest"))
        h = self.conv2(F.relu(self.norm2(h)))
        return h + self.skip(F.interpolate(x, scale_factor=2, mode="nearest"))


class Generator(nn.Module):
    def __init__(self, latent_dim, ch):
        super().__init__()
        widths = [ch * 8, ch * 8, ch * 4, ch * 2, ch, ch]
        self.first = nn.Linear(latent_dim, widths[0] * 16)
        self.blocks = nn.Sequential(*[UpBlock(a, b) for a, b in zip(widths[:-1], widths[1:])])
        self.norm = nn.BatchNorm2d(widths[-1])
        self.out = nn.Conv2d(widths[-1], 3, 3, padding=1)
        self.widths = widths

    def forward(self, z):
        x = self.first(z).view(len(z), self.widths[0], 4, 4)
        return torch.tanh(self.out(F.relu(self.norm(self.blocks(x)))))


class ModulatedConv(nn.Module):
    """Convolution whose input channels are scaled per sample by a style vector (StyleGAN2, arXiv 1912.04958),
    with weight demodulation. Weights use the equalised learning rate of StyleGAN."""

    def __init__(self, a, b, k, w_dim, demodulate=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(b, a, k, k))
        self.bias = nn.Parameter(torch.zeros(b))
        self.affine = nn.Linear(w_dim, a)
        nn.init.ones_(self.affine.bias)
        self.scale, self.pad, self.demodulate = (a * k * k) ** -0.5, k // 2, demodulate

    def forward(self, x, w):
        n, a, h, wd = x.shape
        weight = self.scale * self.weight.unsqueeze(0) * self.affine(w).view(n, 1, a, 1, 1)
        if self.demodulate:
            weight = weight * torch.rsqrt(weight.pow(2).sum(dim=(2, 3, 4), keepdim=True) + 1e-8)
        out = F.conv2d(x.reshape(1, n * a, h, wd), weight.reshape(-1, a, *weight.shape[3:]).to(x.dtype),
                       padding=self.pad, groups=n)
        return out.view(n, -1, h, wd) + self.bias.view(1, -1, 1, 1).to(x.dtype)


class StyleGenerator(nn.Module):
    """StyleGAN2-style generator, reduced: a mapping network from z to w, a learned 4 x 4 constant, modulated
    convolutions with demodulation and skip connections to RGB at every resolution. No noise inputs (the
    output is a deterministic function of z), so the 4 x 4 input is the constant plus a linear map of w, which
    lets the layout vary with z. No style mixing, no path-length penalty. Same widths and output range as
    `Generator`."""

    def __init__(self, latent_dim, ch, mapping_layers=4):
        super().__init__()
        widths = [ch * 8, ch * 8, ch * 4, ch * 2, ch, ch]
        layers = []
        for _ in range(mapping_layers):
            layers += [nn.Linear(latent_dim, latent_dim), nn.LeakyReLU(0.2)]
        self.mapping = nn.Sequential(*layers)
        self.const = nn.Parameter(torch.randn(1, widths[0], 4, 4))
        self.input = nn.Linear(latent_dim, widths[0] * 16)
        self.first = ModulatedConv(widths[0], widths[0], 3, latent_dim)
        self.convs = nn.ModuleList()
        for a, b in zip(widths[:-1], widths[1:]):
            self.convs.append(nn.ModuleList([ModulatedConv(a, b, 3, latent_dim), ModulatedConv(b, b, 3, latent_dim)]))
        self.to_rgb = nn.ModuleList([ModulatedConv(c, 3, 1, latent_dim, demodulate=False) for c in widths])

    def forward(self, z):
        w = self.mapping(z * torch.rsqrt(z.pow(2).mean(dim=1, keepdim=True) + 1e-8))
        x = self.const + self.input(w).view(len(z), -1, 4, 4)
        x = F.leaky_relu(self.first(x, w), 0.2)
        rgb = self.to_rgb[0](x, w)
        for (conv1, conv2), to_rgb in zip(self.convs, self.to_rgb[1:]):
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = F.leaky_relu(conv2(F.leaky_relu(conv1(x, w), 0.2), w), 0.2)
            rgb = F.interpolate(rgb, scale_factor=2, mode="bilinear", align_corners=False) + to_rgb(x, w)
        return torch.tanh(rgb)


def build_generator(latent_dim, ch, arch="resnet", mapping_layers=4):
    if arch == "style":
        return StyleGenerator(latent_dim, ch, mapping_layers)
    return Generator(latent_dim, ch)
