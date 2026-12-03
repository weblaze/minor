import json

import torch
import torch.nn.functional as F

from abstraction.models.diffusion import flow_sample

from .base import Generator


class RefinedGenerator(Generator):
    """A base generator draws, G-Diff refines (SDEdit with the rectified flow of methods/diffusion).

    decode(z): the base generator's image is encoded by G-Diff's autoencoder, standardised, moved to time t of the
    flow (x_t = (1 - t) x_0 + t * noise), integrated back to t = 0 with round(t * sample_steps) Heun steps and
    decoded. t = 0 returns the base image through G-Diff's autoencoder; t = 1 ignores it. The noise of each image is
    seeded by its latent, so the same latent always gives the same image (evaluation, fresh reader, windows).
    Batches are decoded in chunks of `chunk` latents (SD VAE decoding of 32 images does not fit a 4 GB GPU next to
    another encoder); the images do not depend on the chunk size.

    For evaluation of a mapper trained through the base generator: latent shape, scale, encoder and prior are the
    base's, so every evaluation script runs unchanged with `--generator refined --vae <spec>.json`, where the spec
    is {"base": "spatial_vae", "base_path": ".../vae.pt", "gdiff": ".../generator.pt", "t": 0.5}.
    """

    def __init__(self, base, gdiff, t, chunk=8):
        self.base, self.gdiff, self.t, self.chunk = base, gdiff, t, chunk
        self.latent_shape, self.latent_scale = base.latent_shape, base.latent_scale
        self.has_encoder = base.has_encoder

    @classmethod
    def load(cls, path, config, device):
        from . import GENERATORS
        from .diffusion import DiffusionGenerator
        with open(path) as f:
            spec = json.load(f)
        base = GENERATORS[spec["base"]].load(spec["base_path"], config, device)
        return cls(base, DiffusionGenerator.load(spec["gdiff"], config, device), float(spec["t"]))

    def encode(self, x):
        return self.base.encode(x)

    def prior_sample(self, n, generator=None):
        return self.base.prior_sample(n, generator)

    def _noise(self, z):
        out = []
        for latent in z.detach().float().cpu():
            seed = int(latent.abs().sum().item() * 1e4) % 2 ** 31
            out.append(torch.randn(self.gdiff.latent_shape, generator=torch.Generator().manual_seed(seed)))
        return torch.stack(out).to(z.device)

    def decode(self, z):
        if len(z) > self.chunk:
            return torch.cat([self._decode(part) for part in z.split(self.chunk)])
        return self._decode(z)

    def _decode(self, z):
        images = self.base.decode(z).float()
        g = self.gdiff
        size = 8 * g.latent_shape[-1]
        if images.shape[-1] != size:
            images = F.interpolate(images, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
        latents = g.autoencoder.encode(images)
        if isinstance(latents, tuple):
            latents = latents[0]
        x0 = (latents - g.mean) / g.std
        if self.t <= 0:
            return g.autoencoder.decode(x0 * g.std + g.mean)
        xt = (1 - self.t) * x0 + self.t * self._noise(z)
        steps = max(1, round(self.t * g.sample_steps))
        return g.autoencoder.decode(flow_sample(g.model, xt, steps, t_start=self.t) * g.std + g.mean)
