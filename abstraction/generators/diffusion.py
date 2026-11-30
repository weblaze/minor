from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from abstraction.models.diffusion import LatentUNet, flow_sample

from .base import Generator


def load_autoencoder(name, generator_path, device):
    """The autoencoder a G-Diff run was trained with: the SD VAE, or the own autoencoder at the path stored in
    the checkpoint (a Kaggle path for Kaggle runs), else autoencoder.pt beside generator.pt."""
    if name == "sd-vae-ft-mse":
        from abstraction.encoders.sd_vae import SDVAE
        return SDVAE().to(device)
    from abstraction.encoders.own_autoencoder import OwnAutoencoder
    for path in (Path(name), Path(generator_path).with_name("autoencoder.pt")):
        if path.exists():
            return OwnAutoencoder(path, device).to(device)
    raise FileNotFoundError(f"own autoencoder {name} not found; put autoencoder.pt beside {generator_path}")


class DiffusionGenerator(Generator):
    """G-Diff (methods/diffusion/train_diffusion.py, `generator.pt`) as a generator of every bridge.

    The latent is the starting noise of the sampler, 4 x 16 x 16 with prior N(0, I); latent_scale 1. decode(z)
    integrates the learned ODE from z (Heun) and decodes with the run's autoencoder, so each noise gives exactly
    one image and the bridge's losses reach the mapper through the sampler. With gradients on (training a
    bridge) the sampler takes `grad_steps` Heun steps (config section diffusion_generator, default 8, 15 network
    evaluations) and is recomputed in the backward pass in chunks of `grad_chunk` latents (gradient
    checkpointing) to bound memory; without gradients (evaluation, final images) it takes the run's
    `sample_steps` (32). On the G-Diff of Kaggle job 1 (SD VAE) 8 steps give the same images as 32 from the same
    noise, while 3 or 4 steps give a different composition (checked 2026-11-30), so fewer training steps would
    teach the bridge images it never shows. No encoder: bridges use prior samples in place of latents of real
    images, as for G-GAN. A drawer checkpoint (conditioned) is used with the empty condition.
    """

    has_encoder = False

    def __init__(self, model, autoencoder, mean, std, latent_shape, sample_steps, grad_steps, grad_chunk):
        self.model, self.autoencoder = model, autoencoder
        self.mean, self.std = mean, std
        self.latent_shape, self.latent_scale = tuple(latent_shape), 1.0
        self.sample_steps, self.grad_steps, self.grad_chunk = sample_steps, grad_steps, grad_chunk

    @classmethod
    def load(cls, path, config, device):
        state = torch.load(path, map_location=device, weights_only=True)
        shape = tuple(state["latent_shape"])
        model = LatentUNet(shape[0], state["base_channels"], tuple(state["mults"]), state["blocks"], state["heads"],
                           cond_dim=state.get("cond_dim", 0)).to(device)
        model.load_state_dict(state["model"])
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        hp = config.get("diffusion_generator") or {}
        return cls(model, load_autoencoder(state["autoencoder"], path, device), state["latent_mean"].to(device),
                   state["latent_std"].to(device), shape, hp.get("sample_steps") or state["sample_steps"],
                   hp.get("grad_steps", 8), hp.get("grad_chunk", 8))

    def _draw(self, z, steps):
        return self.autoencoder.decode(flow_sample(self.model, z, steps) * self.std + self.mean)

    def decode(self, z):
        if not (torch.is_grad_enabled() and z.requires_grad):
            return self._draw(z, self.sample_steps)
        return torch.cat([checkpoint(self._draw, chunk, self.grad_steps, use_reentrant=False)
                          for chunk in z.split(self.grad_chunk)])
