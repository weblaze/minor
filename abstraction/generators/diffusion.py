import contextlib
import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import torch
from torch.utils.checkpoint import checkpoint

from abstraction.models.diffusion import LatentUNet, flow_sample

from .base import Generator


def kaggle_input_layouts(path, root=Path("/kaggle/input")):
    """Kaggle mounts an input at /kaggle/input/<slug> or at /kaggle/input/{datasets,notebooks}/<owner>/<slug>,
    and the layout can change between sessions, so a stored Kaggle path is looked up in both."""
    parts = PurePosixPath(str(path).replace("\\", "/")).parts
    if parts[1:3] != ("kaggle", "input"):
        return []
    tail = parts[3:]
    if tail and tail[0] in ("datasets", "notebooks"):
        tail = tail[2:]
    if not tail:
        return []
    return [root.joinpath(*tail), *sorted(root.glob("*/*/" + "/".join(tail)))]


def load_autoencoder(name, generator_path, device):
    """The autoencoder a G-Diff run was trained with: the SD VAE, or the own autoencoder at the path stored in
    the checkpoint (a Kaggle path for Kaggle runs, in either Kaggle input layout), else autoencoder.pt beside
    generator.pt."""
    if name == "sd-vae-ft-mse":
        from abstraction.encoders.sd_vae import SDVAE
        return SDVAE().to(device)
    from abstraction.encoders.own_autoencoder import OwnAutoencoder
    for path in (Path(name), *kaggle_input_layouts(name), Path(generator_path).with_name("autoencoder.pt")):
        if path.exists():
            return OwnAutoencoder(path, device).to(device)
    raise FileNotFoundError(f"own autoencoder {name} not found; put autoencoder.pt beside {generator_path}")


def grad_settings(hp, device):
    """(grad_chunk, grad_checkpoint); `auto` keeps the sampler's activations for 32 latents on a TPU or a GPU with
    12 GB or more, and recomputes chunks of 8 elsewhere."""
    large = device.type == "xla" or (device.type == "cuda"
                                     and torch.cuda.get_device_properties(device).total_memory >= 12e9)
    chunk, recompute = hp.get("grad_chunk", "auto"), hp.get("grad_checkpoint", "auto")
    return (32 if large else 8) if chunk == "auto" else chunk, not large if recompute == "auto" else recompute


class DiffusionGenerator(Generator):
    """G-Diff (methods/diffusion/train_diffusion.py, `generator.pt`) as a generator of every bridge.

    The latent is the starting noise of the sampler, 4 x 16 x 16 with prior N(0, I); latent_scale 1. decode(z)
    integrates the learned ODE from z (Heun) and decodes with the run's autoencoder, so each noise gives exactly
    one image and the bridge's losses reach the mapper through the sampler. With gradients on (training a
    bridge) the sampler takes `grad_steps` Heun steps (config section diffusion_generator, default 8, 15 network
    evaluations), in chunks of `grad_chunk` latents; with `grad_checkpoint` each chunk is recomputed in the backward
    pass (gradient checkpointing). Without it about 270 MB per image is kept, which a T4 or TPU chip holds and the
    laptop does not, so both default to `auto` (`grad_settings`). The images and gradients do not depend on either
    setting beyond rounding (checked 2026-12-26). Without gradients (evaluation, final images) it takes the run's
    `sample_steps` (32). On the G-Diff of Kaggle job 1 (SD VAE) 8 steps give the same images as 32 from the same
    noise, while 3 or 4 steps give a different composition (checked 2026-11-30), so fewer training steps would
    teach the bridge images it never shows. No encoder: bridges use prior samples in place of latents of real
    images, as for G-GAN. A drawer checkpoint (conditioned) is used with the empty condition.
    """

    has_encoder = False

    def __init__(self, model, autoencoder, mean, std, latent_shape, sample_steps, grad_steps, grad_chunk,
                 sample_chunk=8, devices=(), grad_checkpoint=True):
        self.model, self.autoencoder = model, autoencoder
        self.mean, self.std = mean, std
        self.latent_shape, self.latent_scale = tuple(latent_shape), 1.0
        self.sample_steps, self.grad_steps, self.grad_chunk = sample_steps, grad_steps, grad_chunk
        self.sample_chunk, self.grad_checkpoint = sample_chunk, grad_checkpoint
        home = mean.device
        self.replicas = {home: (model, autoencoder, mean, std)}
        for device in map(torch.device, devices):
            if device != home:
                self.replicas[device] = (copy.deepcopy(model).to(device), copy.deepcopy(autoencoder).to(device),
                                         mean.to(device), std.to(device))

    @classmethod
    def load(cls, path, config, device):
        state = torch.load(path, map_location="cpu" if str(device).startswith("xla") else device, weights_only=True)
        shape = tuple(state["latent_shape"])
        model = LatentUNet(shape[0], state["base_channels"], tuple(state["mults"]), state["blocks"], state["heads"],
                           cond_dim=state.get("cond_dim", 0)).to(device)
        model.load_state_dict(state["model"])
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        hp = config.get("diffusion_generator") or {}
        devices = hp.get("devices")
        if devices is None:
            devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if device.type == "cuda" else []
        grad_chunk, grad_checkpoint = grad_settings(hp, device)
        print(f"G-Diff: grad_chunk {grad_chunk}, grad_checkpoint {grad_checkpoint}", flush=True)
        return cls(model, load_autoencoder(state["autoencoder"], path, device), state["latent_mean"].to(device),
                   state["latent_std"].to(device), shape, hp.get("sample_steps") or state["sample_steps"],
                   hp.get("grad_steps", 8), grad_chunk, hp.get("sample_chunk", 8), devices, grad_checkpoint)

    def _draw(self, z, steps):
        model, autoencoder, mean, std = self.replicas[z.device]
        return autoencoder.decode(flow_sample(model, z, steps) * std + mean)

    def _draw_chunk(self, z, device, grad):
        on_device = torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
        with torch.set_grad_enabled(grad), on_device:
            z = z.to(device)
            if grad and self.grad_checkpoint:
                if device.type == "xla":
                    from torch_xla.utils.checkpoint import checkpoint as xla_checkpoint
                    return xla_checkpoint(self._draw, z, self.grad_steps)
                return checkpoint(self._draw, z, self.grad_steps, use_reentrant=False)
            return self._draw(z, self.grad_steps if grad else self.sample_steps)

    def decode(self, z):
        grad = torch.is_grad_enabled() and z.requires_grad
        chunks = z.split(self.grad_chunk if grad else self.sample_chunk)
        devices = list(self.replicas)
        jobs = [(chunk, devices[i % len(devices)]) for i, chunk in enumerate(chunks)]
        if len(devices) == 1 or len(chunks) == 1:
            images = [self._draw_chunk(chunk, device, grad) for chunk, device in jobs]
        else:
            with ThreadPoolExecutor(len(devices)) as pool:
                per_device = [pool.submit(lambda d=d: [self._draw_chunk(c, d, grad) for c, dev in jobs if dev == d])
                              for d in devices]
                done = {d: iter(f.result()) for d, f in zip(devices, per_device)}
            images = [next(done[device]) for _, device in jobs]
        return torch.cat([image.to(z.device) for image in images])
