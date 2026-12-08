"""Frozen own autoencoder of G-Diff (`methods/diffusion/train_autoencoder.py`, trained on the art collection only):
the same interface as `sd_vae.SDVAE`, posterior means as latents."""
import torch

from abstraction.models.spatial_vae import SpatialVAE


class OwnAutoencoder(torch.nn.Module):
    def __init__(self, path, device):
        super().__init__()
        state = torch.load(path, map_location="cpu" if str(device).startswith("xla") else device, weights_only=True)
        self.model = SpatialVAE(state["latent_channels"], state["base_channels"], state["blocks"])
        self.model.load_state_dict(state["model"])
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def encode(self, x):
        return self.model.encode(x)[0]

    def decode(self, z):
        return self.model.decode(z).clamp(-1, 1)
