"""Frozen Stable Diffusion autoencoder (stabilityai/sd-vae-ft-mse, MIT licence): images in [-1, 1] to latents
with 4 channels at 1/8 of the image size (the posterior mean), and back.

Training data: the encoder is the original kl-f8 autoencoder, trained on OpenImages according to the model card;
the decoder was fine-tuned on LAION-Aesthetics and LAION-Humans. LAION-Aesthetics is a subset of LAION-5B, which
was filtered by CLIP image-text similarity, so CLIP scores shaped part of the decoder's training data. No text
enters this project through the autoencoder itself.

`pretrained=False` builds a small randomly initialised autoencoder of the same interface for smoke runs."""
import torch
import torch.nn as nn

SD_VAE_ID = "stabilityai/sd-vae-ft-mse"


class SDVAE(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        from diffusers import AutoencoderKL
        if pretrained:
            self.model = AutoencoderKL.from_pretrained(SD_VAE_ID, use_safetensors=True)
        else:
            self.model = AutoencoderKL(down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4,
                                       block_out_channels=(32,) * 4, layers_per_block=1, latent_channels=4)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def encode(self, x):
        return self.model.encode(x).latent_dist.mean

    def decode(self, z):
        return self.model.decode(z).sample.clamp(-1, 1)
