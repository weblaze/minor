# G-GAN: unconditional generator of abstract art

The first version (plain convolutional networks, data loaded from disk) failed on real data; the networks are now residual and the training images are held in memory. Results are recorded in [docs/run_log.md on `base`](https://github.com/weblaze/minor/blob/base/docs/run_log.md).

## Status (2026-12-05)

- Generator in use by the bridges: the "improved G-GAN", residual generator with the R1 penalty and mixed precision, seed 0, resumed to step 101996 on Kaggle (FD 345.7; run log "2026-11-22 — G-GAN run 5"). The earlier generator (step 57568, FD 388) was used by the first S1, Q1, S3 and S4 bridge runs.
- S1, Q1, S3 and the S4 bridge have been trained through it (`--generator gan`, the default of S3 and S4).
- Other GAN options tried on Kaggle and the laptop: the R3GAN loss (`--loss rpgan --r2`), a StyleGAN2-style generator (`--arch style`) and a projected discriminator on frozen DINO v1 (`--disc projected`). None has beaten the improved G-GAN: the style generator was dropped, the projected discriminator collapsed, and the full-width R3GAN run stopped before convergence and can be resumed (`--resume`). Details in the run log.

## 1. Purpose

Phase 2 replaces the VAE generator of phase 1 by an adversarial generator and later by diffusion generators, under the same bridges. G-GAN is the generator only: it is trained on the art collection without any audio input. A bridge then maps audio codes to its latent vectors.

## 2. Method

- Data: training split of the art collection (hash-based split, as in all methods), 128 x 128 px, horizontal flip.
- Generator: latent vector (128-d, standard normal) -> linear layer to a 4 x 4 map -> five residual blocks (batch normalisation, ReLU, nearest-neighbour upsampling, two 3 x 3 convolutions, 1 x 1 skip) -> batch normalisation, ReLU, 3 x 3 convolution, tanh.
- Discriminator: five residual blocks with average pooling and one without, sum pooling, linear output; no batch normalisation. Two regularisers are available: spectral normalisation (`gan.spectral_norm`) or an R1 penalty on real images (`gan.r1_weight`, applied every `gan.r1_every` steps).
- Objective: hinge loss (default).
- Differentiable augmentation (colour, translation, cutout) of real and generated images before the discriminator, for training on a few thousand images.
- An exponential moving average of the generator weights is saved and evaluated.
- `--amp` runs the forward passes in mixed precision; steps with the R1 penalty stay in float32. Not validated by a full run; the run exits at the first non-finite loss. A GTX 1650 returns non-finite values in float16, so the option cannot be checked on that card.
- Every evaluation writes `checkpoint.pt` (generator, discriminator, averaged generator, both optimisers, step); `--resume <checkpoint.pt>` continues from it in a new run directory.
- Options (`train_gan.py`): `--loss rpgan` (relativistic pairing loss of R3GAN, arXiv 2501.05441) with `--r2` (gradient penalty on generated images); `--arch style` (StyleGAN2-style generator with a mapping network, `--mapping-layers`); `--disc projected` (discriminator heads on frozen DINO v1, `--proj-size`).

The latent has the same form as the Q1 VAE latent (128-d vector), so the Q1 bridge can address it without a change of its output dimension.

## 3. Evaluation

Every `gan.eval_every` steps: Frechet and kernel distance (DINOv2 ViT-S/14 CLS features) between `gan.n_eval_samples` samples and the test split of the art collection, and a grid of 64 samples from fixed latent vectors. Reference values measured with the same features and reference set in phase 1: training art 113.3; Q1 VAE reconstructions 208.5; Q1 VAE prior samples 974.7 (`docs/run_log.md`).

## 4. Protocol

`python methods/gan/train_gan.py --seed 0 [--channels 64] [--hours 9] [--no-spectral-norm --r1 10]`

The run stops at `gan.steps` or after `--hours`. The checkpoint `generator.pt` holds the averaged generator of the last evaluation step.

## 5. Limitations

- Unconditional; the bridges address it through its latent vector.
- No mode-coverage measure beyond the Frechet and kernel distances.
- Repetition: every bridge that draws through it gives more near-identical images than real art (twin share, run log); the no-repeat penalty of S3 and Q1 reduces this but does not close the gap.
- First results (run log 2026-11-16): the R1 variant reached FD 682.0 at 13651 steps; the spectral-normalisation variant did not train (FD about 1500). Step time on a T4 in float32: 2.1 s at base_channels 64, batch 64.

## 6. Other scripts in this folder

| Script | Purpose |
|---|---|
| `reach.py` | How close the G-GAN can draw to a given DINOv2 description, by direct latent search |
| `teacher_targets.py` | Descriptions of every window by a trained F1 mapper, for `teach.py` |
| `teach.py` | Picker to drawer: mapper trained to draw what F1 describes |
| `pool_teach.py` | Drawer taught by S2 over a pool of G-GAN images (targets are generator latents) |
