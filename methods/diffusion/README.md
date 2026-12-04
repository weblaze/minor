# G-Diff: latent diffusion generator of abstract art

G-Diff is an unconditional latent generator of abstract art at 128 px, trained by flow matching on the training split of the art collection, with no audio input and no text. A bridge then maps audio codes to its starting noise (`--generator diffusion`), as it maps them to the latent of G-GAN. Results are recorded in [docs/run_log.md on `base`](https://github.com/weblaze/minor/blob/base/docs/run_log.md); this document describes the code.

## Status (2026-12-05)

- G-Diff trained on Kaggle on two autoencoders: the Stable Diffusion VAE (`sd-vae-ft-mse`) and the own autoencoder (`train_autoencoder.py`, trained on the art collection only). Both give painting-like samples without copying training paintings.
- Picker to drawer (`--condition dinov2`, `draw.py`) and refinement of drawn images (`--generator refined`) are built; refinement, in the form tried, made every measure worse.
- The bridges through G-Diff on the own autoencoder (S3 + structure + no-repeat penalty, Q1) started on Kaggle on 2026-12-04 (`scripts/kaggle/experiments/gdiff_grid_s1.yaml`); they need several sessions and continue with `--resume`.

## Scripts

| Script | Purpose | Writes |
|---|---|---|
| `train_autoencoder.py` | Own autoencoder: spatial VAE, 3 x 128 x 128 -> 4 x 16 x 16, trained for reconstruction | `autoencoder.pt`, `checkpoint.pt`, reconstruction grids |
| `train_diffusion.py` | G-Diff, unconditional or as the drawer (`--condition dinov2`) | `generator.pt`, `checkpoint.pt`, sample grids |
| `draw.py` | The drawer draws what a picker (F1 or S2) describes for each test track, and scores the images | `results.json`, `grid.png`, `images/<track id>.png` |
| `profile_plugin.py` | Time of a bridge step through G-Diff by stage (sampler, decoder, DINOv2), and the fidelity of float16 gradients | `runs/profile_gdiff_plugin.json` |
| `check_devices.py` | G-Diff decode on every visible GPU against one GPU: same images and gradients, and the time of each | prints only |

Settings are in `config.yaml` (sections `diffusion` and `autoencoder`). The scripts are run directly (`python methods/diffusion/<script>.py`) or through `scripts/run.py diffusion <script>`. `train_autoencoder.py` and `train_diffusion.py` support `--smoke` (synthetic images, randomly initialised networks, few steps); they are not part of `scripts/smoke.py`.

## Own autoencoder (`train_autoencoder.py`)

The first stage of a latent diffusion model, as the text-free alternative to the Stable Diffusion VAE. Loss: L1 + perceptual loss + a small KL weight, and from `adv_start` a patch discriminator (hinge loss, `disc_norm` in the config) weighted against the reconstruction terms by the ratio of their gradient norms at the last decoder layer. The perceptual loss compares unit-normalised token features of frozen DINO v1 ViT-B/16 (blocks 3, 6, 9, 12); DINOv2 (the evaluation encoder) and label-supervised networks are not used. Because DINO v1 is also the fresh reader of S3, a drawing system on this autoencoder needs a second reader.

Every `eval_every` steps: L1 and Frechet distance (DINOv2) of the reconstructions of the test paintings, and a grid.

```bash
python methods/diffusion/train_autoencoder.py --seed 0 [--hours 9] [--batch-size 16] [--channels 128] [--amp]
python methods/diffusion/train_autoencoder.py <same options> --resume runs/autoencoder_seed0_<time>/checkpoint.pt
```

## G-Diff (`train_diffusion.py`)

The training images and their mirrors are encoded once by the frozen autoencoder (default the SD VAE; `--autoencoder <run>/autoencoder.pt` for the own one) and standardised per channel. A UNet (`abstraction/models/diffusion.py`) predicts the velocity of the straight path between a latent and Gaussian noise (rectified flow), with t drawn from a logit-normal distribution. Sampling integrates the ODE from noise to image with Heun's method (`sample_steps`), so one noise tensor gives exactly one image. The exponential moving average of the weights is saved and evaluated.

Every `eval_every` steps: Frechet and kernel distance (DINOv2) of `n_eval_samples` samples against the test paintings, twin share (repetition), copying (share of samples whose nearest training painting has DINOv2 cosine above 0.9 and 0.95) and a sample grid. At the start, the autoencoder's reconstructions of the test paintings give the lowest FD the generator can reach.

Drawer (`--condition dinov2`): the UNet is conditioned on the unit-length DINOv2 feature of the painting, perturbed by noise of norm about `cond_noise` and dropped with probability `cond_dropout` for classifier-free guidance (`guidance`). The evaluation also reports the DINOv2 cosine of each image to its condition.

```bash
python methods/diffusion/train_diffusion.py --seed 0 [--channels 128] [--batch-size 128] [--hours 9] [--amp]
python methods/diffusion/train_diffusion.py --seed 0 --autoencoder runs/autoencoder_seed0_<time>/autoencoder.pt
python methods/diffusion/train_diffusion.py --seed 0 --condition dinov2 --tag drawer
python methods/diffusion/train_diffusion.py <same options> --resume runs/diffusion_seed0_<time>/checkpoint.pt
```

Other options: `--steps`, `--eval-every`, `--n-eval`, `--sample-steps`, `--tag`, `--config`.

Both trainers write `checkpoint.pt` at every evaluation and stop at `steps` or after `--hours`. `--resume` continues from the checkpoint's step in a new run directory with the networks, the averaged weights (G-Diff) and the optimisers; unlike the bridge trainers (`abstraction/utils/resume.py`) it does not restore the random state.

## Drawing picker descriptions (`draw.py`)

Each test track gets one image from fixed noise and its picker's description: the mean F1 output over its windows (`targets.npz` of `methods/gan/teacher_targets.py`) or the DINOv2 feature of the training painting S2 matched to it (`features_<code>.npz` of `methods/s2/match.py`). Scores: cosine of each image to its own and to another track's description; Mantel r of the audio codes against the descriptions, the DINOv2 features and the DINO v1 features of the images; FD; twin share and copying.

```bash
python methods/diffusion/draw.py --drawer <drawer run>/generator.pt --picks <dir>/targets.npz [--guidance 2]
python methods/diffusion/draw.py --drawer <drawer run>/generator.pt --picks <s2 run>/features_standardised.npz
```

## G-Diff as the generator of a bridge

`abstraction/generators/diffusion.py` (`DiffusionGenerator`, `--generator diffusion --vae <run>/generator.pt`): the latent is the starting noise, 4 x 16 x 16 with prior N(0, I). `decode(z)` integrates the learned ODE and decodes with the run's autoencoder (the own autoencoder is found at the path stored in the checkpoint, else as `autoencoder.pt` beside `generator.pt`). No encoder: bridges use prior samples in place of latents of real images, as for G-GAN. A drawer checkpoint is used with the empty condition.

Config section `diffusion_generator` (all optional):

| Key | Default | Meaning |
|---|---|---|
| `grad_steps` | 8 | Heun steps with gradients on (training a bridge) |
| `grad_chunk` | 8 | latents per chunk with gradients; each chunk is recomputed in the backward pass (gradient checkpointing) |
| `sample_steps` | the run's (32) | Heun steps without gradients (evaluation, final images) |
| `sample_chunk` | 8 | latents per chunk without gradients |
| `devices` | every visible GPU | devices that decode chunks |

Multi-GPU: the generator keeps a copy of the UNet and autoencoder on each device, deals the chunks of a batch to the devices in turn, decodes them in parallel threads and returns the images on the input device. `check_devices.py` checks that this gives the same images and gradients as one GPU.

`abstraction/generators/refine.py` (`RefinedGenerator`, `--generator refined --vae <spec>.json`): a base generator draws and G-Diff refines (SDEdit). The base image is encoded by G-Diff's autoencoder, moved to time `t` of the flow and integrated back with `round(t * sample_steps)` steps; the noise is seeded by the latent, so the same latent always gives the same image. The spec is `{"base": "spatial_vae", "base_path": ".../vae.pt", "gdiff": ".../generator.pt", "t": 0.5}`. Latent shape, scale, encoder and prior are the base's, so a mapper trained through the base generator is evaluated unchanged. Batches are decoded in chunks of 8.

```bash
python methods/diffusion/check_devices.py --generator-path <G-Diff run>/generator.pt --batch 32
python methods/diffusion/profile_plugin.py --gdiff <G-Diff run>/generator.pt [--chunk 8] [--repeats 3]
python scripts/run.py s3 train --generator diffusion --vae <G-Diff run>/generator.pt --variant s3_struct --seed 0 --hours 9 --checkpoint-every 500
```
