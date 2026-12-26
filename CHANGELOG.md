# Changelog

Versioning scheme: `vX.Y.Z`. `X` = a stable, proven winner, method or breakthrough (none yet, so `X` is 0). `Y` = a new method, generator or bridge. `Z` = fixes, runs, clean-ups, infrastructure and docs. Each release gets an annotated git tag. Renumbered on 2026-12-11; each heading names the tag it had before.

## [Unreleased]

### Added
- `scripts/kaggle/lanes.py` and `scripts/kaggle/lanes/`: one lane of training runs per TPU chip or GPU, with resume from the highest-step checkpoint, a common deadline, a host-memory guard and a staged start for untried runs; jobs of the 12-26 week
- `--grad-checkpoint {on,off}` for every bridge that takes `--generator`

### Changed
- G-Diff in a bridge: `diffusion_generator` section in `configs/base.yaml`. On a TPU or a GPU with 12 GB or more the sampler takes 32 latents at once without recomputation; smaller GPUs keep chunks of 8 with recomputation. Same images and gradients up to rounding
- `--hours` of the S1, Q1, S3, S4 and teacher trainers counts from the start of the script, including loading
- TPU: the G-Diff sampler, S4 and Q1 validation and the teacher trainer no longer force extra graph runs; the no-repeat bank has a fixed size

## [0.11.1] - 2026-12-11

Tagged `v0.10.0` before the 2026-12-11 renumbering.

Branch `pipeline`.

Kill-review confirm runs on Kaggle TPU and Colab.

### Added
- Kaggle TPU: `--device xla` for the S3 trainer and the S1 mapper, an `accelerator` job key (`TpuV5E8`), and TPU jobs that run one independent run per v5e chip (`tpu_fair64*`)
- `scripts/colab/`: `launch.py` runs Kaggle job files on Colab VMs, with Drive or upload storage, resume from the Drive copy and a `notebook` cell for browser-kept runtimes; also `autopilot.sh`, `queue.sh`, `guard.sh` and `drivewatch.sh`
- Confirm-run jobs, each with a matched control (and second seeds where planned), on Kaggle GPU and TPU and on Colab: S0 and S1 + no-repeat on the improved G-GAN, S4 on both VAEs, the teacher and the pool teacher, refine sanity checks, and the S3 G-Diff finish
- Soft B-cluster per-group feature term for the S3 and Q1 trainers
- Controls: `s0_shuffled` in the S1 trainer; the S3 shuffled control takes the structure term when `--w-struct` is given
- Teacher trainer: checkpoint and resume, `--skip-test-eval`; `pool_targets.py` builds teacher targets from the S2 pool assignment
- S1 mapper: `--batch` and the no-repeat penalty
- Music-to-visual readout analysis; S4 speed and memory test through the VAEs and G-Diff
- Kaggle notebook jobs saved unrun for TPU runs, with a preflight cell

### Fixed
- S1 mapper on XLA: the graph is synced every step (it grew every step and stalled the TPU session); the final mapper is saved on the CPU
- Resume on XLA: restored tensor extras (the no-repeat bank) move to the training device; generators load checkpoints on the CPU when the device is a TPU
- Kaggle: commands run in bash; the accelerator is chosen with the push flag; a refused push counts as a failure; the own autoencoder is found under both input layouts; torch_xla and libtpu versions pinned for the TPU image
- Colab: shell braces escaped for the runner's `str.format`; UTF-8 output on Windows; job ends noticed within 30 s

## [0.11.0] - 2026-12-04

Tagged `v0.9.1` before the 2026-12-11 renumbering.

Branch `pipeline`.

### Added
- Refined generator: the VAE draws and G-Diff refines
- Exact checkpoint/resume for the S1, S3, S4 and Q1 trainers
- Chunked G-Diff plug-in decode spread over every visible GPU
- G-Diff plug-in profiler and occlusion/blur probes for the fresh reader
- Kaggle jobs: the drawer and S3 through G-Diff, a speed and memory test, and session 1 of the diffusion grid

### Fixed
- Q1 latent term for spatial latents
- Refine decodes in chunks of 8 so fresh-reader runs fit a 4 GB GPU

## [0.10.0] - 2026-12-01

Tagged `v0.9.0` before the 2026-12-11 renumbering.

Branch `pipeline`.

### Added
- G-Diff: latent flow matching, first on Stable Diffusion VAE latents, then on an own autoencoder trained on the art collection only
- G-Diff as a generator for every bridge (`--generator diffusion`); picker-to-drawer G-Diff conditioned on DINOv2
- StyleGAN2-style generator with a projected discriminator on DINO v1 for the G-GAN
- Mixed precision for the own autoencoder; Kaggle jobs for it and for the second seed of the best drawing system

### Fixed
- VAE generators build the network from the config saved with the checkpoint
- The own autoencoder decodes in float32 under `--amp`; VQGAN-style batch-norm patch discriminator
- Style generator input varies with z; its mapping trains at full learning rate

## [0.9.0] - 2026-11-28

Tagged `v0.8.0` before the 2026-12-11 renumbering.

Branch `pipeline`.

### Added
- Repetition penalty (bank-based for S3 and the drawer; no-repeat for Q1) and a twin-share measure in evaluation
- Drawer taught by S2 over a GAN pool; B-anchor by code reflection
- Picker-to-drawer mapper trained on F1 descriptions read by DINOv2 and DINO v1
- R3GAN relativistic pairing loss and R2 penalty option for the G-GAN
- Checks for duplicate paintings across splits, FD of distinct paintings, and Q1 axis orientation
- Kaggle job: S3 with structure term and penalty at batch 64, and the R3GAN G-GAN

## [0.8.0] - 2026-11-22

Tagged `v0.7.0` before the 2026-12-11 renumbering.

Branch `pipeline`.

### Added
- S3: mapper and reader trained together on the G-GAN, a structure term, window consistency, and a second-reader check with a fresh reader on DINO v1
- S4: bridge through the G-GAN trained against the frozen CAV-MAE; `q1_anchor` variant with a weak audio-visual term
- S2 out of sample: match training tracks, place test tracks (kNN or ridge), joint one-to-one assignment, a GAN image pool as gallery, B-cluster and B-anchor
- F1: B-anchor and B-cluster
- G-GAN reach test (latent search towards held-out painting descriptions)
- Kaggle jobs for S3, S4, S1 and Q1 through the G-GAN

### Fixed
- Default CAV-MAE embedding paths resolve from the repository root
- S2 oriented starts survive in B-anchor (low start epsilon, fused GW)

## [0.7.0] - 2026-11-19

Tagged `v0.6.0` before the 2026-12-11 renumbering.

Branch `pipeline`.

### Added
- G-GAN as a generator for the S1 and Q1 bridges, with prior samples as latent reference; mixed precision and resumable checkpoints
- S2: blind matching of tracks and paintings by entropic Gromov-Wasserstein
- S4: CAV-MAE encoder, embedding extraction, a probe of natural audio-visual similarity, and D-S4 scoring of mapping orientations
- Material for the human judging page

### Fixed
- S2 orientations recomputed with the F1 principal-axis sign convention
- Judging trials store run names instead of local paths

## [0.6.0] - 2026-11-15

Tagged `v0.5.1` before the 2026-12-11 renumbering.

Branch `pipeline`.

### Added
- Unconditional GAN generator of abstract art (G-GAN) and its Kaggle job

### Fixed
- Residual generator and discriminator; training data held in memory

## [0.5.1] - 2026-11-15

Tagged `v0.5.0` before the 2026-12-11 renumbering.

All methods on one branch (`pipeline`).

### Added
- All methods on one branch; `abstraction/pipeline/`: shared parser and setup, run names, MERT layers and splits, audio codes, art datasets and synthetic smoke data, DINOv2 builder and feature extraction, structure and distribution scores, genre leakage. The method `common.py` files keep only method-specific code. Numbers of every smoke run unchanged (`scripts/regression.py`)
- `abstraction/generators/`: generator interface (load, decode to [-1, 1], latent shape, latent scale, optional encode) with the S1 spatial VAE and the Q1 vector VAE as implementations; `--generator` option of the S1 and Q1 stages that load a VAE (default: the method's VAE)
- `scripts/run.py`: one front door, `python scripts/run.py <method> <stage> [args...]`, `--list`
- `scripts/kaggle/make_job.py`: Kaggle job from an experiment description (setup commands and chains of stage commands split over two GPUs); `scripts/kaggle/experiments/q1_mean_seeds12.yaml` as example
- `scripts/regression.py`: numerical regression check over the smoke pipelines of all methods (baseline and comparison, CPU forced)
- `docs/pipeline.md`: layout, front door, adding an audio code, bridge, generator or evaluation, experiments and jobs, regression check
- F1: combination sweep, a validation-selected sweep, orientation across seeds, an unattended batch queue
- Q1: jobs for seeds 1 and 2 and the control variants on the mean code
- Results collector and smoke runner; revised roadmap (phases 1, 2, 2.5, 3)

### Changed
- Q1 uses the shared audio-code transform of `abstraction/data/codes.py` (bit-identical codes); its mapper checkpoints now also store the layer indices, and checkpoints without them are still read. S1 keeps its own transform, whose float64 statistics differ from the shared one in the last bits
- `abstraction/data/codes.py`: a transform without layer indices (Q1 checkpoints written before this change) applies to all layers
- `methods/q1/data.py` removed; its contents are in `abstraction/pipeline/data.py` and `abstraction/data/codes.py`

## [0.5.0] - 2026-11-13

Tagged `f1-v0.1.0` before the 2026-12-11 renumbering. F1, branch `f1-feature`.

### Added
- F1: mapping from audio codes to DINOv2 features, nearest-painting retrieval, staged diagnosis, evaluation with pixel-based feature sets

## [0.4.0] - 2026-11-13

Tagged `q1-v0.1.0` before the 2026-12-11 renumbering. Q1, branch `q1-structure`.

### Added
- Q1: vector-latent VAE, sampleability gate, audio-code transforms (standardised, whitened), Stage 0 diagnostics D1 to D3, PCA-alignment and retrieval baselines, mapping trained with feature-space and latent sliced Wasserstein, distance-correlation and neighbour-distribution losses, variants `no_local`, `no_global`, `no_feat` and `shuffled`, evaluation, seed-agreement script, method description in `methods/q1/README.md`
- `--code` option; Kaggle jobs for the KL-weight sweep, the code swap and the standardised code

## [0.3.0] - 2026-11-13

Tagged `s1-v0.1.0` before the 2026-12-11 renumbering. S1, branch `s1-structure`.

### Added
- S1: spatial VAE (GroupNorm, residual blocks), mapping trained with latent sliced Wasserstein and distance-correlation losses, variants `s1`, `s0`, `s1_cycle` and `shuffled`, evaluation script, method description in `methods/s1/README.md`
- `--code` option: mean, standardised or whitened audio code

## [0.2.4] - 2026-11-13

Tagged `base-v0.1.0` before the 2026-12-11 renumbering. Shared foundation, branch `base`.

### Added
- Frozen encoders: MERT-v1-95M (per-layer, time-averaged) and DINOv2 ViT-S/14 (differentiable with respect to the image)
- Audio windowing, hash-based train/val/test splits, embedding shards, extraction scripts
- Losses: distance-correlation, sliced Wasserstein
- Metrics: Mantel test with permutation p-value, kNN overlap, retrieval accuracy, Frechet distance, kernel distance, participation ratio
- Run log: one directory per run with config, git commit, seed and metrics
- `scripts/build_art_set.py`: art collection from WikiArt style folders with a manifest
- `scripts/kaggle/`: job launcher, kernel runner and the feature-extraction job for Kaggle
- Run tag in run directory names (`system.tag`)
- `abstraction/data/codes.py`: mean, standardised and whitened audio-code transforms, optionally over a subset of MERT layers
- `docs/run_log.md`: record of every run on real data
- `docs/roadmap.md`: phases and identifiers
- `scripts/results.py`: one table of all evaluated runs of all methods (`docs/results.md`, `docs/results.csv`) and agreement between runs
- `scripts/smoke.py`: smoke pipeline of every method on a branch

## [0.2.3] - 2026-11-13

Tagged `v0.4.1` before the 2026-12-11 renumbering.

### Added
- `CITATION.cff`
- README: status of the experiments (qualitative), versioning scheme, authors, licence statement


## [0.2.2] - 2026-11-10

Tagged `v0.4.0` before the 2026-12-11 renumbering.

Cleanup after the 2026-11 audit. Removed code remains in the git history (last commit before the cleanup: `ff46080`).

### Removed: text-supervised or label-supervised models (violate the training constraints)
- `abstraction/audio/clap.py`, `preprocessing/extract_clap_features.py`
- `approaches/01_conditioned_autoencoder/` (CLAP-conditioned decoder; VGG16 style loss)
- `approaches/02_latent_diffusion_clap/` (CLAP conditioning; `make_pairs.py` built pseudo-pairs from 16 mood words through CLAP and OpenCLIP text encoders)
- `approaches/04_temporal_video/` (depends on approach 02)
- `abstraction/pipelines/latent_diffusion.py`, `app.py`, `run_overnight.ps1`, `NEXT_STEPS.md`
- `evaluation/clip_alignment.py`, `evaluation/retrieval.py` (CLAP and CLIP), `evaluation/fid.py` (Inception), `evaluation/lpips_diversity.py` (LPIPS)
- `abstraction/models/vae_codec.py` (wrapper for the Stable Diffusion VAE, which is trained with LPIPS on a text-image corpus)
- `ConditionedImageVAE`, `ClapImageDataset`, `LatentDataset`
- `visualization/visualize_latent_space.py` (CLAP embeddings)

### Removed: defects
- `abstraction/models/scheduler.py`: `DDPMScheduler.step` applied the one-step posterior while sampling on a strided subset of the timesteps
- `approaches/03_byol_a_encoder/eval_encoder.py`: genre labels read from folder names; FMA-small folders are numbered
- `abstraction/audio/features.py`, `preprocessing/extract_audio_features.py`, `AudioFeatureDataset`: six 5 s segments averaged frame by frame; per-file normalisation
- `evaluation/reconstruction.py`, `scratch/`: depended on removed code or on files that are not in the repository
- `legacy/` (v0.1): the mapping network was trained with MSE between audio and image latents paired by dataset index (random pairing); the inference scripts require an `ImageVAE` definition that is no longer in the code

### Removed: simulated or stale artefacts
- `legacy/visualization/plot_loss_curves.py`, `plot_cycle_consistency.py`, `plot_image_evolution.py`: the plotted values were generated in the script, not logged from training
- Figures in `visualization/` produced by those scripts (`fid_scores.png`, `cycle_consistency.png`, `image_evolution.png`, three loss-curve figures) and `latent_space_distribution.png`
- `tmodels/` (v0.1 checkpoints that cannot be loaded with the current model definitions; reconstruction images)
- `evaluation/results/vae_reconstruction_test.png`

### Changed
- `README.md` rewritten to state the actual status
- Dependencies reduced to those used by the remaining code
- Placeholder author email removed from `pyproject.toml`

## [0.2.1] — 2026-06-11

Tagged `v0.3.0` before the 2026-12-11 renumbering.

Foundation restructure: modular core package + one subdirectory per approach.

### Added
- `abstraction/` shared core package (models, audio encoders, datasets, pipelines, utils) — `pip install -e .`
- `approaches/01_conditioned_autoencoder/` — stamp the VAE approach complete with CLAP conditioning
- `approaches/02_latent_diffusion_clap/` — latent diffusion + CLAP + classifier-free guidance (primary)
- `approaches/03_byol_a_encoder/` — self-supervised BYOL-A encoder ablation vs CLAP
- `approaches/04_temporal_video/` — per-segment generation + latent interpolation music video
- Evaluation suite: FID, CLAP↔CLIP alignment, LPIPS diversity, retrieval metrics
- Two-layer config (`configs/base.yaml` + per-approach `config.yaml`)
- `CHANGELOG.md`, `NEXT_STEPS.md`, `datasets/README.md`, per-approach READMEs

### Changed
- Dependencies completed (`diffusers`, `transformers`, `wandb`, `laion-clap`, etc. now declared)
- wandb runs grouped per approach with timestamped names
- All `torch.load` calls use `weights_only=True`

### Fixed
- `ImageVAE(latent_dim=...)` constructor mismatch crashing 5 scripts
- Inference flattened spatial latents before the Conv2d decoder (crash)
- `ConditionalUNet.forward` computed a dead path twice per step
- Hardcoded `D:\musicc\` paths and stale comments

### Archived
- v0.1 mapping-network pipeline and legacy CLI scripts moved to `legacy/` (see `legacy/README.md`)

## [0.2.0] — earlier

Tagged `v0.2.0-latent-diffusion` before the 2026-12-11 renumbering.

- Codebase foundation, wandb tracking, latent diffusion pipeline with CLAP conditioning, parallel training scripts.

## [0.1.0] - 2025-04-22

- First mapping network between audio and image latents. Archived in 0.2.1 and removed in 0.2.2: its mapping was trained on random audio–image pairs (pairing by dataset index).
