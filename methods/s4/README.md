# S4: natural audio-visual statistics

S4 takes the relation between sound and image from a model that was pretrained on video (audio track and frames of the same clip) without text or labels. The model is CAV-MAE-Scale++ (Gong et al., ICLR 2023), checkpoint `audio_model.21.pth`, used frozen. Encoder code: `abstraction/encoders/cav_mae.py`.

## Status (2026-12-05)

- Probe and D-S4 run on real data (run log 2026-11-18 and 2026-11-19).
- S4 bridge (`bridge.py`) trained through the G-GAN on Kaggle (run log "2026-11-22 — S4 bridge through the G-GAN"): CAV-MAE can be steered (median rank of the own track 136 against 373 for the shuffled control) but the effect is weak and distance structure is lost (r 0.06). Its term was also tested as a weak anchor on Q1 (`q1_anchor`, run log 2026-11-22) and used to choose orientations by reflection (`reflect_anchor.py`, run log 2026-11-25).
- `bridge.py` takes any generator through `--generator` (default `gan`), but S4 as a stand-alone bridge has so far run only through the G-GAN. Runs through the VAE generators do not fit the 4 GB laptop GPU and are on the Kaggle list; a longer S4 run with its shuffled control through the improved G-GAN is queued on the laptop. Exact checkpoint and resume (`--resume`, `--checkpoint-every`; `abstraction/utils/resume.py`) were added on 2026-12-04; `--hours` now stops and saves a checkpoint that a later session resumes.
- All runs and numbers: [docs/run_log.md on `base`](https://github.com/weblaze/minor/blob/base/docs/run_log.md).

## Stages

| Stage | Output |
|---|---|
| `extract.py` | CAV-MAE embeddings of every track (one per window) and of every painting, in `cav_mae.embeddings` |
| `probe.py` | `results.json`: agreement of CAV-MAE with MERT and with DINOv2, statistics of the track-painting similarity, S4 as a retrieval bridge, and scores of painting assignments made by other methods (D-S4) |
| `d_s4.py` | D-S4: CAV-MAE scores the orientations of a set of F1 mappings (z against random re-assignments, per principal axis) |
| `bridge.py` | S4 bridge: mapper trained so that CAV-MAE pairs each generated image with its own sound among the batch (InfoNCE), plus latent and DINOv2-feature SWD; variants `s4`, `shuffled`, `q1_anchor` (Q1 loss plus `--w-av` times the CAV-MAE term); writes `mapper.pt` in the S1 format |
| `bridge_identify.py` | Does CAV-MAE pair each test image with its own track among all test tracks (top1, top10, median rank) |
| `reflect_anchor.py` | B-anchor by code reflection: picks the orientation of a trained drawing mapper along the leading code axes with CAV-MAE, on validation tracks |

```bash
python scripts/run.py s4 extract --source datasets/fma_small --checkpoint models/cav_mae/audio_model.21.pth
python scripts/run.py s4 probe --assignments "runs/f1_eval_*/features.npz"
python scripts/kaggle/launch.py push scripts/kaggle/jobs/s4_probe.yaml
python scripts/run.py s4 bridge --vae <gan run>/generator.pt --checkpoint models/cav_mae/audio_model.21.pth
python scripts/run.py s4 bridge_identify --vae <gan run>/generator.pt --run runs/<s4 bridge run>
```

`extract.py` needs `torchaudio` (filterbank) and the audio files; both are available on Kaggle. `probe.py` needs only the embeddings, the MERT embeddings and the DINOv2 features of the art set, and runs on a CPU.

## Inputs to the model

- Audio: the windows of the MERT extraction (three contiguous 10 s windows from the centre of the track), 16 kHz, 128-bin filterbank with the settings of the CAV-MAE repository, padded from 998 to 1024 frames, normalised with mean -5.081 and standard deviation 4.4849.
- Images: shorter side scaled to 224, centre crop, ImageNet normalisation. Paintings that are not square lose their margins; DINOv2 features of the other methods are computed on the whole painting scaled to a square.
- Embedding: mean over the tokens after the joint layers, as in the retrieval evaluation of the CAV-MAE repository. A track is the mean of its window embeddings.

## Reading the probe

- `encoder_agreement`: whether CAV-MAE orders the test tracks as MERT does and the test paintings as DINOv2 does.
- `cross_modal.variance_shares`: the share of the variance of the similarity matrix that belongs to the track alone, to the painting alone, and to the pair. Only the pair share can relate particular tracks to particular paintings.
- `cross_modal.window_consistency`: whether the pair part of the similarity is a property of the track (two windows of one track agree) or noise.
- `painting`, `painting_centred`: each test track receives its most similar training painting; scored like the `painting` block of F1.
- `d_s4`: for an assignment of paintings to tracks by another method, the mean similarity of the assigned pairs against random re-assignments of the same paintings (`z`, `p_greater`). Two assignments of opposite orientation can be compared by this score.

The model was pretrained on general video (AudioSet and VGGSound clips). Abstract paintings and studio music are far from that material; the probe measures whether its similarity carries any usable signal for them before a bridge is built on it.
