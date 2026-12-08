"""Teacher targets (the targets.npz of teacher_targets.py) from the S2 pool assignment of pool_teach.py.

The pool teacher regressed generator latents, which memorises (kill review 2026-12-08). The fix named on
2026-11-25: train through the generator with the assigned image's features as fixed targets, i.e. teach.py with
these targets. Every training track gets its assigned pool image (assignment.npz: picks into latents/features):

  dinov2   the pool image's DINOv2 feature, stored by pool_teach.py
  dino_v1  the pool image's DINO v1 feature, computed here by decoding its latent with the same generator

The same target is used for every window of the track. Only training tracks are assigned, so the file holds only
those; run teach.py with --skip-test-eval (its test block compares against F1 picks).

Usage:
  python methods/gan/pool_targets.py --assignment <pool_teach run>/assignment.npz --vae <gan run>/generator.pt --out <dir>
"""
from pathlib import Path
import sys

import numpy as np
import torch

from abstraction.generators import load_generator
from abstraction.pipeline import cli

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "s3"))
from common import base_parser, load_codes  # noqa: E402
from second_reader import DinoV1  # noqa: E402

def main():
    parser = base_parser(__doc__)
    parser.add_argument("--assignment", required=True)
    parser.add_argument("--vae", required=True, help="the generator of the pool")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    config, device = cli.setup(args)

    with np.load(args.assignment) as data:
        ids, picks = data["track_ids"], data["picks"]
        latents, features = data["latents"], data["features"]
    train_ids, codes = load_codes(config, "train")
    missing = set(map(str, train_ids)) - set(map(str, ids))
    if missing:
        raise SystemExit(f"{len(missing)} training tracks have no assigned image")
    n_windows = codes.shape[1]

    generator = load_generator("gan", args.vae, config, device)
    dino_v1 = DinoV1(device)
    v1 = []
    with torch.no_grad():
        for start in range(0, len(picks), 64):
            z = torch.from_numpy(latents[picks[start:start + 64]]).to(device)
            v1.append(dino_v1(generator.decode(z).float()).float().cpu())
    v1 = torch.cat(v1).numpy()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "targets.npz", ids=ids.astype(str), splits=np.array(["train"] * len(ids)),
             dinov2=np.repeat(features[picks][:, None], n_windows, 1).astype(np.float16),
             dino_v1=np.repeat(v1[:, None], n_windows, 1).astype(np.float16),
             pick=np.zeros((len(ids), n_windows), dtype=np.int64),
             pick_cos=np.zeros((len(ids), n_windows), dtype=np.float32), train_names=np.array([""]))
    print(f"wrote {out / 'targets.npz'}: {len(ids)} tracks, {n_windows} windows")


if __name__ == "__main__":
    main()
