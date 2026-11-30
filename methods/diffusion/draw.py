"""Picker to drawer: the drawer (G-Diff conditioned on DINOv2, `train_diffusion.py --condition dinov2`) draws what
a picker describes for each test track, so the picker's choice becomes a new image instead of an existing painting.

Descriptions (`--picks`):
  F1   targets.npz of `methods/gan/teacher_targets.py`: the F1 output of every window; a track's description is
       the mean over its windows
  S2   features_<code>.npz of `methods/s2/match.py`: the DINOv2 feature of the training painting matched to
       each test track
Each track gets one image from fixed noise (seed) and its unit-length description, with classifier-free guidance
(`--guidance`, default the drawer's).

Scores on the test tracks (cosine distances; r = Pearson correlation of the upper triangles of the audio and
image distance matrices, as quick_scores):
  description   DINOv2 cosine of each image to its own description, and to another track's (reference)
  r             audio codes against: the descriptions (the picker itself), the DINOv2 features of the images,
                and the DINO v1 features of the images (a reader the drawer was not conditioned on; DINOv2
                is the drawer's own conditioning space and can overstate r); Mantel p for the image features
  realism       Frechet distance of the images' DINOv2 features to the test paintings
  repetition    twin share (nearest other image above 0.8 / 0.9 DINOv2 cosine); copying: share of images whose
                nearest training painting is above 0.9 / 0.95, with the test paintings as reference
Writes results.json, grid.png (first 64 tracks) and images/<track id>.png.

Usage:
  python methods/diffusion/draw.py --drawer <drawer run>/generator.pt --picks <dir>/targets.npz [--guidance 2]
  python methods/diffusion/draw.py --drawer <drawer run>/generator.pt --picks <s2 run>/features_standardised.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from abstraction.data.splits import split_of
from abstraction.generators.diffusion import load_autoencoder
from abstraction.metrics.distribution import frechet_distance
from abstraction.metrics.structure import distance_matrix, mantel
from abstraction.models.diffusion import LatentUNet, flow_sample
from abstraction.pipeline.data import codes_of, load_layers
from abstraction.pipeline.features import build_dino
from abstraction.pipeline.scores import correlation
from abstraction.utils.config import load_config
from abstraction.utils.runlog import RunLog, set_seed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "s3"))
from second_reader import DinoV1  # noqa: E402
from train_diffusion import copy_share, twin_share  # noqa: E402


def load_art(config):
    """DINOv2 features of every painting from the cache of methods/f1 (names, features, split per painting)."""
    with np.load(Path(config["paths"]["dino_art_features"]) / f"cls_{config['dino']['size']}.npz") as data:
        names, features = data["names"], data["features"]
    val, test = config["split"]["val_percent"], config["split"]["test_percent"]
    return names, features, np.array([split_of(name, val, test) for name in names])


def descriptions(path, config):
    """(picker, test track ids, descriptions (n, 384), audio codes (n, d))."""
    data = np.load(path)
    if "dinov2" in data:
        splits = data["splits"]
        test = splits == "test"
        desc = data["dinov2"][test].astype(np.float32).mean(axis=1)
        ids, layers, layer_splits = load_layers(config)
        assert (ids == data["ids"]).all(), "targets.npz and the MERT shards list different tracks"
        code = config["audio_code"]
        codes, _ = codes_of(layers, layer_splits, code["variant"], code["whiten_dim"], code["layers"])
        return "f1", data["ids"][test], desc, codes[test].mean(axis=1)
    return "s2", data["track_ids"], data["painting_features"].astype(np.float32), data["audio_codes"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drawer", required=True, help="generator.pt of train_diffusion.py --condition dinov2")
    parser.add_argument("--picks", required=True, help="F1 targets.npz or S2 features_<code>.npz")
    parser.add_argument("--guidance", type=float, default=None)
    parser.add_argument("--sample-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--permutations", type=int, default=999)
    args = parser.parse_args()
    config = load_config(str(ROOT / "f1" / "config.yaml"))
    config["system"]["seed"] = args.seed
    if args.tag:
        config["system"]["tag"] = args.tag
    device = torch.device(config["system"]["device"] if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    state = torch.load(args.drawer, map_location=device, weights_only=True)
    if not state.get("cond_dim"):
        raise SystemExit(f"{args.drawer} is not a drawer (unconditional G-Diff)")
    shape = tuple(state["latent_shape"])
    model = LatentUNet(shape[0], state["base_channels"], tuple(state["mults"]), state["blocks"], state["heads"],
                       cond_dim=state["cond_dim"]).to(device).eval()
    model.load_state_dict(state["model"])
    autoencoder = load_autoencoder(state["autoencoder"], args.drawer, device)
    mean, std = state["latent_mean"].to(device), state["latent_std"].to(device)
    guidance = args.guidance if args.guidance is not None else state["guidance"]
    steps = args.sample_steps or state["sample_steps"]
    if state.get("dino") and dict(state["dino"]) != dict(config["dino"]):
        raise SystemExit(f"drawer trained on DINOv2 {state['dino']}, the pickers use {config['dino']}")

    picker, ids, desc, codes = descriptions(args.picks, config)
    config["run"] = {"drawer": args.drawer, "picks": args.picks, "picker": picker, "guidance": guidance,
                     "sample_steps": steps}
    log = RunLog(config["paths"]["runs_dir"], f"draw_{picker}", config, args.seed)
    (log.dir / "images").mkdir()

    dino, dino_v1 = build_dino(config, device, False), DinoV1(device)
    cond = F.normalize(torch.from_numpy(desc), dim=1).to(device)
    noise = torch.randn(len(cond), *shape, generator=torch.Generator().manual_seed(args.seed)).to(device)
    feats, feats_v1, grid = [], [], []
    with torch.no_grad():
        for start in range(0, len(cond), 32):
            c = cond[start:start + 32]
            z = flow_sample(model, noise[start:start + 32], steps, c, guidance)
            images = autoencoder.decode(z * std + mean).float()
            feats.append(dino(images).float().cpu())
            feats_v1.append(dino_v1(images).float().cpu())
            for track_id, image in zip(ids[start:start + 32], images):
                save_image(image * 0.5 + 0.5, log.dir / "images" / f"{track_id}.png")
            if len(grid) < 64:
                grid.extend(images[:64 - len(grid)].cpu())
    save_image(torch.stack(grid) * 0.5 + 0.5, log.dir / "grid.png", nrow=8)
    feats, feats_v1 = torch.cat(feats).numpy(), torch.cat(feats_v1).numpy()

    drawn = F.normalize(torch.from_numpy(feats), dim=1)
    asked = cond.cpu()
    other = asked[torch.randperm(len(asked), generator=torch.Generator().manual_seed(args.seed))]
    names, art, art_splits = load_art(config)
    d_audio = distance_matrix(codes)
    r_image, p_image = mantel(d_audio, distance_matrix(feats), "pearson", args.permutations, args.seed)
    results = {
        "picker": picker, "n_tracks": len(ids), "guidance": guidance, "sample_steps": steps,
        "description_cosine": float((drawn * asked).sum(1).mean()),
        "description_cosine_other": float((drawn * other).sum(1).mean()),
        "r_description": correlation(d_audio, distance_matrix(desc)),
        "r_image_dinov2": r_image, "r_image_dinov2_p": p_image,
        "r_image_dino_v1": correlation(d_audio, distance_matrix(feats_v1)),
        "frechet_distance": frechet_distance(feats, art[art_splits == "test"]),
        "twin_share": twin_share(feats), "copy_share": copy_share(feats, art[art_splits == "train"]),
        "copy_share_test_art": copy_share(art[art_splits == "test"], art[art_splits == "train"]),
    }
    log.save_json("results.json", results)
    print(results)
    print(f"run directory: {log.dir}")


if __name__ == "__main__":
    main()
