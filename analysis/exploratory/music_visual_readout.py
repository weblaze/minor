"""What a system "sees music as": simple visual properties of each test image against audio properties of its track.

Evaluation only (CPU). For every listed eval run with 789 saved images:
  - image properties (brightness, saturation, warmth, colourfulness, colour count, edges, high frequencies,
    compressed size, flat share, contrast) and a complexity composite;
  - audio properties from FMA's features.csv / echonest.csv, genre, and the first PCs of the MERT code;
  - Spearman rho of every image x audio pair, with a max-statistic permutation threshold (track pairing shuffled);
  - cross-validated ridge R2 of each image property from all audio properties, against the same permutation null;
  - the complexity check: image complexity against musical density;
  - per-genre means of every image property, and "ladders" (images of 8 tracks at rising audio quantiles).
Outputs go to --out (JSON summary, CSVs, ladder PNGs).
"""
import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict

GH = Path(__file__).resolve().parents[4]
P = GH / "minor-worktrees/wt-pipe/runs"
K = GH / "minor/runs/kaggle"
FMA = GH / "minor/datasets/fma_metadata_dl/fma_metadata"
GENRES = GH / "minor/datasets/fma_genres.csv"

SYSTEMS = [  # (name, eval run, control name or None)
    ("S3 spatial VAE", P / "s1_eval_s3_struct_svaeL48_seed0_20261130T185010Z", "S3 spatial VAE ctrl"),
    ("S3 spatial VAE ctrl", P / "s1_eval_shuffled_shufsvaeL48_seed0_20261204T171440Z", None),
    ("S3 vector VAE", P / "s1_eval_s3_struct_vvaeL48_seed0_20261201T022319Z", "S3 vector VAE ctrl"),
    ("S3 vector VAE ctrl", P / "s1_eval_shuffled_shufvvaeL48_seed0_20261205T025106Z", None),
    ("Q1 spatial VAE", P / "q1_eval_q1_q1svaed30_seed0_20261205T141952Z", "Q1 spatial VAE ctrl"),
    ("Q1 spatial VAE ctrl", P / "q1_eval_shuffled_q1shufsvaed30_seed0_20261205T200031Z", None),
    ("Q1 vector VAE", P / "q1_eval_q1_q1vvaed30_seed0_20261205T054255Z", "Q1 vector VAE ctrl"),
    ("Q1 vector VAE ctrl", P / "q1_eval_shuffled_q1shufvvaed30_seed0_20261205T112750Z", None),
    ("S0 spatial VAE", P / "s1_eval_s0_s0svae_seed0_20261206T180656Z", "S0 spatial VAE ctrl"),
    ("S0 spatial VAE ctrl", P / "s1_eval_s0_shuffled_s0shufsvae_seed0_20261207T020351Z", None),
    ("S0 vector VAE", P / "s1_eval_s0_s0vvae_seed0_20261207T101733Z", "S0 vector VAE ctrl"),
    ("S0 vector VAE ctrl", P / "s1_eval_s0_shuffled_s0shufvvae_seed0_20261207T184603Z", None),
    ("S3 G-GAN b64", P / "kaggle/abstraction-kaggle-week-1128/runs/s1_eval_s3_struct_k64L48_seed0_20261128T221555Z", "S3 G-GAN ctrl b32"),
    ("S3 G-GAN ctrl b32", P / "s1_eval_shuffled_lapshufd30_seed0_20261124T230723Z", None),
    ("S3 G-GAN clu4", K / "abstraction-ganclu4-pair/runs/s1_eval_s3_struct_ganclu4_seed0_20261208T031434Z", "S3 G-GAN clu4 ctrl+struct"),
    ("S3 G-GAN clu4 ctrl+struct", K / "abstraction-ganclu4-pair/runs/s1_eval_shuffled_shufstructganclu4_seed0_20261208T033618Z", None),
    ("S0 G-GAN", P / "s1_eval_s0_s0g2_seed0_20261202T195917Z", None),
    ("S1 G-GAN", P / "s1_eval_s1_s1g2_seed0_20261203T084715Z", None),
    ("Q1 G-Diff", K / "abstraction-gdiff-grid-s4/runs/q1_eval_q1_gdoq1d30_seed0_20261206T233637Z", None),
]

AUDIO_COLS = {  # features.csv (feature, statistic) -> name
    ("rmse", "mean"): "loudness", ("rmse", "std"): "dynamics", ("spectral_centroid", "mean"): "spectral brightness",
    ("spectral_bandwidth", "mean"): "bandwidth", ("spectral_rolloff", "mean"): "rolloff", ("zcr", "mean"): "noisiness",
}
ECHO = ["tempo", "energy", "danceability", "acousticness", "instrumentalness", "valence"]
IMG = ["brightness", "saturation", "warmth", "colourfulness", "colour count", "edge density", "high frequencies",
       "compressed size", "flat share", "contrast"]


def image_props(path):
    a = np.asarray(Image.open(path).convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    L = 0.299 * r + 0.587 * g + 0.114 * b
    mx, mn = a.max(-1), a.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    rg, yb = r - g, 0.5 * (r + g) - b
    colourful = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    q = (a * 3.999).astype(np.int32)
    codes = q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2]
    counts = np.bincount(codes.ravel(), minlength=64)
    ncol = int((counts >= 0.005 * codes.size).sum())
    sx, sy = ndimage.sobel(L, 0), ndimage.sobel(L, 1)
    edges = float((np.hypot(sx, sy) > 0.4).mean())
    F = np.abs(np.fft.fftshift(np.fft.fft2(L - L.mean()))) ** 2
    yy, xx = np.mgrid[-64:64, -64:64]
    hf = float(F[np.hypot(yy, xx) > 16].sum() / max(F.sum(), 1e-9))
    comp = len(zlib.compress((a * 255).astype(np.uint8).tobytes(), 6)) / a.size
    blocks = L.reshape(16, 8, 16, 8).std(axis=(1, 3))
    flat = float((blocks < 0.02).mean())
    return [L.mean(), sat.mean(), (r - b).mean(), colourful, ncol, edges, hf, comp, flat, L.std()]


def load_audio(track_ids, codes):
    cache = GH / "minor/datasets/fma_metadata_dl/audio_props_small.csv"
    if cache.exists():
        A = pd.read_csv(cache, index_col=0)
    else:
        f = pd.read_csv(FMA / "features.csv", header=[0, 1, 2], index_col=0)
        cols = {}
        for (feat, stat), name in AUDIO_COLS.items():
            cols[name] = f[feat][stat].mean(axis=1)
        cols["spectral contrast"] = f["spectral_contrast"]["mean"].mean(axis=1)
        cols["tonal change"] = f["tonnetz"]["std"].mean(axis=1)
        A = pd.DataFrame(cols)
        e = pd.read_csv(FMA / "echonest.csv", header=[0, 1, 2], index_col=0)["echonest"]["audio_features"]
        A = A.join(e[ECHO], how="left")
        g = pd.read_csv(GENRES)
        gid = g.columns[0]
        A = A.join(g.set_index(gid)[[c for c in g.columns if "genre" in c][0]].rename("genre"), how="left")
        A.index = A.index.astype(int)
        A = A[A["genre"].notna()]
        A.to_csv(cache)
    ids = np.array([int(t) for t in track_ids])
    A = A.reindex(ids)
    pcs = PCA(5, random_state=0).fit_transform(codes)
    for i in range(5):
        A[f"music code PC{i + 1}"] = pcs[:, i]
    return A


def spearman_matrix(X, Y):
    Xr = np.apply_along_axis(rankdata, 0, X)
    Yr = np.apply_along_axis(rankdata, 0, Y)
    Xr = (Xr - Xr.mean(0)) / Xr.std(0)
    Yr = (Yr - Yr.mean(0)) / Yr.std(0)
    return Xr.T @ Yr / len(X)


def ridge_r2(Xa, Y, seed=0):
    kf = KFold(5, shuffle=True, random_state=seed)
    out = []
    for j in range(Y.shape[1]):
        y = Y[:, j]
        pred = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 3, 12)), Xa, y, cv=kf)
        out.append(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return np.array(out)


def zs(v):
    return (v - np.nanmean(v)) / np.nanstd(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(GH / "minor/runs/analysis/music_visual_readout_20261208"))
    ap.add_argument("--perms", type=int, default=200)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "ladders").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    summary, rows_rho, rows_r2, genre_rows = {}, [], [], []

    for name, run, ctrl in SYSTEMS:
        d = np.load(run / "features.npz")
        tids = [str(t) for t in d["track_ids"]]
        imgs = run / "images"
        keep = [i for i, t in enumerate(tids) if (imgs / f"{t}.png").exists()]
        tids = [tids[i] for i in keep]
        codes = d["audio_codes"][keep]
        I = np.array([image_props(imgs / f"{t}.png") for t in tids], dtype=np.float64)
        A = load_audio(tids, codes)
        num = [c for c in A.columns if c != "genre"]
        full = [c for c in num if A[c].notna().all()]
        Xa = np.column_stack([zs(A[c].to_numpy(float)) for c in full] +
                             [pd.get_dummies(A["genre"]).to_numpy(float)])
        Ia = np.column_stack([zs(I[:, j]) for j in range(I.shape[1])])

        rho = spearman_matrix(Ia, A[full].to_numpy(float))
        null_max = []
        for _ in range(args.perms):
            p = rng.permutation(len(Ia))
            null_max.append(np.abs(spearman_matrix(Ia[p], A[full].to_numpy(float))).max())
        thr = float(np.quantile(null_max, 0.95))
        r2 = ridge_r2(Xa, Ia)
        r2_null = np.array([ridge_r2(Xa[rng.permutation(len(Xa))], Ia, seed=k) for k in range(10)])
        r2_thr = np.quantile(r2_null, 0.95, axis=0)

        complexity = zs(Ia[:, IMG.index("edge density")]) + zs(Ia[:, IMG.index("compressed size")]) + \
            zs(Ia[:, IMG.index("colour count")]) - zs(Ia[:, IMG.index("flat share")])
        density = zs(A["loudness"].to_numpy(float)) + zs(A["noisiness"].to_numpy(float)) + \
            zs(A["spectral contrast"].to_numpy(float)) + zs(A["spectral brightness"].to_numpy(float))
        crho = float(spearman_matrix(complexity[:, None], density[:, None])[0, 0])
        cnull = [abs(spearman_matrix(complexity[rng.permutation(len(density))][:, None], density[:, None])[0, 0]) for _ in range(args.perms)]

        sig = [(IMG[i], full[j], round(float(rho[i, j]), 3)) for i in range(len(IMG)) for j in range(len(full)) if abs(rho[i, j]) > thr]
        sig.sort(key=lambda t: -abs(t[2]))
        summary[name] = {
            "run": run.name, "n": len(tids), "control": ctrl,
            "max_abs_rho": round(float(np.abs(rho).max()), 3), "rho_threshold_95": round(thr, 3),
            "n_significant_pairs": len(sig), "top_pairs": sig[:12],
            "mean_r2": round(float(r2.mean()), 4), "r2": dict(zip(IMG, np.round(r2, 3).tolist())),
            "r2_above_null": [IMG[j] for j in range(len(IMG)) if r2[j] > r2_thr[j]],
            "complexity_vs_density_rho": round(crho, 3), "complexity_null_95": round(float(np.quantile(cnull, 0.95)), 3),
        }
        for i in range(len(IMG)):
            for j, c in enumerate(full):
                rows_rho.append({"system": name, "image": IMG[i], "audio": c, "rho": rho[i, j]})
            rows_r2.append({"system": name, "image": IMG[i], "r2": r2[i], "null95": r2_thr[i]})
        gdf = pd.DataFrame(I, columns=IMG)
        gdf["genre"] = A["genre"].to_numpy()
        for g, sub in gdf.groupby("genre"):
            genre_rows.append({"system": name, "genre": g, "n": len(sub), **sub[IMG].mean().round(4).to_dict()})

        for prop in ("loudness", "spectral brightness", "noisiness"):
            v = A[prop].to_numpy(float)
            order = np.argsort(v)
            picks = [order[int(q * (len(order) - 1))] for q in np.linspace(0.02, 0.98, 8)]
            strip = Image.new("RGB", (8 * 130 + 2, 132), "black")
            for k, i in enumerate(picks):
                strip.paste(Image.open(imgs / f"{tids[i]}.png").convert("RGB").resize((128, 128)), (2 + 130 * k, 2))
            strip.save(out / "ladders" / f"{name.replace(' ', '_').replace('+', 'p')}__{prop.replace(' ', '_')}.png")
        print(f"{name}: n {len(tids)}, sig pairs {len(sig)} (thr {thr:.3f}), mean R2 {r2.mean():.3f}, "
              f"complexity~density {crho:+.3f}", flush=True)

    pd.DataFrame(rows_rho).to_csv(out / "rho.csv", index=False)
    pd.DataFrame(rows_r2).to_csv(out / "r2.csv", index=False)
    pd.DataFrame(genre_rows).to_csv(out / "genre_means.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
