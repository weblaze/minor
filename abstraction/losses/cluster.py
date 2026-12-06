"""Soft B-cluster: a per-group distribution term in place of the single global feature term.

The training tracks (mean audio code) and the training paintings (DINOv2 features) are each split into k groups by
k-means on unit vectors. Audio groups are paired one-to-one with art groups by the permutation that best matches the
two sets of centroid cosine distances, weighted by group sizes (Gromov-Wasserstein restricted to permutations, solved
exactly by enumeration, so k is kept small). The two spaces are never compared directly, so the pairing uses no shared
space and no labels. During training each image's audio group is the nearest audio centroid of its window code, and the
term is the size-weighted mean over the batch's groups of the sliced Wasserstein distance between the group's image
features and features of its paired art group. Unlike hard B-cluster nothing is restricted: an image may land anywhere,
but each group of images is asked to spread like its paired art group, which forbids collapse inside a region.

`random_pairing` replaces the matched pairing by a random permutation (control: does the pairing matter?).
"""
from itertools import permutations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

from .distribution import sliced_wasserstein


def _unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _cosine_distances(x):
    return 1.0 - x @ x.T


def match_groups(audio_centres, art_centres, audio_sizes, art_sizes):
    """Permutation p (audio group i -> art group p[i]) minimising sum_ij w_i w_j (D_a[i,j] - D_b[p_i,p_j])^2."""
    d_a, d_b = _cosine_distances(audio_centres), _cosine_distances(art_centres)
    w = audio_sizes / audio_sizes.sum()
    best, best_cost = None, np.inf
    for p in permutations(range(len(w))):
        p = np.array(p)
        cost = float((np.outer(w, w) * (d_a - d_b[np.ix_(p, p)]) ** 2).sum())
        if cost < best_cost:
            best, best_cost = p, cost
    return best, best_cost


class GroupPrior:
    def __init__(self, track_codes, art_features, k, seed, device, random_pairing=False):
        if k > 8:
            raise ValueError("soft B-cluster pairs groups by enumeration; use k <= 8")
        audio = _unit(np.asarray(track_codes, dtype=np.float64))
        art = _unit(np.asarray(art_features, dtype=np.float64))
        audio_model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(audio)
        art_model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(art)
        audio_sizes = np.bincount(audio_model.labels_, minlength=k).astype(float)
        art_sizes = np.bincount(art_model.labels_, minlength=k).astype(float)
        pairing, cost = match_groups(_unit(audio_model.cluster_centers_), _unit(art_model.cluster_centers_),
                                     audio_sizes, art_sizes)
        if random_pairing:
            pairing = np.random.default_rng(seed).permutation(k)
        self.k, self.pairing, self.cost = k, pairing, cost
        self.audio_sizes, self.art_sizes = audio_sizes.tolist(), art_sizes.tolist()
        self.audio_centres = torch.as_tensor(_unit(audio_model.cluster_centers_), dtype=torch.float32, device=device)
        labels = torch.as_tensor(art_model.labels_, device=device)
        self.art_index = [torch.nonzero(labels == g).squeeze(1) for g in range(k)]

    def summary(self):
        return {"k": self.k, "pairing": self.pairing.tolist(), "pairing_cost": self.cost,
                "audio_group_sizes": self.audio_sizes, "art_group_sizes": self.art_sizes}

    def groups_of(self, codes):
        return (F.normalize(codes.float(), dim=1) @ self.audio_centres.T).argmax(1)

    def loss(self, codes, features, real_features, n_real, n_projections, generator):
        """Size-weighted mean over the batch's audio groups (two images or more) of the SWD to the paired art group."""
        groups = self.groups_of(codes)
        total, weight = features.new_zeros(()), 0
        for g in groups.unique().tolist():
            members = groups == g
            n = int(members.sum())
            if n < 2:
                continue
            pool = self.art_index[self.pairing[g]]
            pick = pool[torch.randint(len(pool), (n_real,), generator=generator).to(pool.device)]
            total = total + n * sliced_wasserstein(features[members], real_features[pick], n_projections)
            weight += n
        return total / max(weight, 1)
