"""Checkpoints that let a bridge run continue exactly where it stopped (another Kaggle session, or the laptop).

A checkpoint holds the step, the state of every module, optimiser and scheduler, the sampling generators of the
run and the global random states (Python, NumPy, torch CPU and CUDA), plus run-specific extras. Resuming restores
all of it, so the continued run draws the same batches and noise as an uninterrupted one (up to nondeterministic
GPU kernels). Written atomically: a run killed while saving keeps the previous checkpoint.
"""
import glob
import os
import random
from pathlib import Path

import numpy as np
import torch


def to_cpu(obj):
    """The same nested structure with every tensor on the CPU (TPU tensors cannot be pickled directly)."""
    if torch.is_tensor(obj):
        return obj.cpu()
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(v) for v in obj)
    return obj


def save_checkpoint(path, step, modules, optimiser, scheduler, generators, **extra):
    state = {
        "step": step,
        "modules": {name: m.state_dict() for name, m in modules.items()},
        "optimiser": optimiser.state_dict(),
        "scheduler": scheduler.state_dict(),
        "generators": {name: g.get_state() for name, g in generators.items()},
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
        "extra": extra,
    }
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(to_cpu(state), tmp)
    os.replace(tmp, path)


def load_checkpoint(path, modules, optimiser, scheduler, generators, device):
    """Restores everything in place; returns (step, extra)."""
    state = torch.load(path, map_location="cpu" if device.type == "xla" else device, weights_only=False)
    for name, m in modules.items():
        m.load_state_dict(state["modules"][name])
    optimiser.load_state_dict(state["optimiser"])
    scheduler.load_state_dict(state["scheduler"])
    for name, g in generators.items():
        g.set_state(state["generators"][name].cpu())
    random.setstate(state["rng"]["python"])
    np.random.set_state(state["rng"]["numpy"])
    torch.set_rng_state(state["rng"]["torch"].cpu())
    if state["rng"]["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["rng"]["cuda"]][:torch.cuda.device_count()])
    extra = {k: v.to(device) if torch.is_tensor(v) else v for k, v in state["extra"].items()}
    return state["step"], extra


def latest_checkpoint(run, roots):
    """(path, step) of the highest-step checkpoint.pt in any directory <run>_<timestamp> under `roots`, else
    (None, 0). `run` is the run directory name up to the seed, e.g. s3_train_shuffled_gdoshuf48_seed0."""
    best = (None, 0)
    for root in roots:
        for path in glob.glob(f"{glob.escape(str(root))}/**/{glob.escape(run)}_2*/checkpoint.pt", recursive=True):
            try:
                step = torch.load(path, map_location="cpu", weights_only=False)["step"]
            except Exception as error:
                print(f"skipped unreadable checkpoint {path}: {error}", flush=True)
                continue
            if step > best[1]:
                best = (path, step)
    return best
