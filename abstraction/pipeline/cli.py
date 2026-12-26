import argparse

import torch

from abstraction.utils.config import load_config

SMOKE_HELP = "synthetic data, randomly initialised DINOv2, few steps; checks the code path only"


def base_parser(description, config_path, smoke_help=SMOKE_HELP):
    parser = argparse.ArgumentParser(description=description,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(config_path))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--tag", default=None, help="appended to the run directory name")
    parser.add_argument("--code", choices=("mean", "standardised", "whitened"), default=None,
                        help="audio code variant; overrides audio_code.variant")
    parser.add_argument("--smoke", action="store_true", help=smoke_help)
    parser.add_argument("--device", choices=("cuda", "cpu", "xla"), default=None,
                        help="overrides system.device; xla runs on a TPU through torch_xla")
    return parser


def setup(args):
    """Config with the command-line overrides applied, and the device."""
    config = load_config(args.config)
    if args.seed is not None:
        config["system"]["seed"] = args.seed
    if args.tag:
        config["system"]["tag"] = args.tag
    if args.code:
        config["audio_code"]["variant"] = args.code
    if getattr(args, "layers", None):
        config["audio_code"]["layers"] = args.layers
    if getattr(args, "grad_checkpoint", None):
        config["diffusion_generator"]["grad_checkpoint"] = args.grad_checkpoint == "on"
    name = getattr(args, "device", None) or config["system"]["device"]
    config["system"]["device"] = name
    if name == "xla":
        import torch_xla
        return config, torch_xla.device() if hasattr(torch_xla, "device") else _xla_model().xla_device()
    device = torch.device(name if name == "cpu" or torch.cuda.is_available() else "cpu")
    return config, device


def _xla_model():
    import torch_xla.core.xla_model as xm
    return xm


def step_done(device):
    """Ends one training step on a TPU (runs the traced graph); does nothing elsewhere."""
    if device.type == "xla":
        import torch_xla
        torch_xla.sync() if hasattr(torch_xla, "sync") else _xla_model().mark_step()


def run_name(method, stem, smoke):
    return f"{method}_{stem}" + ("_smoke" if smoke else "")
