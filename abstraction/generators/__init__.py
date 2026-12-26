"""Image generators behind a common interface (see base.Generator).

A bridge loads its generator with `load_generator(args.generator, args.vae, config, device)`;
`--generator` selects the implementation and `--vae` names the checkpoint.
"""
from .base import Generator
from .diffusion import DiffusionGenerator
from .gan import GANGenerator
from .refine import RefinedGenerator
from .vae import SpatialVAEGenerator, VectorVAEGenerator

GENERATORS = {
    "diffusion": DiffusionGenerator,
    "gan": GANGenerator,
    "refined": RefinedGenerator,
    "spatial_vae": SpatialVAEGenerator,
    "vector_vae": VectorVAEGenerator,
}


def add_generator_argument(parser, default):
    parser.add_argument("--generator", choices=sorted(GENERATORS), default=default,
                        help=f"image generator loaded from --vae, the checkpoint (default: {default}); "
                             "gan: generator.pt of methods/gan/train_gan.py; "
                             "diffusion: generator.pt of methods/diffusion/train_diffusion.py; "
                             "refined: a JSON spec of a base generator refined by G-Diff (generators/refine.py)")
    parser.add_argument("--grad-checkpoint", choices=("on", "off"), default=None,
                        help="diffusion: recompute the sampler in the backward pass to save memory; "
                             "overrides diffusion_generator.grad_checkpoint")
    return parser


def load_generator(name, path, config, device):
    return GENERATORS[name].load(path, config, device)
