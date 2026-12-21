"""Write "teacher" weights for a twin experiment with a learned component.

A residual network starts as the zero function (zero last layer), so a model with it equals the
analytic model. For a twin experiment the truth is the same learned model with nonzero weights,
the teacher: this script takes the block's initialization (its seed, or its weights_file) and
replaces the last layer by seeded normal values of the given scale. Truth runs then use the
teacher as their ``weights_file``, and the optimization starts from the analytic model (or any
other weights) and learns towards it. The teacher is realizable by the trained model, so the loss
can reach zero.

Usage (from the repository root, in the Firedrake environment)::

    python -m workflows.make_teacher_weights tswe-nn.cfg --block neural_hamiltonian \\
        --seed 11 --scale 1.0 --output runs/teachers/tswe-energy.npz

The weights are saved with the network configuration (dimswe.ml.networks.save_params), so
loading them into a block with a different network fails instead of silently misbehaving.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from workflows.common import load_yaml, resolve_path  # noqa: E402
from workflows.learned import LEARNED_BLOCKS  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cfg", help="Model cfg containing the learned block")
    parser.add_argument("--block", required=True, choices=LEARNED_BLOCKS, help="Learned block")
    parser.add_argument("--output", required=True, help="Path of the .npz weights file to write")
    parser.add_argument("--seed", type=int, default=11, help="Seed of the last layer (default 11)")
    parser.add_argument("--scale", type=float, default=1.0, help="Standard deviation of the last layer (default 1)")
    return parser.parse_args()


def teacher_weights(parameters: dict, block: str, seed: int, scale: float):
    """Return (network, weights) of a block's teacher: its initialization with a random last layer."""
    from dimswe.ml.networks import MLP, load_params
    from workflows.learned import block_network

    network, config = block_network(parameters, block)
    if not isinstance(network, MLP):
        raise ValueError(f"{block}: teacher weights need an MLP network (residual or mlp/rates), "
                         f"not {type(network).__name__}")
    if scale <= 0:
        raise ValueError("--scale must be positive")
    theta = (load_params(config.weights_file, network) if config.weights_file is not None
             else network.init_params(config.seed))
    return network, network.with_random_output_layer(theta, seed, scale)


def main() -> None:
    """Build the teacher weights and save them."""
    from dimswe.ml.networks import save_params

    args = parse_args()
    parameters = load_yaml(resolve_path(args.cfg))
    if args.block not in parameters:
        raise ValueError(f"{args.cfg} has no '{args.block}' block")
    network, theta = teacher_weights(parameters, args.block, args.seed, args.scale)
    output = resolve_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_params(str(output), network, theta)
    print(f"wrote {network.n_params} {args.block} teacher weights (seed {args.seed}, scale {args.scale}) to {output}")


if __name__ == "__main__":
    main()
