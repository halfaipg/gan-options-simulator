"""
Generate option market paths from a trained simulator.

    python -m src.generate logs/<timestamp>/lstm_gan --n_paths 100 --n_steps 250 --output paths.npz

The output file holds ``paths`` with shape (n_paths, n_steps, n_strikes,
n_maturities), and the ``strikes`` (relative) and ``maturities`` (years) of the grid.
"""

import argparse
import os

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np

from src.simulator import QUANTITIES, MarketSimulator


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate option market paths from a trained simulator")
    parser.add_argument("model_dir", help="Directory of a trained model, e.g. logs/<timestamp>/lstm_gan")
    parser.add_argument("--n_paths", type=int, default=100, help="Number of paths")
    parser.add_argument("--n_steps", type=int, default=250, help="Number of daily steps per path")
    parser.add_argument("--quantity", choices=QUANTITIES, default="implied_vol", help="What to generate")
    parser.add_argument("--seed", type=int, default=None, help="Seed for a reproducible sample")
    parser.add_argument("--output", default="paths.npz", help="Output file")
    args = parser.parse_args(argv)

    simulator = MarketSimulator.load(args.model_dir)
    paths = simulator.sample(args.n_paths, args.n_steps, args.quantity, args.seed)
    np.savez_compressed(args.output, paths=paths, strikes=simulator.strikes, maturities=simulator.maturities,
                        quantity=args.quantity)
    print(f"Wrote {args.quantity} paths with shape {paths.shape} to {args.output}")
    return paths


if __name__ == "__main__":
    main()
