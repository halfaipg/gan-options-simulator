"""
Grid search over the regularisation of the LSTM-GAN, as in section 5 of Wiese
et al. (2019): spectral normalisation on the discriminator or on both networks,
gradient penalties, and the two adversarial objectives.

    python -m src.grid_search --n_components 0 --jobs 8

Every other option of ``run.py`` is accepted and applies to all configurations.
"""

import argparse
import itertools
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import pandas as pd

from src.evaluation.metrics import selection_score
from src.main import parse_args, run


def configurations(rollout_steps):
    """The grid: dicts of options overriding the command line."""
    grid = [dict(loss='gan', r1_gamma=gamma, spectral_norm=norm)
            for gamma, norm in itertools.product([0.0, 1.0, 10.0], ['none', 'discriminator', 'both'])]
    grid.append(dict(loss='wgan-gp', r1_gamma=0.0, spectral_norm='none'))
    return [dict(config, rollout_steps=steps) for steps in rollout_steps for config in grid]


def _run_configuration(job):
    args, config, directory, threads = job
    args = argparse.Namespace(**{**vars(args), **config, 'no_plots': True,
                                 'train_lstm': True, 'train_tcn': False, 'train_var': False, 'train_qmle': False})
    scores = run(args, os.path.join(directory, 'logs'), directory, threads).loc[('log_dlv', 'LSTM-GAN')]
    n_series = args.n_strikes * args.n_maturities
    return {**config, 'selection': selection_score(scores, n_series), **scores}


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--grid_rollout_steps", type=int, nargs='+', default=[1, 20],
                        help="Values of --rollout_steps in the grid (1 is the paper's objective)")
    grid_args, remaining = parser.parse_known_args(argv)
    args = parse_args(remaining)

    directory = os.path.join(args.plots_dir, 'grid-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
    grid = configurations(grid_args.grid_rollout_steps)
    jobs = max(1, min(args.jobs, len(grid)))
    threads = max(1, (os.cpu_count() or 1) // jobs)
    work = [(args, config, os.path.join(directory, f"config_{i:02d}"), threads) for i, config in enumerate(grid)]
    print(f"Running {len(grid)} configurations, {jobs} at a time")
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context('spawn')) as pool:
        results = list(pool.map(_run_configuration, work))

    table = pd.DataFrame(results).sort_values('selection').reset_index(drop=True)
    table.to_csv(os.path.join(directory, 'grid_search.csv'), index=False)
    print("\nConfigurations by selection score on log-DLVs (lower is better):")
    print(table.round(3).to_string())
    print(f"\nResults saved to {directory}")
    return table


if __name__ == "__main__":
    main(sys.argv[1:])
