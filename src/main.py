"""
End-to-end pipeline: data -> log-DLVs -> (optional PCA) -> training -> generated
paths -> benchmark scores and plots, following Wiese et al. (2019).
"""

import argparse
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')  # hide TensorFlow's info and warning logs

import numpy as np
import pandas as pd
import tensorflow as tf

from src.data.data_loader import default_grid, load_implied_vol_history, simulate_implied_vols
from src.data.dimension_reduction import FeatureTransform
from src.data.transformations import DLV_CAP, DLV_FLOOR, dlv_to_implied_vol, implied_vol_to_dlv
from src.evaluation.metrics import compute_scores, evaluate_model, selection_score, summarize_scores
from src.evaluation.visualization import create_evaluation_dashboard
from src.models.lstm_gan import LSTMGAN
from src.models.qmle import QMLEModel
from src.models.tcn_gan import TCNGAN
from src.models.var import VARModel
from src.simulator import MarketSimulator
from src.utils.helpers import create_time_windows, ensure_dir


def load_dataset(args):
    """
    Historical log-DLV surfaces, from ``--data_file`` or simulated.

    Returns
    -------
    tuple
        (log_dlvs, strikes, maturities) with log_dlvs of shape
        (n_days, n_strikes * n_maturities), strike-major
    """
    if args.data_file:
        implied_vols, strikes, maturities = load_implied_vol_history(args.data_file)
        source = args.data_file
    else:
        strikes, maturities = default_grid(args.n_strikes, args.n_maturities)
        implied_vols = simulate_implied_vols(args.n_samples, strikes, maturities, args.base_volatility,
                                             seed=args.data_seed, dynamics=args.dynamics)
        source = f"synthetic data ('{args.dynamics}' dynamics)"
    dlvs = implied_vol_to_dlv(implied_vols, strikes, maturities)
    clipped = np.mean((dlvs <= DLV_FLOOR) | (dlvs >= DLV_CAP))
    print(f"Loaded {len(dlvs)} surfaces on a {len(strikes)}x{len(maturities)} grid from {source} "
          f"({clipped:.2%} of DLVs at the floor or cap, i.e. not arbitrage-free)")
    return np.log(dlvs).reshape(len(dlvs), -1), strikes, maturities


def split_windows(features, window_length, train_ratio, rng):
    """
    Cut the series into overlapping windows and split them at random into a
    training and a validation set, as in the paper.
    """
    windows = create_time_windows(features, window_length).astype(np.float32)
    if len(windows) < 2:
        raise ValueError(f"The series has {len(features)} steps, too short for windows of length {window_length}")
    order = rng.permutation(len(windows))
    n_train = max(1, int(train_ratio * len(windows)))
    return windows[order[:n_train]], windows[order[n_train:]]


def make_dataset(windows, batch_size):
    """Shuffled, batched tf.data pipeline over training windows."""
    batch_size = min(batch_size, len(windows))
    return (tf.data.Dataset.from_tensor_slices(windows)
            .shuffle(len(windows))
            .batch(batch_size, drop_remainder=True))


def generate_log_dlvs(model, transform, features, n_paths, n_steps, rng):
    """
    Generate log-DLV paths by recursive sampling, starting conditional models
    from initial states drawn at random from the historical series.

    Returns
    -------
    ndarray, shape (n_paths, n_steps, n_dlvs)
    """
    return MarketSimulator(model, transform, [], [], features).sample_log_dlvs(n_paths, n_steps, rng)


def log_implied_vols(log_dlvs, strikes, maturities):
    """Convert flattened log-DLVs (..., n_strikes * n_maturities) to log-implied volatilities."""
    surfaces = np.exp(log_dlvs).reshape(log_dlvs.shape[:-1] + (len(strikes), len(maturities)))
    return np.log(dlv_to_implied_vol(surfaces, strikes, maturities)).reshape(log_dlvs.shape)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="GAN-based equity option market simulator (Wiese et al., 2019)")

    data = parser.add_argument_group("data")
    data.add_argument("--data_file", type=str, default=None,
                      help="npz file with a history of implied volatilities (arrays implied_vols, strikes, "
                           "maturities); synthetic data is used if not given")
    data.add_argument("--dynamics", choices=["jump", "linear"], default="jump",
                      help="Dynamics of the synthetic data: 'jump' is non-linear with heavy tails, "
                           "'linear' is close to a Gaussian VAR")
    data.add_argument("--data_seed", type=int, default=42, help="Seed of the synthetic data")
    data.add_argument("--n_samples", type=int, default=2257, help="Length of the synthetic history (2257 days in the paper)")
    data.add_argument("--n_strikes", type=int, default=8, help="Number of strikes in the option grid")
    data.add_argument("--n_maturities", type=int, default=4, help="Number of maturities in the option grid")
    data.add_argument("--base_volatility", type=float, default=0.2, help="Base implied volatility of the synthetic data")
    data.add_argument("--n_components", type=int, default=5,
                      help="Number of PCA components; 0 trains the explicit model on all log-DLVs")

    models = parser.add_argument_group("models")
    models.add_argument("--train_lstm", action="store_true", help="Train the conditional LSTM-GAN")
    models.add_argument("--train_tcn", action="store_true", help="Train the unconditional TCN-GAN benchmark")
    models.add_argument("--train_var", action="store_true", help="Fit the VAR benchmark")
    models.add_argument("--train_qmle", action="store_true", help="Train the qMLE benchmark")
    models.add_argument("--sequence_length", type=int, default=10, help="Number of past steps L in the LSTM-GAN state")
    models.add_argument("--rollout_steps", type=int, default=20,
                        help="Generated steps the LSTM-GAN discriminator judges; 1 is the paper's one-step objective")
    models.add_argument("--tcn_receptive_field", type=int, default=256, help="Receptive field of the TCN (power of two)")
    models.add_argument("--var_order", type=int, default=2, help="Order p of the VAR benchmark")
    models.add_argument("--units", type=int, default=64, help="Width of the LSTM-GAN and qMLE networks")
    models.add_argument("--noise_dim", type=int, default=32, help="Dimension of the noise input")

    training = parser.add_argument_group("training")
    training.add_argument("--loss", choices=["gan", "wgan-gp"], default="gan", help="Adversarial objective")
    training.add_argument("--r1_gamma", type=float, default=1.0,
                          help="R1 gradient penalty weight for --loss gan (0 to disable)")
    training.add_argument("--spectral_norm", choices=["none", "discriminator", "both"], default="none",
                          help="Spectral normalisation of the discriminator, or of both networks")
    training.add_argument("--learning_rate", type=float, default=None,
                          help="Adam learning rate of the GANs (default 2e-4 for gan, 1e-4 for wgan-gp)")
    training.add_argument("--ema_decay", type=float, default=0.0,
                          help="Decay of the moving average of the generator weights (0 to disable)")
    training.add_argument("--noise_df", type=float, default=None,
                          help="Degrees of freedom of Student-t generator noise (Gaussian if not given)")
    training.add_argument("--epochs", type=int, default=500, help="Number of training epochs")
    training.add_argument("--batch_size", type=int, default=64, help="Batch size")
    training.add_argument("--train_ratio", type=float, default=0.85, help="Share of windows used for training")
    training.add_argument("--eval_every", type=int, default=100,
                          help="Score the generator every this many updates and keep the best one (0 to disable)")

    evaluation = parser.add_argument_group("evaluation")
    evaluation.add_argument("--n_paths", type=int, default=40, help="Number of generated paths used for the scores")
    evaluation.add_argument("--generate_length", type=int, default=None,
                            help="Length of the generated paths (defaults to the length of the history)")

    evaluation.add_argument("--no_plots", action="store_true", help="Only write the scores and the paths")

    parser.add_argument("--seed", type=int, default=42, help="Random seed for training and generation")
    parser.add_argument("--n_seeds", type=int, default=1,
                        help="Repeat the run with seeds seed, seed + 1, ... on the same data and report "
                             "the mean and standard deviation of the scores")
    parser.add_argument("--jobs", type=int, default=1, help="Number of seeds to run in parallel")
    parser.add_argument("--log_dir", type=str, default="logs", help="Directory for the trained simulators and training histories")
    parser.add_argument("--plots_dir", type=str, default="plots", help="Directory for scores, paths and plots")

    args = parser.parse_args(argv)
    if not (args.train_lstm or args.train_tcn or args.train_var or args.train_qmle):
        args.train_lstm = args.train_tcn = args.train_var = args.train_qmle = True
    return args


def run(args, log_dir, plots_dir, threads=None):
    """Run the pipeline once with ``args.seed``; returns the table of scores."""
    if threads:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    ensure_dir(plots_dir)

    # Step 1: data, as log-DLVs
    log_dlvs, strikes, maturities = load_dataset(args)

    # Step 2: representation fed to the models (PCA-compressed or explicit)
    transform = FeatureTransform(args.n_components or None).fit(log_dlvs)
    features = transform.encode(log_dlvs)
    if transform.reducer:
        explained = transform.reducer.cumulative_explained_variance[-1]
        print(f"PCA with {args.n_components} components explains {explained:.1%} of the variance")
    else:
        print(f"Explicit model on all {transform.feature_dim} log-DLVs")

    n_steps = args.generate_length or len(log_dlvs)

    def training_scores(model):
        generated = generate_log_dlvs(model, transform, features, args.n_paths, n_steps, rng)
        return compute_scores(log_dlvs, generated)

    gan_options = dict(noise_dim=args.noise_dim, loss=args.loss, r1_gamma=args.r1_gamma,
                       spectral_norm=args.spectral_norm, learning_rate=args.learning_rate,
                       ema_decay=args.ema_decay, noise_df=args.noise_df)
    increment_std = np.diff(features, axis=0).std(axis=0)
    train_options = dict(epochs=args.epochs, eval_every=max(1, args.eval_every))
    if args.eval_every:
        train_options.update(eval_fn=training_scores,
                             selection_fn=lambda scores: selection_score(scores, log_dlvs.shape[1]))

    # Step 3: train the models
    models = {}
    if args.train_var:
        train_windows, _ = split_windows(features, args.var_order + 1, args.train_ratio, rng)
        models['VAR'] = VARModel(order=args.var_order, seed=args.seed).fit(train_windows)
        print(f"Fitted {models['VAR'].name} on {len(train_windows)} windows")

    if args.train_qmle:
        train_windows, val_windows = split_windows(features, args.sequence_length + 1, args.train_ratio, rng)
        print(f"Training qMLE on {len(train_windows)} windows with early stopping...")
        models['qMLE'] = QMLEModel(transform.feature_dim, args.sequence_length, units=args.units,
                                   increment_std=increment_std)
        models['qMLE'].fit(train_windows, val_windows, batch_size=args.batch_size)

    if args.train_lstm:
        train_windows, _ = split_windows(features, args.sequence_length + args.rollout_steps,
                                         args.train_ratio, rng)
        print(f"Training LSTM-GAN on {len(train_windows)} windows for {args.epochs} epochs...")
        model = LSTMGAN(transform.feature_dim, args.sequence_length, rollout_steps=args.rollout_steps,
                        increment_std=increment_std, generator_units=args.units,
                        discriminator_units=args.units,
                        log_dir=os.path.join(log_dir, 'lstm_gan'), **gan_options)
        model.train(make_dataset(train_windows, args.batch_size), **train_options)
        models['LSTM-GAN'] = model

    if args.train_tcn:
        train_windows, _ = split_windows(features, args.tcn_receptive_field, args.train_ratio, rng)
        print(f"Training TCN-GAN on {len(train_windows)} windows for {args.epochs} epochs...")
        model = TCNGAN(transform.feature_dim, args.tcn_receptive_field,
                       log_dir=os.path.join(log_dir, 'tcn_gan'), **gan_options)
        model.train(make_dataset(train_windows, args.batch_size), **train_options)
        models['TCN-GAN'] = model

    # Step 4: generate paths and evaluate, on log-DLVs and on log-implied volatilities
    print(f"Generating {args.n_paths} paths of length {n_steps} per model and evaluating...")
    real = {'log_dlv': log_dlvs, 'log_iv': log_implied_vols(log_dlvs, strikes, maturities)}
    labels = {'log_dlv': 'log-DLVs', 'log_iv': 'log-implied volatilities'}
    scores = {key: {} for key in real}
    for name, model in models.items():
        generated_log_dlvs = generate_log_dlvs(model, transform, features, args.n_paths, n_steps, rng)
        generated = {'log_dlv': generated_log_dlvs,
                     'log_iv': log_implied_vols(generated_log_dlvs, strikes, maturities)}
        slug = re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')
        MarketSimulator(model, transform, strikes, maturities, features).save(os.path.join(log_dir, slug))
        prefix = os.path.join(plots_dir, slug)
        np.savez_compressed(f"{prefix}_paths.npz", log_dlvs=generated_log_dlvs,
                            strikes=strikes, maturities=maturities)
        for key in real:
            results = evaluate_model(real[key], generated[key])
            scores[key][name] = results['scores']
            if not args.no_plots:
                create_evaluation_dashboard(results, real[key], generated[key], strikes, maturities,
                                            save_path=f"{prefix}_{key}", label=labels[key])

    if transform.reducer:
        # What the compression alone costs: the history itself, compressed and reconstructed.
        # No model on these components can be expected to score better on the full surface.
        reconstructed = transform.decode(features)
        bound = {'log_dlv': reconstructed, 'log_iv': log_implied_vols(reconstructed, strikes, maturities)}
        for key in real:
            scores[key][f'PCA({args.n_components}) bound'] = compute_scores(real[key], bound[key])

    comparison = pd.concat({key: summarize_scores(value) for key, value in scores.items()},
                           names=['series', 'model'])
    comparison.to_csv(os.path.join(plots_dir, 'model_comparison.csv'))
    return comparison


def _run_seed(job):
    args, seed, log_dir, plots_dir, threads = job
    return run(argparse.Namespace(**{**vars(args), 'seed': seed}), log_dir, plots_dir, threads)


def main(args):
    """Run the complete simulation pipeline, once or for several seeds."""
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    log_dir = os.path.join(args.log_dir, timestamp)
    plots_dir = os.path.join(args.plots_dir, timestamp)

    if args.n_seeds <= 1:
        comparison = run(args, log_dir, plots_dir)
        print("\nScores (lower is better):")
        print(comparison.round(3).to_string())
        print(f"\nResults saved to {plots_dir}")
        return comparison

    jobs = max(1, min(args.jobs, args.n_seeds))
    threads = max(1, (os.cpu_count() or 1) // jobs) if jobs > 1 else None
    seeds = range(args.seed, args.seed + args.n_seeds)
    work = [(args, seed, os.path.join(log_dir, f"seed_{seed}"), os.path.join(plots_dir, f"seed_{seed}"), threads)
            for seed in seeds]
    if jobs > 1:
        with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context('spawn')) as pool:
            tables = list(pool.map(_run_seed, work))
    else:
        tables = [_run_seed(job) for job in work]

    runs = pd.concat(dict(zip(seeds, tables)), names=['seed'])
    summary = runs.groupby(level=['series', 'model'], sort=False).agg(['mean', 'std'])
    runs.to_csv(os.path.join(plots_dir, 'model_comparison_runs.csv'))
    summary.to_csv(os.path.join(plots_dir, 'model_comparison.csv'))
    mean, std = summary.xs('mean', axis=1, level=1), summary.xs('std', axis=1, level=1)
    print(f"\nScores over {args.n_seeds} seeds, mean ± standard deviation (lower is better):")
    print((mean.round(3).astype(str) + ' ± ' + std.round(3).astype(str)).to_string())
    print(f"\nResults saved to {plots_dir}")
    return summary


if __name__ == "__main__":
    main(parse_args())
