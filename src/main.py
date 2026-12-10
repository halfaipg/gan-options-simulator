"""
End-to-end pipeline: data -> log-DLVs -> (optional PCA) -> training -> generated
paths -> benchmark scores and plots, following Wiese et al. (2019).
"""

import argparse
import os
from datetime import datetime

import numpy as np
import pandas as pd
import tensorflow as tf

from src.data.data_loader import OptionDataLoader
from src.data.dimension_reduction import FeatureTransform
from src.data.transformations import DLV_CAP, DLV_FLOOR, dlv_to_implied_vol
from src.evaluation.metrics import compute_scores, evaluate_model, selection_score, summarize_scores
from src.evaluation.visualization import create_evaluation_dashboard
from src.models.lstm_gan import LSTMGAN
from src.models.tcn_gan import TCNGAN
from src.models.var import VARModel
from src.utils.helpers import create_time_windows, ensure_dir


def create_synthetic_dataset(n_samples=2257, n_strikes=8, n_maturities=4, base_volatility=0.2, seed=None):
    """
    Create a synthetic history of log-DLV surfaces.

    Returns
    -------
    tuple
        (log_dlvs, strikes, maturities) with log_dlvs of shape
        (n_samples, n_strikes * n_maturities), strike-major
    """
    loader = OptionDataLoader(symbol='synthetic')
    _, dlvs, strikes, maturities = loader.create_synthetic_data(
        n_samples=n_samples, n_strikes=n_strikes, n_maturities=n_maturities,
        base_volatility=base_volatility, seed=seed)
    floored = np.mean(dlvs <= DLV_FLOOR)
    print(f"Created {n_samples} synthetic surfaces on a {n_strikes}x{n_maturities} grid "
          f"({floored:.2%} of DLVs at the floor)")
    return np.log(dlvs).reshape(n_samples, -1), strikes, maturities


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
            .batch(batch_size, drop_remainder=True)
            .prefetch(tf.data.AUTOTUNE))


def generate_log_dlvs(model, transform, features, n_paths, n_steps, rng):
    """
    Generate log-DLV paths by recursive sampling, starting conditional models
    from initial states drawn at random from the historical series.

    Returns
    -------
    ndarray, shape (n_paths, n_steps, n_dlvs)
    """
    initial_states = None
    state_length = getattr(model, 'state_length', 0)
    if state_length:
        starts = rng.integers(0, len(features) - state_length + 1, size=n_paths)
        initial_states = np.stack([features[s:s + state_length] for s in starts])
    log_dlvs = transform.decode(model.generate_paths(n_paths, n_steps, initial_states))
    return np.clip(log_dlvs, np.log(DLV_FLOOR), np.log(DLV_CAP))


def log_implied_vols(log_dlvs, strikes, maturities):
    """Convert flattened log-DLVs (..., n_strikes * n_maturities) to log-implied volatilities."""
    surfaces = np.exp(log_dlvs).reshape(log_dlvs.shape[:-1] + (len(strikes), len(maturities)))
    return np.log(dlv_to_implied_vol(surfaces, strikes, maturities)).reshape(log_dlvs.shape)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="GAN-based equity option market simulator (Wiese et al., 2019)")

    data = parser.add_argument_group("data")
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
    models.add_argument("--sequence_length", type=int, default=10, help="Number of past steps L in the LSTM-GAN state")
    models.add_argument("--rollout_steps", type=int, default=20,
                        help="Generated steps the LSTM-GAN discriminator judges; 1 is the paper's one-step objective")
    models.add_argument("--tcn_receptive_field", type=int, default=256, help="Receptive field of the TCN (power of two)")
    models.add_argument("--var_order", type=int, default=2, help="Order p of the VAR benchmark")
    models.add_argument("--noise_dim", type=int, default=32, help="Dimension of the noise input")

    training = parser.add_argument_group("training")
    training.add_argument("--loss", choices=["gan", "wgan-gp"], default="gan", help="Adversarial objective")
    training.add_argument("--r1_gamma", type=float, default=1.0,
                          help="R1 gradient penalty weight for --loss gan (0 to disable)")
    training.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    training.add_argument("--batch_size", type=int, default=64, help="Batch size")
    training.add_argument("--train_ratio", type=float, default=0.85, help="Share of windows used for training")
    training.add_argument("--eval_every", type=int, default=100,
                          help="Score the generator every this many updates and keep the best one (0 to disable)")

    evaluation = parser.add_argument_group("evaluation")
    evaluation.add_argument("--n_paths", type=int, default=40, help="Number of generated paths used for the scores")
    evaluation.add_argument("--generate_length", type=int, default=None,
                            help="Length of the generated paths (defaults to the length of the history)")

    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--log_dir", type=str, default="logs", help="Directory for training logs and weights")
    parser.add_argument("--plots_dir", type=str, default="plots", help="Directory for scores, paths and plots")

    args = parser.parse_args(argv)
    if not (args.train_lstm or args.train_tcn or args.train_var):
        args.train_lstm = args.train_tcn = args.train_var = True
    return args


def main(args):
    """Run the complete simulation pipeline."""
    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    log_dir = os.path.join(args.log_dir, timestamp)
    plots_dir = os.path.join(args.plots_dir, timestamp)
    ensure_dir(plots_dir)

    # Step 1: data, as log-DLVs
    log_dlvs, strikes, maturities = create_synthetic_dataset(
        args.n_samples, args.n_strikes, args.n_maturities, args.base_volatility, seed=args.seed)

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

    gan_options = dict(noise_dim=args.noise_dim, loss=args.loss, r1_gamma=args.r1_gamma)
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

    if args.train_lstm:
        train_windows, _ = split_windows(features, args.sequence_length + args.rollout_steps,
                                         args.train_ratio, rng)
        print(f"Training LSTM-GAN on {len(train_windows)} windows for {args.epochs} epochs...")
        model = LSTMGAN(transform.feature_dim, args.sequence_length, rollout_steps=args.rollout_steps,
                        increment_std=np.diff(features, axis=0).std(axis=0),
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
        prefix = os.path.join(plots_dir, name.lower().replace('-', '_'))
        np.savez_compressed(f"{prefix}_paths.npz", log_dlvs=generated_log_dlvs,
                            strikes=strikes, maturities=maturities)
        for key in real:
            results = evaluate_model(real[key], generated[key])
            scores[key][name] = results['scores']
            create_evaluation_dashboard(results, real[key], generated[key], strikes, maturities,
                                        save_path=f"{prefix}_{key}", label=labels[key])

    comparison = pd.concat({key: summarize_scores(value) for key, value in scores.items()},
                           names=['series', 'model'])
    comparison.to_csv(os.path.join(plots_dir, 'model_comparison.csv'))
    print("\nScores (lower is better):")
    print(comparison.round(3).to_string())
    print(f"\nResults saved to {plots_dir}")
    return comparison


if __name__ == "__main__":
    main(parse_args())
