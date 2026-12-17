import numpy as np
import pandas as pd
import tensorflow as tf

from src.data.data_loader import default_grid, simulate_implied_vols
from src.evaluation.metrics import EXTRA_SCORE_NAMES, SCORE_NAMES
from src.data.transformations import check_no_arbitrage
from src.generate import main as generate
from src.main import main, parse_args
from src.simulator import MarketSimulator

SMALL = ["--n_samples", "300", "--epochs", "1", "--eval_every", "3", "--n_paths", "3", "--rollout_steps", "2",
         "--tcn_receptive_field", "8", "--no_plots"]


def test_pipeline_over_seeds(tmp_path):
    args = parse_args(SMALL + ["--n_seeds", "2", "--log_dir", str(tmp_path / "logs"),
                               "--plots_dir", str(tmp_path / "plots")])
    summary = main(args)
    models = ['VAR', 'qMLE', 'LSTM-GAN', 'TCN-GAN', 'PCA(5) bound']
    assert list(summary.index) == [(series, model) for series in ('log_dlv', 'log_iv') for model in models]
    assert list(summary.columns.get_level_values(0).unique()) == SCORE_NAMES + EXTRA_SCORE_NAMES
    assert np.all(np.isfinite(summary.to_numpy()))

    (run_dir,) = (tmp_path / "plots").iterdir()
    runs = pd.read_csv(run_dir / "model_comparison_runs.csv")
    assert sorted(runs['seed'].unique()) == [42, 43]
    paths = np.load(run_dir / "seed_42" / "lstm_gan_paths.npz")
    assert paths['log_dlvs'].shape == (3, 300, 32)


def test_pipeline_on_a_history_file(tmp_path):
    strikes, maturities = default_grid(5, 3)
    implied_vols = simulate_implied_vols(200, strikes, maturities, seed=1)
    np.savez(tmp_path / "history.npz", implied_vols=implied_vols, strikes=strikes, maturities=maturities)
    args = parse_args(SMALL + ["--train_var", "--n_components", "0", "--data_file", str(tmp_path / "history.npz"),
                               "--log_dir", str(tmp_path / "logs"), "--plots_dir", str(tmp_path / "plots")])
    comparison = main(args)
    assert list(comparison.index) == [('log_dlv', 'VAR'), ('log_iv', 'VAR')]
    (run_dir,) = (tmp_path / "plots").iterdir()
    assert np.load(run_dir / "var_paths.npz")['log_dlvs'].shape == (3, 200, 15)


def test_saved_simulators_can_be_loaded_and_sampled(tmp_path):
    args = parse_args(SMALL + ["--log_dir", str(tmp_path / "logs"), "--plots_dir", str(tmp_path / "plots")])
    main(args)
    (log_dir,) = (tmp_path / "logs").iterdir()
    strikes, maturities = default_grid()
    for name in ['var', 'qmle', 'lstm_gan', 'tcn_gan']:
        simulator = MarketSimulator.load(log_dir / name)
        implied_vols = simulator.sample(3, 20, seed=1)
        assert implied_vols.shape == (3, 20, 8, 4)
        assert np.all(np.isfinite(implied_vols)) and np.all(implied_vols > 0)
        np.testing.assert_array_equal(implied_vols, simulator.sample(3, 20, seed=1))
        calls = simulator.sample(3, 20, quantity='call_price', seed=1)
        assert all(check_no_arbitrage(surface, strikes, maturities) for surface in calls.reshape(-1, 8, 4))
        np.testing.assert_allclose(np.exp(simulator.sample(3, 20, quantity='log_dlv', seed=1)),
                                   simulator.sample(3, 20, quantity='dlv', seed=1))

    output = tmp_path / "paths.npz"
    generate(["--n_paths", "2", "--n_steps", "5", "--seed", "0", "--output", str(output), str(log_dir / "lstm_gan")])
    saved = np.load(output)
    assert saved['paths'].shape == (2, 5, 8, 4) and str(saved['quantity']) == 'implied_vol'


def test_loaded_simulator_reproduces_the_trained_model(tmp_path):
    args = parse_args(SMALL + ["--train_lstm", "--n_components", "0", "--ema_decay", "0.9",
                               "--log_dir", str(tmp_path / "logs"), "--plots_dir", str(tmp_path / "plots")])
    main(args)
    (log_dir,) = (tmp_path / "logs").iterdir()
    (plots_dir,) = (tmp_path / "plots").iterdir()
    simulator = MarketSimulator.load(log_dir / "lstm_gan")
    saved = np.load(plots_dir / "lstm_gan_paths.npz")['log_dlvs']
    state = saved[0, :10]  # any valid surface history will do as a starting state
    tf.random.set_seed(3)
    first = simulator.sample_log_dlvs(1, 5, initial_states=state)
    tf.random.set_seed(3)
    second = MarketSimulator.load(log_dir / "lstm_gan").sample_log_dlvs(1, 5, initial_states=state)
    np.testing.assert_array_equal(first, second)
    assert first.shape == (1, 5, 32)
