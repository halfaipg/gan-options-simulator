import numpy as np
import pandas as pd

from src.data.data_loader import default_grid, simulate_implied_vols
from src.evaluation.metrics import EXTRA_SCORE_NAMES, SCORE_NAMES
from src.main import main, parse_args

SMALL = ["--n_samples", "300", "--epochs", "1", "--eval_every", "3", "--n_paths", "3", "--rollout_steps", "2",
         "--tcn_receptive_field", "8", "--no_plots"]


def test_pipeline_over_seeds(tmp_path):
    args = parse_args(SMALL + ["--n_seeds", "2", "--log_dir", str(tmp_path / "logs"),
                               "--plots_dir", str(tmp_path / "plots")])
    summary = main(args)
    models = ['VAR', 'qMLE', 'LSTM-GAN', 'TCN-GAN']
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
