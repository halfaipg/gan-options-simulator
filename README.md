# Equity Option Market Simulation using GANs (after arXiv:1911.01700)

This project provides a framework for generating realistic synthetic equity option market data using Generative Adversarial Networks (GANs). It is an implementation based on the methodologies presented in the paper "Deep Hedging: Learning to Simulate Equity Option Markets" by Wiese et al. (2019) [[arXiv:1911.01700]](https://arxiv.org/abs/1911.01700).

Financial modeling and the backtesting of trading strategies often require large datasets that capture complex market dynamics. Real-world data can be limited or costly. This framework aims to address this by providing tools to simulate option market behavior, specifically focusing on the generation of realistic Discrete Local Volatility (DLV) surfaces over time.

## What is implemented

| Paper (Wiese et al., 2019) | Here |
|---|---|
| Option prices are transformed to discrete local volatilities (DLVs), for which no-arbitrage is positivity | `src/data/transformations.py`: exact, vectorised price / implied vol <-> DLV maps (Buehler & Ryskin's implicit finite-difference construction). Any positive DLV grid maps back to an arbitrage-free call surface. |
| Models work on log-DLVs, optionally compressed with PCA (5 components) | `FeatureTransform` in `src/data/dimension_reduction.py`; `--n_components 5` (default) or `--n_components 0` for the explicit model |
| Conditional generator `X[t+1] = g(Z[t+1], S[t])`, discriminator on `[S[t], X[t+1]]` | `src/models/lstm_gan.py` (LSTM over the last L observations) |
| GAN and WGAN-GP objectives | `--loss gan` or `--loss wgan-gp` |
| Grid search over spectral normalisation and gradient penalties | `--spectral_norm {none,discriminator,both}`, `--r1_gamma`; `python -m src.grid_search` runs the grid |
| qMLE benchmark: conditional Gaussian with diagonal covariance, early stopping | `src/models/qmle.py` |
| Unconditional TCN benchmark `X[t+1] = g(Z[t+1], ..., Z[t+1-L])`, receptive field 256 | `src/models/tcn_gan.py` |
| VAR(2) benchmark | `src/models/var.py` |
| Seven benchmark scores, on 40 generated paths of the length of the history, computed every 100 generator updates; best parameters reported | `src/evaluation/metrics.py`; the generator with the best training-time score is kept |
| Scores reported on implied volatilities | Final scores and plots for both log-DLVs and log-implied volatilities |

### Where this differs from the paper

*   **Data.** The paper uses EURO STOXX 50 option prices (2011-2019), which are not freely available. By default the pipeline trains on a synthetic implied volatility history (`simulate_implied_vols`) converted to DLVs, so results are not comparable with the paper's tables. The default dynamics (`--dynamics jump`) have regimes, upward jumps that decay slowly, heavy-tailed daily changes and a leverage effect; `--dynamics linear` is a near linear-Gaussian process that a VAR reproduces almost perfectly. To train on your own data, pass `--data_file history.npz` with arrays `implied_vols` (days x strikes x maturities), `strikes` (relative, K/F) and `maturities` (years).
*   **Multi-step discriminator (default).** With the paper's one-step objective the generator's long recursive paths drifted out of the historical range here. By default the generator is rolled forward `--rollout_steps 20` steps from a historical state and the discriminator judges the whole window. `--rollout_steps 1` is the paper's objective.
*   **Unspecified details.** The paper gives no architectures or hyperparameters. Layer sizes, noise dimension, state length, optimiser settings, the standardisation of the inputs, the parameterisation of the generator output as an increment, and the way the seven scores are combined for model selection are choices made here. The aggregation of the scores over the series (mean over series, Frobenius norm for correlation matrices) is also an interpretation; see the docstrings in `metrics.py`.
*   **Spectral normalisation** divides every weight matrix by its largest singular value after each update (as the Keras layer does), instead of reparameterising the weights inside the gradient computation.
*   **Three extra scores.** The paper's distributional scores only look at levels. `skew_r`, `kurtosis_r` and `acf_abs_r` look at daily changes: their skewness, their kurtosis and the autocorrelation of their absolute value (clustering of large moves). They are reported but not used for model selection.
*   **DLV boundaries.** The transform needs a strike on each side of the grid where the price is known. They are placed at 0 and 3 (relative), where "intrinsic value" and "zero" hold essentially exactly, so every arbitrage-free surface maps to finite DLVs. The DLVs at the two edge strikes are consequently on a different scale from the interior ones.

## Results on the synthetic data

Mean ± standard deviation over 5 training seeds on the default synthetic history (`python run.py --n_seeds 5`), scores on log-DLVs, lower is better. The first seven columns are the paper's scores.

| | epdf | skew | kurtosis | acf_x | acf_r | cross_corr_x | cross_corr_r | skew_r | kurtosis_r | acf_abs_r |
|---|---|---|---|---|---|---|---|---|---|---|
| PCA(5) bound | 0.25 | 0.15 | 0.38 | 0.18 | 0.08 | 1.38 | 10.10 | 0.70 | 6.91 | 0.12 |
| VAR(2) | 0.32 ± 0.01 | 0.69 ± 0.08 | 0.87 ± 0.04 | 0.24 ± 0.08 | 0.08 ± 0.01 | 1.79 ± 0.31 | 10.16 ± 0.13 | 0.77 ± 0.00 | 7.74 ± 0.01 | 0.22 ± 0.00 |
| qMLE | 0.44 ± 0.10 | 0.86 ± 0.57 | 1.09 ± 0.93 | 0.45 ± 0.22 | 0.10 ± 0.00 | 4.30 ± 1.14 | 11.43 ± 0.30 | 0.74 ± 0.02 | 7.13 ± 0.19 | 0.15 ± 0.02 |
| LSTM-GAN | 0.32 ± 0.06 | 0.22 ± 0.04 | 0.51 ± 0.15 | 0.30 ± 0.14 | 0.13 ± 0.03 | 1.75 ± 0.15 | 9.88 ± 0.63 | 0.73 ± 0.09 | 7.24 ± 0.25 | 0.16 ± 0.04 |
| TCN-GAN | 0.28 ± 0.02 | 0.21 ± 0.05 | 0.40 ± 0.08 | 0.28 ± 0.15 | 0.14 ± 0.02 | 2.32 ± 0.62 | 11.27 ± 0.68 | 0.73 ± 0.04 | 6.50 ± 0.34 | 0.21 ± 0.03 |

The full table, including log-implied volatilities and the individual runs, is in `results/`. All models use 5 principal components. The `PCA(5) bound` row is the history itself compressed to 5 components and reconstructed, scored against the original: it is what the compression alone costs, so no 5-component model can be expected to do better. (The pipeline now writes this row; the one above comes from a single evaluation and is not in the CSVs in `results/`.) The VAR is fitted to the same data each time; its spread comes from the random train split and the sampled paths.

What this shows, and what it does not:

*   The two GANs reproduce the shape of the distributions (skewness, kurtosis) clearly better than VAR and qMLE, which is the paper's main finding. On the density score and the autocorrelation of levels the GANs and the VAR are within noise of each other, and the VAR is best on the autocorrelation of daily changes.
*   The TCN-GAN is weakest on the dependence of daily changes; on log-implied volatilities its `acf_r` is 0.25 against 0.06 for the LSTM-GAN and 0.02 for the VAR. The paper reports the same weakness for its TCN benchmark.
*   `cross_corr_r` (about 10) and `kurtosis_r` (about 7) are at the compression bound for every model: with 5 components the idiosyncratic moves of single series, which carry most of the heavy tails and decorrelate the daily changes, are discarded before any model sees them. With 10 components the bound falls to 4.9 and 2.9, with 20 to 1.2 and 0.6. The generated daily changes are also thin-tailed in their own right (excess kurtosis around 1 per series against up to 27 in the history).
*   Tried on the compressed model and not adopted (3 seeds each, 500 epochs): a moving average of the generator weights (`--ema_decay 0.999`) made every score worse (epdf 0.46 against 0.33); Student-t noise (`--noise_df 4`) changed nothing beyond noise; `--r1_gamma 0.1` and `--rollout_steps 40` were within noise of the defaults. `--noise_df 3 --r1_gamma 0.3` lowered `kurtosis_r` to 4.7 from 7.4 at a slightly worse epdf (0.37); the two changes were not separated and it is not the default.
*   **Explicit model** (`--n_components 0`, all 32 log-DLVs, the best model in the paper). With the default settings it does not train: in a grid over spectral normalisation, gradient penalties and both objectives (20 configurations, 100 epochs) every run produced paths that drift apart (epdf above 1). With wider networks and much longer training (`--units 128 --epochs 1500`, about three hours) it reached the level of the compressed model on two of three seeds (epdf 0.30 and 0.32) and collapsed on the third. Adding `--ema_decay 0.999` gave the same picture (epdf 0.35 and 0.41, the same third seed collapsed), and a stronger penalty (`--r1_gamma 3`) collapsed on all three. When it does train it delivers what the paper uses it for: `cross_corr_r` of 2.0 and 2.3, far below the 5-component bound of 10. Treat it as trainable but unstable.
*   The paper's one-step objective (`--rollout_steps 1`) did not give usable long paths in any configuration tried here.
*   The Yahoo Finance snapshot (`fetch_snapshot`) was run once against live data and its parsing is tested on constructed quotes, but it is not exercised in CI.

## Installation

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt        # pinned versions the code is tested with
pip install -r requirements-dev.txt    # optional: tests, notebook, market data snapshot
```

Tested with Python 3.11 and TensorFlow 2.22 (Keras 3).

## Usage

```bash
python run.py                            # VAR, qMLE, LSTM-GAN and TCN-GAN with the defaults
python run.py --train_lstm --epochs 100  # a quick look at the LSTM-GAN only
python run.py --n_seeds 5 --jobs 5       # mean and standard deviation of the scores over 5 seeds
python run.py --n_components 0 --units 128 --epochs 1500 --train_lstm   # explicit model (hours)
python run.py --data_file history.npz    # your own implied volatility history
python -m src.grid_search --jobs 8       # grid over spectral normalisation, penalties and objectives
python run.py --help
```

### Generating paths from a trained model

Every run saves each trained model as a simulator under `logs/<timestamp>/<model>/`. To sample from one:

```bash
python -m src.generate logs/<timestamp>/lstm_gan --n_paths 100 --n_steps 250 --output paths.npz
```

```python
from src.simulator import MarketSimulator

simulator = MarketSimulator.load("logs/<timestamp>/lstm_gan")
implied_vols = simulator.sample(n_paths=100, n_steps=250, seed=0)        # (100, 250, strikes, maturities)
calls = simulator.sample(100, 250, quantity="call_price")                # relative to the forward
scenarios = simulator.sample_log_dlvs(100, 20, initial_states=recent)    # start from given surfaces
```

`--quantity` / `quantity` is one of `implied_vol`, `call_price`, `dlv`, `log_dlv`. Every generated surface is free of static arbitrage, because the models generate DLVs. `initial_states` takes the last `sequence_length` historical log-DLV surfaces (flattened) to simulate forward from a given market state.

Main options:

*   `--train_lstm`, `--train_tcn`, `--train_var`, `--train_qmle`: models to train (all four if none is given).
*   `--n_components INT`: PCA components (default 5); 0 for the explicit model.
*   `--sequence_length INT`: past steps L in the state of the LSTM-GAN and qMLE models (default 10).
*   `--rollout_steps INT`: generated steps judged by the LSTM-GAN discriminator (default 20; 1 = paper).
*   `--units INT`: width of the LSTM-GAN and qMLE networks (default 64).
*   `--tcn_receptive_field INT`: receptive field of the TCN (default 256).
*   `--loss {gan,wgan-gp}`, `--r1_gamma FLOAT`, `--spectral_norm {none,discriminator,both}`, `--learning_rate FLOAT`: adversarial objective and regularisation.
*   `--ema_decay FLOAT`: use a moving average of the generator weights (0 = off). `--noise_df FLOAT`: Student-t instead of Gaussian generator noise.
*   `--epochs INT` (default 500), `--batch_size INT` (default 64), `--train_ratio FLOAT` (default 0.85, random split of windows as in the paper).
*   `--eval_every INT`: generator updates between score evaluations (default 100; 0 disables evaluation and model selection).
*   `--n_paths INT`, `--generate_length INT`: number and length of generated paths for the scores (default 40 paths of the length of the history).
*   `--seed`, `--n_seeds`, `--jobs`: training seed, number of seeds to repeat the run with, and how many to run in parallel.
*   `--data_file`, or for synthetic data `--dynamics`, `--data_seed`, `--n_samples`, `--n_strikes`, `--n_maturities`, `--base_volatility` (defaults: 2257 days on the paper's 8 x 4 grid).

Outputs:

*   `logs/<timestamp>/<model>/`: the trained simulator (configuration, weights, feature transform, grid) and `history.json` with losses and training-time scores.
*   `plots/<timestamp>/model_comparison.csv`: the scores per model, for log-DLVs and log-implied volatilities (mean and standard deviation with `--n_seeds`, with the individual runs in `model_comparison_runs.csv`).
*   `plots/<timestamp>/<model>_paths.npz`: the generated log-DLV paths, shape (paths, steps, strikes x maturities).
*   `plots/<timestamp>/<model>_<series>_*.png`: paths, densities, kurtosis, ACF and cross-correlations, historical against generated (`--no_plots` skips them).

Training time for one run with five runs in parallel on a 16-core laptop CPU: about 20 minutes for the LSTM-GAN and about 2 hours 40 minutes for the TCN-GAN at the default 500 epochs. VAR and qMLE take seconds. Use `--train_lstm --train_var --train_qmle` to skip the TCN-GAN, or `--epochs 100` for a quick, lower-quality run.

`notebooks/demo.ipynb` walks through the transformation, a short training run and the scores.

`src.data.data_loader.fetch_snapshot("SPY")` builds today's implied volatility and DLV surface from the option chain on Yahoo Finance (needs `yfinance`). That is one surface, not a history, so it cannot be used for training.

Tests: `python -m pytest`.

## Project Structure

```
.
├── latex_paper/           # LaTeX source of the paper
├── src/
│   ├── data/              # DLV transforms, synthetic data, history and snapshot loaders, PCA
│   ├── evaluation/        # Benchmark scores and plots
│   ├── models/            # Shared GAN training (base_model), LSTM-GAN, TCN-GAN, qMLE, VAR
│   ├── utils/             # Helper functions
│   ├── simulator.py       # Trained model + transform: save, load, sample
│   ├── generate.py        # Command line: sample paths from a saved simulator
│   ├── grid_search.py     # Grid over regularisation settings
│   └── main.py            # Pipeline
├── notebooks/demo.ipynb
├── tests/
├── requirements.txt
└── run.py                 # Command-line entry point
```

## Scores

All scores compare the historical series with generated paths; lower is better.

*   `epdf`: absolute difference of the empirical densities on historical quantile bins.
*   `skew`, `kurtosis`: difference in skewness and kurtosis.
*   `acf_x`: difference of the autocorrelation function of the levels over the first 32 lags.
*   `acf_r`: the same for daily changes, first lag.
*   `cross_corr_x`, `cross_corr_r`: difference of the cross-correlation matrices of levels and of daily changes.
*   `skew_r`, `kurtosis_r`, `acf_abs_r`: not in the paper, see above.

Because there is only one historical path, even a perfect generator does not score zero, and a model fitted to that path can score better than independent samples from the process that produced it.

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs, feature requests, or suggestions.

## License

MIT License, see [LICENSE](LICENSE).

## Citation

If you use this code or build upon the concepts in your research, please cite the original paper:

```bibtex
@misc{wiese2019deep,
      title={Deep Hedging: Learning to Simulate Equity Option Markets},
      author={Magnus Wiese and Lianjun Bai and Ben Wood and Hans Buehler},
      year={2019},
      eprint={1911.01700},
      archivePrefix={arXiv},
      primaryClass={q-fin.CP}
}
```

Link: [https://arxiv.org/abs/1911.01700](https://arxiv.org/abs/1911.01700)

## Acknowledgements

This project is based on the work of Magnus Wiese, Lianjun Bai, Ben Wood, and Hans Buehler. 