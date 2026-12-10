# Equity Option Market Simulation using GANs (after arXiv:1911.01700)

This project provides a framework for generating realistic synthetic equity option market data using Generative Adversarial Networks (GANs). It is an implementation based on the methodologies presented in the paper "Deep Hedging: Learning to Simulate Equity Option Markets" by Wiese et al. (2019) [[arXiv:1911.01700]](https://arxiv.org/abs/1911.01700).

Financial modeling and the backtesting of trading strategies often require large datasets that capture complex market dynamics. Real-world data can be limited or costly. This framework aims to address this by providing tools to simulate option market behavior, specifically focusing on the generation of realistic Discrete Local Volatility (DLV) surfaces over time.

## What is implemented

| Paper (Wiese et al., 2019) | Here |
|---|---|
| Option prices are transformed to discrete local volatilities (DLVs), for which no-arbitrage is positivity | `src/data/transformations.py`: exact, vectorised price / implied vol <-> DLV maps (Buehler & Ryskin's implicit finite-difference construction). Any positive DLV grid maps back to an arbitrage-free call surface. |
| Models work on log-DLVs, optionally compressed with PCA (5 components) | `FeatureTransform` in `src/data/dimension_reduction.py`; `--n_components 5` (default) or `--n_components 0` for the explicit model |
| Conditional generator `X[t+1] = g(Z[t+1], S[t])`, discriminator on `[S[t], X[t+1]]` | `src/models/lstm_gan.py` (LSTM over the last L observations) |
| GAN and WGAN-GP objectives, gradient penalties | `--loss gan` (with R1 penalty, `--r1_gamma`) or `--loss wgan-gp` |
| Unconditional TCN benchmark `X[t+1] = g(Z[t+1], ..., Z[t+1-L])`, receptive field 256 | `src/models/tcn_gan.py` |
| VAR(2) benchmark | `src/models/var.py` |
| Seven benchmark scores, on 40 generated paths of the length of the history, computed every 100 generator updates; best parameters reported | `src/evaluation/metrics.py`; the generator with the best training-time score is kept |
| Scores reported on implied volatilities | Final scores and plots for both log-DLVs and log-implied volatilities |

### Where this differs from the paper

*   **Data.** The paper uses EURO STOXX 50 option prices (2011-2019), which are not freely available. The pipeline trains on a synthetic implied volatility history (`simulate_implied_vols`: regime-switching level, skew and term-structure factors) converted to DLVs. Results are therefore not comparable with the paper's tables. `OptionDataLoader` can fetch a current option chain from Yahoo Finance and convert it to a DLV surface, but that is a single day, not a history, and that path is not covered by tests.
*   **Multi-step discriminator (default).** With the paper's one-step objective the generator matched one-step transitions but its long recursive paths drifted out of the historical range on the synthetic data. By default the generator is rolled forward `--rollout_steps 20` steps from a historical state and the discriminator judges the whole window. `--rollout_steps 1` is the paper's objective.
*   **Unspecified details.** The paper gives no architectures or hyperparameters. Layer sizes, noise dimension, state length, optimiser settings, the standardisation of the inputs, the parameterisation of the generator output as an increment, and the way the seven scores are combined for model selection are choices made here. The aggregation of the scores over the series (mean over series, Frobenius norm for correlation matrices) is also an interpretation; see the docstrings in `metrics.py`.
*   **DLV boundaries.** The transform needs a strike on each side of the grid where the price is known. They are placed at 0 and 3 (relative), where "intrinsic value" and "zero" hold essentially exactly, so every arbitrage-free surface maps to finite DLVs. The DLVs at the two edge strikes are consequently on a different scale from the interior ones.
*   **Not implemented.** The qMLE-trained models and spectral normalisation.

### Known limitations

*   On the synthetic data the compressed LSTM-GAN (5 components) gets close to, but does not reach, the scores of samples from the true process, and the VAR benchmark matches it or beats it (the synthetic data is close to linear-Gaussian, which favours VAR).
*   The TCN-GAN matches the marginal distributions but not the dependence of daily changes (high `acf_r`), so its paths look noisy. The paper reports the same for its TCN benchmark.
*   The explicit model on all 32 log-DLVs (`--n_components 0`), the best model in the paper, did not train to a usable state with these settings: generated paths drift apart. Quality degrades as the dimension grows (10 components are already clearly worse than 5).

## Installation

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.11 and TensorFlow 2.22 (Keras 3).

## Usage

```bash
python run.py                      # VAR, LSTM-GAN and TCN-GAN with the defaults
python run.py --train_lstm --epochs 50
python run.py --train_lstm --loss wgan-gp
python run.py --help
```

Main options:

*   `--train_lstm`, `--train_tcn`, `--train_var`: models to train (all three if none is given).
*   `--n_components INT`: PCA components (default 5); 0 for the explicit model.
*   `--sequence_length INT`: past steps L in the LSTM-GAN state (default 10).
*   `--rollout_steps INT`: generated steps judged by the LSTM-GAN discriminator (default 20; 1 = paper).
*   `--tcn_receptive_field INT`: receptive field of the TCN (default 256).
*   `--loss {gan,wgan-gp}`, `--r1_gamma FLOAT`: adversarial objective and R1 penalty weight.
*   `--epochs INT` (default 100), `--batch_size INT` (default 64), `--train_ratio FLOAT` (default 0.85, random split of windows as in the paper).
*   `--eval_every INT`: generator updates between score evaluations (default 100; 0 disables evaluation and model selection).
*   `--n_paths INT`, `--generate_length INT`: number and length of generated paths for the scores (default 40 paths of the length of the history).
*   `--n_samples`, `--n_strikes`, `--n_maturities`, `--base_volatility`: synthetic data (defaults: 2257 days on the paper's 8 x 4 grid).

Outputs:

*   `logs/<timestamp>/<model>/`: generator and discriminator weights (`*.weights.h5`) and `history.json` with losses and training-time scores.
*   `plots/<timestamp>/model_comparison.csv`: the seven scores per model, for log-DLVs and log-implied volatilities.
*   `plots/<timestamp>/<model>_paths.npz`: the generated log-DLV paths, shape (paths, steps, strikes x maturities).
*   `plots/<timestamp>/<model>_<series>_*.png`: paths, densities, kurtosis, ACF and cross-correlations, historical against generated.

A full default run (all three models, 100 epochs) takes about 13 minutes on a 16-core laptop CPU; the LSTM-GAN alone about 5.

Tests: `python -m pytest`.

## Project Structure

```
.
├── latex_paper/           # LaTeX source of the paper
├── src/
│   ├── data/              # DLV transforms, synthetic data, market data loader, PCA
│   ├── evaluation/        # Benchmark scores and plots
│   ├── models/            # Shared GAN training (base_model), LSTM-GAN, TCN-GAN, VAR
│   ├── utils/             # Helper functions
│   └── main.py            # Pipeline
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

Because there is only one historical path, even a perfect generator does not score zero. On the default synthetic data, samples from the true process score roughly epdf 0.2, skew 0.1, kurtosis 0.35, acf_x 0.3, acf_r 0.02 on log-DLVs.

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