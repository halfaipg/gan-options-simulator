"""
Plots comparing historical and generated surfaces, in the layout of the figures
of Wiese et al. (2019): one small panel per grid point, a row per maturity and
a column per relative strike.

Series are expected in the flattened order of a (n_strikes, n_maturities)
surface, i.e. series ``i * n_maturities + j`` is strike i, maturity j.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

REAL_COLOR = '#257de0'
GENERATED_COLOR = '#f47230'
TEXT_COLOR = '#666666'
CORRELATION_CMAP = LinearSegmentedColormap.from_list('correlation', ['#1757ac', '#efefef', '#f47230'])


def _style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#cccccc')
    ax.tick_params(colors=TEXT_COLOR, labelsize=7, length=2)
    ax.grid(True, color='#eeeeee', linewidth=0.6)
    ax.set_axisbelow(True)


def _surface_grid(strikes, maturities, title, sharey=False):
    """Figure with one panel per (maturity, strike), labelled along the edges."""
    n_strikes, n_maturities = len(strikes), len(maturities)
    fig, axes = plt.subplots(n_maturities, n_strikes, figsize=(1.9 * n_strikes + 0.6, 1.5 * n_maturities + 0.9),
                             sharex=True, sharey=sharey, squeeze=False)
    for j, maturity in enumerate(maturities):
        for i, strike in enumerate(strikes):
            _style(axes[j, i])
            if j == 0:
                axes[j, i].set_title(f'K = {strike:.2f}', fontsize=8, color=TEXT_COLOR)
        axes[j, 0].set_ylabel(f'{maturity * 252:.0f}d', fontsize=8, color=TEXT_COLOR)
    fig.suptitle(title, fontsize=11, x=0.01, ha='left')
    return fig, axes


def _legend(fig):
    handles = [plt.Line2D([], [], color=REAL_COLOR, lw=2, label='Historical'),
               plt.Line2D([], [], color=GENERATED_COLOR, lw=2, label='Generated')]
    fig.legend(handles=handles, loc='upper right', ncol=2, frameon=False, fontsize=8)


def plot_distributions(real, generated, strikes, maturities, title='Empirical densities', bins=40):
    """Histogram densities of each series, historical against all generated paths pooled."""
    pooled = generated.reshape(-1, generated.shape[-1])
    fig, axes = _surface_grid(strikes, maturities, title)
    for j in range(len(maturities)):
        for i in range(len(strikes)):
            series = i * len(maturities) + j
            low, high = np.quantile(np.concatenate([real[:, series], pooled[:, series]]), [0.001, 0.999])
            edges = np.linspace(low, high, bins + 1)
            axes[j, i].hist(real[:, series], bins=edges, density=True, color=REAL_COLOR, alpha=0.55)
            axes[j, i].hist(pooled[:, series], bins=edges, density=True, histtype='step',
                            color=GENERATED_COLOR, linewidth=1.3)
            axes[j, i].set_yticks([])
    _legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def plot_acf(real_acf, generated_acf, strikes, maturities, title='Autocorrelation'):
    """Autocorrelation functions of shape (lags, n_series), lags starting at 1."""
    fig, axes = _surface_grid(strikes, maturities, title, sharey=True)
    lags = np.arange(1, len(real_acf) + 1)
    for j in range(len(maturities)):
        for i in range(len(strikes)):
            series = i * len(maturities) + j
            axes[j, i].plot(lags, real_acf[:, series], color=REAL_COLOR, linewidth=1.5)
            axes[j, i].plot(lags, generated_acf[:, series], color=GENERATED_COLOR, linewidth=1.5)
    for ax in axes[-1]:
        ax.set_xlabel('Lag', fontsize=8, color=TEXT_COLOR)
    _legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def plot_kurtosis(real_kurtosis, generated_kurtosis, title='Excess kurtosis'):
    """Excess kurtosis of each series, historical against generated."""
    fig, ax = plt.subplots(figsize=(9, 3.2))
    _style(ax)
    index = np.arange(len(real_kurtosis))
    ax.plot(index, real_kurtosis, 'o-', color=REAL_COLOR, linewidth=1.5, markersize=4, label='Historical')
    ax.plot(index, generated_kurtosis, 'o-', color=GENERATED_COLOR, linewidth=1.5, markersize=4, label='Generated')
    ax.set_xlabel('Series (strike-major order)', fontsize=8, color=TEXT_COLOR)
    ax.set_title(title, fontsize=11, loc='left')
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def plot_cross_correlations(real_corr, generated_corr, title='Cross-correlation'):
    """Historical and generated cross-correlation matrices side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), constrained_layout=True)
    for ax, matrix, label in zip(axes, [real_corr, generated_corr], ['Historical', 'Generated']):
        image = ax.imshow(matrix, cmap=CORRELATION_CMAP, vmin=-1, vmax=1)
        ax.set_title(label, fontsize=9, color=TEXT_COLOR)
        ax.tick_params(colors=TEXT_COLOR, labelsize=7, length=2)
    fig.colorbar(image, ax=axes, shrink=0.8).ax.tick_params(labelsize=7, colors=TEXT_COLOR)
    fig.suptitle(title, fontsize=11, x=0.01, ha='left')
    return fig


def plot_paths(real, generated_path, strikes, maturities, title='Historical and generated paths'):
    """
    The historical series (top) and one generated path (bottom) for every
    maturity, one line per strike. Inputs have shape (T, n_series).
    """
    n_strikes, n_maturities = len(strikes), len(maturities)
    fig, axes = plt.subplots(2, n_maturities, figsize=(3.6 * n_maturities, 5.2), sharey='col', squeeze=False)
    shades = plt.cm.Blues(np.linspace(0.35, 0.95, n_strikes)), plt.cm.Oranges(np.linspace(0.35, 0.95, n_strikes))
    for row, (data, label) in enumerate([(real, 'Historical'), (generated_path, 'Generated')]):
        for j, maturity in enumerate(maturities):
            ax = axes[row, j]
            _style(ax)
            for i in range(n_strikes):
                ax.plot(data[:, i * n_maturities + j], color=shades[row][i], linewidth=0.7)
            ax.set_title(f'{label}, {maturity * 252:.0f}d', fontsize=8, color=TEXT_COLOR)
    fig.suptitle(f'{title} (one line per strike, darker = higher strike)', fontsize=11, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def plot_dlv_surface(dlvs, strikes, maturities, title='DLV surface', cmap='Blues'):
    """3D plot of a single surface of shape (n_strikes, n_maturities)."""
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection='3d')
    X, Y = np.meshgrid(strikes, maturities)
    surface = ax.plot_surface(X, Y, np.asarray(dlvs).T, cmap=cmap, linewidth=0, antialiased=True)
    ax.set_xlabel('Relative strike')
    ax.set_ylabel('Maturity (years)')
    ax.set_title(title, loc='left')
    fig.colorbar(surface, ax=ax, shrink=0.5, aspect=10)
    return fig


def create_evaluation_dashboard(results, real, generated, strikes, maturities, save_path=None, label='log-DLVs'):
    """
    Create the comparison plots for one model.

    Parameters
    ----------
    results : dict
        Output of :func:`src.evaluation.metrics.evaluate_model`.
    real : ndarray, shape (T, n_series)
    generated : ndarray, shape (M, T', n_series)
    strikes, maturities : grid of the surface
    save_path : str, optional
        Prefix for the saved figures; if given, figures are written as
        ``{save_path}_{name}.png`` and closed.
    label : str
        Name of the plotted quantity (plural), used in titles.

    Returns
    -------
    dict of figures (empty if they were saved and closed)
    """
    figures = {
        'paths': plot_paths(real, generated[0], strikes, maturities, f'Historical and generated {label}'),
        'distributions': plot_distributions(real, generated, strikes, maturities, f'Empirical densities of {label}'),
        'kurtosis': plot_kurtosis(results['real_kurtosis'], results['gen_kurtosis'], f'Excess kurtosis of {label}'),
        'acf': plot_acf(results['real_acf'], results['gen_acf'], strikes, maturities, f'ACF of {label}'),
        'acf_returns': plot_acf(results['real_acf_returns'], results['gen_acf_returns'], strikes, maturities,
                                f'ACF of daily changes in {label}'),
        'cross_corr': plot_cross_correlations(results['real_corr'], results['gen_corr'],
                                              f'Cross-correlation of {label}'),
        'cross_corr_returns': plot_cross_correlations(results['real_corr_returns'], results['gen_corr_returns'],
                                                      f'Cross-correlation of daily changes in {label}'),
    }
    if save_path is None:
        return figures
    for name, fig in figures.items():
        fig.savefig(f"{save_path}_{name}.png", dpi=150, bbox_inches='tight')
        plt.close(fig)
    return {}
