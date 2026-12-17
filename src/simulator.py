"""
A trained market simulator: a generative model together with everything needed
to turn its output into option surfaces, which can be saved and loaded.

    simulator = MarketSimulator.load("logs/<timestamp>/lstm_gan")
    implied_vols = simulator.sample(n_paths=100, n_steps=250)   # (100, 250, n_strikes, n_maturities)
"""

import json
import os

import numpy as np
import tensorflow as tf

from src.data.dimension_reduction import FeatureTransform
from src.data.transformations import DLV_CAP, DLV_FLOOR, dlv_to_call_prices, dlv_to_implied_vol
from src.models.lstm_gan import LSTMGAN
from src.models.qmle import QMLEModel
from src.models.tcn_gan import TCNGAN
from src.models.var import VARModel

MODEL_CLASSES = {cls.__name__: cls for cls in (LSTMGAN, TCNGAN, QMLEModel, VARModel)}
QUANTITIES = ('implied_vol', 'call_price', 'dlv', 'log_dlv')


class MarketSimulator:
    """
    Parameters
    ----------
    model : LSTMGAN, TCNGAN, QMLEModel or VARModel
        Trained generative model of the features.
    transform : FeatureTransform
        Fitted map between log-DLVs and the model's features.
    strikes, maturities : array-like
        Relative strikes and maturities (in years) of the option grid.
    history : ndarray, shape (n_days, feature_dim)
        Historical features; conditional models start from states drawn from it.
    """

    def __init__(self, model, transform, strikes, maturities, history):
        self.model = model
        self.transform = transform
        self.strikes = np.asarray(strikes, dtype=float)
        self.maturities = np.asarray(maturities, dtype=float)
        self.history = np.asarray(history, dtype=np.float32)

    def sample_log_dlvs(self, n_paths, n_steps, rng=None, initial_states=None):
        """
        Flattened log-DLV paths of shape (n_paths, n_steps, n_strikes * n_maturities).

        ``initial_states`` are historical log-DLVs of shape
        (state_length, n_strikes * n_maturities), or one such state per path,
        for conditional models; drawn at random from the history if not given.
        """
        state_length = getattr(self.model, 'state_length', 0)
        states = None
        if state_length:
            if initial_states is not None:
                states = self.transform.encode(initial_states)
            else:
                rng = np.random.default_rng() if rng is None else rng
                starts = rng.integers(0, len(self.history) - state_length + 1, size=n_paths)
                states = np.stack([self.history[s:s + state_length] for s in starts])
        log_dlvs = self.transform.decode(self.model.generate_paths(n_paths, n_steps, states))
        return np.clip(log_dlvs, np.log(DLV_FLOOR), np.log(DLV_CAP))

    def sample(self, n_paths, n_steps, quantity='implied_vol', seed=None, initial_states=None):
        """
        Generate paths of option surfaces.

        Parameters
        ----------
        n_paths, n_steps : int
            Number of paths and of daily steps per path.
        quantity : {'implied_vol', 'call_price', 'dlv', 'log_dlv'}
            What to return. Call prices are undiscounted and relative to the
            forward. Every surface is free of static arbitrage whatever the
            quantity, because the model generates DLVs.
        seed : int, optional
            Makes the sample reproducible.
        initial_states : ndarray, optional
            See :meth:`sample_log_dlvs`.

        Returns
        -------
        ndarray, shape (n_paths, n_steps, n_strikes, n_maturities)
        """
        if quantity not in QUANTITIES:
            raise ValueError(f"Unknown quantity '{quantity}', expected one of {QUANTITIES}")
        if seed is not None:
            tf.random.set_seed(seed)
            if hasattr(self.model, 'rng'):
                self.model.rng = np.random.default_rng(seed)
        log_dlvs = self.sample_log_dlvs(n_paths, n_steps, np.random.default_rng(seed), initial_states)
        log_dlvs = log_dlvs.reshape(n_paths, n_steps, len(self.strikes), len(self.maturities))
        if quantity == 'log_dlv':
            return log_dlvs
        if quantity == 'dlv':
            return np.exp(log_dlvs)
        convert = dlv_to_implied_vol if quantity == 'implied_vol' else dlv_to_call_prices
        return convert(np.exp(log_dlvs), self.strikes, self.maturities)

    def save(self, directory):
        """Save the simulator to ``directory``."""
        os.makedirs(directory, exist_ok=True)
        self.model.save(directory)
        np.savez(os.path.join(directory, 'simulator.npz'), strikes=self.strikes, maturities=self.maturities,
                 history=self.history, **{f'transform_{k}': v for k, v in self.transform.state().items()})
        with open(os.path.join(directory, 'simulator.json'), 'w') as f:
            json.dump({'model_class': type(self.model).__name__}, f, indent=2)

    @classmethod
    def load(cls, directory):
        """Load a simulator saved with :meth:`save`."""
        with open(os.path.join(directory, 'simulator.json')) as f:
            model = MODEL_CLASSES[json.load(f)['model_class']].load(directory)
        with np.load(os.path.join(directory, 'simulator.npz')) as data:
            prefix = 'transform_'
            transform = FeatureTransform.from_state({k[len(prefix):]: data[k] for k in data.files
                                                     if k.startswith(prefix)})
            return cls(model, transform, data['strikes'], data['maturities'], data['history'])
