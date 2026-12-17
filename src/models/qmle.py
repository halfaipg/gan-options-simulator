"""
Conditional Gaussian model trained by quasi maximum likelihood (qMLE): the
likelihood-based benchmark of Wiese et al. (2019).

The next observation given the state is assumed Gaussian with a diagonal
covariance matrix, ``X[t+1] | S[t] ~ N(mu(S[t]), diag(sigma(S[t])^2))``, where
``mu`` and ``sigma`` are the outputs of a recurrent network over the last L
observations. Training minimises the negative log-likelihood with early
stopping on the validation set.
"""

import json
import os

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

from .lstm_gan import IncrementFeatures


class QMLEModel:
    """
    Parameters
    ----------
    output_dim : int
        Dimension of the series.
    state_length : int
        Number of past observations L in the state.
    units : int
        Width of the LSTM and dense layers.
    increment_std : array-like of shape (output_dim,), optional
        Standard deviation of the one-step changes of each series (default 1).
        As in :class:`LSTMGAN`, the network models the next change in these units.
    learning_rate : float
        Adam learning rate.
    """

    def __init__(self, output_dim, state_length, units=64, increment_std=None, learning_rate=1e-3):
        self.name = 'qMLE'
        self.output_dim = output_dim
        self.state_length = state_length
        self.units = units
        self.learning_rate = learning_rate
        self.increment_std = (np.ones(output_dim, dtype=np.float32) if increment_std is None
                              else np.asarray(increment_std, dtype=np.float32))
        self.optimizer = tf.keras.optimizers.Adam(learning_rate)
        self.history = {'train_nll': [], 'val_nll': [], 'selected_epoch': None}

        state = layers.Input(shape=(state_length, output_dim), name='state')
        x = IncrementFeatures(self.increment_std)(state)
        x = layers.LSTM(units)(x)
        x = layers.Dense(units, activation='relu')(x)
        mean = layers.Dense(output_dim, name='mean')(x)
        log_std = layers.Dense(output_dim, name='log_std')(x)
        self.network = models.Model(state, [mean, log_std], name='qmle')

        self._train_step = tf.function(self._train_step)
        self._rollout = tf.function(self._rollout)

    def _nll(self, windows, training):
        """Mean negative log-likelihood (up to a constant) of the last step of each window."""
        state, target = windows[:, :-1, :], windows[:, -1, :]
        mean, log_std = self.network(state, training=training)
        z = ((target - state[:, -1, :]) / self.increment_std - mean) * tf.exp(-log_std)
        return tf.reduce_mean(tf.reduce_sum(0.5 * tf.square(z) + log_std, axis=-1))

    def _train_step(self, windows):
        with tf.GradientTape() as tape:
            loss = self._nll(windows, training=True)
        variables = self.network.trainable_variables
        self.optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))
        return loss

    def fit(self, train_windows, val_windows, max_epochs=200, patience=10, batch_size=64, verbose=1):
        """
        Fit to windows of shape (n, state_length + 1, output_dim), stopping when
        the validation likelihood has not improved for ``patience`` epochs and
        restoring the best weights.
        """
        train_windows = np.asarray(train_windows, dtype=np.float32)
        val_windows = tf.constant(np.asarray(val_windows, dtype=np.float32))
        dataset = (tf.data.Dataset.from_tensor_slices(train_windows)
                   .shuffle(len(train_windows)).batch(min(batch_size, len(train_windows))))
        best_value, best_weights, best_epoch = np.inf, self.network.get_weights(), 0
        for epoch in range(1, max_epochs + 1):
            train_nll = float(np.mean([self._train_step(batch) for batch in dataset]))
            val_nll = float(self._nll(val_windows, training=False))
            self.history['train_nll'].append(train_nll)
            self.history['val_nll'].append(val_nll)
            if val_nll < best_value:
                best_value, best_weights, best_epoch = val_nll, self.network.get_weights(), epoch
            elif epoch - best_epoch >= patience:
                break
        self.network.set_weights(best_weights)
        self.history['selected_epoch'] = best_epoch
        if verbose:
            print(f"[{self.name}] stopped after {epoch} epochs, best validation NLL {best_value:.4f} "
                  f"at epoch {best_epoch}")
        return self

    def save(self, directory):
        """Save the configuration and the weights, so that :meth:`load` can rebuild the model."""
        os.makedirs(directory, exist_ok=True)
        self.network.save_weights(os.path.join(directory, 'network.weights.h5'))
        config = dict(output_dim=self.output_dim, state_length=self.state_length, units=self.units,
                      increment_std=self.increment_std.tolist(), learning_rate=self.learning_rate)
        with open(os.path.join(directory, 'config.json'), 'w') as f:
            json.dump(config, f, indent=2)
        with open(os.path.join(directory, 'history.json'), 'w') as f:
            json.dump(self.history, f, indent=2)

    @classmethod
    def load(cls, directory):
        """Rebuild a model saved with :meth:`save`."""
        with open(os.path.join(directory, 'config.json')) as f:
            model = cls(**json.load(f))
        model.network.load_weights(os.path.join(directory, 'network.weights.h5'))
        return model

    def _rollout(self, state, n_steps):
        outputs = tf.TensorArray(tf.float32, size=n_steps)
        for i in tf.range(n_steps):
            mean, log_std = self.network(state, training=False)
            noise = tf.random.normal(tf.shape(mean))
            generated = state[:, -1, :] + self.increment_std * (mean + tf.exp(log_std) * noise)
            outputs = outputs.write(i, generated)
            state = tf.concat([state[:, 1:, :], generated[:, None, :]], axis=1)
        return tf.transpose(outputs.stack(), [1, 0, 2])

    def generate_paths(self, n_paths, n_steps, initial_states):
        """
        Generate paths by recursive sampling from initial states of shape
        (n_paths, state_length, output_dim). Returns (n_paths, n_steps, output_dim).
        """
        states = np.asarray(initial_states, dtype=np.float32)
        if states.ndim == 2:
            states = np.repeat(states[None], n_paths, axis=0)
        if states.shape != (n_paths, self.state_length, self.output_dim):
            raise ValueError(f"initial_states has shape {states.shape}, expected "
                             f"{(n_paths, self.state_length, self.output_dim)}")
        return self._rollout(tf.constant(states), tf.constant(n_steps)).numpy()
