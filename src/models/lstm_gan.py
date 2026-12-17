"""
Conditional recurrent GAN: the main model of Wiese et al. (2019).

The generator maps noise and a state of the last L observations to the next
observation, ``X[t+1] = g(Z[t+1], S[t])`` with ``S[t] = [X[t-L+1], ..., X[t]]``.
The discriminator sees the state together with the next observation,
``d([S[t], X[t+1]])``, as a sequence of length L + 1.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

from .base_model import BaseGAN


class IncrementFeatures(layers.Layer):
    """
    Append scaled first differences to a sequence of levels:
    (batch, time, N) -> (batch, time, 2N), with a zero difference at the first step.

    The series are highly persistent, so one-step changes are small next to the
    levels; presenting them on a unit scale lets the networks see them.
    """

    def __init__(self, increment_std, **kwargs):
        super().__init__(**kwargs)
        self.inverse_std = tf.constant(1.0 / np.asarray(increment_std), dtype=tf.float32)

    def call(self, sequence):
        increments = (sequence[:, 1:, :] - sequence[:, :-1, :]) * self.inverse_std
        increments = tf.pad(increments, [[0, 0], [1, 0], [0, 0]])
        return tf.concat([sequence, increments], axis=-1)


class LSTMGAN(BaseGAN):
    """
    Conditional GAN with LSTM generator and discriminator.

    Training batches are windows of shape
    (batch, state_length + rollout_steps, output_dim).

    Parameters
    ----------
    output_dim : int
        Dimension of the series (number of DLVs, or of principal components).
    state_length : int
        Number of past observations L in the state.
    noise_dim : int
        Dimension of the noise vector.
    generator_units, discriminator_units : int
        Width of the LSTM and dense layers.
    rollout_steps : int
        Number of recursively generated steps the discriminator judges. With 1
        this is the paper's objective d([S[t], X[t+1]]). With k > 1 the generator
        is rolled forward k steps from a historical state and the discriminator
        sees [S[t], X[t+1], ..., X[t+k]], which also penalises errors that only
        show up when generated values are fed back into the state.
    increment_std : array-like of shape (output_dim,), optional
        Standard deviation of the one-step changes of each series (default 1).
        The generator network outputs the next change in these units,
        ``X[t+1] = X[t] + increment_std * net(Z, S)``, and both networks see past
        changes on the same scale. This is the same map g(Z, S), parameterised so
        that the persistence of the series does not have to be learned.
    **kwargs
        Training options, see :class:`BaseGAN`.
    """

    def __init__(self, output_dim, state_length, noise_dim=32, generator_units=64,
                 discriminator_units=64, rollout_steps=1, increment_std=None, residual=True, **kwargs):
        self.state_length = state_length
        self.rollout_steps = rollout_steps
        self.residual = residual
        self.generator_units = generator_units
        self.discriminator_units = discriminator_units
        self.increment_std = (np.ones(output_dim, dtype=np.float32) if increment_std is None
                              else np.asarray(increment_std, dtype=np.float32))
        super().__init__('LSTM-GAN', output_dim, noise_dim, **kwargs)
        self._rollout = tf.function(self._rollout)

    def build_generator(self):
        noise = layers.Input(shape=(self.noise_dim,), name='noise')
        state = layers.Input(shape=(self.state_length, self.output_dim), name='state')

        x = IncrementFeatures(self.increment_std)(state)
        x = layers.LSTM(self.generator_units)(x)
        x = layers.Concatenate()([x, noise])
        x = layers.Dense(self.generator_units, activation='relu')(x)
        x = layers.Dense(self.generator_units, activation='relu')(x)
        x = layers.Dense(self.output_dim)(x)
        if self.residual:
            x = layers.Rescaling(self.increment_std)(x)
            x = layers.Add()([x, state[:, -1, :]])
        return models.Model([noise, state], x, name='generator')

    def build_discriminator(self):
        sequence = layers.Input(shape=(self.state_length + self.rollout_steps, self.output_dim), name='state_and_next')
        # unrolled so that the gradient penalties can differentiate through it twice
        x = IncrementFeatures(self.increment_std)(sequence)
        x = layers.LSTM(self.discriminator_units, unroll=True)(x)
        x = layers.Dense(self.discriminator_units)(x)
        x = layers.LeakyReLU(0.2)(x)
        x = layers.Dense(1)(x)
        return models.Model(sequence, x, name='discriminator')

    def get_config(self):
        return dict(super().get_config(), state_length=self.state_length, rollout_steps=self.rollout_steps,
                    generator_units=self.generator_units, discriminator_units=self.discriminator_units,
                    increment_std=self.increment_std.tolist(), residual=self.residual)

    def real_samples(self, batch):
        return batch

    def fake_samples(self, batch, training):
        sequence = batch[:, :self.state_length, :]
        for _ in range(self.rollout_steps):
            noise = self.sample_noise([tf.shape(sequence)[0], self.noise_dim])
            generated = self.generator([noise, sequence[:, -self.state_length:, :]], training=training)
            sequence = tf.concat([sequence, generated[:, None, :]], axis=1)
        return sequence

    def _rollout(self, state, n_steps):
        outputs = tf.TensorArray(tf.float32, size=n_steps)
        for i in tf.range(n_steps):
            noise = self.sample_noise([tf.shape(state)[0], self.noise_dim])
            generated = self.generator([noise, state], training=False)
            outputs = outputs.write(i, generated)
            state = tf.concat([state[:, 1:, :], generated[:, None, :]], axis=1)
        return tf.transpose(outputs.stack(), [1, 0, 2])

    def generate_paths(self, n_paths, n_steps, initial_states=None):
        """
        Generate paths by recursive sampling, feeding generated values back into the state.

        Parameters
        ----------
        n_paths : int
        n_steps : int
        initial_states : ndarray, shape (n_paths, state_length, output_dim) or (state_length, output_dim)
            Initial states, typically sampled from the historical series.

        Returns
        -------
        ndarray, shape (n_paths, n_steps, output_dim)
            The generated steps (the initial states are not included).
        """
        if initial_states is None:
            raise ValueError("LSTMGAN is a conditional model and needs initial states")
        states = np.asarray(initial_states, dtype=np.float32)
        if states.ndim == 2:
            states = np.repeat(states[None], n_paths, axis=0)
        if states.shape != (n_paths, self.state_length, self.output_dim):
            raise ValueError(f"initial_states has shape {states.shape}, expected "
                             f"{(n_paths, self.state_length, self.output_dim)}")
        return self._rollout(tf.constant(states), tf.constant(n_steps)).numpy()
