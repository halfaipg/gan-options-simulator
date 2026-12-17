"""
Unconditional temporal convolutional GAN: the TCN benchmark of Wiese et al.
(2019), following Quant GANs (Wiese et al., 2019b).

The generator is a causal dilated convolution over i.i.d. noise,
``X[t+1] = g(Z[t+1], ..., Z[t+1-L])`` where L + 1 is its receptive field.
There is no conditioning on past observations: all temporal dependence has to
be created from the noise inside the receptive field.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

from .base_model import BaseGAN


def build_tcn(input_dim, output_dim, hidden_units, receptive_field, name):
    """
    Stack of residual blocks of causal convolutions with kernel size 2 and
    dilations 1, 2, 4, ... No padding is used, so an input of length T gives an
    output of length ``T - receptive_field + 1``.
    """
    n_blocks = int(np.log2(receptive_field))
    if 2 ** n_blocks != receptive_field or n_blocks < 1:
        raise ValueError("receptive_field must be a power of two, at least 2")

    inputs = layers.Input(shape=(None, input_dim))
    x = inputs
    for block in range(n_blocks):
        dilation = 2 ** block
        y = layers.Conv1D(hidden_units, 2, dilation_rate=dilation)(x)
        y = layers.LeakyReLU(0.2)(y)
        y = layers.Conv1D(hidden_units, 1)(y)
        y = layers.LeakyReLU(0.2)(y)
        skip = layers.Cropping1D((dilation, 0))(x)
        if block == 0:
            skip = layers.Conv1D(hidden_units, 1)(skip)
        x = layers.Add()([y, skip])
    outputs = layers.Conv1D(output_dim, 1)(x)
    return models.Model(inputs, outputs, name=name)


class TCNGAN(BaseGAN):
    """
    GAN with TCN generator and discriminator.

    Training batches are windows of shape (batch, window, output_dim) with
    ``window >= receptive_field``; the discriminator scores every sub-window of
    length ``receptive_field`` and averages.

    Parameters
    ----------
    output_dim : int
        Dimension of the series.
    receptive_field : int
        Receptive field of generator and discriminator, a power of two
        (256 in the paper).
    noise_dim : int
        Dimension of the noise per time step.
    hidden_units : int
        Number of channels in the convolutions.
    **kwargs
        Training options, see :class:`BaseGAN`.
    """

    def __init__(self, output_dim, receptive_field=256, noise_dim=32, hidden_units=64, **kwargs):
        self.receptive_field = receptive_field
        self.hidden_units = hidden_units
        super().__init__('TCN-GAN', output_dim, noise_dim, **kwargs)

    def build_generator(self):
        return build_tcn(self.noise_dim, self.output_dim, self.hidden_units, self.receptive_field, 'generator')

    def build_discriminator(self):
        tcn = build_tcn(self.output_dim, 1, self.hidden_units, self.receptive_field, 'discriminator_tcn')
        inputs = layers.Input(shape=(None, self.output_dim))
        logits = layers.GlobalAveragePooling1D()(tcn(inputs))
        return models.Model(inputs, logits, name='discriminator')

    def _sample(self, n_paths, n_steps, training=False):
        noise = self.sample_noise([n_paths, n_steps + self.receptive_field - 1, self.noise_dim])
        return self.generator(noise, training=training)

    def get_config(self):
        return dict(super().get_config(), receptive_field=self.receptive_field, hidden_units=self.hidden_units)

    def real_samples(self, batch):
        return batch

    def fake_samples(self, batch, training):
        return self._sample(tf.shape(batch)[0], tf.shape(batch)[1], training=training)

    def generate_paths(self, n_paths, n_steps, initial_states=None):
        """
        Generate paths from noise. ``initial_states`` is ignored: the model is unconditional.

        Returns
        -------
        ndarray, shape (n_paths, n_steps, output_dim)
        """
        return self._sample(n_paths, n_steps).numpy()
