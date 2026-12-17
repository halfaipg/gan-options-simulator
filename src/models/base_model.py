"""
Shared adversarial training logic for the generative models.
"""

import json
import os
from abc import ABC, abstractmethod
from datetime import datetime

import numpy as np
import tensorflow as tf

from ..utils.helpers import calculate_time_difference, ensure_dir


class BaseGAN(ABC):
    """
    Base class for GAN-trained time series generators.

    Subclasses build the two networks and define what the discriminator sees:
    :meth:`real_samples` and :meth:`fake_samples` both return a tensor of shape
    (batch, time, output_dim), so the losses and penalties below are shared.

    Parameters
    ----------
    name : str
        Model name, used for logs.
    output_dim : int
        Dimension of the generated series (number of DLVs or principal components).
    noise_dim : int
        Dimension of the Gaussian noise fed to the generator per time step.
    loss : {'gan', 'wgan-gp'}
        'gan' is the objective of Goodfellow et al. (2014) with the
        non-saturating generator loss; 'wgan-gp' is Gulrajani et al. (2017).
    gp_weight : float
        Gradient penalty weight for 'wgan-gp'.
    r1_gamma : float
        Weight of the R1 gradient penalty on real samples (Mescheder et al.,
        2018) for 'gan'; 0 disables it.
    spectral_norm : {'none', 'discriminator', 'both'}
        Spectral normalisation (Miyato et al., 2018) of every weight matrix of
        the discriminator, or of discriminator and generator (Brock et al.,
        2018). After each update the matrices are divided by their largest
        singular value, tracked by one power-iteration step.
    ema_decay : float
        If positive, an exponential moving average of the generator weights
        with this decay is kept during training and used for evaluation, model
        selection and, after training, generation. Averaging damps the
        oscillation of adversarial training. 0 disables it.
    noise_df : float, optional
        Degrees of freedom of Student-t noise; Gaussian noise (the paper's
        choice) if None.
    n_critic : int, optional
        Discriminator updates per generator update (default 1 for 'gan', 5 for 'wgan-gp').
    learning_rate : float, optional
        Adam learning rate (default 2e-4 for 'gan', 1e-4 for 'wgan-gp').
    log_dir : str, optional
        Directory for the weights and the training history. Nothing is written if None.
    """

    def __init__(self, name, output_dim, noise_dim, loss='gan', gp_weight=10.0, r1_gamma=0.0,
                 spectral_norm='none', ema_decay=0.0, noise_df=None, n_critic=None, learning_rate=None, log_dir=None):
        if loss not in ('gan', 'wgan-gp'):
            raise ValueError(f"Unknown loss '{loss}', expected 'gan' or 'wgan-gp'")
        if spectral_norm not in ('none', 'discriminator', 'both'):
            raise ValueError(f"Unknown spectral_norm '{spectral_norm}', expected 'none', 'discriminator' or 'both'")
        self.name = name
        self.spectral_norm = spectral_norm
        self.ema_decay = ema_decay
        self.noise_df = noise_df
        self.output_dim = output_dim
        self.noise_dim = noise_dim
        self.loss = loss
        self.gp_weight = gp_weight
        self.r1_gamma = r1_gamma
        self.n_critic = n_critic or (5 if loss == 'wgan-gp' else 1)

        wasserstein = loss == 'wgan-gp'
        self.learning_rate = learning_rate = learning_rate or (1e-4 if wasserstein else 2e-4)
        beta_1, beta_2 = (0.0, 0.9) if wasserstein else (0.5, 0.999)
        self.generator_optimizer = tf.keras.optimizers.Adam(learning_rate, beta_1=beta_1, beta_2=beta_2)
        self.discriminator_optimizer = tf.keras.optimizers.Adam(learning_rate, beta_1=beta_1, beta_2=beta_2)

        self.generator = self.build_generator()
        self.discriminator = self.build_discriminator()

        self._discriminator_sn = self._spectral_state(self.discriminator, spectral_norm != 'none')
        self._generator_sn = self._spectral_state(self.generator, spectral_norm == 'both')
        self._ema = ([tf.Variable(w, trainable=False) for w in self.generator.trainable_variables]
                     if ema_decay > 0 else [])

        self.log_dir = log_dir
        self.history = {'gen_loss': [], 'disc_loss': [], 'scores': [], 'selected_generator_step': None}
        self.generator_steps = 0
        self._discriminator_step = tf.function(self._discriminator_step)
        self._generator_step = tf.function(self._generator_step)

    # -- to be provided by subclasses ---------------------------------------

    @abstractmethod
    def build_generator(self):
        """Return the generator network."""

    @abstractmethod
    def build_discriminator(self):
        """Return the discriminator, mapping (batch, time, output_dim) to one logit per sample."""

    @abstractmethod
    def real_samples(self, batch):
        """Discriminator input built from a batch of training data."""

    @abstractmethod
    def fake_samples(self, batch, training):
        """Discriminator input built from generator output for the same batch."""

    @abstractmethod
    def generate_paths(self, n_paths, n_steps, initial_states=None):
        """Generate ``n_paths`` paths of length ``n_steps``; returns (n_paths, n_steps, output_dim)."""

    # -- noise and weight averaging ---------------------------------------------

    def sample_noise(self, shape):
        """Noise fed to the generator: standard normal, or Student-t scaled to unit variance."""
        noise = tf.random.normal(shape)
        if self.noise_df is None:
            return noise
        half = self.noise_df / 2.0
        mixing = tf.random.gamma(shape, alpha=half, beta=half)
        return noise / tf.sqrt(mixing) * np.sqrt((self.noise_df - 2.0) / self.noise_df)

    def _swap_averaged_weights(self):
        """Exchange the generator weights with their moving average (call twice to undo)."""
        for weight, average in zip(self.generator.trainable_variables, self._ema):
            current = weight.numpy()
            weight.assign(average)
            average.assign(current)

    # -- spectral normalisation -------------------------------------------------

    def _spectral_state(self, network, enabled):
        """Pairs (weight matrix, power-iteration vector) for the kernels of ``network``."""
        if not enabled:
            return []
        state = [(w, tf.Variable(tf.random.normal([1, w.shape[-1]]), trainable=False))
                 for w in network.trainable_variables if len(w.shape) >= 2]
        for _ in range(10):  # converge the power iteration before training starts
            self._normalize(state)
        return state

    @staticmethod
    def _normalize(state):
        for weight, u in state:
            matrix = tf.reshape(weight, [-1, weight.shape[-1]])
            v = tf.math.l2_normalize(tf.matmul(u, matrix, transpose_b=True))
            u_new = tf.math.l2_normalize(tf.matmul(v, matrix))
            sigma = tf.matmul(tf.matmul(v, matrix), u_new, transpose_b=True)[0, 0]
            u.assign(u_new)
            weight.assign(weight / tf.maximum(sigma, 1e-12))

    # -- losses ---------------------------------------------------------------

    def _gradient_penalty(self, samples, target):
        """E[(||grad_x D(x)|| - target)^2] over the batch."""
        with tf.GradientTape() as tape:
            tape.watch(samples)
            logits = self.discriminator(samples, training=True)
        gradients = tape.gradient(logits, samples)
        norms = tf.sqrt(tf.reduce_sum(tf.square(gradients), axis=[1, 2]) + 1e-12)
        return tf.reduce_mean(tf.square(norms - target))

    def _discriminator_step(self, batch):
        real = self.real_samples(batch)
        fake = self.fake_samples(batch, training=True)
        with tf.GradientTape() as tape:
            real_logits = self.discriminator(real, training=True)
            fake_logits = self.discriminator(fake, training=True)
            if self.loss == 'wgan-gp':
                loss = tf.reduce_mean(fake_logits) - tf.reduce_mean(real_logits)
                epsilon = tf.random.uniform([tf.shape(real)[0], 1, 1])
                loss += self.gp_weight * self._gradient_penalty(epsilon * real + (1.0 - epsilon) * fake, 1.0)
            else:
                loss = (tf.reduce_mean(tf.nn.softplus(-real_logits))
                        + tf.reduce_mean(tf.nn.softplus(fake_logits)))
                if self.r1_gamma > 0:
                    loss += 0.5 * self.r1_gamma * self._gradient_penalty(real, 0.0)
        variables = self.discriminator.trainable_variables
        self.discriminator_optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))
        self._normalize(self._discriminator_sn)
        return loss

    def _generator_step(self, batch):
        with tf.GradientTape() as tape:
            fake_logits = self.discriminator(self.fake_samples(batch, training=True), training=True)
            if self.loss == 'wgan-gp':
                loss = -tf.reduce_mean(fake_logits)
            else:
                loss = tf.reduce_mean(tf.nn.softplus(-fake_logits))
        variables = self.generator.trainable_variables
        self.generator_optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))
        self._normalize(self._generator_sn)
        for weight, average in zip(variables, self._ema):
            average.assign(self.ema_decay * average + (1.0 - self.ema_decay) * weight)
        return loss

    # -- training -------------------------------------------------------------

    def train(self, dataset, epochs=100, eval_fn=None, eval_every=100, selection_fn=None, verbose=1):
        """
        Train the model.

        Parameters
        ----------
        dataset : tf.data.Dataset
            Batches of training data in the format expected by the subclass.
        epochs : int
            Number of passes over the dataset.
        eval_fn : callable, optional
            ``eval_fn(model) -> dict`` of scores, called every ``eval_every``
            generator updates (the paper evaluates every 100).
        eval_every : int
            Number of generator updates between evaluations.
        selection_fn : callable, optional
            ``selection_fn(scores) -> float``, lower is better. If given, the
            generator weights with the best value over all evaluations are
            restored at the end of training. GAN training does not converge
            monotonically, and the paper likewise reports the best-scoring
            parameters.
        verbose : int
            0 is silent, 1 prints one line per epoch and per evaluation.

        Returns
        -------
        dict
            History with per-epoch mean losses and the evaluation scores.
        """
        start_time = datetime.now()
        step = 0
        best_value, best_weights, best_step = np.inf, None, None
        for epoch in range(epochs):
            disc_losses, gen_losses = [], []
            for batch in dataset:
                disc_losses.append(self._discriminator_step(batch))
                step += 1
                if step % self.n_critic:
                    continue
                gen_losses.append(self._generator_step(batch))
                self.generator_steps += 1
                if eval_fn is not None and self.generator_steps % eval_every == 0:
                    self._swap_averaged_weights()
                    scores = eval_fn(self)
                    self.history['scores'].append({'generator_step': self.generator_steps, **scores})
                    if selection_fn is not None and selection_fn(scores) < best_value:
                        best_value, best_step = selection_fn(scores), self.generator_steps
                        best_weights = self.generator.get_weights()
                    self._swap_averaged_weights()
                    if verbose:
                        print(f"  step {self.generator_steps}: "
                              + ", ".join(f"{k}={v:.3f}" for k, v in scores.items()))

            disc_loss = float(np.mean(disc_losses))
            gen_loss = float(np.mean(gen_losses)) if gen_losses else float('nan')
            self.history['disc_loss'].append(disc_loss)
            self.history['gen_loss'].append(gen_loss)
            if verbose:
                print(f"[{self.name}] epoch {epoch + 1}/{epochs} - disc_loss: {disc_loss:.4f}, "
                      f"gen_loss: {gen_loss:.4f} - {calculate_time_difference(start_time)}")

        if best_weights is None:
            self._swap_averaged_weights()  # generate with the averaged weights
        else:
            self.generator.set_weights(best_weights)
            self.history['selected_generator_step'] = best_step
            if verbose:
                print(f"[{self.name}] restored the generator from step {best_step} (selection score {best_value:.3f})")
        if self.log_dir is not None:
            self.save_weights(self.log_dir)
            with open(os.path.join(self.log_dir, 'history.json'), 'w') as f:
                json.dump(self.history, f, indent=2)
        return self.history

    # -- persistence ----------------------------------------------------------

    def save_weights(self, directory):
        """Save generator and discriminator weights to ``directory``."""
        ensure_dir(directory)
        self.generator.save_weights(os.path.join(directory, 'generator.weights.h5'))
        self.discriminator.save_weights(os.path.join(directory, 'discriminator.weights.h5'))

    def load_weights(self, directory):
        """Load weights saved by :meth:`save_weights`."""
        self.generator.load_weights(os.path.join(directory, 'generator.weights.h5'))
        self.discriminator.load_weights(os.path.join(directory, 'discriminator.weights.h5'))
        return self

    def get_config(self):
        """Constructor arguments as JSON-serialisable values; subclasses add their own."""
        return dict(output_dim=self.output_dim, noise_dim=self.noise_dim, loss=self.loss,
                    gp_weight=self.gp_weight, r1_gamma=self.r1_gamma, spectral_norm=self.spectral_norm,
                    ema_decay=self.ema_decay, noise_df=self.noise_df, n_critic=self.n_critic,
                    learning_rate=self.learning_rate)

    def save(self, directory):
        """Save the configuration and the weights, so that :meth:`load` can rebuild the model."""
        self.save_weights(directory)
        with open(os.path.join(directory, 'config.json'), 'w') as f:
            json.dump(self.get_config(), f, indent=2)

    @classmethod
    def load(cls, directory):
        """Rebuild a model saved with :meth:`save`."""
        with open(os.path.join(directory, 'config.json')) as f:
            return cls(**json.load(f)).load_weights(directory)

    def summary(self):
        """Print a summary of both networks."""
        self.generator.summary()
        self.discriminator.summary()
