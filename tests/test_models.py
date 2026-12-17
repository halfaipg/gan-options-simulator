import numpy as np
import pytest
import tensorflow as tf

from src.data.dimension_reduction import FeatureTransform
from src.models.lstm_gan import LSTMGAN
from src.models.qmle import QMLEModel
from src.models.tcn_gan import TCNGAN
from src.models.var import VARModel
from src.utils.helpers import create_time_windows


def dataset(windows, batch_size=16):
    return tf.data.Dataset.from_tensor_slices(windows.astype(np.float32)).batch(batch_size, drop_remainder=True)


@pytest.fixture
def series():
    rng = np.random.default_rng(0)
    x = np.zeros((300, 4))
    for t in range(1, len(x)):
        x[t] = 0.9 * x[t - 1] + rng.standard_normal(4)
    return x


@pytest.mark.parametrize("options", [dict(loss='gan'), dict(loss='gan', r1_gamma=1.0), dict(loss='wgan-gp'),
                                      dict(loss='gan', rollout_steps=3)])
def test_lstm_gan_trains_both_networks(series, options):
    model = LSTMGAN(4, state_length=5, noise_dim=8, generator_units=16, discriminator_units=16, **options)
    windows = create_time_windows(series, 5 + model.rollout_steps)
    before = [[w.copy() for w in net.get_weights()] for net in (model.generator, model.discriminator)]
    history = model.train(dataset(windows), epochs=1, verbose=0)
    assert np.isfinite(history['disc_loss'][-1]) and np.isfinite(history['gen_loss'][-1])
    for net, old in zip((model.generator, model.discriminator), before):
        assert any(not np.array_equal(a, b) for a, b in zip(net.get_weights(), old)), net.name

    paths = model.generate_paths(3, 20, windows[:3, :5])
    assert paths.shape == (3, 20, 4) and np.all(np.isfinite(paths))


def test_lstm_gan_rollout_feeds_generated_values_back(series):
    model = LSTMGAN(4, state_length=5, noise_dim=8, generator_units=16, discriminator_units=16)
    state = series[:5].astype(np.float32)
    tf.random.set_seed(1)
    paths = model.generate_paths(1, 3, state)
    tf.random.set_seed(1)
    first = model.generate_paths(1, 1, state)
    np.testing.assert_allclose(paths[:, :1], first, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError):
        model.generate_paths(2, 3)


@pytest.mark.parametrize("loss", ['gan', 'wgan-gp'])
def test_tcn_gan(series, loss):
    model = TCNGAN(4, receptive_field=8, noise_dim=4, hidden_units=8, loss=loss)
    history = model.train(dataset(create_time_windows(series, 8)), epochs=1, verbose=0)
    assert np.isfinite(history['disc_loss'][-1])
    assert model.generate_paths(2, 50).shape == (2, 50, 4)
    with pytest.raises(ValueError):
        TCNGAN(4, receptive_field=100)


def test_save_and_load_weights(series, tmp_path):
    model = LSTMGAN(4, state_length=5, noise_dim=8, generator_units=16, discriminator_units=16)
    model.save_weights(str(tmp_path))
    other = LSTMGAN(4, state_length=5, noise_dim=8, generator_units=16, discriminator_units=16)
    other.load_weights(str(tmp_path))
    for a, b in zip(model.generator.get_weights(), other.generator.get_weights()):
        np.testing.assert_array_equal(a, b)


def test_var_recovers_coefficients():
    rng = np.random.default_rng(0)
    A = np.array([[0.8, 0.1], [0.0, 0.5]])
    x = np.zeros((5000, 2))
    for t in range(1, len(x)):
        x[t] = A @ x[t - 1] + 0.1 * rng.standard_normal(2)
    model = VARModel(order=1, seed=0).fit(create_time_windows(x, 2))
    np.testing.assert_allclose(model.coefficients[:2].T, A, atol=0.05)
    paths = model.generate_paths(4, 100, x[:1])
    assert paths.shape == (4, 100, 2)
    assert abs(paths.std() - x.std()) < 0.1


@pytest.mark.parametrize("n_components", [None, 2])
def test_feature_transform(series, n_components):
    transform = FeatureTransform(n_components).fit(series)
    features = transform.encode(series)
    assert features.shape == (300, n_components or 4)
    np.testing.assert_allclose(features.std(axis=0), 1.0, atol=1e-6)
    if n_components is None:
        np.testing.assert_allclose(transform.decode(features), series, atol=1e-6)
    paths = transform.decode(np.stack([features, features]))
    assert paths.shape == (2, 300, 4)
    np.testing.assert_allclose(paths[0], transform.decode(features))


@pytest.mark.parametrize("mode, normalised", [('discriminator', (False, True)), ('both', (True, True))])
def test_spectral_normalisation(series, mode, normalised):
    model = LSTMGAN(4, state_length=5, noise_dim=8, generator_units=16, discriminator_units=16,
                    spectral_norm=mode, r1_gamma=1.0)
    model.train(dataset(create_time_windows(series, 6)), epochs=2, verbose=0)
    for network, expected in zip((model.generator, model.discriminator), normalised):
        norms = [np.linalg.svd(w.numpy().reshape(-1, w.shape[-1]), compute_uv=False)[0]
                 for w in network.trainable_variables if len(w.shape) >= 2]
        assert np.allclose(norms, 1.0, atol=0.05) == expected
    with pytest.raises(ValueError):
        LSTMGAN(4, state_length=5, spectral_norm='generator')


def test_qmle_learns_a_gaussian_autoregression():
    rng = np.random.default_rng(0)
    x = np.zeros((3000, 2))
    for t in range(1, len(x)):
        x[t] = 0.9 * x[t - 1] + [0.3, 0.1] * rng.standard_normal(2)
    windows = create_time_windows(x, 4)
    tf.keras.utils.set_random_seed(0)
    model = QMLEModel(2, state_length=3, units=16, increment_std=np.diff(x, axis=0).std(axis=0))
    model.fit(windows[::2], windows[1::2], max_epochs=30, patience=5, verbose=0)
    assert model.history['val_nll'][model.history['selected_epoch'] - 1] == min(model.history['val_nll'])

    paths = model.generate_paths(20, 500, windows[:20, :3])
    assert paths.shape == (20, 500, 2)
    np.testing.assert_allclose(paths[:, 100:].std(axis=(0, 1)), x.std(axis=0), rtol=0.25)
    np.testing.assert_allclose(np.diff(paths, axis=1).std(axis=(0, 1)), np.diff(x, axis=0).std(axis=0), rtol=0.15)


def test_weight_averaging_is_used_after_training(series):
    tf.keras.utils.set_random_seed(0)
    model = LSTMGAN(4, state_length=5, noise_dim=8, generator_units=16, discriminator_units=16, ema_decay=0.5)
    initial = [w.numpy() for w in model.generator.trainable_variables]
    batch = tf.constant(create_time_windows(series, 6)[:16].astype(np.float32))
    model._discriminator_step(batch)
    model._generator_step(batch)
    stepped = [w.numpy() for w in model.generator.trainable_variables]
    for average, before, after in zip(model._ema, initial, stepped):
        np.testing.assert_allclose(average.numpy(), 0.5 * before + 0.5 * after, rtol=1e-5, atol=1e-7)

    model.train(dataset(create_time_windows(series, 6)), epochs=1, verbose=0)
    raw = [average.numpy() for average in model._ema]  # after the final swap these hold the raw weights
    assert any(not np.array_equal(w.numpy(), r) for w, r in zip(model.generator.trainable_variables, raw))


def test_student_noise_has_unit_variance_and_heavy_tails():
    tf.random.set_seed(0)
    model = TCNGAN(2, receptive_field=4, noise_dim=2, hidden_units=4, noise_df=5.0)
    noise = model.sample_noise([200000, 2]).numpy()
    assert abs(noise.std() - 1.0) < 0.03
    assert np.mean(noise ** 4) / np.mean(noise ** 2) ** 2 > 5.0  # 3 for a Gaussian
    assert abs(TCNGAN(2, receptive_field=4, noise_dim=2, hidden_units=4).sample_noise([200000, 2]).numpy().std() - 1) < 0.01
