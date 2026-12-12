import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from furax.mapmaking import interpolate_gaps
from furax.mapmaking.noise import (
    OneOverFNoiseModel,
    bin_periodogram,
    draw_stationary,
    periodogram,
    window_valid_fraction,
)


def _gaps(n_samples: int, padding: int) -> jax.Array:
    """Short gaps flagging 3% of the samples, before a padded tail."""
    gaps = jnp.zeros(n_samples, bool)
    for start in range(500, n_samples - padding - 100, 2_000):
        gaps = gaps.at[start : start + 60].set(True)
    return gaps


@jax.jit
def _periodogram(signal, padding):
    return periodogram(signal, fs=10.0, padding=padding)


@pytest.mark.parametrize('padding', [0, 4_096])
def test_periodogram_is_the_white_level(padding):
    # white noise of unit variance per sample: the one-sided PSD is 2 / fs
    signal = jax.random.normal(jax.random.key(0), (2, 2**15), dtype=jnp.float64)
    f, psd = _periodogram(signal, (0, padding))
    assert_allclose(f, jnp.fft.rfftfreq(2**15, 1 / 10.0))
    assert psd.shape == (2, f.size)
    assert jnp.all(psd[:, 0] == 0)  # differencing removes the zero frequency
    assert_allclose(jnp.mean(psd[:, 1:], axis=1), 2 / 10.0, rtol=0.02)


def test_periodogram_leaves_out_the_padding_of_each_channel():
    signal = jax.random.normal(jax.random.key(0), (2, 2**15), dtype=jnp.float64)
    before, after = jnp.array([0, 1_000]), jnp.array([4_096, 0])
    t = jnp.arange(2**15)
    padded = (t < before[:, None]) | (t >= 2**15 - after[:, None])
    _, expected = _periodogram(signal, (before, after))
    _, garbage = _periodogram(jnp.where(padded, 1e6, signal), (before, after))
    assert_allclose(garbage, expected, rtol=1e-10)


def test_periodogram_of_a_channel_all_padding_is_zero():
    signal = jax.random.normal(jax.random.key(0), (2, 256), dtype=jnp.float64)
    _, psd = _periodogram(signal, (0, jnp.array([0, 256])))
    assert jnp.all(psd[0, 1:] > 0)
    assert_array_equal(psd[1], 0)


def test_periodogram_without_padding_takes_all_samples():
    signal = jax.random.normal(jax.random.key(0), (2, 2**15), dtype=jnp.float64)
    _, psd = periodogram(signal, fs=10.0)
    _, expected = _periodogram(signal, (0, 0))
    assert_allclose(psd, expected, rtol=1e-10)


def test_periodogram_preserves_float32():
    signal = jax.random.normal(jax.random.key(0), (2, 256), dtype=jnp.float32)
    f, psd = periodogram(signal, fs=jnp.array(10.0, dtype=jnp.float32))
    assert f.dtype == psd.dtype == jnp.float32


def test_periodogram_fits_a_steep_spectrum():
    truth = OneOverFNoiseModel(*(jnp.array([v]) for v in (1.0, 3.0, 0.5, 1e-4)))
    # a stretch of a longer draw, which is not periodic over the stretch
    n = 2**15
    long = truth.draw(jax.random.key(0), jax.ShapeDtypeStruct((1, 4 * n), jnp.float64), 10.0)
    signal = long[:, n : 2 * n] + 100.0
    gaps = _gaps(n, 0)

    filled = interpolate_gaps(jnp.where(gaps, 1e6, signal), ~gaps)
    model = OneOverFNoiseModel.fit(*_periodogram(filled, (0, 0)))

    assert_allclose(model.sigma, truth.sigma, rtol=0.02)
    assert_allclose(model.alpha, truth.alpha, rtol=0.05)
    assert_allclose(model.fk, truth.fk, rtol=0.1)


@pytest.mark.parametrize('padding', [0, 4_096])
@pytest.mark.parametrize('length', [10, 1_000], ids=['short gaps', 'long gaps'])
def test_valid_fraction_is_the_white_level_a_fill_without_noise_keeps(length, padding):
    # unit white noise, a fifth of it flagged
    n = 2**16
    signal = jax.random.normal(jax.random.key(0), (8, n), dtype=jnp.float64)
    gaps = jnp.zeros(n, bool)
    for start in range(1_000, n - padding - length, 5 * length):
        gaps = gaps.at[start : start + length].set(True)
    padded = jnp.arange(n) >= n - padding
    f, psd = _periodogram(interpolate_gaps(signal, ~(gaps | padded)), (0, padding))
    white = jnp.mean(psd[:, f > 1.0]) / (2 / 10.0)
    fraction = window_valid_fraction(jnp.broadcast_to(gaps, signal.shape), padding=(0, padding))
    assert fraction.shape == (8,)
    assert white < 0.85
    assert_allclose(white / fraction, 1, rtol=0.01)


def test_valid_fraction_of_a_window_of_gaps_only_is_zero():
    gaps = jnp.broadcast_to(jnp.array([[False], [True]]), (2, 256))
    assert_allclose(window_valid_fraction(gaps), [1.0, 0.0])


@pytest.mark.parametrize('padding', [1, 3])
def test_bin_periodogram_averages_the_ordinates_of_each_bin(padding):
    # a PSD equal to the frequency: each bin of kept ordinates averages both alike
    fs, n = 10.0, 2**14
    f = jnp.fft.rfftfreq(n, 1 / fs)
    duration = jnp.full((2, 3), n / fs / padding)  # the TOD spans a third of a padded transform
    psd = jnp.broadcast_to(f, (2, 3, f.size))
    keep = jnp.ones((3, f.size), bool).at[1, 300:310].set(False)  # a masked band, one channel
    f_bin, psd_bin, weight = jax.jit(bin_periodogram)(f, psd, duration=duration, keep=keep)
    # bins 0 to 99 of one resolution, then 1% wide up to 8192 resolutions: 100 + 443
    assert f_bin.shape == psd_bin.shape == weight.shape == (2, 3, 543)
    filled = weight > 0
    assert_allclose(psd_bin[filled], f_bin[filled], rtol=1e-12)
    # one independent ordinate per resolution 1 / T, from half a resolution up
    kept = (f * duration[0, 0] >= 0.5) & keep
    assert_allclose(jnp.sum(weight, -1), jnp.broadcast_to(jnp.sum(kept, -1) / padding, (2, 3)))
    assert_array_equal(psd_bin[~filled], 0)


@pytest.mark.parametrize('n_frequencies', [16, 18])
def test_draw_stationary_rejects_a_psd_of_another_length(n_frequencies):
    with pytest.raises(ValueError, match='17 frequencies'):
        draw_stationary(jax.random.key(0), jnp.ones((3, n_frequencies)), 32, 8.0)
