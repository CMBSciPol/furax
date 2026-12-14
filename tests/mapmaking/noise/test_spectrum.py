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


def _gaps(n_samples: int) -> jax.Array:
    """Short gaps flagging 3% of the samples."""
    gaps = jnp.zeros(n_samples, bool)
    for start in range(500, n_samples - 100, 2_000):
        gaps = gaps.at[start : start + 60].set(True)
    return gaps


@jax.jit
def _periodogram(signal, padding):
    return periodogram(signal, fs=10.0, padding=padding)


@pytest.mark.parametrize('padding', [0, 4_096])
def test_periodogram_is_the_white_level(padding):
    # white noise of unit variance per sample: the one-sided PSD is 2 / fs
    signal = jax.random.normal(jax.random.key(0), (2, 2**15), dtype=jnp.float64)
    f, psd, keep = _periodogram(signal, (0, padding))
    # the frequencies of the window, then its Nyquist frequency repeated with a zero PSD
    m = (2**15 - padding) // 2 + 1
    assert f.shape == (2**14 + 1,)
    assert_allclose(f[:m], jnp.fft.rfftfreq(2**15 - padding, 1 / 10.0))
    assert_allclose(f[m:], 5.0)
    assert psd.shape == (2, f.size)
    assert_array_equal(psd[:, m:], 0)
    assert jnp.all(psd[:, 0] == 0)  # differencing removes the zero frequency
    # the frequencies of the window, but zero
    k = jnp.arange(f.size)
    assert_array_equal(keep, (k > 0) & (k < m))
    assert_allclose(jnp.mean(psd[:, 1:m], axis=1), 2 / 10.0, rtol=0.02)


@pytest.mark.parametrize('n_window', [10_000, 10_001], ids=['even', 'odd'])
def test_padded_periodogram_is_that_of_its_window(n_window):
    # one buffer for every window, as in a bucket: a single compilation
    signal = jax.random.normal(jax.random.key(0), (2, n_window), dtype=jnp.float64).cumsum(-1)
    f_window, expected, _ = periodogram(signal, fs=10.0)
    padded = jnp.pad(signal, ((0, 0), (0, 2**15 - n_window)), constant_values=1e6)
    f, psd, _ = _periodogram(padded, (0, 2**15 - n_window))
    assert_allclose(f[: f_window.size], f_window)
    assert_allclose(psd[:, : f_window.size], expected, rtol=1e-8, atol=1e-12 * jnp.max(expected))


def test_periodogram_leaves_out_the_padding():
    signal = jax.random.normal(jax.random.key(0), (2, 2**15), dtype=jnp.float64)
    before, after = 1_000, 4_096
    t = jnp.arange(2**15)
    padded = (t < before) | (t >= 2**15 - after)
    _, expected, _ = _periodogram(signal, (before, after))
    _, garbage, _ = _periodogram(jnp.where(padded, 1e6, signal), (before, after))
    assert_allclose(garbage, expected, rtol=1e-10)


def test_periodogram_of_a_window_all_padding_is_zero():
    signal = jax.random.normal(jax.random.key(0), (2, 256), dtype=jnp.float64)
    f, psd, keep = _periodogram(signal, (0, 256))
    assert jnp.all(jnp.isfinite(f))
    assert_array_equal(psd, 0)
    assert not jnp.any(keep)


def test_periodogram_preserves_float32():
    signal = jax.random.normal(jax.random.key(0), (2, 256), dtype=jnp.float32)
    f, psd, _ = periodogram(signal, fs=jnp.array(10.0, dtype=jnp.float32))
    assert f.dtype == psd.dtype == jnp.float32


def test_periodogram_fits_a_steep_spectrum():
    truth = OneOverFNoiseModel(*(jnp.array([v]) for v in (1.0, 3.0, 0.5, 1e-4)))
    # a stretch of a longer draw, which is not periodic over the stretch
    n = 2**15
    long = truth.draw(jax.random.key(0), jax.ShapeDtypeStruct((1, 4 * n), jnp.float64), 10.0)
    signal = long[:, n : 2 * n] + 100.0
    gaps = _gaps(n)

    filled = interpolate_gaps(jnp.where(gaps, 1e6, signal), ~gaps, 10.0)
    model = OneOverFNoiseModel.fit(*_periodogram(filled, (0, 0)))

    assert_allclose(model.sigma, truth.sigma, rtol=0.02)
    assert_allclose(model.alpha, truth.alpha, rtol=0.05)
    assert_allclose(model.fk, truth.fk, rtol=0.1)


@pytest.mark.parametrize('padding', [0, 4_096])
@pytest.mark.parametrize('length', [10, 1_000], ids=['short gaps', 'long gaps'])
# at a low sample rate, the edge means of the fill hold a few samples, and it keeps part of their
# white noise: short gaps then read a lower level
@pytest.mark.parametrize(('fs', 'rtol'), [(200.0, 0.01), (8.0, 0.05)])
def test_valid_fraction_is_the_white_level_a_fill_without_noise_keeps(length, padding, fs, rtol):
    # unit white noise, a fifth of it flagged
    n = 2**16
    signal = jax.random.normal(jax.random.key(0), (8, n), dtype=jnp.float64)
    gaps = jnp.zeros(n, bool)
    for start in range(1_000, n - padding - length, 5 * length):
        gaps = gaps.at[start : start + length].set(True)
    padded = jnp.arange(n) >= n - padding
    filled = interpolate_gaps(signal, ~(gaps | padded), fs)
    f, psd, keep = periodogram(filled, fs=fs, padding=(0, padding))
    white = jnp.mean(psd[:, keep & (f > fs / 10)]) / (2 / fs)
    fraction = window_valid_fraction(jnp.broadcast_to(gaps, signal.shape), padding=(0, padding))
    assert fraction.shape == (8,)
    assert white < 0.85
    assert_allclose(white / fraction, 1, rtol=rtol)


def test_valid_fraction_of_a_window_of_gaps_only_is_zero():
    gaps = jnp.broadcast_to(jnp.array([[False], [True]]), (2, 256))
    assert_allclose(window_valid_fraction(gaps), [1.0, 0.0])


def test_bin_periodogram_averages_the_ordinates_of_each_bin():
    # a PSD equal to the frequency: each bin of kept ordinates averages both alike
    fs, n = 10.0, 2**14
    f = jnp.fft.rfftfreq(n, 1 / fs)
    psd = jnp.broadcast_to(f, (2, 3, f.size))
    keep = jnp.ones((3, f.size), bool).at[1, 300:310].set(False)  # a masked band, one channel
    f_bin, psd_bin, weight = jax.jit(bin_periodogram)(f, psd, keep)
    # bins 0 to 99 of one resolution, then 1% wide up to 8192 resolutions: 100 + 443
    assert f_bin.shape == psd_bin.shape == weight.shape == (2, 3, 543)
    filled = weight > 0
    assert_allclose(psd_bin[filled], f_bin[filled], rtol=1e-12)
    # the weights count the kept ordinates, but the zero frequency
    kept = (f > 0) & keep
    assert_array_equal(jnp.sum(weight, -1), jnp.broadcast_to(jnp.sum(kept, -1), (2, 3)))
    assert_array_equal(psd_bin[~filled], 0)


@pytest.mark.parametrize('n_frequencies', [16, 18])
def test_draw_stationary_rejects_a_psd_of_another_length(n_frequencies):
    with pytest.raises(ValueError, match='17 frequencies'):
        draw_stationary(jax.random.key(0), jnp.ones((3, n_frequencies)), 32, 8.0)
