import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose

from furax.mapmaking.noise import OneOverFNoiseModel, draw_stationary, periodogram
from furax.mapmaking.noise.spectrum import _fill_gaps


def _gaps(n_samples: int, padding: int) -> jax.Array:
    """Short gaps flagging 3% of the samples, then a padded tail."""
    valid = jnp.ones(n_samples, bool)
    for start in range(500, n_samples - padding - 100, 2_000):
        valid = valid.at[start : start + 60].set(False)
    return valid.at[n_samples - padding :].set(False)


@jax.jit
def _periodogram(signal, valid):
    return periodogram(signal, fs=10.0, valid=valid)


@pytest.mark.parametrize('padding', [0, 4_096])
def test_periodogram_is_the_white_level(padding):
    # white noise of unit variance per sample: the one-sided PSD is 2 / fs, filled gaps included
    signal = jax.random.normal(jax.random.key(0), (2, 2**15), dtype=jnp.float64)
    f, psd, duration = _periodogram(signal, _gaps(2**15, padding))
    assert_allclose(f, jnp.fft.rfftfreq(2**15, 1 / 10.0))
    assert psd.shape == (2, f.size)
    assert_allclose(duration, (2**15 - padding) / 10.0)  # the padding is not in the span
    assert jnp.all(psd[:, 0] == 0)  # differencing removes the zero frequency
    assert_allclose(jnp.mean(psd[:, 1:], axis=1), 2 / 10.0, rtol=0.02)


def test_periodogram_ignores_the_values_of_invalid_samples():
    signal = jax.random.normal(jax.random.key(0), (2, 2**15), dtype=jnp.float64)
    valid = _gaps(2**15, 4_096)
    garbage = jnp.where(valid, signal, 1e6)
    assert_allclose(_periodogram(garbage, valid).psd, _periodogram(signal, valid).psd, rtol=1e-10)


def test_periodogram_without_filling_uses_the_flagged_values_but_not_the_padding():
    signal = jax.random.normal(jax.random.key(0), (2, 2**15), dtype=jnp.float64)
    valid = _gaps(2**15, 4_096)
    span = jnp.arange(2**15) < 2**15 - 4_096  # the same padding, without the gaps
    psd = periodogram(signal, fs=10.0, valid=valid, fill_gaps=False).psd
    assert_allclose(psd, periodogram(signal, fs=10.0, valid=span).psd, rtol=1e-12)


def test_periodogram_preserves_float32():
    signal = jax.random.normal(jax.random.key(0), (2, 256), dtype=jnp.float32)
    spectrum = periodogram(signal, fs=jnp.array(10.0, dtype=jnp.float32))
    for name, array in spectrum._asdict().items():
        assert array.dtype == jnp.float32, name


def test_periodogram_fits_a_steep_spectrum():
    truth = OneOverFNoiseModel(*(jnp.array([v]) for v in (1.0, 3.0, 0.5, 1e-4)))
    # a stretch of a longer draw, which is not periodic over the stretch
    n = 2**15
    long = truth.draw(jax.random.key(0), jax.ShapeDtypeStruct((1, 4 * n), jnp.float64), 10.0)
    signal = long[:, n : 2 * n] + 100.0
    valid = _gaps(n, 0)

    model = OneOverFNoiseModel.fit(_periodogram(signal, valid))

    assert_allclose(model.sigma, truth.sigma, rtol=0.02)
    assert_allclose(model.alpha, truth.alpha, rtol=0.05)
    assert_allclose(model.fk, truth.fk, rtol=0.1)


@pytest.mark.parametrize('n_frequencies', [16, 18])
def test_draw_stationary_rejects_a_psd_of_another_length(n_frequencies):
    with pytest.raises(ValueError, match='17 frequencies'):
        draw_stationary(jax.random.key(0), jnp.ones((3, n_frequencies)), 32, 8.0)


def test_periodogram_fills_the_gaps_of_a_channel_whatever_the_array_holding_it():
    signal = jax.random.normal(jax.random.key(0), (1, 2**12), dtype=jnp.float64)
    valid = _gaps(2**12, 0)
    alone = _fill_gaps(signal, valid[None])
    # padded at both ends, beside another channel
    padded = jnp.zeros((2, 2**13)).at[1, 100 : 100 + 2**12].set(signal[0])
    padded_valid = jnp.zeros((2, 2**13), bool).at[:, 100 : 100 + 2**12].set(valid)
    stacked = _fill_gaps(padded, padded_valid)
    assert_allclose(stacked[1, 100 : 100 + 2**12], alone[0], rtol=1e-14)
