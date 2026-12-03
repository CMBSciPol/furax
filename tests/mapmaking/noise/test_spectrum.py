import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose

from furax.mapmaking.noise import draw_stationary, padding_aware_welch


@pytest.mark.parametrize(('n_samples', 'padding'), [(1024, 512), (127, 0)], ids=['padded', 'short'])
def test_padding_aware_welch_matches_the_unpadded_signal(n_samples, padding):
    # padding is ignored, and a segment longer than the signal is clipped to it
    signal = jax.random.normal(jax.random.key(0), (2, n_samples), dtype=jnp.float64)
    expected_f, expected_psd = jax.scipy.signal.welch(signal, fs=100.0, nperseg=256)
    padded = jnp.pad(signal, ((0, 0), (0, padding)))
    actual_f, actual_psd = padding_aware_welch(padded, padding, fs=jnp.array(100.0), nperseg=256)
    assert_allclose(actual_f, expected_f)
    assert_allclose(actual_psd, expected_psd, rtol=1e-12, atol=1e-12)


def test_padding_aware_welch_preserves_float32():
    signal = jax.random.normal(jax.random.key(0), (2, 256), dtype=jnp.float32)
    frequencies, psd = padding_aware_welch(
        signal, 0, fs=jnp.array(100.0, dtype=jnp.float32), nperseg=128
    )
    assert frequencies.dtype == jnp.float32
    assert psd.dtype == jnp.float32


@jax.jit
def _welch(signal, padding, valid):
    return padding_aware_welch(signal, padding, fs=jnp.array(100.0), nperseg=256, valid=valid)


def test_padding_aware_welch_skips_flagged_segments():
    nperseg, step = 256, 128
    signal = jax.random.normal(jax.random.key(0), (3, 1024), dtype=jnp.float64)
    glitched = signal.at[0, 300:340].set(1e6)
    valid = jnp.ones_like(signal, bool)
    valid = valid.at[0, 300:340].set(False)  # the segments starting at 128 and 256 hold them
    valid = valid.at[2, ::100].set(False)  # no segment is clean: the detector keeps them all

    _, psd = _welch(glitched.at[2].set(signal[2]), jnp.array(0), valid)  # padding traced

    def segment(s):
        return jax.scipy.signal.welch(signal[0, s : s + nperseg], fs=100.0, nperseg=nperseg)[1]

    starts = [s for s in range(0, 1024 - nperseg + 1, step) if s not in (128, 256)]
    assert_allclose(psd[0], sum(map(segment, starts)) / len(starts), rtol=1e-10, atol=1e-12)
    _, unmasked = padding_aware_welch(signal, 0, fs=jnp.array(100.0), nperseg=nperseg)
    assert_allclose(psd[1:], unmasked[1:], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('n_frequencies', [16, 18])
def test_draw_stationary_rejects_a_psd_of_another_length(n_frequencies):
    with pytest.raises(ValueError, match='17 frequencies'):
        draw_stationary(jax.random.key(0), jnp.ones((3, n_frequencies)), 32, 8.0)
