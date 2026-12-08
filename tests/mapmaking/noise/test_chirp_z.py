import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from furax.mapmaking.noise._chirp_z import _square_mod, chirp_z_dft


@pytest.mark.parametrize('n', [1, 2, 999, 1_000, 1_537])
def test_chirp_z_dft_is_the_dft_of_the_first_n_samples(n):
    x = np.zeros((2, 1_537))
    x[:, :n] = np.random.default_rng(0).standard_normal((2, n))
    # one compilation for every n
    actual = jax.jit(chirp_z_dft, static_argnums=2)(jnp.asarray(x), n, 769)
    expected = np.fft.fft(x[:, :n], axis=-1)
    m = min(n, 769)
    assert_allclose(actual[:, :m], expected[:, :m], atol=1e-10 * np.max(np.abs(expected)))


def test_square_mod_does_not_overflow_32_bit_integers():
    q = 2 * 1_000_003
    r = np.array([0, 1, 46_341, 1_000_000, q - 1])
    actual = _square_mod(jnp.asarray(r, jnp.int32), jnp.asarray(q, jnp.int32))
    assert actual.dtype == jnp.int32
    assert_array_equal(actual, [int(v) ** 2 % q for v in r])


@pytest.mark.insubprocess
def test_chirp_z_dft_in_single_precision():
    jax.config.update('jax_enable_x64', False)
    n = 100_000  # past 46 340, where the square of a sample index overflows 32 bits
    x = np.random.default_rng(0).standard_normal(n).astype(np.float32)
    actual = chirp_z_dft(jnp.asarray(x), n, n // 2 + 1)
    assert actual.dtype == jnp.complex64
    expected = np.fft.rfft(x.astype(np.float64))
    assert_allclose(actual, expected, atol=1e-4 * np.max(np.abs(expected)))
