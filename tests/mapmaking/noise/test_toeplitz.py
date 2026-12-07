import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import block_diag, circulant

from furax.mapmaking.noise import OneOverFNoiseModel, WhiteNoiseModel, toeplitz_inverse_covariance
from furax.mapmaking.noise.toeplitz import apodization_window

SHAPE = (2, 200)
STRUCT = jax.ShapeDtypeStruct(SHAPE, jnp.float64)


def test_one_over_f_operator_approximates_the_inverse_covariance():
    model = OneOverFNoiseModel(
        sigma=jnp.array([0.5, 1.0]),
        alpha=jnp.array([-2.5, -2.0]),
        fk=jnp.array([0.3, 0.5]),
        f0=jnp.array([0.01, 0.01]),
    )
    # the exact covariance of a periodic stationary noise, in each channel: the circulant matrix
    # of the autocorrelation, the inverse FFT of the variance per sample in each frequency
    psd = model.psd(jnp.fft.rfftfreq(SHAPE[1], 1 / 10.0))
    autocorrelation = jnp.fft.irfft(psd * 10.0 / 2, n=SHAPE[1])
    exact = jnp.linalg.inv(block_diag(*map(circulant, autocorrelation)))
    correlation_length = 40
    approx = toeplitz_inverse_covariance(model, STRUCT, 10.0, correlation_length).as_matrix()
    # away from the ends of the TOD, where the band is cut, to 1% of the diagonal
    interior = jnp.arange(2 * SHAPE[1]) % SHAPE[1]
    interior = (interior >= correlation_length) & (interior < SHAPE[1] - correlation_length)
    error = jnp.abs(approx - exact)[interior] / jnp.diag(exact)[interior, None]
    assert jnp.all(error < 0.01)


def test_white_model_gives_its_diagonal_operator():
    model = WhiteNoiseModel(jnp.array([0.5, 2.0]))
    x = jax.random.normal(jax.random.key(0), SHAPE)
    expected = model.inverse_covariance(STRUCT, 10.0)(x)
    assert_allclose(toeplitz_inverse_covariance(model, STRUCT, 10.0, 8)(x), expected)


@pytest.mark.parametrize('kind', ['chebwin', 'gaussian'])
def test_apodization_window_falls_from_one_at_the_diagonal(kind):
    w = apodization_window(50, kind=kind)
    assert w.shape == (50,)
    assert_allclose(w[0], 1.0)
    assert jnp.all(jnp.diff(w) <= 0)


def test_apodization_window_invalid_kind():
    with pytest.raises(ValueError, match='not supported'):
        apodization_window(10, kind='bogus')
