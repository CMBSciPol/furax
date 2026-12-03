import jax
import jax.numpy as jnp
import pytest
from scipy.linalg import block_diag, circulant

from furax.mapmaking.noise import OneOverFNoiseModel, WhiteNoiseModel

SAMPLE_RATE = 8.0
N_DRAWS = 20_000
SIGMA = jnp.array([0.5, 1.0, 2.0])
WHITE = WhiteNoiseModel(SIGMA)
ONE_OVER_F = OneOverFNoiseModel(
    sigma=SIGMA, alpha=jnp.full(3, -2.0), fk=jnp.array([0.5, 1.0, 2.0]), f0=jnp.full(3, 0.1)
)


@pytest.mark.parametrize(
    ('model', 'n_samples'),
    [
        pytest.param(WHITE, 32, id='white'),
        pytest.param(ONE_OVER_F, 32, id='one-over-f-even'),
        pytest.param(ONE_OVER_F, 33, id='one-over-f-odd'),
    ],
)
def test_draws_have_the_covariance_of_the_model(model, n_samples):
    # the covariance of a periodic stationary noise, in each channel: the circulant matrix of the
    # autocorrelation, the inverse FFT of the variance per sample in each frequency
    psd = model.psd(jnp.fft.rfftfreq(n_samples, 1 / SAMPLE_RATE))
    autocorrelation = jnp.fft.irfft(psd * SAMPLE_RATE / 2, n=n_samples)
    expected = block_diag(*map(circulant, autocorrelation))

    structure = jax.ShapeDtypeStruct((3, n_samples), jnp.float64)
    draw = jax.jit(jax.vmap(lambda key: model.draw(key, structure, SAMPLE_RATE)))
    draws = draw(jax.random.split(jax.random.key(0), N_DRAWS)).reshape(N_DRAWS, -1)
    empirical = draws.T @ draws / N_DRAWS
    # the standard error of each entry of the empirical covariance of Gaussian draws
    error = jnp.sqrt((jnp.outer(jnp.diag(expected), jnp.diag(expected)) + expected**2) / N_DRAWS)
    # 6 standard errors: across the ~10⁴ entries, a false failure has probability ~10⁻⁵
    assert jnp.all(jnp.abs(empirical - expected) < 6 * error)
