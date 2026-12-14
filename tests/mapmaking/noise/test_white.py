import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from furax.mapmaking.config import NoiseFitConfig
from furax.mapmaking.noise import WhiteNoiseModel, periodogram


class TestWhiteNoiseModel:
    def test_psd_is_sigma_squared(self):
        model = WhiteNoiseModel(sigma=jnp.array([1.5, 2.0]))
        assert_array_equal(model.psd(jnp.array([0.1, 1.0, 5.0])), [[2.25] * 3, [4.0] * 3])
        assert model.white() is model

    def test_covariance_is_the_variance_per_sample(self):
        # a one-sided PSD sigma² spreads over the 5 Hz up to Nyquist: a variance 5 sigma² per sample
        model = WhiteNoiseModel(sigma=jnp.array([0.0, 1.0, 2.0]))
        variance = jnp.array([0.0, 5.0, 20.0])
        struct = jax.ShapeDtypeStruct((3, 4), jnp.float64)
        x = jax.random.normal(jax.random.key(0), struct.shape)
        assert_allclose(model.covariance(struct, 10.0)(x), variance[:, None] * x)
        # zero for a channel without noise
        inverse = jnp.array([0.0, 1 / 5, 1 / 20])
        assert_allclose(model.inverse_covariance(struct, 10.0)(x), inverse[:, None] * x)
        assert_allclose(model.std(10.0), jnp.sqrt(variance))
        assert_allclose(model.net**2 * 10.0, variance)

    def test_from_std_and_from_net(self):
        model = WhiteNoiseModel(sigma=jnp.array([1.0, 2.0]))
        assert_allclose(WhiteNoiseModel.from_std(model.std(10.0), 10.0).sigma, model.sigma)
        assert_allclose(WhiteNoiseModel.from_net(model.net).sigma, model.sigma)


@pytest.mark.parametrize('lead', [(3,), (2, 3)], ids=['modulated', 'demodulated'])
def test_fit_recovers_sigma_from_a_draw(lead):
    sigma = jnp.linspace(1.0, 2.0, 3) * jnp.ones(lead)
    structure = jax.ShapeDtypeStruct((*lead, 2**14), jnp.float64)
    samples = WhiteNoiseModel(sigma).draw(jax.random.key(0), structure, 10.0)
    model = WhiteNoiseModel.fit(*periodogram(samples, fs=10.0))
    assert_allclose(model.sigma, sigma, rtol=0.02)


def test_fit_of_a_channel_without_noise_is_zero():
    f = jnp.linspace(0.0, 5.0, 101)
    psd = jnp.full((2, f.size), 4.0) * jnp.array([[1.0], [0.0]])  # a white level of 2, then none
    assert_allclose(WhiteNoiseModel.fit(f, psd).sigma, [2.0, 0.0])


def test_fit_leaves_out_the_frequencies_not_kept():
    f = jnp.linspace(0.0, 5.0, 101)
    psd = jnp.where((f > 2.0) & (f < 3.0), 100.0, 4.0)[None]  # a line on a white level of 2
    keep = (f <= 2.0) | (f >= 3.0)
    assert_allclose(WhiteNoiseModel.fit(f, psd, keep).sigma, [2.0])


@pytest.mark.parametrize(
    ('top', 'high_freq_nyquist', 'sigma'),
    [
        (5.0, None, 2.0),  # the top octave, 2.5 to 5 Hz
        (3.0, None, 2.0),  # the top octave of the kept frequencies, 1.5 to 3 Hz
        (3.0, 0.5, 2.0),
        # above 1 Hz: 49 frequencies in the excess, 151 above it
        (3.0, 0.2, ((49 * 104 + 151 * 4) / 200) ** 0.5),
    ],
)
def test_fit_takes_the_level_in_the_white_band(top, high_freq_nyquist, sigma):
    f = jnp.linspace(0.0, 5.0, 501)
    psd = jnp.where(f < 1.5, 104.0, 4.0)[None]  # a low-frequency excess over a white level of 2
    keep = f <= top
    config = NoiseFitConfig(high_freq_nyquist=high_freq_nyquist)
    model = jax.jit(lambda psd: WhiteNoiseModel.fit(f, psd, keep, config=config))(psd)
    assert_allclose(model.sigma, [sigma], rtol=1e-6)


def test_fit_divides_out_the_valid_fraction():
    # gaps filled without noise lower the white level by the valid fraction
    f = jnp.linspace(0.0, 5.0, 101)
    psd = jnp.full((2, f.size), 4.0) * jnp.array([[1.0], [0.25]])
    fraction = jnp.array([1.0, 0.25])
    assert_allclose(
        WhiteNoiseModel.fit(f, psd, valid_fraction=fraction).sigma,
        [2.0, 2.0],
    )
