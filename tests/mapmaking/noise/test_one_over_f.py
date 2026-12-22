import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from furax.mapmaking.config import NoiseFitConfig
from furax.mapmaking.noise import OneOverFNoiseModel, periodogram
from furax.mapmaking.noise.one_over_f import _F0_MIN, _fit_one_over_f_model, _fit_psd_model_masked
from furax.mapmaking.noise.white import _white_band_start
from furax.obs.stokes import StokesQU


class TestOneOverFNoiseModel:
    @pytest.fixture
    def model(self):
        return OneOverFNoiseModel(
            sigma=jnp.array([0.5, 1.0]),
            alpha=jnp.array([2.5, 2.0]),
            fk=jnp.array([0.3, 0.5]),
            f0=jnp.array([0.01, 0.01]),
        )

    def test_psd_expression(self, model):
        f = jnp.array([0.0, 0.003, 0.1, 1.0, 5.0])
        sigma, alpha, fk, f0 = (p[:, None] for p in (model.sigma, model.alpha, model.fk, model.f0))
        expected = sigma**2 * (f**alpha + fk**alpha) / (f**alpha + f0**alpha)
        assert_allclose(model.psd(f), expected, rtol=1e-12)

    def test_psd_of_a_steep_spectrum(self):
        # f0**alpha underflows to 0, so the PSD in closed form would give 0 / 0 at f = f0
        alpha, f0 = 100.0, 1e-4
        model = OneOverFNoiseModel(
            sigma=jnp.array([1.0]),
            alpha=jnp.array([alpha]),
            fk=jnp.array([2 * f0]),
            f0=jnp.array([f0]),
        )
        psd = model.psd(jnp.array([0.0, f0, 1.0]))
        assert_allclose(psd[0], [2**alpha, (2**alpha + 1) / 2, 1.0], rtol=1e-12)

    def test_psd_gradients_are_finite(self):
        # a channel with no noise, and the zero frequency, where log f and log sigma diverge
        model = OneOverFNoiseModel(
            sigma=jnp.array([0.0, 1.0]),
            alpha=jnp.array([0.0, 2.5]),
            fk=jnp.array([1.0, 0.3]),
            f0=jnp.array([0.1, 0.01]),
        )
        grads = jax.jacrev(lambda m: m.psd(jnp.array([0.0, 0.1, 1.0])))(model)
        for name in ('sigma', 'alpha', 'fk', 'f0'):
            assert jnp.all(jnp.isfinite(getattr(grads, name))), name

    def test_from_net(self, model):
        same = OneOverFNoiseModel.from_net(model.net, model.alpha, model.fk, model.f0)
        assert_allclose(same.sigma, model.sigma)

    def test_draw_keeps_the_structure_of_a_stokes_tod(self, model):
        # a demodulated model: the parameters of each detector in each stream
        params = (model.sigma, model.alpha, model.fk, model.f0)
        model = OneOverFNoiseModel(*(jnp.stack([p, p]) for p in params))
        draw = model.draw(jax.random.key(0), StokesQU.structure_for((2, 64)), 10.0)
        assert isinstance(draw, StokesQU)
        assert draw.shape == (2, 64)


def test_fit_leaves_out_unusable_data():
    f = jnp.fft.rfftfreq(256, 1 / 10.0)
    band = (f > 2) & (f < 3)
    truth = OneOverFNoiseModel(
        sigma=jnp.array([0.5]), alpha=jnp.array([2.5]), fk=jnp.array([0.3]), f0=jnp.array([0.08])
    )
    noisy = truth.psd(f).at[:, 0].set(0)  # zero detrended power
    noisy = jnp.where(band, 1e3 * noisy, noisy)  # a corrupted band
    psd = jnp.concatenate([noisy, jnp.zeros_like(noisy)])
    result = _fit_one_over_f_model(f, psd, ~band, NoiseFitConfig())
    assert jnp.all(jnp.isfinite(result['fit']))
    assert jnp.all(jnp.isfinite(result['inv_fisher']))
    assert_allclose(result['fit'][0], [0.5, 2.5, 0.3, 0.08], rtol=1e-6)
    # a channel without noise gets the lowest f0, from the lowest frequency used
    assert_allclose(result['fit'][1], [0, 0, 1, _F0_MIN * f[1]])


def test_fit_keeps_the_layout_of_the_channels():
    # each channel must keep its own parameters
    # this compares two fits (not with the truth): one iteration is enough
    f = jnp.fft.rfftfreq(256, 1 / 10.0)
    level = jnp.arange(1.0, 7.0).reshape(2, 3)
    truth = OneOverFNoiseModel(
        sigma=level,
        alpha=jnp.full(level.shape, 2.5),
        fk=0.1 * level,
        f0=jnp.full(level.shape, 1e-3),
    )
    psd = truth.psd(f)
    config = NoiseFitConfig(max_iter=1)
    model = OneOverFNoiseModel.fit(f, psd, config=config)
    flat = OneOverFNoiseModel.fit(f, psd.reshape(6, -1), config=config)
    for name in ('sigma', 'alpha', 'fk', 'f0'):
        assert_array_equal(getattr(model, name), getattr(flat, name).reshape(2, 3), err_msg=name)


def test_fit_divides_out_the_valid_fraction():
    # gaps filled without noise lower the white level and keep the 1/f part
    truth = OneOverFNoiseModel(*(jnp.array([v]) for v in (1.0, 2.0, 0.5, 0.02)))
    f = jnp.fft.rfftfreq(2**14, 1 / 20.0)
    rho = 0.7
    psd = truth.psd(f) - (1 - rho) * truth.sigma[:, None] ** 2
    model = OneOverFNoiseModel.fit(f, psd, valid_fraction=jnp.array([rho]))
    for name in ('sigma', 'alpha', 'fk', 'f0'):
        assert_allclose(getattr(model, name), getattr(truth, name), rtol=0.01, err_msg=name)


def test_binning_a_periodogram_keeps_the_fit():
    truth = OneOverFNoiseModel(*(jnp.array([v]) for v in (1.0, 3.0, 1.0, 1e-4)))
    samples = truth.draw(jax.random.key(0), jax.ShapeDtypeStruct((1, 2**14), jnp.float64), 20.0)
    f, psd, keep = periodogram(samples, fs=20.0)
    keep &= (f < 4) | (f >= 4.5)  # a masked band, cutting through a bin
    config = NoiseFitConfig()
    binned = _fit_one_over_f_model(f, psd, keep, config)
    unbinned = _fit_psd_model_masked(
        f,
        psd[0],
        weight=keep.astype(f.dtype),
        f0_min=_F0_MIN * f[1],
        fk_max=f[-1],
        low_f_threshold=f[-1] * config.low_freq_nyquist,
        high_f_threshold=_white_band_start(f, keep, config),
        max_iter=config.max_iter,
        tol=config.tol,
    )
    # the statistical error of fk and alpha is a few percent here
    assert_allclose(binned['fit'][0], unbinned['fit'], rtol=1e-3)


def test_fit_of_a_padded_periodogram_matches_the_unpadded_one():
    # f0 within the band, where the data constrain it
    truth = OneOverFNoiseModel(*(jnp.array([v]) for v in (1.0, 2.0, 0.5, 0.02)))
    n, n_buffer = 2**14, 3 * 2**13
    samples = truth.draw(jax.random.key(0), jax.ShapeDtypeStruct((1, n), jnp.float64), 20.0)
    padded = jnp.zeros((1, n_buffer)).at[:, :n].set(samples)
    model = OneOverFNoiseModel.fit(*periodogram(samples, fs=20.0))
    from_padded = OneOverFNoiseModel.fit(*periodogram(padded, fs=20.0, padding=(0, n_buffer - n)))
    # the same periodogram: only the convergence of the optimizer separates the fits
    for name in ('sigma', 'alpha', 'fk', 'f0'):
        assert_allclose(getattr(from_padded, name), getattr(model, name), rtol=1e-6, err_msg=name)


def test_fit_of_a_padded_white_periodogram_is_finite():
    # without a 1/f excess the frequencies of the bins bound the starts of f0, and the top bins, past
    # the window, have no kept ordinates
    n, n_buffer = 2**14, 3 * 2**13  # the shapes of the test above
    samples = jax.random.normal(jax.random.key(0), (1, n))
    padded = jnp.zeros((1, n_buffer)).at[:, :n].set(samples)
    model = OneOverFNoiseModel.fit(*periodogram(padded, fs=20.0, padding=(0, n_buffer - n)))
    for name in ('sigma', 'alpha', 'fk', 'f0'):
        assert jnp.all(jnp.isfinite(getattr(model, name))), name


@pytest.mark.parametrize(
    ('alpha', 'fk', 'f0'),
    [
        # a decade below the knee, where a fixed f0 flattened the fitted alpha by 0.3 to 0.5
        (1.0, 0.5, 0.05),
        (2.0, 0.5, 0.05),
        (3.0, 0.5, 0.05),
        # 0.3 fk, where the spectrum rises by a factor of 27 only: a start from the power law of the
        # lowest frequencies, nearly flat, sent some channels to alpha = 0 and fk to infinity
        (3.0, 0.5, 0.15),
        # flat over all the frequencies the start is estimated from, below 0.2 Hz: a start with the
        # knee at the lowest frequency left some channels in a local minimum, with f0 far too low
        (3.0, 3.0, 1.0),
    ],
)
def test_fit_recovers_a_spectrum_that_flattens_within_the_band(alpha, fk, f0):
    # the statistical error of one channel is about 0.1 on alpha and 10 to 40% on f0
    truth = OneOverFNoiseModel(*(jnp.full(16, v) for v in (1.0, alpha, fk, f0)))
    samples = truth.draw(jax.random.key(0), jax.ShapeDtypeStruct((16, 2**16), jnp.float64), 20.0)
    model = OneOverFNoiseModel.fit(*periodogram(samples, fs=20.0))
    # no channel is far off, which the averages below could hide
    assert_allclose(model.alpha, alpha, atol=0.6)
    assert_allclose(jnp.mean(model.alpha), alpha, atol=0.1)
    assert_allclose(jnp.median(model.f0), f0, rtol=0.3)
    assert_allclose(jnp.mean(model.fk), fk, rtol=0.05)


def test_fit_bounds_alpha_when_the_spectrum_flattens_under_the_knee():
    # f0 = 0.6 fk: the spectrum rises by a factor of 3 at most, and only bounds alpha from below
    truth = OneOverFNoiseModel(*(jnp.full(8, v) for v in (1.0, 2.0, 0.05, 0.03)))
    samples = truth.draw(jax.random.key(0), jax.ShapeDtypeStruct((8, 2**16), jnp.float64), 20.0)
    model = OneOverFNoiseModel.fit(*periodogram(samples, fs=20.0))
    assert jnp.all((model.alpha > 0) & (model.alpha <= 6))
    assert_allclose(jnp.median(model.f0), 0.03, rtol=0.15)
