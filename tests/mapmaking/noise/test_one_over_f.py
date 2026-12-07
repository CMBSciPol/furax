import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose

from furax.mapmaking.config import NoiseFitConfig
from furax.mapmaking.noise import OneOverFNoiseModel, padding_aware_welch
from furax.mapmaking.noise.one_over_f import _fit_one_over_f_model
from furax.obs.stokes import StokesQU


class TestOneOverFNoiseModel:
    @pytest.fixture
    def model(self):
        return OneOverFNoiseModel(
            sigma=jnp.array([0.5, 1.0]),
            alpha=jnp.array([-2.5, -2.0]),
            fk=jnp.array([0.3, 0.5]),
            f0=jnp.array([0.01, 0.01]),
        )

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


def test_fit_one_over_f_model_recovers_the_parameters():
    f = jnp.fft.rfftfreq(256, 1 / 10.0)[1:]
    truth = OneOverFNoiseModel(
        sigma=jnp.array([0.5]), alpha=jnp.array([-2.5]), fk=jnp.array([0.3]), f0=jnp.array([1e-4])
    )
    result = _fit_one_over_f_model(f, truth.psd(f), keep=f > 0, config=NoiseFitConfig(max_iter=50))
    assert result['fit'].shape == (1, 4)
    assert result['inv_fisher'].shape == (1, 4, 4)
    assert jnp.all(jnp.isfinite(result['loss']))
    # sigma, alpha, f_knee; the offset f0 is barely constrained by a spectrum that starts above it
    assert_allclose(result['fit'][0, :3], [0.5, -2.5, 0.3], rtol=0.05)


def test_fit_recovers_the_parameters_of_a_draw():
    truth = OneOverFNoiseModel(
        sigma=jnp.array([0.5, 1.0]),
        alpha=jnp.full(2, -2.5),
        fk=jnp.array([0.3, 0.5]),
        f0=jnp.full(2, 0.01),
    )
    samples = truth.draw(jax.random.key(0), jax.ShapeDtypeStruct((2, 2**16), jnp.float64), 10.0)
    f, psd = padding_aware_welch(samples, 0, fs=jnp.array(10.0), nperseg=2048)
    model = OneOverFNoiseModel.fit(f, psd, keep=f > 0, config=NoiseFitConfig(max_iter=50))
    for name in ('sigma', 'alpha', 'fk'):
        assert_allclose(getattr(model, name), getattr(truth, name), rtol=0.1, err_msg=name)
