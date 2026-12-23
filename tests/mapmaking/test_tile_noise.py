import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from furax.mapmaking import ReaderField
from furax.mapmaking._tile_noise import _fit_frequencies, tile_noise_model
from furax.mapmaking.config import MapMakingConfig, NoiseFitConfig, WeightingConfig, WeightingMode
from furax.mapmaking.noise import WhiteNoiseModel
from furax.obs import TODFormat


class TestIdentityNoise:
    @pytest.fixture
    def tod_format(self):
        return TODFormat((4, 200), jnp.float64)

    @pytest.fixture
    def identity_config(self):
        return MapMakingConfig(weighting=WeightingConfig(mode=WeightingMode.IDENTITY))

    @pytest.mark.parametrize(('stokes', 'shape'), [(None, (4,)), ('QU', (2, 4))])
    def test_noise_model_creates_unit_white_noise(self, identity_config, stokes, shape):
        # one noise model covers every stream of a demodulated TOD, with a leading stream axis
        tod_format = TODFormat((4, 200), jnp.float64, stokes=stokes)
        data = {'timestamps': jnp.linspace(0, 1, 200)}
        noise_model, fs = tile_noise_model(
            data, identity_config, tod_format, 200, jnp.ones((4, 200), bool), jnp.ones(4, bool)
        )
        assert isinstance(noise_model, WhiteNoiseModel)
        # a unit variance per sample: the one-sided PSD sigma² spreads over fs / 2
        assert_allclose(noise_model.sigma**2 * fs / 2, jnp.ones(shape))
        assert noise_model.sigma.dtype == tod_format.dtype

    def test_identity_noise_model_acts_as_identity(self, identity_config, tod_format):
        data = {'timestamps': jnp.linspace(0, 1, 200)}
        noise_model, fs = tile_noise_model(
            data, identity_config, tod_format, 200, jnp.ones((4, 200), bool), jnp.ones(4, bool)
        )
        inv_op = noise_model.inverse_covariance(tod_format.structure, fs)
        fwd_op = noise_model.covariance(tod_format.structure, fs)
        x = jax.random.normal(jax.random.key(1), (4, 200))
        assert_allclose(inv_op(x), x, rtol=1e-12)
        assert_allclose(fwd_op(x), x, rtol=1e-12)


@pytest.mark.parametrize('stokes', [None, 'QU'])
@pytest.mark.parametrize('fill', ['linear', 'pca'])
def test_fitted_noise_fills_the_gaps(fill, stokes):
    """The flagged samples do not enter the fit, unless they are not filled."""
    n_dets, n_samples, fs = 4, 2**13, 10.0
    config = MapMakingConfig(
        weighting=WeightingConfig(fitting=NoiseFitConfig(fill=fill)), detector_tile_size=0
    )
    tod_format = TODFormat((n_dets, n_samples), jnp.float64, stokes=stokes)
    shape = (tod_format.n_streams, n_dets, n_samples)
    valid = jnp.ones((n_dets, n_samples), bool).at[:, 1_000:1_100].set(False)
    noise = jnp.where(valid, jax.random.normal(jax.random.key(0), shape), 1e6)
    data = _fit_data(tod_format.from_array(noise), n_samples, fs)
    model, _ = tile_noise_model(data, config, tod_format, n_samples, valid, jnp.ones(n_dets, bool))
    # unit variance per sample
    assert_allclose(model.sigma**2 * fs / 2, 1, rtol=0.1)

    config.weighting.fitting.fill = None
    model, _ = tile_noise_model(data, config, tod_format, n_samples, valid, jnp.ones(n_dets, bool))
    assert jnp.all(model.sigma**2 * fs / 2 > 100)


def test_noise_fit_with_pca_fill_ignores_the_dropped_detectors():
    n_dets, n_samples, fs = 4, 2_000, 2.0  # a unit variance per sample is a unit PSD
    fitting = NoiseFitConfig(fill='pca', mask_hwp_harmonics=False)
    config = MapMakingConfig(weighting=WeightingConfig(fitting=fitting), detector_tile_size=0)
    tod_format = TODFormat((n_dets, n_samples), jnp.float64)
    valid = jnp.ones((n_dets, n_samples), bool).at[0, :1_200].set(False)
    valid = valid.at[1, 1_500:1_600].set(False)
    kept = jnp.array([False, True, True, True])

    def fit(x):
        model, _ = tile_noise_model(
            _fit_data(x, n_samples, fs), config, tod_format, n_samples, valid, kept
        )
        return model.sigma

    x = jax.random.normal(jax.random.key(0), (n_dets, n_samples))
    expected = fit(x)
    drift = 1e3 * jnp.sin(jnp.arange(n_samples) / 50)
    assert_allclose(fit(x.at[0].add(drift))[1:], expected[1:], rtol=1e-6)
    # the dropped detector still has a fit of its own
    assert_allclose(expected[0], 1, rtol=0.2)


@pytest.mark.parametrize(
    ('options', 'excluded'),
    [
        ({'mask_hwp_harmonics': False}, [0.0]),  # the range: [1e-8 Nyquist, Nyquist)
        ({}, [0.0, 1.0, 2.0, 4.0]),  # 1, 2 and 4 times the HWP frequency
        (
            {'mask_hwp_harmonics': False, 'mask_ptc_harmonics': True, 'ptc_freq': 1.5},
            [0.0, 1.5, 3.0],
        ),
        ({'mask_hwp_harmonics': False, 'max_freq_nyquist': 0.8}, [0.0, 4.0, 4.5]),
    ],
)
def test_fit_frequencies_leave_out_the_range_and_harmonics(options, excluded):
    f = jnp.arange(0.0, 5.0, 0.5)  # sample rate 10 Hz
    hwp_frequency = jnp.array(-1.0)  # its sign is the direction of rotation
    keep = _fit_frequencies(f, jnp.array(10.0), hwp_frequency, jnp.inf, NoiseFitConfig(**options))
    assert_array_equal(f[~keep], excluded)


@pytest.mark.parametrize(('cutoff', 'excluded'), [(3.0, [0.0, 3.0, 3.5, 4.0, 4.5]), (0.0, None)])
def test_fit_frequencies_leave_out_those_above_the_cutoff(cutoff, excluded):
    f = jnp.arange(0.0, 5.0, 0.5)  # sample rate 10 Hz
    config = NoiseFitConfig(mask_hwp_harmonics=False)
    fit_frequencies = jax.jit(lambda f, cutoff: _fit_frequencies(f, 10.0, 1.0, cutoff, config))
    keep = fit_frequencies(f, cutoff)
    assert_array_equal(f[~keep], f if excluded is None else excluded)


def _fit_data(tod, n_samples, fs):
    """The fields that the noise fit reads, with a HWP that rotates at 2 Hz."""
    return {
        ReaderField.TIMESTAMPS: jnp.arange(n_samples) / fs,
        ReaderField.HWP_ANGLES: 2 * jnp.pi * 2.0 * jnp.arange(n_samples) / fs,
        ReaderField.SAMPLE_DATA: tod,
    }
