import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from furax.mapmaking import ReaderField
from furax.mapmaking._observation import real_extent
from furax.mapmaking._tile import (
    _dropped_detectors,
    _fit_frequencies,
    _noise_model,
    _sample_mask,
    low_rank_tile_spectra,
    restrict_streams,
)
from furax.mapmaking.config import (
    GapsConfig,
    HealpixConfig,
    LandscapeConfig,
    LowRankNoiseFitConfig,
    MapMakingConfig,
    NoiseFitConfig,
    WeightingConfig,
    WeightingMode,
)
from furax.mapmaking.noise import WhiteNoiseModel
from furax.obs import TODFormat
from furax.obs.stokes import StokesIQU, StokesQU


class TestSampleMask:
    @pytest.mark.parametrize('tail_value', [True, False])
    def test_pomme_tail_always_masked(self, tail_value: bool):
        """_sample_mask zeros the tail regardless of whether tail samples are valid.

        True tail:  |F(mask)| = 1 > 0.5/tau → interval_mask False → masked out.
        False tail: |F(mask)| = 0 < 0.5/tau → interval_mask True, but mask & True = False.
        """
        tau, n_det, n_samp = 4, 1, 10  # 2 full intervals + tail of 2
        mask = jnp.ones((n_det, n_samp), dtype=bool)
        if not tail_value:
            mask = mask.at[0, 2 * tau :].set(False)

        config = _pomme_config(tau)
        result = _sample_mask({'valid_sample_masks': mask}, config)

        assert_array_equal(result[0, 2 * tau :], jnp.zeros(n_samp - 2 * tau, dtype=bool))

    def test_pomme_widens_scanning_mask_to_whole_intervals(self):
        """An interval partially flagged by the scanning mask is dropped whole.

        The weight must be constant on every interval for it to commute with the Pomme projector,
        whichever mask flags the samples.
        """
        tau, n_det, n_samp = 4, 2, 12  # 3 whole intervals
        sample_mask = jnp.ones((n_det, n_samp), dtype=bool)
        scanning = jnp.ones(n_samp, dtype=bool).at[5].set(False)  # one sample of interval 1

        config = _pomme_config(tau)
        data = {'valid_sample_masks': sample_mask, 'valid_scanning_masks': scanning}
        result = _sample_mask(data, config)

        expected = jnp.ones((n_det, n_samp), dtype=bool).at[:, tau : 2 * tau].set(False)
        assert_array_equal(result, expected)

    def test_scanning_mask_applies_without_pomme(self):
        n_det, n_samp = 2, 6
        sample_mask = jnp.ones((n_det, n_samp), dtype=bool)
        scanning = jnp.ones(n_samp, dtype=bool).at[1].set(False)
        data = {'valid_sample_masks': sample_mask, 'valid_scanning_masks': scanning}
        result = _sample_mask(data, MapMakingConfig())
        assert_array_equal(result, sample_mask.at[:, 1].set(False))


@pytest.mark.parametrize(
    ('max_flagged_fraction', 'expected'),
    [
        (0.5, [False, False, True, False]),
        (1.0, [False, False, False, False]),
    ],
)
def test_over_flagged(max_flagged_fraction, expected):
    """A detector is dropped above the threshold, not at it; the padding does not count.

    The last detector pads the observation: none of its samples is good, but it is not dropped.
    """
    n_real, n_padding = 8, 4
    mask = jnp.ones((4, n_real + n_padding), bool).at[:, n_real:].set(False).at[3].set(False)
    mask = mask.at[1, :4].set(False).at[2, :5].set(False)  # 4/8 and 5/8 flagged
    padding = {ReaderField.SAMPLE_DATA: jnp.array([1, n_padding])}
    n_detectors, n_samples = real_extent(padding, mask.shape)
    config = MapMakingConfig(gaps=GapsConfig(max_flagged_fraction=max_flagged_fraction))
    over_flagged, _ = _dropped_detectors(mask, n_detectors, n_samples, True, config, None)
    assert_array_equal(over_flagged, expected)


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
        noise_model, fs = _noise_model(
            data, identity_config, tod_format, 200, jnp.ones((4, 200), bool), jnp.ones(4, bool)
        )
        assert isinstance(noise_model, WhiteNoiseModel)
        # a unit variance per sample: the one-sided PSD sigma² spreads over fs / 2
        assert_allclose(noise_model.sigma**2 * fs / 2, jnp.ones(shape))
        assert noise_model.sigma.dtype == tod_format.dtype

    def test_identity_noise_model_acts_as_identity(self, identity_config, tod_format):
        data = {'timestamps': jnp.linspace(0, 1, 200)}
        noise_model, fs = _noise_model(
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
    model, _ = _noise_model(data, config, tod_format, n_samples, valid, jnp.ones(n_dets, bool))
    # unit variance per sample
    assert_allclose(model.sigma**2 * fs / 2, 1, rtol=0.1)

    config.weighting.fitting.fill = None
    model, _ = _noise_model(data, config, tod_format, n_samples, valid, jnp.ones(n_dets, bool))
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
        model, _ = _noise_model(
            _fit_data(x, n_samples, fs), config, tod_format, n_samples, valid, kept
        )
        return model.sigma

    x = jax.random.normal(jax.random.key(0), (n_dets, n_samples))
    expected = fit(x)
    drift = 1e3 * jnp.sin(jnp.arange(n_samples) / 50)
    assert_allclose(fit(x.at[0].add(drift))[1:], expected[1:], rtol=1e-6)
    # the dropped detector still has a fit of its own
    assert_allclose(expected[0], 1, rtol=0.2)


@pytest.mark.parametrize('fill', ['linear', 'pca'])
def test_low_rank_spectra_fill_the_gaps(fill):
    """The flagged samples do not enter the low-rank fit, unless they are not filled."""
    n_dets, n_samples, fs = 4, 2**13, 10.0
    config = MapMakingConfig(
        weighting=WeightingConfig(
            mode=WeightingMode.LOW_RANK,
            fitting=NoiseFitConfig(fill=fill),
            low_rank=LowRankNoiseFitConfig(bin_edges=(0.5, 1.0, 1.8)),
        ),
        detector_tile_size=0,
        fft_friendly_sample_count=True,
    )
    tod_format = TODFormat((n_dets, n_samples), jnp.float64)
    valid = jnp.ones((n_dets, n_samples), bool).at[:, 1_000:1_100].set(False)
    noise = jnp.where(valid, jax.random.normal(jax.random.key(0), (n_dets, n_samples)), 1e6)
    data = _fit_data(noise, n_samples, fs) | {ReaderField.VALID_SAMPLE_MASKS: valid}
    padding = {ReaderField.SAMPLE_DATA: jnp.array([0, 0])}

    def level():
        _, white, _ = low_rank_tile_spectra(data, config, tod_format, padding, fs, None)
        return white

    # unit variance per sample
    assert_allclose(level(), 1, rtol=0.1)
    config.weighting.fitting.fill = None
    assert jnp.all(level() > 100)


def _fit_data(tod, n_samples, fs):
    """The fields that the noise fit reads, with a HWP that rotates at 2 Hz."""
    return {
        ReaderField.TIMESTAMPS: jnp.arange(n_samples) / fs,
        ReaderField.HWP_ANGLES: 2 * jnp.pi * 2.0 * jnp.arange(n_samples) / fs,
        ReaderField.SAMPLE_DATA: tod,
    }


def test_restrict_streams_keeps_the_streams_of_the_map():
    tod = jnp.arange(30.0).reshape(3, 2, 5)  # (stream, detector, sample)
    fits = jnp.arange(24.0).reshape(3, 2, 4)  # (stream, detector, parameter)
    data = {ReaderField.SAMPLE_DATA: StokesIQU.from_array(tod), ReaderField.NOISE_MODEL_FITS: fits}
    restricted = restrict_streams(data, 'QU')
    assert isinstance(restricted[ReaderField.SAMPLE_DATA], StokesQU)
    assert_array_equal(restricted[ReaderField.SAMPLE_DATA].data, tod[1:])
    assert_array_equal(restricted[ReaderField.NOISE_MODEL_FITS], fits[1:])


def _pomme_config(tau: int) -> MapMakingConfig:
    landscape = LandscapeConfig(stokes='QU', healpix=HealpixConfig())
    return MapMakingConfig(pomme_tau=tau, landscape=landscape)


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
