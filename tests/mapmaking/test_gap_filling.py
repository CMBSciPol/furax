from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
from numpy.testing import assert_allclose, assert_array_equal

from furax import FourierOperator, MaskOperator, SymmetricBandToeplitzOperator
from furax.mapmaking import fill_gaps_constrained, fill_gaps_pca, interpolate_gaps
from furax.mapmaking._observation import HashedObservationMetadata
from furax.mapmaking.gap_filling import generate_noise_realization
from furax.mapmaking.noise import WhiteNoiseModel, draw_stationary, toeplitz_inverse_covariance
from furax.obs.stokes import StokesIQU


@pytest.mark.parametrize('shape', [(10,), (2, 100), (1, 2, 100)])
@pytest.mark.parametrize('n_lags', [1, 20])  # fewer and more lags than the 10 samples
def test_generate_realization_shape(shape: tuple[int, ...], n_lags: int):
    structure = jax.ShapeDtypeStruct(shape, float)
    band = 0.5 ** jnp.arange(n_lags)
    ninv = SymmetricBandToeplitzOperator(band, in_structure=structure)
    xi = generate_noise_realization(jax.random.key(0), ninv)
    assert xi.shape == shape
    assert jnp.all(jnp.isfinite(xi))


def test_generate_realization_covariance():
    band = np.array([2.0, -0.5, 0.2])
    structure = jax.ShapeDtypeStruct((4, 2**16), float)
    ninv = SymmetricBandToeplitzOperator(jnp.array(band), in_structure=structure)
    xi = generate_noise_realization(jax.random.key(0), ninv)
    actual = [jnp.mean(xi[:, lag:] * xi[:, : xi.shape[1] - lag]) for lag in range(4)]
    # the inverse of the matrix of the operator over a period much longer than the correlations
    covariance = np.linalg.inv(scipy.linalg.circulant(np.r_[band, np.zeros(59), band[:0:-1]]))
    # 5 standard deviations of the variance of 2¹⁸ white samples
    atol = 5 * covariance[0, 0] * np.sqrt(2 / 2**18)
    assert_allclose(actual, covariance[0, :4], atol=atol)


def _metadata(detector_uids, uid=1) -> HashedObservationMetadata:
    return HashedObservationMetadata(
        uid=jnp.uint32(uid),
        telescope_uid=jnp.uint32(2),
        detector_uids=jnp.asarray(detector_uids, jnp.uint32),
    )


def test_generate_realization_with_metadata():
    # the metadata is a pytree of array leaves, folded into the random key under tracing: it
    # need not be hashable, and it tells the realizations of different observations apart
    ndet, nsamp = 3, 100
    structure = jax.ShapeDtypeStruct((ndet, nsamp), float)
    ninv = SymmetricBandToeplitzOperator(jnp.array([1.0]), in_structure=structure)

    def realization(uid):
        metadata = _metadata(jnp.arange(ndet), uid)
        return generate_noise_realization(jax.random.key(0), ninv, metadata=metadata)

    first = realization(1)
    assert first.shape == (ndet, nsamp)
    assert not jnp.allclose(first, realization(2))
    # each detector gets its own
    assert not jnp.allclose(first[0], first[1])


@pytest.fixture
def dummy_shape():
    return (2, 2, 100)


@pytest.fixture
def dummy_x(dummy_shape):
    key = jax.random.key(987654321)
    return jax.random.uniform(key, dummy_shape, dtype=float)


@pytest.fixture
def dummy_mask(dummy_shape):
    mask = jnp.ones(dummy_shape, dtype=bool)
    samples = dummy_shape[-1]
    gap_size = samples // 10
    left, right = (samples - gap_size) // 2, (samples + gap_size) // 2
    return mask.at[..., left:right].set(False)


@pytest.fixture
def dummy_ninv(dummy_x):
    structure = jax.ShapeDtypeStruct(dummy_x.shape, dummy_x.dtype)
    # Correlated inverse-noise (banded Toeplitz, diagonally dominant -> SPD).
    return SymmetricBandToeplitzOperator(jnp.array([1.0, -0.2, 0.05]), in_structure=structure)


@pytest.fixture
def dummy_mask_op(dummy_x, dummy_mask):
    structure = jax.ShapeDtypeStruct(dummy_x.shape, dummy_x.dtype)
    return MaskOperator.from_boolean_mask(dummy_mask, in_structure=structure)


@pytest.mark.parametrize('do_jit', [False, True])
def test_valid_samples_and_no_nans(do_jit, dummy_x, dummy_ninv, dummy_mask_op):
    func = jax.jit(fill_gaps_constrained) if do_jit else fill_gaps_constrained
    y = func(jax.random.key(1234), dummy_x, dummy_ninv, dummy_mask_op)
    good = dummy_mask_op.to_boolean_mask()
    assert_array_equal(y[good], dummy_x[good])  # good samples untouched
    assert not jnp.any(jnp.isnan(y))


def test_constrained_fill_accepts_a_boolean_mask():
    # a mask of the samples alone applies to every detector and stream
    structure = StokesIQU.structure_for((2, 100), jnp.float64)
    ninv = SymmetricBandToeplitzOperator(jnp.array([1.0, -0.2]), in_structure=structure)
    x = StokesIQU.from_array(jax.random.normal(jax.random.key(0), (3, 2, 100)))
    good = jnp.ones(100, bool).at[40:60].set(False)
    everywhere = StokesIQU.from_array(jnp.broadcast_to(good, (3, 2, 100)))
    mask = MaskOperator.from_boolean_mask(everywhere, in_structure=structure)
    key = jax.random.key(1)
    expected = fill_gaps_constrained(key, x, ninv, mask)
    actual = fill_gaps_constrained(key, x, ninv, good)
    assert_allclose(actual.data, expected.data, rtol=1e-12)


def test_filled_gaps_have_zero_weighted_residual(dummy_x, dummy_ninv, dummy_mask_op):
    """The defining constrained-realization condition: `(N⁻¹ (x_fill − ξ))` vanishes on the gaps.

    Verifying it directly proves the fill is the inverse-noise-only solve -- no covariance `N`.
    """
    y = fill_gaps_constrained(
        jax.random.key(7),
        dummy_x,
        dummy_ninv,
        dummy_mask_op,
        max_cg_steps=200,
        rtol=1e-12,
    )
    xi = generate_noise_realization(jax.random.key(7), dummy_ninv)
    weighted_residual = dummy_ninv(y - xi)
    bad = ~dummy_mask_op.to_boolean_mask()
    assert jnp.any(bad)  # the test is vacuous without gaps
    assert_allclose(weighted_residual[bad], 0.0, atol=1e-6)


@pytest.mark.parametrize('kind', ['toeplitz', 'fourier'])
def test_constrained_fill_solves_detectors_of_unequal_noise(kind):
    # the weighted residual vanishes in the gaps of each detector, relative to its level
    level = jnp.array([1e-2, 1.0, 1e2])
    structure = jax.ShapeDtypeStruct((3, 1_000), float)
    bands = jnp.array([2.0, -0.9]) / level[:, None] ** 2

    def spectrum(f):
        return bands[:, :1] + 2 * bands[:, 1:] * jnp.cos(2 * jnp.pi * f)

    if kind == 'toeplitz':
        ninv = SymmetricBandToeplitzOperator(bands, in_structure=structure)
    else:
        ninv = FourierOperator(spectrum, in_structure=structure, sample_rate=1.0)
    good = jnp.arange(1_000) % 200 < 150
    x = level[:, None] * jax.random.normal(jax.random.key(0), structure.shape)
    key = jax.random.key(1)
    y = fill_gaps_constrained(key, x, ninv, good, rtol=1e-10)
    residual = level[:, None] * ninv(y - generate_noise_realization(key, ninv))
    assert_allclose(residual[:, ~good], 0, atol=1e-6)


@pytest.mark.parametrize('sample_rate', [1.0, 10.0, 200.0])
def test_filled_gaps_have_the_noise_level_of_the_model(sample_rate):
    n = 2**14
    structure = jax.ShapeDtypeStruct((2, n), float)
    sigma = jnp.array([1.0, 3.0])
    expected = sigma * np.sqrt(sample_rate / 2)  # the standard deviation per sample
    x = expected[:, None] * jax.random.normal(jax.random.key(0), (2, n))
    ninv = toeplitz_inverse_covariance(WhiteNoiseModel(sigma), structure, sample_rate, 16)
    good = jnp.arange(n) % 1_000 < 500
    y = fill_gaps_constrained(jax.random.key(1), x, ninv, good)
    assert_allclose(jnp.std(y[:, ~good], axis=1), expected, rtol=0.05)


@pytest.mark.parametrize('batch', [(), (3,)])
@pytest.mark.parametrize('det_shape', [(), (2,), (2, 2)])
def test_split_key_folds_the_uids_of_each_detector(batch, det_shape):
    uids = np.arange(5, 5 + np.prod(det_shape, dtype=int)).reshape(det_shape)
    key = jax.random.key(0)
    keys = jax.random.split(key, batch) if batch else key
    actual = _metadata(uids).split_key(keys)
    assert actual.shape == (*batch, *det_shape)
    for b in np.ndindex(batch):
        for d in np.ndindex(det_shape):
            expected = keys[b]
            for uid in (1, 2, int(uids[d])):
                expected = jax.random.fold_in(expected, uid)
            assert actual[(*b, *d)] == expected


def test_generate_realization_with_several_detector_axes():
    # the detectors are told apart by their uids, however they are laid out
    def realization(det_shape):
        structure = jax.ShapeDtypeStruct((*det_shape, 100), float)
        ninv = SymmetricBandToeplitzOperator(jnp.array([1.0]), in_structure=structure)
        metadata = _metadata(jnp.arange(4).reshape(det_shape))
        return generate_noise_realization(jax.random.key(0), ninv, metadata)

    assert_array_equal(realization((2, 2)).reshape(4, 100), realization((4,)))


@pytest.mark.parametrize('with_metadata', [False, True])
def test_noise_realization_is_independent_between_streams(with_metadata):
    n = 2**14
    structure = StokesIQU.structure_for((2, n), jnp.float64)
    bands = jnp.broadcast_to(jnp.array([2.0, -0.5]), (3, 2, 2))
    ninv = SymmetricBandToeplitzOperator(bands, in_structure=structure)
    metadata = _metadata([5, 6]) if with_metadata else None
    xi = generate_noise_realization(jax.random.key(0), ninv, metadata)
    assert isinstance(xi, StokesIQU)
    correlation = jnp.corrcoef(xi.data.reshape(6, n))
    assert_allclose(correlation, jnp.eye(6), atol=0.1)


@pytest.mark.parametrize('do_jit', [False, True])
@pytest.mark.parametrize(
    ('sample_rate', 'half_width'), [(8.0, 1), (20.0, 2), (200.0, 20), (1000.0, 32)]
)
def test_interpolate_gaps(do_jit, sample_rate, half_width):
    # padded ends and a gap, the same for two channels
    func = jax.jit(interpolate_gaps) if do_jit else interpolate_gaps
    t = np.arange(400)
    valid = ((t >= 100) & (t < 200)) | ((t >= 250) & (t < 350))
    signal = np.random.default_rng(0).normal(size=(2, 400)) + np.where(t < 225, 1.0, 30.0)
    # the means of the valid samples within 0.1 s, at most 32 samples, of each edge
    edges = [100, 199, 250, 349]
    near = [valid & (np.abs(t - edge) <= half_width) for edge in edges]
    means = [[x[window].mean() for window in near] for x in signal]
    lines = np.stack([np.interp(t, edges, mean) for mean in means])
    actual = func(jnp.where(valid, signal, 1e6), jnp.array(valid), sample_rate)
    assert_allclose(actual, np.where(valid, signal, lines), rtol=1e-12)


def test_interpolate_gaps_follows_a_drift_at_a_low_sample_rate():
    # a parabola sampled at 8 Hz with a short gap: the fill meets the drift at both edges
    t = np.arange(800) / 8.0
    drift = (t - 50.0) ** 2
    valid = np.ones(800, bool)
    valid[400:403] = False
    filled = interpolate_gaps(jnp.asarray(drift), jnp.asarray(valid), 8.0)
    line = np.interp(t[400:403], t[[399, 403]], drift[[399, 403]])
    # the edge means, over 3 samples, miss the drift by less than 0.05; over 64, by about 6
    assert_allclose(filled[400:403], line, atol=0.05)


def test_interpolate_gaps_without_valid_samples():
    # a mask per channel: the first one is valid, the second one is flagged
    x = jnp.full((2, 100), 1e6)
    filled = interpolate_gaps(x, jnp.array([[True], [False]]), 1.0)
    assert_array_equal(filled, x.at[1].set(0))


def _staggered_gaps(n_dets: int, n: int) -> jax.Array:
    """A gap of 100 samples per detector, no two of them at the same time."""
    starts = 200 + 150 * jnp.arange(n_dets)[:, None]
    t = jnp.arange(n)
    return (t < starts) | (t >= starts + 100)


def _atmosphere(n_dets: int, n: int) -> tuple[jax.Array, jax.Array]:
    """Detectors of unequal white noise that share a drift, and their white levels per sample."""
    keys = jax.random.split(jax.random.key(0), 4)
    level = jnp.exp(0.5 * jax.random.normal(keys[1], (n_dets,)))
    offsets = 100 * jax.random.normal(keys[2], (n_dets, 1))
    return _drift(keys[0], n) + offsets + level[:, None] * jax.random.normal(
        keys[3], (n_dets, n)
    ), level


def _drift(key: jax.Array, n: int) -> jax.Array:
    """An atmospheric drift sampled at 20 Hz, of spectrum ∝ f⁻³ above 10 mHz."""
    f = jnp.fft.rfftfreq(n, 1 / 20.0)
    return draw_stationary(key, 0.1 * jnp.maximum(f, 0.01) ** -3, n, 20.0)


def _rms(filled, x, level, where):
    return jnp.sqrt(jnp.mean(((filled - x) / level[:, None]) ** 2, where=where))


def _smallest_rms(level):
    """The rms error of the best fill without noise, when the other detectors give the drift.

    In units of its level, a detector has its own noise, which the fill cannot know, and the noise
    of the weighted mean of the others.
    """
    weight = level**-2
    return jnp.sqrt(jnp.mean(1 + weight / (jnp.sum(weight) - weight)))


@pytest.mark.parametrize('do_jit', [False, True])
def test_fill_gaps_pca_leaves_the_white_noise_only(do_jit):
    x, level = _atmosphere(32, 2**13)
    valid = _staggered_gaps(32, 2**13)

    fill = partial(fill_gaps_pca, sample_rate=200.0, n_modes=1)
    func = jax.jit(fill) if do_jit else fill
    filled = func(jnp.where(valid, x, 1e6), valid, level**-2)
    assert_array_equal(filled[valid], x[valid])
    assert_allclose(_rms(filled, x, level, ~valid), _smallest_rms(level), rtol=0.05)
    linear = interpolate_gaps(x, valid, 200.0)
    assert _rms(linear, x, level, ~valid) > 1.5 * _rms(filled, x, level, ~valid)
    # only the ratios of the weights matter
    assert_allclose(func(x, valid, 49 * level**-2), filled, rtol=1e-8)


def test_fill_gaps_pca_interpolates_the_modes_that_the_valid_detectors_miss():
    # three wafers of 16 detectors, each with a drift of its own besides the common one
    n = 2**12
    x, level = _atmosphere(48, n)
    wafers = jnp.stack([_drift(k, n) for k in jax.random.split(jax.random.key(5), 3)])
    x = x + jnp.repeat(wafers, 16, axis=0)
    # the first wafer is flagged at once: no valid detector measures its own drift there
    valid = jnp.ones((48, n), dtype=bool).at[:16, 2000:2400].set(False)
    filled = fill_gaps_pca(x, valid, level**-2, 200.0, n_modes=4)
    linear = interpolate_gaps(x, valid, 200.0)
    assert _rms(filled, x, level, ~valid) < 1.1 * _rms(linear, x, level, ~valid)


def test_fill_gaps_pca_leaves_out_the_detectors_of_zero_weight():
    x, level = _atmosphere(8, 2**12)
    x = x.at[0].add(1e3 * jnp.sin(jnp.arange(2**12) / 50))  # a strong mode of its own
    valid = _staggered_gaps(8, 2**12)
    weights = (level**-2).at[0].set(0)
    filled = fill_gaps_pca(x, valid, weights, 200.0, n_modes=1)
    assert_array_equal(filled[valid], x[valid])
    others = fill_gaps_pca(x[1:], valid[1:], weights[1:], 200.0, n_modes=1)
    assert_allclose(filled[1:], others, rtol=1e-8)
    assert_allclose(filled[0], interpolate_gaps(x[0], valid[0], 200.0), rtol=1e-12)


def test_fill_gaps_pca_does_not_depend_on_the_padding():
    n = 2**12
    x, level = _atmosphere(8, n)
    weights = level**-2
    valid = _staggered_gaps(8, n)
    padded = jnp.zeros((8, 2 * n)).at[:, :n].set(x)
    padded_valid = jnp.zeros((8, 2 * n), bool).at[:, :n].set(valid)
    assert_allclose(
        fill_gaps_pca(padded, padded_valid, weights, 200.0)[:, :n],
        fill_gaps_pca(x, valid, weights, 200.0),
        rtol=1e-8,
    )


def test_fill_gaps_pca_handles_detectors_without_samples_or_weight():
    x, level = _atmosphere(8, 2**12)
    x = x.at[0].set(1e6).at[1].set(3.0)
    valid = _staggered_gaps(8, 2**12).at[0].set(False)
    # the second detector is constant: its weight is zero
    weights = (level**-2).at[1].set(0)
    filled = fill_gaps_pca(x, valid, weights, 200.0)
    assert jnp.all(jnp.isfinite(filled))
    assert_array_equal(filled[valid], x[valid])
    assert_array_equal(filled[0], 0)
    assert_allclose(filled[1], 3.0, rtol=1e-12)
    # they do not change the modes of the others
    assert_allclose(filled[2:], fill_gaps_pca(x[2:], valid[2:], weights[2:], 200.0), rtol=1e-8)


def test_fill_gaps_pca_treats_each_stream_on_its_own():
    x, level = _atmosphere(8, 2**12)
    valid = _staggered_gaps(8, 2**12)
    streams = jnp.stack([x, x[::-1] ** 2])
    weights = jnp.stack([level**-2, level[::-1] ** -4])
    filled = fill_gaps_pca(streams, valid, weights, 200.0)
    for k in range(2):
        assert_allclose(filled[k], fill_gaps_pca(streams[k], valid, weights[k], 200.0), rtol=1e-8)


def test_fill_gaps_pca_rejects_no_mode():
    with pytest.raises(ValueError, match='n_modes'):
        fill_gaps_pca(jnp.zeros((4, 100)), jnp.ones(100, bool), jnp.ones(4), 200.0, n_modes=0)


@pytest.mark.parametrize('n_modes', [4, 5])
def test_fill_gaps_pca_with_no_fewer_modes_than_detectors_is_linear(n_modes):
    x = jax.random.normal(jax.random.key(0), (4, 100))
    valid = jnp.ones((4, 100), bool).at[1, 40:60].set(False)
    filled = fill_gaps_pca(x, valid, jnp.ones(4), 200.0, n_modes=n_modes)
    assert_array_equal(filled, interpolate_gaps(x, valid, 200.0))
