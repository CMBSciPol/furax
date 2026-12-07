import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
from numpy.testing import assert_allclose, assert_array_equal

from furax import MaskOperator, SymmetricBandToeplitzOperator
from furax.mapmaking import gap_fill
from furax.mapmaking._observation import HashedObservationMetadata
from furax.mapmaking.gap_filling import generate_noise_realization
from furax.mapmaking.noise import WhiteNoiseModel, toeplitz_inverse_covariance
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
    func = jax.jit(gap_fill) if do_jit else gap_fill
    y = func(jax.random.key(1234), dummy_x, dummy_ninv, dummy_mask_op)
    good = dummy_mask_op.to_boolean_mask()
    assert_array_equal(y[good], dummy_x[good])  # good samples untouched
    assert not jnp.any(jnp.isnan(y))


def test_filled_gaps_have_zero_weighted_residual(dummy_x, dummy_ninv, dummy_mask_op):
    """The defining constrained-realization condition: `(N⁻¹ (x_fill − ξ))` vanishes on the gaps.

    Verifying it directly proves the fill is the inverse-noise-only solve -- no covariance `N`.
    """
    y = gap_fill(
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


@pytest.mark.parametrize('sample_rate', [1.0, 10.0, 200.0])
def test_filled_gaps_have_the_noise_level_of_the_model(sample_rate):
    n = 2**14
    structure = jax.ShapeDtypeStruct((2, n), float)
    sigma = jnp.array([1.0, 3.0])
    expected = sigma * np.sqrt(sample_rate / 2)  # the standard deviation per sample
    x = expected[:, None] * jax.random.normal(jax.random.key(0), (2, n))
    ninv = toeplitz_inverse_covariance(WhiteNoiseModel(sigma), structure, sample_rate, 16)
    good = jnp.arange(n) % 1_000 < 500
    mask = MaskOperator.from_boolean_mask(
        jnp.broadcast_to(good, structure.shape), in_structure=structure
    )
    y = gap_fill(jax.random.key(1), x, ninv, mask)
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
