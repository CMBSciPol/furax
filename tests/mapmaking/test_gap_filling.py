import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from furax import MaskOperator, SymmetricBandToeplitzOperator
from furax.core import BlockDiagonalOperator
from furax.mapmaking import gap_fill
from furax.mapmaking._observation import HashedObservationMetadata
from furax.mapmaking.gap_filling import _folded_psd, _get_kernel, generate_noise_realization
from furax.obs.stokes import StokesIQU


@pytest.mark.parametrize(
    'n_tt, fft_size, expected_kernel',
    [
        ([1], 1, [1]),
        ([1], 2, [1, 0]),
        ([1], 4, [1, 0, 0, 0]),
        ([1, 2], 4, [1, 2, 0, 2]),
        ([3, 2, 1], 8, [3, 2, 1, 0, 0, 0, 1, 2]),
    ],
)
def test_get_kernel(n_tt: list[int], fft_size: int, expected_kernel: list[int]):
    expected_kernel = np.array(expected_kernel)
    actual_kernel = _get_kernel(jnp.array(n_tt), fft_size)
    assert_allclose(actual_kernel, expected_kernel)


@pytest.mark.parametrize('n_tt, fft_size', [([1, 2], 1), ([1, 2, 3], 4)])
def test_get_kernel_fail_lagmax(n_tt: list[int], fft_size: int):
    # This test should fail because the maximum lag is too large for the required fft_size
    with pytest.raises(ValueError):
        _ = _get_kernel(jnp.array(n_tt), fft_size)


@pytest.mark.parametrize('shape', [(10,), (2, 100), (1, 2, 100)])
def test_generate_realization_shape(shape: tuple[int, ...]):
    structure = jax.ShapeDtypeStruct(shape, float)
    cov = SymmetricBandToeplitzOperator(jnp.array([1.0]), in_structure=structure)
    assert generate_noise_realization(jax.random.key(0), cov, 1.0).shape == shape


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
    cov = SymmetricBandToeplitzOperator(jnp.array([1.0]), in_structure=structure)

    def realization(uid):
        metadata = _metadata(jnp.arange(ndet), uid)
        return generate_noise_realization(jax.random.key(0), cov, 1.0, metadata=metadata)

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


@pytest.mark.parametrize(
    'n_tt, fft_size', [([1], 1), ([1], 2), ([1], 4), ([1, 2], 4), ([3, 2, 1], 8)]
)
def test_get_psd_non_negative(n_tt, fft_size):
    psd = _folded_psd(n_tt, fft_size)
    assert np.all(psd >= 0)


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
    rate = 1.0
    y = gap_fill(
        jax.random.key(7),
        dummy_x,
        dummy_ninv,
        dummy_mask_op,
        rate=rate,
        max_cg_steps=200,
        rtol=1e-12,
    )
    xi = generate_noise_realization(jax.random.key(7), dummy_ninv, rate, inverse=True)
    weighted_residual = dummy_ninv(y - xi)
    bad = ~dummy_mask_op.to_boolean_mask()
    assert jnp.any(bad)  # the test is vacuous without gaps
    assert_allclose(weighted_residual[bad], 0.0, atol=1e-6)


def test_gap_fill_pytree_tod():
    """gap_fill handles a pytree TOD with a multi-block inverse-noise operator.

    Each leaf is filled independently: good samples stay exact and the weighted residual
    `(N⁻¹ (x_fill − ξ))` vanishes on that leaf's gaps.
    """
    sa = jax.ShapeDtypeStruct((2, 100), float)
    sb = jax.ShapeDtypeStruct((3, 100), float)
    blocks = {
        'a': SymmetricBandToeplitzOperator(jnp.array([1.0, -0.2, 0.05]), in_structure=sa),
        'b': SymmetricBandToeplitzOperator(jnp.array([1.0, -0.1]), in_structure=sb),
    }
    ninv = BlockDiagonalOperator(blocks)
    x = {
        'a': jax.random.normal(jax.random.key(1), (2, 100)),
        'b': jax.random.normal(jax.random.key(2), (3, 100)),
    }
    good = {
        'a': jnp.ones((2, 100), bool).at[:, 45:55].set(False),
        'b': jnp.ones((3, 100), bool).at[:, 20:30].set(False),
    }
    mask = MaskOperator.from_boolean_mask(good, in_structure=ninv.in_structure)

    rate = 1.0
    y = gap_fill(jax.random.key(7), x, ninv, mask, rate=rate, max_cg_steps=200, rtol=1e-12)
    xi = generate_noise_realization(jax.random.key(7), ninv, rate, inverse=True)
    weighted_residual = ninv(jax.tree.map(jnp.subtract, y, xi))
    boolean = mask.to_boolean_mask()
    for leaf in ('a', 'b'):
        assert_array_equal(y[leaf][boolean[leaf]], x[leaf][boolean[leaf]])  # good untouched
        bad = ~boolean[leaf]
        assert jnp.any(bad)
        assert_allclose(weighted_residual[leaf][bad], 0.0, atol=1e-6)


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
        cov = SymmetricBandToeplitzOperator(jnp.array([1.0]), in_structure=structure)
        metadata = _metadata(jnp.arange(4).reshape(det_shape))
        return generate_noise_realization(jax.random.key(0), cov, 1.0, metadata)

    assert_array_equal(realization((2, 2)).reshape(4, 100), realization((4,)))


@pytest.mark.parametrize('with_metadata', [False, True])
def test_noise_realization_is_independent_between_streams(with_metadata):
    n = 2**14
    structure = StokesIQU.structure_for((2, n), jnp.float64)
    bands = jnp.broadcast_to(jnp.array([2.0, -0.5]), (3, 2, 2))
    ninv = SymmetricBandToeplitzOperator(bands, in_structure=structure)
    metadata = _metadata([5, 6]) if with_metadata else None
    xi = generate_noise_realization(jax.random.key(0), ninv, 10.0, metadata, inverse=True)
    assert isinstance(xi, StokesIQU)
    correlation = jnp.corrcoef(xi.data.reshape(6, n))
    assert_allclose(correlation, jnp.eye(6), atol=0.1)
