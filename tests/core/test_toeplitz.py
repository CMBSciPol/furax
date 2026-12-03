import itertools
from math import prod

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
import pytest
from jax import jit
from numpy.testing import assert_allclose

from furax import AbstractLinearOperator, SymmetricBandToeplitzOperator
from furax.core import dense_symmetric_band_toeplitz
from furax.obs.stokes import StokesQU


@pytest.mark.parametrize(
    'n, band_values, expected_matrix',
    [
        (1, [1], [[1]]),
        (2, [1], [[1, 0], [0, 1]]),
        (2, [1, 2], [[1, 2], [2, 1]]),
        (3, [1], [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        (3, [1, 2], [[1, 2, 0], [2, 1, 2], [0, 2, 1]]),
        (3, [1, 2, 3], [[1, 2, 3], [2, 1, 2], [3, 2, 1]]),
    ],
)
def test_dense_symmetric_band_toeplitz(
    n: int, band_values: list[int], expected_matrix: list[list[int]]
):
    band_values = np.array(band_values)
    expected_matrix = np.array(expected_matrix)
    actual_matrix = dense_symmetric_band_toeplitz(n, band_values)
    assert_allclose(actual_matrix, expected_matrix)


@pytest.mark.parametrize(
    'n, band_values',
    itertools.chain.from_iterable(
        [[(n, jnp.arange(1, k + 2)) for k in range(n)] for n in range(1, 5)]
    ),
)
def test_fft(n: int, band_values):
    x = jnp.arange(n) + 1
    in_structure = jax.ShapeDtypeStruct((n,), jnp.float64)
    actual_y = SymmetricBandToeplitzOperator(band_values, in_structure=in_structure, method='fft')(
        x
    )
    expected_y = SymmetricBandToeplitzOperator(
        band_values, in_structure=in_structure, method='dense'
    )(x)
    assert_allclose(actual_y, expected_y)


@pytest.mark.parametrize('do_jit', [False, True])
@pytest.mark.parametrize('method', SymmetricBandToeplitzOperator.METHODS)
def test_methods(method: str, do_jit: bool) -> None:
    band_values = jnp.array([4.0, 3, 2, 1])
    in_structure = jax.ShapeDtypeStruct((6,), jnp.float64)
    x = jnp.array([1.0, 2, 3, 4, 5, 6])
    expected_y = jnp.array([20.0, 33, 48, 57, 58, 50])
    op = SymmetricBandToeplitzOperator(band_values, in_structure=in_structure, method=method)
    if do_jit:
        # to avoid error: TypeError: unhashable type: 'jaxlib.xla_extension.ArrayImpl'
        # we capture op in the lambda closure
        func = jit(op.mv)
    else:
        func = op.mv
    y = func(x)
    assert_allclose(y, expected_y, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize('method', SymmetricBandToeplitzOperator.METHODS)
@pytest.mark.parametrize(
    'in_shape, band_shape',
    [
        ((2, 6), (4,)),
        ((2, 6), (1, 4)),
        ((2, 6), (2, 4)),
        ((1, 2, 6), (4,)),
        ((1, 2, 6), (1, 4)),
        ((1, 2, 6), (1, 1, 4)),
        ((1, 2, 6), (1, 2, 4)),
        ((2, 1, 6), (1, 1, 4)),
        ((2, 1, 6), (2, 1, 4)),
        ((2, 2, 6), (1, 1, 4)),
        ((2, 2, 6), (1, 2, 4)),
        ((2, 2, 6), (2, 1, 4)),
        ((2, 2, 6), (2, 2, 4)),
        ((1, 2, 2, 6), (2, 1, 4)),
    ],
    ids=lambda x: str(x).replace(' ', ''),
)
def test_multidimensional(
    in_shape: tuple[int, ...], band_shape: tuple[int, ...], method: str
) -> None:
    band_values = jnp.arange(prod(band_shape), dtype=jnp.float64).reshape(band_shape)
    in_structure = jax.ShapeDtypeStruct(in_shape, jnp.float64)
    op = SymmetricBandToeplitzOperator(band_values, in_structure=in_structure, method=method)
    broadcast_band_values = jnp.broadcast_to(band_values, in_shape[:-1] + (4,))
    expected_blocks = [
        dense_symmetric_band_toeplitz(6, band_values_)
        for band_values_ in broadcast_band_values.reshape(-1, 4)
    ]
    expected_matrix = jsl.block_diag(*expected_blocks)

    actual_matrix = AbstractLinearOperator.as_matrix(op)
    assert_allclose(actual_matrix, expected_matrix, rtol=1e-7, atol=1e-7)

    actual_matrix = op.as_matrix()
    assert_allclose(actual_matrix, expected_matrix, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize(
    'n, expected',
    [(1, 1), (2, 2), (3, 4), (4, 4), (5, 8), (1023, 1024), (1024, 1024), (1025, 2048)],
)
def test_next_power_of_two(n: int, expected: int):
    assert SymmetricBandToeplitzOperator._get_next_power_of_two(n) == expected


@pytest.mark.parametrize(
    'overlap, expected_fft_size',
    [(0, 2), (1, 2), (2, 4), (3, 8), (6, 32), (100, 1024), (998, 8192), (1998, 16384)],
)
def test_optimal_fft_size(overlap: int, expected_fft_size: int):
    assert SymmetricBandToeplitzOperator._get_optimal_fft_size(overlap) == expected_fft_size


def test_stokes_input_is_convolved_stream_by_stream():
    # a band per stream and detector, applied to the stream and detector it belongs to
    bands = jnp.array([[[1.0, 0.5, 0.2], [1.0, 0.3, 0.1]], [[2.0, 0.1, 0.0], [1.0, 0.2, 0.1]]])
    q, u = jax.random.normal(jax.random.key(0), (2, 2, 7))
    x = StokesQU(q, u)
    op = SymmetricBandToeplitzOperator(bands, in_structure=jax.eval_shape(lambda: x))

    y = op(x)

    assert isinstance(y, StokesQU)
    for component, band, expected in zip((y.q, y.u), bands, (q, u), strict=True):
        per_stream = SymmetricBandToeplitzOperator(
            band, in_structure=jax.ShapeDtypeStruct(expected.shape, expected.dtype)
        )
        assert_allclose(component, per_stream(expected), rtol=1e-6, atol=1e-6)


def test_stokes_input_matrix_is_block_diagonal_over_streams_and_detectors():
    bands = jnp.array([[[1.0, 0.5, 0.2], [1.0, 0.3, 0.1]], [[2.0, 0.1, 0.0], [1.0, 0.2, 0.1]]])
    q, u = jax.random.normal(jax.random.key(1), (2, 2, 4))
    x = StokesQU(q, u)
    op = SymmetricBandToeplitzOperator(bands, in_structure=jax.eval_shape(lambda: x))

    matrix = op.as_matrix()

    expected = jsl.block_diag(
        *(dense_symmetric_band_toeplitz(4, band) for band in bands.reshape(4, 3))
    )
    assert_allclose(matrix, expected)
    # the matrix acts as the operator on the flattened stream-major TOD
    assert_allclose(matrix @ x.data.ravel(), op(x).data.ravel(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('method', ['dense', 'overlap_save_parallel'])
def test_banded_inverse_keeps_the_band_and_method(method: str):
    op = SymmetricBandToeplitzOperator(
        jnp.array([[2.0, 0.5, 0.1], [1.0, 0.0, 0.0]]),
        in_structure=jax.ShapeDtypeStruct((2, 16), jnp.float64),
        method=method,
    )
    inv = op.banded_inverse()
    assert inv.band_values.shape == op.band_values.shape
    assert inv.method == op.method
    assert inv.fft_size == op.fft_size
    assert inv.in_structure == op.in_structure
    # a diagonal band inverts exactly
    assert_allclose(inv.band_values[1], [1.0, 0.0, 0.0])


def test_banded_inverse_inverts_a_well_conditioned_band():
    # a band with a flat spectrum (2 ± 0.2): its inverse decays fast and the cut drops little
    op = SymmetricBandToeplitzOperator(
        jnp.array([2.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        in_structure=jax.ShapeDtypeStruct((64,), jnp.float64),
    )
    product = op.banded_inverse().as_matrix() @ op.as_matrix()
    # away from the edges, where the band of the inverse is cut by the matrix boundary
    assert_allclose(product[8:-8, 8:-8], np.eye(64)[8:-8, 8:-8], atol=1e-9)


def test_banded_inverse_applies_the_window():
    op = SymmetricBandToeplitzOperator(
        jnp.array([2.0, 0.5]), in_structure=jax.ShapeDtypeStruct((6,), jnp.float64)
    )
    window = jnp.array([1.0, 0.5])
    assert_allclose(op.banded_inverse(window).band_values, op.banded_inverse().band_values * window)
