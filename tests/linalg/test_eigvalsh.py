"""Tests for analytic eigvalsh implementations."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import special_ortho_group

from furax.linalg import eigvalsh


def assert_eigvalsh_close(A_np, rtol=1e-4, atol=1e-4):
    expected = np.linalg.eigvalsh(A_np)
    actual = np.asarray(eigvalsh(jnp.array(A_np)))
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


def random_spd(seed, batch, n):
    B = np.random.default_rng(seed).standard_normal((batch, n, n))
    return B @ B.swapaxes(-1, -2) + n * np.eye(n)


def rotated(eigenvalues, seed=0):
    """Symmetric matrix with the given eigenvalues, in a random basis."""
    R = special_ortho_group.rvs(len(eigenvalues), random_state=seed)
    return (R * np.asarray(eigenvalues)) @ R.T


@pytest.mark.parametrize(
    'A',
    [
        np.array([[[7.0]]]),
        np.eye(2)[None],
        np.array([[[3.0, 0.0], [0.0, 5.0]]]),
        np.array([[[5.0, 0.0], [0.0, 3.0]]]),
        np.array([[[3.0, 1.0], [1.0, 3.0]]]),
        random_spd(0, 100, 2),
        np.eye(3)[None],
        3.0 * np.eye(3)[None],
        np.array([[[1.0, 0, 0], [0, 2.0, 0], [0, 0, 3.0]]]),
        np.array([[[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 5.0]]]),
        # I decoupled from QU
        np.array([[[4.0, 0.0, 0.0], [0.0, 3.0, 1.0], [0.0, 1.0, 3.0]]]),
        np.array([[[4.0, 2.0, 1.0], [2.0, 5.0, 3.0], [1.0, 3.0, 6.0]]]),
        random_spd(1, 1000, 3),
        np.eye(4)[None],
        random_spd(3, 50, 4),
    ],
    ids=lambda A: f'{A.shape[0]}x{A.shape[-1]}x{A.shape[-1]}',
)
def test_matches_numpy(A):
    assert_eigvalsh_close(A)


def test_3x3_batch_block_diagonal():
    A = random_spd(2, 1000, 3)
    A[:, 0, 1] = A[:, 1, 0] = 0.0
    A[:, 0, 2] = A[:, 2, 0] = 0.0
    assert_eigvalsh_close(A)


@pytest.mark.parametrize(('n', 'scale'), [(2, 1e-160), (2, 1e160), (3, 1e-160), (3, 1e160)])
def test_scale_invariant(n, scale):
    # the eigenvalues of s·A are s times those of A, whatever the magnitude of s
    A = random_spd(5, 20, n)
    expected = scale * np.linalg.eigvalsh(A)
    actual = np.asarray(eigvalsh(jnp.array(scale * A)))
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=0)


@pytest.mark.parametrize('eigenvalues', [[1e-6, 1.0], [1e-6, 1.0, 2.0]])
def test_ill_conditioned(eigenvalues):
    # the condition-number cut compares the smallest eigenvalue with the largest
    A = rotated(eigenvalues)[None]
    np.testing.assert_allclose(eigvalsh(jnp.array(A))[0], eigenvalues, rtol=1e-6, atol=1e-13)


@pytest.mark.parametrize('eigenvalues', [[1.0, 1.0 + 1e-9, 2.0], [1e-6, 1e-6, 1.0]])
def test_3x3_near_repeated_eigenvalues(eigenvalues):
    # the closed form loses accuracy on a close pair: about √ε times the spread of the eigenvalues
    A = rotated(eigenvalues)[None]
    np.testing.assert_allclose(eigvalsh(jnp.array(A))[0], eigenvalues, rtol=0, atol=1e-7)


@pytest.mark.parametrize('n', [2, 3, 4])
def test_jit_vmap(n):
    A = random_spd(6, 8, n)
    actual = jax.jit(jax.vmap(eigvalsh))(jnp.array(A))
    np.testing.assert_allclose(actual, np.linalg.eigvalsh(A), rtol=1e-10)


@pytest.mark.parametrize('batch_size', [1, 3, 20, 100])
def test_4x4_batch_size_keeps_order(batch_size):
    # 4 * 5 = 20 matrices: batch sizes that divide it, that do not, and that exceed it
    rng = np.random.default_rng(0)
    X = rng.standard_normal((4, 5, 4, 4))
    A = X + np.swapaxes(X, -1, -2)
    actual = eigvalsh(jnp.array(A), batch_size=batch_size)
    np.testing.assert_allclose(actual, np.linalg.eigvalsh(A), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize('shape', [(4,), (3, 4)])
def test_invalid_shape(shape):
    with pytest.raises(ValueError, match='eigvalsh requires'):
        eigvalsh(jnp.ones(shape))
