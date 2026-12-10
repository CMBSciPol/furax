from functools import partial

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


@jax.jit
@partial(jnp.vectorize, signature='(2,2)->(2)')
def _eigvalsh_2x2(A: Float[Array, '2 2']) -> Float[Array, ' 2']:
    """Analytic eigenvalues of batched symmetric 2x2 matrices, sorted ascending."""
    # symmetric 2x2 matrix
    #   [ a  c ]
    #   [ c  b ]
    # characteristic polynomial
    #   λ² - (a+b)λ + (ab - c²) = 0
    # gives via the quadratic formula
    #   λ = (a+b)/2  ±  sqrt(((a-b)/2)² + c²)
    a, b, c = A[0, 0], A[1, 1], A[0, 1]
    mean = (a + b) / 2.0
    half_diff = jnp.hypot((a - b) / 2.0, c)  # no overflow or underflow of the squares
    return jnp.stack([mean - half_diff, mean + half_diff])


@jax.jit
@partial(jnp.vectorize, signature='(3,3)->(3)')
def _eigvalsh_3x3(A: Float[Array, '3 3']) -> Float[Array, ' 3']:
    """Analytic eigenvalues of batched symmetric 3x3 matrices, sorted ascending.

    Uses the trigonometric method for real symmetric matrices.
    https://en.wikipedia.org/wiki/Eigenvalue_algorithm#3%C3%973_matrices
    """
    # The eigenvalues scale with A: working on A/s, with entries in [-1, 1], keeps the squares
    # below from overflowing or underflowing. s = 0 is the zero matrix, left as it is.
    s = jnp.max(jnp.abs(A))
    s = jnp.where(s > 0, s, 1.0)
    A = A / s

    # The rest is written entry by entry: reductions over the matrix axes keep XLA from fusing the
    # whole computation into a single kernel.
    # 3x3 symmetric matrix
    #   [ a  d  e ]
    #   [ d  b  f ]
    #   [ e  f  c ]
    a, b, c = A[0, 0], A[1, 1], A[2, 2]
    d, e, f = A[0, 1], A[0, 2], A[1, 2]

    q = (a + b + c) / 3.0
    p = jnp.sqrt(((a - q) ** 2 + (b - q) ** 2 + (c - q) ** 2 + 2.0 * (d**2 + e**2 + f**2)) / 6.0)

    # B = (A - qI) / p is traceless with eigenvalues in [-2, 2], so det(B)/2 lies in [-1, 1].
    # p = 0 means A = qI: B is then zero and all three eigenvalues are q.
    inv_p = jnp.where(p > 0, 1.0 / p, 0.0)
    a, b, c = (a - q) * inv_p, (b - q) * inv_p, (c - q) * inv_p
    d, e, f = d * inv_p, e * inv_p, f * inv_p
    det_b = a * (b * c - f * f) - d * (d * c - f * e) + e * (d * f - b * e)
    # Near ±1, where two eigenvalues are close, arccos amplifies the rounding error of det(B):
    # the close pair is then only accurate to about √ε times p.
    phi = jnp.arccos(jnp.clip(det_b / 2.0, -1.0, 1.0)) / 3.0

    # The eigenvalues are q + 2p cos(phi + 2πk/3), k = 0, 1, 2, with phi ∈ [0, π/3].
    largest = q + 2.0 * p * jnp.cos(phi)
    smallest = q + 2.0 * p * jnp.cos(phi + 2.0 * jnp.pi / 3.0)
    middle = 3.0 * q - largest - smallest  # the trace is 3q
    return s * jnp.stack([smallest, middle, largest])


def eigvalsh(A: Float[Array, '... n n'], batch_size: int = 10_000) -> Float[Array, '... n']:
    r"""Eigenvalues of batched symmetric matrices, sorted ascending.

    Uses an analytic closed-form for n<=3, and jax.numpy.linalg.eigvalsh for larger matrices.

    The 3x3 closed form is not as accurate as `jax.numpy.linalg.eigvalsh` for matrices with two
    nearly equal eigenvalues.

    Args:
        A: Batched symmetric matrix array with shape (..., n, n).
        batch_size: Number of matrices passed at once to `jax.numpy.linalg.eigvalsh` for n>3.
            Bounds the device memory used for its workspace.
    """
    if A.ndim < 2 or A.shape[-1] != A.shape[-2]:
        raise ValueError(f'eigvalsh requires (..., n, n) input, got shape {A.shape}')
    n = A.shape[-1]
    if n == 1:
        return A[..., 0]  # the only column, (..., 1)
    if n == 2:
        return _eigvalsh_2x2(A)
    if n == 3:
        return _eigvalsh_3x3(A)
    flat = A.reshape(-1, n, n)
    result = jax.lax.map(jnp.linalg.eigvalsh, flat, batch_size=batch_size)
    return result.reshape(*A.shape[:-2], n)
