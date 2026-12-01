r"""Polarization fields over a focal plane.

A point $(\xi, \eta)$ of a focal plane of radius $R$ has the complex position
$\zeta = (-\eta - i\xi) / R$. A polarization field is a complex function $Q + iU$ of it,

$$ P(\zeta) = \sum_k c_k F_k(\zeta), \qquad c_k = a_k + i b_k, $$

over functions $F_k$: monomials $\zeta^p \bar\zeta^q$, which turn $p - q$ times around the
origin, or Zernike polynomials. In a frame rotated by $\gamma$, its Stokes parameters are the
real and imaginary parts of $e^{2i\gamma} P$, linear in the real amplitudes $(a_k, b_k)$:

$$
\begin{pmatrix} Q \\ U \end{pmatrix}
= \sum_k
\begin{pmatrix}
    \mathrm{Re}\, w_k & -\mathrm{Im}\, w_k \\
    \mathrm{Im}\, w_k & \mathrm{Re}\, w_k
\end{pmatrix}
\begin{pmatrix} a_k \\ b_k \end{pmatrix},
\qquad w_k = e^{2i\gamma} F_k(\zeta).
$$
"""

import jax
import jax.numpy as jnp
from jax import Array
from jaxtyping import Complex, Float

from furax.math.zernike import zernike_vander

from ..config import FieldConfig

__all__ = [
    'polarization_field',
    'field_functions',
    'polarization_field_couplings',
]


def polarization_field(
    config: FieldConfig,
    xi: Float[Array, ' *point'],
    eta: Float[Array, ' *point'],
    amplitudes: Float[Array, '*batch mode'],
) -> Complex[Array, '...']:
    r"""The field $P = \sum_k (a_k + i b_k) F_k$ at the points $(\xi, \eta)$.

    Args:
        config: The field.
        xi: The first coordinate of the points, in radians.
        eta: The second coordinate of the points, in radians.
        amplitudes: The pairs $(a_k, b_k)$ along the last axis, in the order of the functions of
            [`field_functions`][].

    Returns:
        The field, `(*batch, *point)`.
    """
    functions = field_functions(config, xi, eta)  # (*point, field)
    pairs = amplitudes.reshape(*amplitudes.shape[:-1], -1, 2)
    c = jax.lax.complex(pairs[..., 0], pairs[..., 1])  # (..., field)
    return jnp.tensordot(c, functions, axes=((-1,), (-1,)))


def field_functions(
    config: FieldConfig,
    xi: Float[Array, ' *point'],
    eta: Float[Array, ' *point'],
) -> Complex[Array, '*point field']:
    r"""The functions $F_k$ of a field at the points $(\xi, \eta)$.

    For a field of order $n$:

    - `'quadrupole'`: $\zeta^2 |\zeta|^{2j}$ for $0 \le j < n$, two turns; with
      `config.shifted_axis`, also $\zeta |\zeta|^{2j}$ for $0 \le j < n$, one turn, and
      $\zeta^3 |\zeta|^{2(j - 1)}$ for $1 \le j < n$, three turns.
    - `'polynomial'`: the monomials $\zeta^p \bar\zeta^q$ with $1 \le p + q \le n$.

    The monomials are ordered by degree $p + q$, then by number of turns $p - q$.
    - `'zernike'`: the Zernike polynomials $Z_{n'}^m(\xi / R, \eta / R)$ of radial order
      $n' \le n$, in the order of [`zernike_vander`][furax.math.zernike.zernike_vander].

    `config.uniform` adds the constant, first.
    """
    if config.kind == 'zernike':
        functions = zernike_vander(xi / config.radius, eta / config.radius, config.order)
        return functions if config.uniform else functions[..., 1:]  # the first is uniform
    if config.kind == 'quadrupole':
        exponents = _winding_exponents(config.order, config.shifted_axis, config.uniform)
    else:
        # by degree n, then by turns p - q = 2p - n
        degrees = range(0 if config.uniform else 1, config.order + 1)
        exponents = [(p, n - p) for n in degrees for p in range(n + 1)]
    zeta = (-eta - 1j * xi) / config.radius
    return jnp.stack([zeta**p * jnp.conj(zeta) ** q for p, q in exponents], axis=-1)


def polarization_field_couplings(
    weights: Complex[Array, '*point field'], streams: str
) -> Float[Array, 'stream *point mode']:
    r"""The real matrix that maps the amplitudes $(a_k, b_k)$ to $Q$ and $U$ of $\sum_k c_k w_k$.

    For a field in a frame rotated by $\gamma$, the weights are $w_k = e^{2i\gamma} F_k$:

    $$
    Q = \sum_k a_k\, \mathrm{Re}\, w_k - b_k\, \mathrm{Im}\, w_k, \qquad
    U = \sum_k a_k\, \mathrm{Im}\, w_k + b_k\, \mathrm{Re}\, w_k.
    $$

    Args:
        weights: The complex weights $w_k$ at the points.
        streams: The rows of the matrix, in order, among `'q'` and `'u'`.

    Returns:
        The matrix, `(stream, *point, mode)`, with the modes $(a_0, b_0, a_1, b_1, \dots)$.

    Raises:
        ValueError: If `streams` names a stream other than `'q'` and `'u'`.
    """
    if not set(streams) <= set('qu'):
        raise ValueError(f"'streams' must name Q and U streams only, got {streams!r}")
    w = weights
    rows = {'q': [w.real, -w.imag], 'u': [w.imag, w.real]}  # the coefficients of (a_k, b_k)
    couplings = jnp.stack([jnp.stack(rows[s], axis=-1) for s in streams])
    return couplings.reshape(*couplings.shape[:-2], -1)  # (stream, *point, field x 2)


def _winding_exponents(
    radial_order: int, shifted_axis: bool, uniform: bool
) -> list[tuple[int, int]]:
    r"""The exponents $(p, q)$ of the monomials $\zeta^p \bar\zeta^q$ of a quadrupolar field.

    Examples:
        >>> _winding_exponents(1, shifted_axis=True, uniform=True)
        [(0, 0), (1, 0), (2, 0)]
    """
    exponents = [(j + 2, j) for j in range(radial_order)]
    if shifted_axis:
        exponents += [(j + 1, j) for j in range(radial_order)]
        exponents += [(j + 2, j - 1) for j in range(1, radial_order)]
    if uniform:
        exponents.append((0, 0))
    return sorted(exponents, key=lambda pq: (sum(pq), pq[0] - pq[1]))
