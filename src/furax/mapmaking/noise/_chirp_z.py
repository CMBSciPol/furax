"""The DFT of a length known only at run time, by the chirp-z transform."""

import jax.numpy as jnp
from jax.typing import DTypeLike
from jaxtyping import Array, Complex, Float, Int, Integer
from scipy.fft import next_fast_len


def chirp_z_dft(
    x: Float[Array, '*channels samples'],
    n: Int[Array, ''] | int,
    n_frequencies: int,
) -> Complex[Array, '*channels {n_frequencies}']:
    r"""The first `n_frequencies` coefficients of the DFT of length `n` of `x`, on its last axis.

    The coefficients are $X_k = \sum_t x_t \, e^{-2 i \pi t k / n}$, the sum over all the samples
    of `x`: for those past the first `n` zero, they are the DFT of the first `n` samples. The
    shapes depend on `n_frequencies` and the length of `x` only, so `n` can vary at run time
    without a new compilation.

    Bluestein's algorithm writes $t k = (t^2 + k^2 - (k - t)^2) / 2$, which turns the sum into a
    convolution computed with FFTs of a fixed size, about `x.shape[-1] + n_frequencies`.

    Args:
        x: The samples, on the last axis.
        n: The length of the DFT, positive.
        n_frequencies: The number of coefficients.
    """
    n_samples = x.shape[-1]
    size = next_fast_len(n_samples + n_frequencies - 1)
    n = jnp.asarray(n)
    # the chirp is even, and every index below is less than `size` in absolute value
    lags = jnp.arange(size)
    chirp = _chirp(lags, n, x.dtype)
    a = x * chirp[:n_samples]
    # the lags -(n_samples - 1) to n_frequencies - 1 of the circular convolution
    b = jnp.conj(chirp[jnp.where(lags < n_frequencies, lags, size - lags)])
    convolution = jnp.fft.ifft(jnp.fft.fft(a, size, axis=-1) * jnp.fft.fft(b), axis=-1)
    return chirp[:n_frequencies] * convolution[..., :n_frequencies]


def _chirp(m: Integer[Array, ' m'], n: Int[Array, ''], dtype: DTypeLike) -> Complex[Array, ' m']:
    r"""$e^{-i \pi m^2 / n}$, with $m^2$ reduced modulo $2 n$ in integers to keep the phase exact."""
    q = 2 * n
    phase = (jnp.pi * (_square_mod(m % q, q) / n)).astype(dtype)
    return jnp.exp(-1j * phase)


def _square_mod(r: Integer[Array, ' m'], q: Int[Array, '']) -> Integer[Array, ' m']:
    """$r^2$ modulo $q$, for $0 <= r < q < 2^{30}$, without overflowing 32-bit integers."""
    if jnp.iinfo(r.dtype).bits >= 64:
        return r * r % q
    # r² overflows 32 bits past 46 340: double and add, each partial result below 2q
    result = jnp.zeros_like(r)
    for bit in reversed(range(30)):
        result = 2 * result % q
        result = jnp.where((r >> bit) & 1, (result + r) % q, result)
    return result
