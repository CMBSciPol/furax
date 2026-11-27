"""Noise of independent channels, its PSD constant in each frequency bin."""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike, Complex, Float, Inexact, Key, PyTree

from furax.core import LowRankFourierOperator
from furax.core.utils import rfft_folds
from furax.tree import unravel

from ._base import NoiseModel
from .spectrum import variance_per_sample
from .white import WhiteNoiseModel

# The channels the operators of a model transform at once: one at a time is several times slower,
# on a CPU as on a GPU, and a detector tile has 16 by default.
_FFT_BATCH_SIZE = 16


@jax.tree_util.register_dataclass
@dataclass
class BinnedNoiseModel(NoiseModel):
    """Independent channels, coloured in time: the PSD of each is constant in each frequency bin.

    It is the decoupled term $D$ of a [`LowRankNoiseModel`][furax.mapmaking.noise.LowRankNoiseModel].
    The channels are the streams and detectors of a TOD, flattened stream-major. The last bin,
    above the last edge, extends to any Nyquist frequency.
    """

    diagonal: Float[Array, 'bin channel']
    """The one-sided PSD $D_b$ of each channel in each bin, in units² per Hz."""

    edges: tuple[float, ...] = field(metadata={'static': True})
    """Interior bin boundaries in Hz (see [`LowRankFourierOperator.edges`][])."""

    lead: tuple[int, ...] = field(metadata={'static': True})
    """The shape of the channel axes: `(streams, detectors)` for a demodulated TOD."""

    def psd(self, f: Float[Array, ' a']) -> Float[Array, '... a']:
        bins = jnp.searchsorted(jnp.array(self.edges), f, side='right')
        return self.diagonal[bins].T.reshape(*self.lead, f.size)

    def draw(
        self,
        key: Key[Array, ''],
        in_structure: PyTree[jax.ShapeDtypeStruct],
        sample_rate: Float[ArrayLike, ''],
    ) -> PyTree[Array]:
        """A realization of the noise, periodic over the TOD.

        Its covariance is that of [`fourier_covariance`][furax.mapmaking.noise.fourier_covariance],
        exactly. The `sample_rate` places the bins, so it must be concrete.
        """
        coefficients = self._coefficients(key, in_structure, float(jnp.asarray(sample_rate)))
        return _to_tod(coefficients, in_structure)

    def white(self) -> WhiteNoiseModel:
        """The white noise of the last bin, above the last edge."""
        return WhiteNoiseModel(jnp.sqrt(self.diagonal[-1]).reshape(self.lead))

    def _coefficients(
        self, key: Key[Array, ''], in_structure: PyTree[jax.ShapeDtypeStruct], sample_rate: float
    ) -> Complex[Array, 'channel frequency']:
        """The rfft coefficients of a draw on TODs of structure `in_structure`, its channels flat."""
        n = jax.tree.leaves(in_structure)[0].shape[-1]
        bins = jnp.searchsorted(
            jnp.array(self.edges), jnp.fft.rfftfreq(n, 1 / sample_rate), 'right'
        )
        variance = variance_per_sample(self.diagonal[bins].T, sample_rate)
        k_real, k_imag = jax.random.split(key)
        coefficients = jax.lax.complex(
            jax.random.normal(k_real, variance.shape, variance.dtype),
            jax.random.normal(k_imag, variance.shape, variance.dtype),
        )
        return coefficients * _amplitude_scale(n, variance.shape[-1]) * jnp.sqrt(variance)


def _to_tod(
    coefficients: Complex[Array, 'channel frequency'],
    in_structure: PyTree[jax.ShapeDtypeStruct],
) -> PyTree[Array]:
    """The TOD of structure `in_structure` of the rfft `coefficients` of its flat channels."""
    leaves = jax.tree.leaves(in_structure)
    channels = jnp.fft.irfft(coefficients, n=leaves[0].shape[-1]).astype(leaves[0].dtype)
    return unravel(in_structure, channels, trailing_ndim=1)


def _fourier_operator(
    diagonal: Float[Array, 'bin channel'],
    modes: Inexact[Array, 'channel mode'] | None,
    core: Inexact[Array, 'coupled mode mode'] | None,
    edges: tuple[float, ...],
    sample_rate: float,
    in_structure: PyTree[jax.ShapeDtypeStruct],
    *,
    inverse: bool = False,
) -> LowRankFourierOperator:
    r"""The operator $D + V G V^\dagger$ of PSDs in units² per Hz, in each bin of `edges`.

    Without modes, it couples no channels, and with `inverse` it is $D^{-1}$.
    """
    n_bins, n_channels = diagonal.shape
    variance = variance_per_sample(diagonal, sample_rate)
    if inverse:
        assert modes is None
        variance = 1 / variance
    if modes is None or core is None:
        modes = jnp.zeros((n_channels, 1), diagonal.dtype)  # an inert mode
        core = jnp.zeros((n_bins, 1, 1), diagonal.dtype)
    return LowRankFourierOperator(
        variance,
        modes,
        variance_per_sample(core, sample_rate),
        edges=edges,
        sample_rate=sample_rate,
        in_structure=in_structure,
        batch_size=_FFT_BATCH_SIZE,
    )


def _amplitude_scale(n: int, n_frequencies: int) -> Array:
    r"""$\sqrt{n / w_f}$ over the first frequencies of `n` samples."""
    return jnp.sqrt(n / rfft_folds(n, n_frequencies))


def _bin_fractions(edges: tuple[float, ...], sample_rate: float, dtype: jnp.dtype) -> Array:
    """The fraction of the frequencies up to Nyquist that falls in each bin."""
    bounds = np.array([0.0, *edges, sample_rate / 2]).clip(0, sample_rate / 2)
    return jnp.asarray(np.diff(bounds) / (sample_rate / 2), dtype)


def _bin_bounds(edges: tuple[float, ...], sample_rate: float, n_samples: int) -> list[int]:
    """The first rfft frequency of each bin of `n_samples`, then the number of frequencies.

    The bins are placed as [`LowRankFourierOperator`][furax.core.LowRankFourierOperator] does.
    """
    n_frequencies = n_samples // 2 + 1
    inner = [int(np.ceil(edge * n_samples / sample_rate)) for edge in edges]
    return [0, *(min(max(i, 0), n_frequencies) for i in inner), n_frequencies]
