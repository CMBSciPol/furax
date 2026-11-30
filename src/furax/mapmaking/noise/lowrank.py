"""Detector-correlated noise model: a diagonal plus a few common modes per frequency bin."""

import itertools
import logging
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike, Bool, Complex, Float, Inexact, Int, Key, PyTree

from furax import AbstractLinearOperator, symmetric
from furax.core._lowrank import mode_power
from furax.tree import normal_like, unravel

from ..config import LowRankNoiseFitConfig
from ._base import NoiseModel
from .binned import (
    BinnedNoiseModel,
    _amplitude_scale,
    _bin_bounds,
    _bin_fractions,
    _fourier_operator,
    _to_tod,
)
from .spectrum import variance_per_sample
from .white import WhiteNoiseModel

logger = logging.getLogger(__name__)


# Tracy-Widom (beta = 1) quantiles, for the fluctuation of the largest eigenvalue of pure noise.
_TRACY_WIDOM_QUANTILES = (0.9, 0.95, 0.99, 0.999)
_TRACY_WIDOM_VALUES = (0.4501, 0.9793, 2.0234, 3.2724)


# The diagonal of a channel never falls below this fraction of its measured power in a bin.
_DIAGONAL_FLOOR = 1e-2


class LowRankFitSummary(NamedTuple):
    """Per-bin statistics of a low-rank noise model (see [`LowRankNoiseModel.summary`][])."""

    n_modes: Int[Array, ' bin']
    """The number of modes of nonzero power."""
    top_power: Float[Array, ' bin']
    """The largest power of the modes, the diagonal of the core $G_b$."""
    diagonal_quantiles: Float[Array, 'bin 3']
    """The 0, 1 and 50 % quantiles of the diagonal $D_b$ over the white level of each channel."""
    weight_quantiles: Float[Array, 'bin 3']
    """The 50, 99 and 100 % quantiles of the diagonal of $N^{-1}$ over its zero-lag value."""


@jax.tree_util.register_dataclass
@dataclass
class LowRankNoiseModel(NoiseModel):
    r"""Noise covariance $N(f) = D_b + V G_b V^\dagger$ in frequency bins, across channels.

    The channels are the streams and detectors of a TOD, flattened stream-major, as
    [`LowRankFourierOperator`][furax.core.LowRankFourierOperator] takes them. The covariance is
    a one-sided PSD, in units² per Hz; its operators are built by
    [`fourier_covariance`][furax.mapmaking.noise.fourier_covariance] and
    [`fourier_inverse_covariance`][furax.mapmaking.noise.fourier_inverse_covariance].
    """

    diagonal: Float[Array, 'bin channel']
    """The diagonal $D_b$ of each bin, in units² per Hz."""

    modes: Inexact[Array, 'channel mode']
    """The modes $V$, the same in every bin but the last, which has none; padded with zeros."""

    core: Inexact[Array, 'coupled mode mode']
    """The mode covariance $G_b$ of the first bins, in units² per Hz."""

    white_level: Float[Array, ' channel']
    r"""The level $\sigma$ of the [`white`][] model of each channel, in units per $\sqrt{Hz}$,
    kept by [`select`][]: that of the model of the channels it was selected from, not of their
    marginal model."""

    edges: tuple[float, ...] = field(metadata={'static': True})
    """Interior bin boundaries in Hz (see [`LowRankFourierOperator.edges`][])."""

    lead: tuple[int, ...] = field(metadata={'static': True})
    """The shape of the channel axes: `(streams, detectors)` for a demodulated TOD."""

    def psd(self, f: Float[Array, ' a']) -> Float[Array, '... a']:
        """The diagonal of $N(f)$: the PSD of each channel, correlated modes included."""
        bins = jnp.searchsorted(jnp.array(self.edges), f, side='right')
        power = _diagonal_power(self.diagonal, self.modes, self.core)
        return power[bins].T.reshape(*self.lead, f.size)

    def select(self, channels: Array, lead: tuple[int, ...]) -> 'LowRankNoiseModel':
        """The marginal model of some of the channels, such as those of a detector tile.

        Args:
            channels: The indices of the channels kept, in the flat order of `lead`.
            lead: The shape of their channel axes.
        """
        return replace(
            self,
            diagonal=self.diagonal[:, channels],
            modes=self.modes[channels],
            white_level=self.white_level[channels],
            lead=lead,
        )

    def draw(
        self,
        key: Key[Array, ''],
        in_structure: PyTree[jax.ShapeDtypeStruct],
        sample_rate: Float[ArrayLike, ''],
    ) -> PyTree[Array]:
        r"""A realization of the noise, periodic over the TOD.

        Its covariance is that of [`fourier_covariance`][furax.mapmaking.noise.fourier_covariance],
        exactly: it is $D^{1/2} w + T a$, with $w$ and the amplitudes $a$ of the modes (see
        [`LowRankModesOperator`][]) standard normal. The `sample_rate` places the bins, so it must
        be concrete.
        """
        sample_rate = float(jnp.asarray(sample_rate))
        key_decoupled, key_modes = jax.random.split(key)
        coefficients = self.decoupled()._coefficients(key_decoupled, in_structure, sample_rate)
        T = low_rank_modes(self, in_structure, sample_rate)
        modes = T.coefficients(normal_like(T.in_structure, key_modes))
        coefficients = coefficients.at[:, : modes.shape[-1]].add(modes)
        return _to_tod(coefficients, in_structure)

    def decoupled(self) -> BinnedNoiseModel:
        r"""The term $D$ of $N = D + V G V^\dagger$, without the common modes.

        It is not the marginal noise of each channel, $D + \operatorname{diag}(V G V^\dagger)$: the
        modes are left out, not averaged in. A detector tile is weighted by its inverse, the
        modes being marginalized over the whole observation (see [`modes_core`][]).
        """
        return BinnedNoiseModel(self.diagonal, self.edges, self.lead)

    def white(self) -> WhiteNoiseModel:
        """The white noise whose weight is the zero-lag of $N^{-1}$, channel by channel.

        It is the diagonal of the weight in the time domain: the average of the diagonal of
        $N^{-1}(f)$ over the frequencies up to Nyquist.
        """
        return WhiteNoiseModel(self.white_level.reshape(self.lead))

    def summary(
        self, sample_rate: float, alive: Bool[Array, ' channel'] | None = None
    ) -> LowRankFitSummary:
        """Per-bin statistics of the model, over the live channels, by default all of them.

        The diagonal is compared with the white level of each channel, that of the last bin.

        Args:
            sample_rate: The sample rate of the TOD, in Hz, which places the bins.
            alive: The channels the statistics are taken over.
        """
        n_uncoupled = self.diagonal.shape[0] - self.core.shape[0]
        core_diagonal = jnp.diagonal(self.core, axis1=1, axis2=2)
        core_diagonal = jnp.pad(core_diagonal, ((0, n_uncoupled), (0, 0)))
        if alive is None:
            alive = jnp.ones(self.diagonal.shape[1], bool)
        whitened = jnp.where(alive, self.diagonal / self.diagonal[-1], jnp.nan)
        weight_diagonal = _weight_diagonal(
            self.diagonal, self.modes, self.core, self.edges, sample_rate
        )
        # the zero-lag of the weight, in weight per sample, from the white level
        zero_lag = 2 / (sample_rate * self.white_level**2)
        ratio = jnp.where(alive, weight_diagonal / zero_lag, jnp.nan)
        return LowRankFitSummary(
            n_modes=jnp.sum(core_diagonal > 0, axis=1),
            top_power=jnp.max(core_diagonal, axis=1),
            diagonal_quantiles=jnp.nanquantile(whitened, jnp.array([0.0, 0.01, 0.5]), axis=1).T,
            weight_quantiles=jnp.nanquantile(ratio, jnp.array([0.5, 0.99, 1.0]), axis=1).T,
        )

    @classmethod
    def fit(
        cls,
        samples: Float[Array, 'channel sample'],
        *,
        sample_rate: float,
        n_real: int | Array | None = None,
        edges: tuple[float, ...] | None = None,
        lead: tuple[int, ...] | None = None,
        config: LowRankNoiseFitConfig | None = None,
    ) -> 'LowRankNoiseModel':
        r"""Fit the noise covariance $N(f) = D + V G V^\top$ in frequency bins from the data.

        The covariance is estimated from the Fourier transform of the whole observation, its mean
        removed and its ends tapered over `config.taper` seconds. Every sample enters the fit,
        flagged or not. The modes $V$ are the same at every frequency: they come from the channel
        covariance averaged over `config.mode_band`, each channel whitened by its level in
        `config.whitening_band`, as the eigenvectors above the largest eigenvalue that pure noise
        would produce, with at most `config.max_modes`.
        In every bin (see [`bin_edges`][furax.mapmaking.noise.bin_edges]), the power of the
        amplitudes $V^\top x$ of the modes gives the diagonal core $G$, and the power left in each
        channel once the modes are projected out gives the diagonal $D$. Above the last edge the
        noise is white, at the level of each channel in `config.whitening_band`.

        Args:
            samples: Time-ordered data of all channels, with the samples last.
            sample_rate: Sample rate in Hz.
            n_real: Number of samples before the padded tail, or `None` for no padding.
            edges: The edges of the bins in Hz; by default, those of
                [`bin_edges`][furax.mapmaking.noise.bin_edges] for all the samples.
            lead: The shape of the channel axes, `(streams, detectors)` for a demodulated TOD; by
                default, a single axis.
            config: Fit options.

        Returns:
            The fitted noise model.
        """
        config = config or LowRankNoiseFitConfig()
        n_samples = samples.shape[-1]
        n_real = n_samples if n_real is None else n_real
        edges = bin_edges(config, sample_rate, n_samples) if edges is None else edges
        spectra, level = _low_rank_spectra(samples, sample_rate, n_real, config)
        return _fit_low_rank_spectra(
            spectra, level, n_samples, n_real, sample_rate, edges, lead=lead, config=config
        )


def low_rank_modes(
    model: LowRankNoiseModel, in_structure: PyTree[jax.ShapeDtypeStruct], sample_rate: float
) -> 'LowRankModesOperator':
    """The correlated modes $T$ of `model`, onto TODs of structure `in_structure`.

    See [`LowRankModesOperator`][].

    Args:
        model: The noise model.
        in_structure: The structure of the TOD.
        sample_rate: The sample rate of the TOD, in Hz, which places the bins.
    """
    return LowRankModesOperator.create(model, in_structure, sample_rate)


def modes_core(model: LowRankNoiseModel, n_samples: int, sample_rate: float) -> 'ModesCore':
    r"""$K = (1 + T^\top D^{-1} T)^{-1}$ on the amplitudes of the modes of a TOD of `n_samples`.

    With it, $N^{-1} = D^{-1} - D^{-1} T K T^\top D^{-1}$ (see [`LowRankModesOperator`][]). It is
    a $k \times k$ matrix per coupled bin, the same at each of its frequencies, but at the zero
    and Nyquist frequencies, where only the real parts of the coefficients enter.

    Args:
        model: The noise model.
        n_samples: The number of samples of the TOD, its padding included.
        sample_rate: The sample rate of the TOD, in Hz, which places the bins.
    """
    V = model.modes
    L = _core_factors(variance_per_sample(model.core, sample_rate))
    n_coupled = L.shape[0]
    inverse_diagonal = 1 / variance_per_sample(model.diagonal[:n_coupled], sample_rate)
    modes_gram = jnp.einsum('ck,bc,cj->bkj', V.conj(), inverse_diagonal, V)
    gram = jnp.conj(L).mT @ modes_gram @ L
    generic = jnp.linalg.inv(jnp.eye(gram.shape[-1], dtype=gram.dtype) + gram)

    def real(b: int) -> Array:
        # the real parts of the coefficients, from the real and imaginary parts of the amplitudes
        factors = V @ L[b]
        basis = jnp.concatenate([factors.real, -factors.imag], axis=-1)
        gram = basis.T @ (inverse_diagonal[b][:, None] * basis)
        inverse = jnp.linalg.inv(jnp.eye(gram.shape[-1], dtype=gram.dtype) + gram)
        return (inverse + inverse.T) / 2

    bounds = _bin_bounds(model.edges, sample_rate, n_samples)
    nyquist = None
    if n_samples % 2 == 0 and bounds[n_coupled] == n_samples // 2 + 1:
        nyquist = real(n_coupled - 1)
    return ModesCore(
        (generic + jnp.conj(generic).mT) / 2,
        real(0),
        nyquist,
        model.edges,
        sample_rate,
        n_samples,
        in_structure=_amplitudes(model, n_samples, sample_rate, model.diagonal.dtype),
    )


def _amplitudes(
    model: LowRankNoiseModel, n_samples: int, sample_rate: float, dtype: Any
) -> jax.ShapeDtypeStruct:
    """The amplitudes of the modes of a TOD of `n_samples`: `(frequency, mode, 2)`."""
    bounds = _bin_bounds(model.edges, sample_rate, n_samples)
    n_low = bounds[model.core.shape[0]]
    dtype = jnp.promote_types(dtype, jnp.float32)
    return jax.ShapeDtypeStruct((n_low, model.modes.shape[-1], 2), dtype)


def _zero_lag(
    diagonal: Float[Array, 'bin channel'],
    modes: Inexact[Array, 'channel mode'],
    core: Inexact[Array, 'coupled mode mode'],
    edges: tuple[float, ...],
    sample_rate: float,
) -> Float[Array, ' channel']:
    """The zero-lag of $N^{-1}$ of each channel, in weight per sample.

    It is the diagonal of the weight in the time domain: the average of the diagonal of
    $N^{-1}(f)$ over the frequencies up to Nyquist.
    """
    power = _weight_diagonal(diagonal, modes, core, edges, sample_rate)
    return _bin_fractions(edges, sample_rate, power.dtype) @ power


def _weight_diagonal(
    diagonal: Float[Array, 'bin channel'],
    modes: Inexact[Array, 'channel mode'],
    core: Inexact[Array, 'coupled mode mode'],
    edges: tuple[float, ...],
    sample_rate: float,
) -> Float[Array, 'bin channel']:
    """The diagonal of $N^{-1}(f)$ of each channel in each bin, in weight per sample."""
    structure = jax.ShapeDtypeStruct((diagonal.shape[1], 1), diagonal.dtype)
    weight = _fourier_operator(diagonal, modes, core, edges, sample_rate, structure).inverse()
    return _diagonal_power(weight.diagonal, weight.modes, weight.core)


class LowRankModesOperator(AbstractLinearOperator):
    r"""The correlated modes of a low-rank noise model, from amplitudes of unit variance to a TOD.

    In each coupled bin $b$, with $G_b = L_b L_b^\dagger$ and $A_b = V L_b$, the amplitudes
    $\zeta_f$ of each frequency $f$ of the bin, complex, make the Fourier coefficients
    $\sqrt{n / w_f} \, A_b \zeta_f$ of the TOD of $n$ samples, $w_f$ being 1 at the zero and
    Nyquist frequencies and 2 elsewhere. With standard normal real and imaginary parts, the TOD has
    the covariance $V G_b V^\dagger$ of the modes, as
    [`LowRankFourierOperator`][furax.core.LowRankFourierOperator] defines it: weighting by the
    diagonal $D^{-1}$ and solving for the amplitudes under their prior marginalizes them into the
    weight $N^{-1} = (D + V G V^\dagger)^{-1}$.

    The amplitudes are `(frequency, mode, 2)`, the real and imaginary parts last, over the
    frequencies of the coupled bins.
    """

    modes: Inexact[Array, 'channel mode']
    """The modes $V$."""
    core_factors: Inexact[Array, 'coupled mode mode']
    """$L_b$ of each coupled bin."""
    scale: Float[Array, 'coupled channel'] | None
    """A diagonal $D_b$ by which the modes of each coupled bin are scaled, $D_b A_b$; `None` for
    none (see [`weighted_by`][furax.mapmaking.noise.LowRankModesOperator.weighted_by])."""
    edges: tuple[float, ...] = field(metadata={'static': True})
    sample_rate: float = field(metadata={'static': True})
    tod_treedef: Any = field(metadata={'static': True})
    """The pytree structure of the TOD."""
    tod_leaves: tuple[jax.ShapeDtypeStruct, ...] = field(metadata={'static': True})
    """The structure of each leaf of the TOD, its channels first and its samples last."""

    @classmethod
    def create(
        cls,
        model: LowRankNoiseModel,
        tod_structure: PyTree[jax.ShapeDtypeStruct],
        sample_rate: float,
    ) -> 'LowRankModesOperator':
        """The modes of `model`, onto TODs of structure `tod_structure` sampled at `sample_rate`."""
        leaves, treedef = jax.tree.flatten(tod_structure)
        structure = _amplitudes(model, leaves[0].shape[-1], sample_rate, leaves[0].dtype)
        return cls(
            model.modes,
            _core_factors(variance_per_sample(model.core, sample_rate)),
            None,
            model.edges,
            sample_rate,
            treedef,
            tuple(leaves),
            in_structure=structure,
        )

    def weighted_by(self, diagonal: Float[Array, 'bin channel']) -> 'LowRankModesOperator':
        r"""$D T$, for $D$ diagonal in each frequency bin, such as the weight $D^{-1}$ of a model.

        The modes give the frequencies of the coupled bins only, on which $D$ scales each channel
        by its value in the bin: $D T$ is the operator of the modes $D_b A_b$, which takes no more
        Fourier transforms than $T$.

        Args:
            diagonal: The value of $D$ in each bin, for each channel; the bins past the coupled
                ones are unused.
        """
        scale = diagonal[: len(self.core_factors)]
        if self.scale is not None:
            scale = scale * self.scale
        return type(self)(
            self.modes,
            self.core_factors,
            scale,
            self.edges,
            self.sample_rate,
            self.tod_treedef,
            self.tod_leaves,
            in_structure=self.in_structure,
        )

    def mv(self, x: Float[Array, 'frequency mode 2']) -> PyTree[Array]:
        n = self.tod_leaves[0].shape[-1]
        coefficients = self.coefficients(x)
        coefficients = jnp.pad(coefficients, [(0, 0), (0, n // 2 + 1 - coefficients.shape[-1])])
        channels = jnp.fft.irfft(coefficients, n=n).astype(self.tod_leaves[0].dtype)
        structure = jax.tree.unflatten(self.tod_treedef, list(self.tod_leaves))
        return unravel(structure, channels, trailing_ndim=1)

    def coefficients(
        self, x: Float[Array, 'frequency mode 2']
    ) -> Complex[Array, 'channel frequency']:
        """The rfft coefficients of the TOD of the amplitudes `x`, over the coupled frequencies.

        The TOD is their inverse rfft, which keeps only the real parts at the zero and Nyquist
        frequencies; the channels are flattened.
        """
        n = self.tod_leaves[0].shape[-1]
        bounds = _bin_bounds(self.edges, self.sample_rate, n)
        zeta = jax.lax.complex(x[..., 0], x[..., 1])
        n_coupled = len(self.core_factors)
        # L_b ζ_f bin by bin, then V once for all the frequencies
        mixed = jnp.concatenate(
            [
                self.core_factors[b].astype(zeta.dtype) @ zeta[start:stop].T
                for b, (start, stop) in enumerate(itertools.pairwise(bounds[: n_coupled + 1]))
            ],
            axis=-1,
        )
        coefficients = self.modes.astype(zeta.dtype) @ mixed
        if self.scale is not None:
            bins = np.repeat(np.arange(n_coupled), np.diff(bounds[: n_coupled + 1]))
            coefficients = coefficients * self.scale[bins].T
        return coefficients * _amplitude_scale(n, zeta.shape[0])


@symmetric
class ModesCore(AbstractLinearOperator):
    r"""$K$ of [`modes_core`][], on the amplitudes of the modes of a TOD.

    The amplitudes are those of [`LowRankModesOperator`][], `(frequency, mode, 2)`.
    """

    generic: Inexact[Array, 'coupled mode mode']
    """The complex $k \times k$ matrix of each coupled bin."""
    zero: Float[Array, 'amplitude amplitude']
    """The real $2k \times 2k$ matrix of the zero frequency, on its real then imaginary parts."""
    nyquist: Float[Array, 'amplitude amplitude'] | None
    """That of the Nyquist frequency, when it is coupled."""
    edges: tuple[float, ...] = field(metadata={'static': True})
    sample_rate: float = field(metadata={'static': True})
    n_samples: int = field(metadata={'static': True})
    """The number of samples of the TOD, padding included."""

    def mv(self, x: Float[Array, 'frequency mode 2']) -> Float[Array, 'frequency mode 2']:
        bounds = _bin_bounds(self.edges, self.sample_rate, self.n_samples)
        zeta = jax.lax.complex(x[..., 0], x[..., 1])
        pieces = [
            zeta[start:stop] @ self.generic[b].astype(zeta.dtype).T
            for b, (start, stop) in enumerate(itertools.pairwise(bounds[: len(self.generic) + 1]))
        ]
        out = jnp.concatenate(pieces)
        out = jnp.stack([out.real, out.imag], axis=-1).astype(x.dtype)
        out = out.at[0].set(_apply_real(self.zero, x[0]))
        if self.nyquist is not None:
            out = out.at[-1].set(_apply_real(self.nyquist, x[-1]))
        return out


def bin_edges(
    config: LowRankNoiseFitConfig, sample_rate: float, n_samples: int
) -> tuple[float, ...]:
    """The edges in Hz of the bins of the model, as `config.bin_edges` gives them.

    Unless given, the edges run from the narrowest width, `config.min_bin_frequencies` of an
    observation of `n_samples`, to the top of `config.mode_band`, each `config.bin_ratio` above
    the previous one, by that width at least; a last bin narrower than it is merged into the
    previous one.
    """
    if config.bin_edges is not None:
        return tuple(float(e) for e in config.bin_edges)
    width = config.min_bin_frequencies * sample_rate / n_samples
    top = float(config.mode_band[1])
    if top < 2 * width:
        raise ValueError(f'The mode band {config.mode_band} Hz holds no bin of {width:.3g} Hz')
    edges = [width]
    while (step := max(edges[-1] * config.bin_ratio, edges[-1] + width)) < top:
        edges.append(step)
    if len(edges) > 1 and top - edges[-1] < width:
        edges.pop()
    return (*edges, top)


def _low_rank_spectra(
    samples: Float[Array, 'channel sample'],
    sample_rate: float,
    n_real: int | Array,
    config: LowRankNoiseFitConfig,
) -> tuple[Inexact[Array, 'channel frequency'], Float[Array, ' channel']]:
    """What the low-rank fit takes of each channel.

    That is its spectrum up to the top of the mode band, and its white
    level. Each channel is taken alone, so that a detector tile gives the rows of its channels
    (see [`_fit_low_rank_spectra`][]). The samples past `n_real` are padding.
    """
    frequencies = np.fft.rfftfreq(samples.shape[-1], 1 / sample_rate)
    return _observation_spectra(
        samples,
        n_real,
        frequencies,
        float(config.mode_band[1]),
        config.whitening_band,
        _taper_samples(config, sample_rate),
    )


def _fit_low_rank_spectra(
    spectra: Inexact[Array, 'channel frequency'],
    level: Float[Array, ' channel'],
    n_samples: int,
    n_real: int | Array,
    sample_rate: float,
    edges: tuple[float, ...],
    *,
    lead: tuple[int, ...] | None = None,
    config: LowRankNoiseFitConfig | None = None,
) -> LowRankNoiseModel:
    """The low-rank noise model of the channels of an observation, from [`_low_rank_spectra`][].

    The channels with no white power are dead: they take no part in the modes.

    Args:
        spectra: The spectrum of each channel up to the top of the mode band.
        level: The white level of each channel.
        n_samples: The number of samples of the TOD the spectra are of, its padding included.
        n_real: The number of samples before its padding.
        sample_rate: Sample rate in Hz.
        edges: The edges of the bins in Hz (see [`bin_edges`][furax.mapmaking.noise.bin_edges]).
        lead: The shape of the channel axes, as in [`LowRankNoiseModel.fit`][].
        config: Fit options.
    """
    config = config or LowRankNoiseFitConfig()
    n_channels = spectra.shape[0]
    efficiency = _window_efficiency(n_samples, n_real, _taper_samples(config, sample_rate))
    alive = level > 0
    median = jnp.nanmedian(jnp.where(alive, level, jnp.nan))
    level = jnp.where(alive, level, jnp.where(jnp.isnan(median), 1.0, median))

    vectors = _correlated_modes(spectra, level, sample_rate, n_samples, efficiency, alive, config)
    # the bins as the operator places them, each a range of frequencies
    bounds = np.maximum(_bin_bounds(edges, sample_rate, n_samples)[1:-1], 1)
    start, widths = bounds[0], np.diff(bounds)
    coefficients = spectra[:, start : bounds[-1]]
    amplitudes = vectors.T @ coefficients
    residual = coefficients - vectors @ amplitudes
    bins = jnp.asarray(np.repeat(np.arange(widths.size), widths))

    def mean(x: Array) -> Array:
        """The mean of `|x|²` over the frequencies of each bin, `(bin, row)`; 0 if empty."""
        sums = jax.ops.segment_sum(jnp.abs(x.T) ** 2, bins, widths.size)
        return sums / np.maximum(widths, 1)[:, None]

    filled = jnp.asarray(widths > 0)[:, None]
    diagonals = jnp.maximum(mean(residual), _DIAGONAL_FLOOR * mean(coefficients))
    diagonals = jnp.where(filled & alive & (diagonals > 0), diagonals, level)
    powers = jnp.where(filled, mean(amplitudes), 0)

    # bins: [0, edge0) repeats the first fitted bin, then the fitted ones; the white level above
    # is an uncoupled last bin, which the operator applies without an FFT
    diagonal = jnp.concatenate([diagonals[:1], diagonals, level[None]])
    core = jax.vmap(jnp.diag)(jnp.concatenate([powers[:1], powers]))
    # the spectra are in variance per sample, the model in units² per Hz
    to_psd = 2 / sample_rate
    diagonal, core = diagonal * to_psd, core * to_psd
    # the zero-lag of the whole model, which the rows selected from it keep
    zero_lag = _zero_lag(diagonal, vectors, core, edges, sample_rate)
    model = LowRankNoiseModel(
        diagonal,
        vectors,
        core,
        jnp.sqrt(to_psd / zero_lag),
        edges=edges,
        lead=(n_channels,) if lead is None else tuple(lead),
    )
    # Decided when the fit is traced: no host callback unless the record would be logged
    if logger.isEnabledFor(logging.DEBUG):
        jax.debug.callback(_log_fit, *model.summary(sample_rate, alive))
    return model


def _apply_real(matrix: Float[Array, 'a a'], x: Float[Array, 'mode 2']) -> Float[Array, 'mode 2']:
    """A real matrix on the real then imaginary parts of the amplitudes of one frequency."""
    return (matrix @ x.T.reshape(-1)).reshape(2, -1).T


def _core_factors(core: Inexact[Array, 'coupled mode mode']) -> Inexact[Array, 'coupled mode mode']:
    r"""$L_b$ with $G_b = L_b L_b^\dagger$, from the eigendecomposition of $G_b$."""
    eigenvalues, vectors = jnp.linalg.eigh(core)
    return vectors * jnp.sqrt(jnp.clip(eigenvalues, 0))[..., None, :]


def _diagonal_power(
    diagonal: Float[Array, 'bin channel'],
    modes: Inexact[Array, 'coupled channel mode'],
    core: Inexact[Array, 'coupled mode mode'],
) -> Float[Array, 'bin channel']:
    """Per-channel power of each bin; the bins past the modes are uncoupled."""
    return diagonal.at[: core.shape[0]].add(mode_power(modes, core))


def _log_fit(n_modes: Array, top_power: Array, diagonal_q: Array, ratio_q: Array) -> None:
    lines = [
        f'  bin {b}: {int(n_modes[b])} modes, top power {float(top_power[b]):.3g},'
        f' D/white min/1%/median {np.array2string(np.asarray(diagonal_q[b]), precision=3)},'
        f' weight/zero-lag median/99%/max {np.array2string(np.asarray(ratio_q[b]), precision=3)}'
        for b in range(len(n_modes))
    ]
    logger.debug(
        'Low-rank noise fit, per bin (mode power relative to the diagonal, others to white):\n%s',
        '\n'.join(lines),
    )


def _observation_spectra(
    samples: Float[Array, 'channel sample'],
    n_real: int | Array,
    frequencies: np.ndarray,
    top: float,
    band: tuple[float, float],
    n_taper: int,
) -> tuple[Array, Array]:
    """Spectra of the whole observation up to `top`, with their white-band power.

    The samples past `n_real` are left out. The spectra are normalised by the power of the
    window, so that white noise of per-sample variance σ² has E|X|² = σ².
    """
    in_band = (frequencies >= band[0]) & (frequencies <= band[1])
    if not in_band.any():
        raise ValueError(f'No frequency in the whitening band {band} Hz')
    n_low = int(np.searchsorted(frequencies, top))
    n_samples = samples.shape[-1]
    real = jnp.arange(n_samples) < n_real
    window = _window(n_samples, n_real, n_taper).astype(samples.dtype)
    mean = jnp.where(real, samples, 0).sum(axis=1, keepdims=True) / n_real
    coefficients = jnp.fft.rfft((samples - mean) * window) / jnp.sqrt(jnp.sum(window**2))
    level = jnp.mean(jnp.abs(coefficients[:, in_band]) ** 2, axis=1)
    return coefficients[:, :n_low], level


def _taper_samples(config: LowRankNoiseFitConfig, sample_rate: float) -> int:
    """The samples of the taper at each end of an observation, at least one."""
    return max(round(config.taper * sample_rate), 1)


def _window(n_samples: int, n_real: int | Array, n_taper: int) -> Array:
    """The cosine taper over `n_taper` samples at each end of the first `n_real`, zero after."""
    t = jnp.arange(n_samples)
    ramp = jnp.clip(jnp.minimum(t + 1, n_real - t) / n_taper, 0, 1)
    return jnp.where(t < n_real, (1 - jnp.cos(jnp.pi * ramp)) / 2, 0)


def _window_efficiency(n_samples: int, n_real: int | Array, n_taper: int) -> Array:
    """The fraction of independent Fourier coefficients of the window.

    That is its effective number of samples, `(Σw²)²/Σw⁴`, over the length of the transform.
    """
    window = _window(n_samples, n_real, n_taper)
    return jnp.sum(window**2) ** 2 / jnp.sum(window**4) / n_samples


def _correlated_modes(
    spectra: Inexact[Array, 'channel frequency'],
    level: Float[Array, ' channel'],
    sample_rate: float,
    n_samples: int,
    efficiency: Array,
    alive: Bool[Array, ' channel'],
    config: LowRankNoiseFitConfig,
) -> Float[Array, 'channel max_modes']:
    """The orthonormal modes of the channels, from their covariance over `config.mode_band`.

    Each channel is whitened by its white level, so that pure noise has unit eigenvalues. The
    kept eigenvalues less that unit floor, the channels' own noise along each mode, are
    un-whitened, and the modes re-orthonormalized in the channel space. The unused modes are zero.
    """
    k = config.max_modes
    _, start, stop, _ = _bin_bounds(config.mode_band, sample_rate, n_samples)
    start = max(start, 1)
    if stop <= start:
        return jnp.zeros((spectra.shape[0], k), level.dtype)
    coefficients = spectra[:, start:stop]
    sigma = jnp.where(alive, jnp.sqrt(level), jnp.inf)  # dead channels whitened to zero
    gram = (coefficients @ coefficients.conj().T).real / jnp.outer(sigma, sigma)
    unit, eigenvalues = _whitened_modes(
        gram, stop - start, (stop - start) * efficiency, alive, config
    )
    factors = jnp.sqrt(level)[:, None] * unit * jnp.sqrt(jnp.maximum(eigenvalues - 1, 0))
    vectors, singular, _ = jnp.linalg.svd(factors, full_matrices=False)
    tolerance = singular[0] * max(factors.shape) * jnp.finfo(factors.dtype).eps
    vectors = jnp.where(singular > tolerance, vectors, 0)
    return jnp.pad(vectors, ((0, 0), (0, k - vectors.shape[1])))


def _whitened_modes(
    gram: Float[Array, 'channel channel'],
    n_columns: int,
    n_independent: Array,
    alive: Bool[Array, ' channel'],
    config: LowRankNoiseFitConfig,
) -> tuple[Array, Array]:
    """The modes of the whitened Gram `Re(z z^H)` of `n_columns` Fourier coefficients.

    The noise edge is that of `n_independent` samples, the columns' worth once their correlations
    are accounted for, scaled to the columns they are averaged over.

    Returns the strongest unit vectors `(channel, mode)` and their eigenvalues `(mode,)`, in units
    of the white level; both are zero for the modes that are not kept.
    """
    n_candidates = min(config.max_modes, gram.shape[0])
    values, vectors = jnp.linalg.eigh(gram)
    values, vectors = values[::-1][:n_candidates], vectors[:, ::-1][:, :n_candidates]
    eigenvalues = values / n_columns  # covariance eigenvalues; pure noise is ~1
    n_independent = jnp.maximum(n_independent, 1)
    edge = _noise_edge(jnp.sum(alive), 2 * n_independent, config.threshold_quantile) / 2
    threshold = edge * n_columns / n_independent
    # at most half the real samples
    keep = (values > threshold) & (jnp.arange(n_candidates) < jnp.floor(n_independent))
    return jnp.where(keep, vectors, 0), jnp.where(keep, eigenvalues, 0)


def _noise_edge(n_channels: Array, n_samples: Array, quantile: float) -> Array:
    """Quantile of the largest eigenvalue of `X Xᵀ` for pure noise.

    `X` is an `n_channels × n_samples` matrix of unit-variance Gaussian entries. This is Johnstone's
    Marchenko-Pastur and Tracy-Widom approximation.
    """
    p = jnp.sqrt(n_channels - 0.5)
    m = jnp.sqrt(n_samples - 0.5)
    centre = (m + p) ** 2
    scale = (m + p) * (1 / m + 1 / p) ** (1 / 3)
    fluctuation = jnp.interp(
        quantile, jnp.array(_TRACY_WIDOM_QUANTILES), jnp.array(_TRACY_WIDOM_VALUES)
    )
    return centre + scale * fluctuation
