"""White noise, uncorrelated in time and across channels."""

from dataclasses import dataclass
from typing import Self

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Bool, Float, Key, PyTree

from furax.core import DiagonalOperator
from furax.tree import normal_like

from ..config import NoiseFitConfig
from ._base import NoiseModel
from .spectrum import _positive_or_one, variance_per_sample


@jax.tree_util.register_dataclass
@dataclass
class WhiteNoiseModel(NoiseModel):
    r"""A model of white (uncorrelated) noise.

    The PSD of each channel is $S(f) = \sigma^2$.
    """

    sigma: Float[Array, '*channels']
    """The white noise level per channel."""

    @classmethod
    def from_net(cls, net: Float[Array, '*channels']) -> Self:
        """Alternative constructor that takes the NET of each channel instead of `sigma`."""
        return cls(jnp.sqrt(2) * net)

    @classmethod
    def from_std(cls, std: Float[Array, '*channels'], sample_rate: Float[ArrayLike, '']) -> Self:
        """Alternative constructor that takes the standard deviation per sample instead of `sigma`.

        Args:
            std: The standard deviation per sample of each channel.
            sample_rate: The sample rate of the TOD, in Hz.
        """
        return cls(std * jnp.sqrt(2 / sample_rate))

    def psd(self, f: Float[Array, ' a']) -> Float[Array, '... a']:
        return jnp.broadcast_to(self.sigma[..., None] ** 2, (*self.sigma.shape, f.shape[-1]))

    def covariance(
        self, in_structure: PyTree[jax.ShapeDtypeStruct], sample_rate: Float[ArrayLike, '']
    ) -> DiagonalOperator:
        r"""The covariance $N$: the variance $\sigma^2 f_s / 2$ on every sample.

        Args:
            in_structure: The structure of the TOD.
            sample_rate: The sample rate of the TOD, in Hz.
        """
        # one variance per channel, broadcast over the samples
        return DiagonalOperator(self._variance(sample_rate)[..., None], in_structure=in_structure)

    def inverse_covariance(
        self, in_structure: PyTree[jax.ShapeDtypeStruct], sample_rate: Float[ArrayLike, '']
    ) -> DiagonalOperator:
        """The inverse covariance $N^{-1}$: the inverse variance, zero for a channel of zero `sigma`.

        Args:
            in_structure: The structure of the TOD.
            sample_rate: The sample rate of the TOD, in Hz.
        """
        variance = self._variance(sample_rate)
        inv_var = jnp.where(variance > 0, 1 / jnp.where(variance > 0, variance, 1), 0.0)
        return DiagonalOperator(inv_var[..., None], in_structure=in_structure)

    def draw(
        self,
        key: Key[Array, ''],
        in_structure: PyTree[jax.ShapeDtypeStruct],
        sample_rate: Float[ArrayLike, ''],
    ) -> PyTree[Array]:
        # no need for FFTs in the white noise case
        std = self.std(sample_rate)[..., None]
        return jax.tree.map(lambda x: std * x, normal_like(in_structure, key))

    def white(self) -> Self:
        return self

    @classmethod
    def fit(
        cls,
        f: Float[Array, ' freq'],
        psd: Float[Array, '*channels freq'],
        keep: Bool[Array, ' freq'] | None = None,
        *,
        valid_fraction: Float[ArrayLike, '*#channels'] = 1.0,
        config: NoiseFitConfig | None = None,
    ) -> Self:
        r"""The white level of each channel, from its PSD.

        The level is the square root of the mean of the PSD over the white band, divided by
        `valid_fraction`: the PSD of gaps filled without noise lacks their share of the white
        noise. The white band holds the kept frequencies above half the highest one, or above
        `config.high_freq_nyquist` of the Nyquist frequency, the highest frequency of the
        periodogram, when it is set. A channel without noise has a zero level.

        Args:
            f: The frequencies in Hz.
            psd: The PSD of each channel at the frequencies `f`.
            keep: Whether each frequency enters the fit; `None` keeps them all.
            valid_fraction: The factor by which filling the gaps without noise lowered the white
                part of the PSD of each channel.
            config: Fit options.
        """
        config = config or NoiseFitConfig()
        keep = jnp.ones(f.shape, dtype=bool) if keep is None else keep
        threshold = _white_band_start(f, keep, config)
        flat = psd.reshape(-1, f.size)
        sigma = jax.vmap(lambda p: _approximate_white_noise(f, p, keep, threshold))(flat)
        rho = _positive_or_one(jnp.asarray(valid_fraction, psd.dtype))
        return cls(sigma.reshape(psd.shape[:-1]) / jnp.sqrt(rho))

    def _variance(self, sample_rate: Float[ArrayLike, '']) -> Float[Array, '*channels']:
        """The variance of each channel per sample, at `sample_rate`."""
        return variance_per_sample(self.sigma**2, sample_rate)


def _white_band_start(
    f: Float[Array, ' freq'], keep: Bool[Array, ' freq'], config: NoiseFitConfig
) -> Float[Array, '']:
    """The frequency above which a PSD is white: the top octave of the kept frequencies by default."""
    if config.high_freq_nyquist is None:
        return jnp.max(jnp.where(keep, f, 0)) / 2
    return f[-1] * config.high_freq_nyquist


def _approximate_white_noise(
    f: Float[Array, ' a'],
    Pxx: Float[Array, ' a'],
    mask: Bool[Array, ' a'],
    high_f_threshold: Float[ArrayLike, ''],
) -> Float[Array, '1']:
    # Obtain an approximate level estimated from high-frequency > high_f_threshold
    high_f_mask = jnp.logical_and(mask, f > high_f_threshold)
    return jnp.sqrt(jnp.sum(jnp.where(high_f_mask, Pxx, 0)) / jnp.maximum(jnp.sum(high_f_mask), 1))
