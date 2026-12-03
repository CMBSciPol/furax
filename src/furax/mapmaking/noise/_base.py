"""Common interface to all noise models."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float, Key, PyTree

from .spectrum import variance_per_sample

if TYPE_CHECKING:
    from .white import WhiteNoiseModel


@jax.tree_util.register_dataclass
@dataclass
class NoiseModel(ABC):
    r"""A parametric description of noise power spectral density (PSD).

    The PSD $S(f)$ is one-sided, in units² per Hz, as returned by [`scipy.signal.welch`][] with
    its defaults (`return_onesided=True`, `scaling='density'`), so that the model is independent
    of the sampling. The operators and draws on a TOD therefore need its sample rate $f_s$.

    The model does not choose how its covariance is represented on a TOD: the diagonal operators
    of its [`white`][] model, or the banded ones of
    [`toeplitz_inverse_covariance`][furax.mapmaking.noise.toeplitz_inverse_covariance], are built
    from it.

    A model describes each channel of a TOD, all its axes but the last, the samples: a detector,
    or a stream of a detector in a demodulated TOD. Its parameters carry these channel axes.

    The table below summarises the unit conventions for white noise data of unit $u$, and how they
    relate to the `sigma` parameter of the white noise model.

    | quantity            | unit                     | value                   | in furax             |
    | ------------------- | ------------------------ | ----------------------- | -------------------- |
    | PSD $S(f)$          | $u^2 / \mathrm{Hz}$      | $\sigma^2$              | [`psd`][]            |
    | `sigma`             | $u / \sqrt{\mathrm{Hz}}$ | $\sigma$                | `white().sigma`      |
    | NET                 | $u \sqrt{\mathrm{s}}$    | $\sigma / \sqrt 2$      | [`net`][]            |
    | std per sample      | $u$                      | $\sigma \sqrt{f_s / 2}$ | [`std`][]            |
    | variance per sample | $u^2$                    | $\sigma^2 f_s / 2$      | `white().covariance` |
    """

    @abstractmethod
    def psd(self, f: Float[Array, ' a']) -> Float[Array, '... a']:
        """The PSD of each channel at the frequencies `f`, in Hz.

        It is the auto-spectrum of each channel: a model that couples channels holds their
        cross-spectra besides.
        """

    @abstractmethod
    def draw(
        self,
        key: Key[Array, ''],
        in_structure: PyTree[jax.ShapeDtypeStruct],
        sample_rate: Float[ArrayLike, ''],
    ) -> PyTree[Array]:
        """A realization of the noise, with all its correlations, in time and across channels.

        Args:
            key: The random key.
            in_structure: The structure of the TOD.
            sample_rate: The sample rate of the TOD, in Hz.
        """

    @property
    def net(self) -> Float[Array, '*channels']:
        r"""The noise-equivalent temperature of each channel, from the level of its [`white`][] model.

        In units·$\sqrt{\mathrm{s}}$: a white noise of NET $n$ has the one-sided PSD $2 n^2$, and
        the variance $n^2 f_s$ per sample.
        """
        return self.white().sigma / jnp.sqrt(2)

    def std(self, sample_rate: Float[ArrayLike, '']) -> Float[Array, '*channels']:
        """The standard deviation per sample of the [`white`][] model of each channel.

        For a model correlated in time, it leaves out the correlated part, whose variance grows
        with the length of the TOD.

        Args:
            sample_rate: The sample rate of the TOD, in Hz.
        """
        return jnp.sqrt(variance_per_sample(self.white().sigma ** 2, sample_rate))

    @abstractmethod
    def white(self) -> 'WhiteNoiseModel':
        """The model without its correlations in time.

        Each model says which white level stands for it.
        """
