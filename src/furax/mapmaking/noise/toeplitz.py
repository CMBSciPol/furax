"""Banded Toeplitz inverse covariance of a noise model from its PSD."""

from typing import Literal

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float, PyTree
from scipy.fft import next_fast_len
from scipy.signal import get_window

from furax.core import SymmetricBandToeplitzOperator

from ._base import NoiseModel
from .spectrum import variance_per_sample

CHEBWIN_ATTENUATION_DB = 150.0
"""The sidelobe attenuation of the Dolph-Chebyshev apodization window, in dB."""

GAUSSIAN_CUT_SIGMAS = 3.0
"""The cut of a band apodized by the Gaussian window, in standard deviations of the window."""


def toeplitz_inverse_covariance(
    model: NoiseModel,
    in_structure: PyTree[jax.ShapeDtypeStruct],
    sample_rate: Float[ArrayLike, ''],
    correlation_length: int,
) -> SymmetricBandToeplitzOperator:
    """A banded Toeplitz approximation of the inverse covariance $N^{-1}$ of `model`.

    Its band is the autocorrelation of the inverse PSD of each channel, cut at
    `correlation_length` samples and apodized. The correlations across channels are dropped.

    Where the PSD rises at low frequency, the inverse PSD falls to zero smoothly, so its
    autocorrelation is short and the cut is safe. The covariance $N$ itself is long-ranged under
    $1/f$ noise; its banded approximation is the
    [`banded_inverse`][furax.core.SymmetricBandToeplitzOperator.banded_inverse] of this operator,
    with the same apodization window.

    Args:
        model: The noise model.
        in_structure: The structure of the TOD.
        sample_rate: The sample rate of the TOD, in Hz.
        correlation_length: The band of the operator, in samples.
    """
    # a period holding the band and its mirror; the autocorrelation of the inverse PSD is short,
    # so the lags folded back by the period are negligible
    kernel_size = next_fast_len(2 * correlation_length - 1)
    freq = jnp.fft.rfftfreq(kernel_size, 1 / sample_rate)
    psd = variance_per_sample(model.psd(freq), sample_rate)
    inv_psd = jnp.where(psd > 0, 1 / psd, 0.0)
    band = jnp.fft.irfft(inv_psd, n=kernel_size)[..., :correlation_length]
    band = band * apodization_window(correlation_length)
    return SymmetricBandToeplitzOperator(band, in_structure=in_structure)


def apodization_window(
    size: int, kind: Literal['chebwin', 'gaussian'] = 'chebwin'
) -> Float[Array, ' {size}']:
    """The weights that apodize the cut of a symmetric band of `size` lags.

    The weights are one side of a symmetric window of `2 * size` samples: the first one, for the
    diagonal, is 1, and they fall to near zero at the last lag of the band. Multiplying a band by
    them smooths its cut, which would otherwise ring in its spectrum.

    Args:
        size: The number of lags of the band, the diagonal included.
        kind: The window: `'chebwin'`, a Dolph-Chebyshev window of `CHEBWIN_ATTENUATION_DB`
            sidelobe attenuation, or `'gaussian'`, a Gaussian window whose cut lies at
            `GAUSSIAN_CUT_SIGMAS` standard deviations.

    Raises:
        ValueError: If `kind` is not one of these.
    """
    if kind == 'chebwin':
        window_type = ('chebwin', CHEBWIN_ATTENUATION_DB)
    elif kind == 'gaussian':
        window_type = ('gaussian', size / GAUSSIAN_CUT_SIGMAS)
    else:
        raise ValueError(f'Apodization window {kind!r} is not supported.')
    window = jnp.array(get_window(window_type, 2 * size))
    return jnp.fft.ifftshift(window)[:size]
