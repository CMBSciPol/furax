"""Noise spectrum estimation."""

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Bool, Float, Key

from furax.core.utils import rfft_folds


def padding_aware_welch(
    tod: Array,
    sample_padding: Array | int,
    *,
    fs: Array,
    nperseg: int,
    valid: Bool[Array, '*dets samples'] | None = None,
) -> tuple[Array, Array]:
    """Estimate a Welch PSD without averaging windows from a padded tail or over flagged samples.

    The segment length sets the number of frequency bins, so it is static and cannot depend on
    `sample_padding`. When fewer than `nperseg` real samples are available, there is therefore no
    all-real segment to average and the estimate falls back to the first one, padding included.
    Keep `nperseg` at or below the real sample count to stay in the regime where this is exact.

    With `valid`, a detector's estimate also leaves out every segment that contains a sample
    flagged invalid, which is the maximum-likelihood estimate for segments that are independent.
    A detector with no fully valid segment falls back to the segments of real samples, flagged
    ones included.

    Args:
        tod: Time-ordered data with detector and sample axes.
        sample_padding: Number of padded samples at the end of the sample axis.
        fs: Sampling frequency.
        nperseg: Number of samples per Welch segment, clipped to the buffer length.
        valid: Whether each sample is valid, with the shape of `tod`, or `None` to keep them all.

    Returns:
        The sample frequencies and power spectral density.
    """
    input_samples = tod.shape[-1]
    nperseg = min(nperseg, input_samples)

    noverlap = nperseg // 2
    frequencies, _, spectrum = jax.scipy.signal.stft(
        tod,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        detrend='constant',  # ty: ignore[invalid-argument-type]
        boundary=None,
        padded=False,
    )
    periodograms = jnp.real(jnp.conjugate(spectrum) * spectrum)
    window = (jnp.ones(1) if nperseg == 1 else jnp.hanning(nperseg + 1)[:-1]).astype(tod.dtype)
    density_scale = window.sum() ** 2 / (fs * jnp.sum(window**2))
    periodograms *= density_scale
    end = None if nperseg % 2 else -1
    periodograms = periodograms.at[..., 1:end, :].mul(2)

    step = nperseg - noverlap
    real_samples = input_samples - sample_padding
    n_valid = jnp.maximum(1, 1 + (real_samples - nperseg) // step)
    segments = jnp.arange(periodograms.shape[-1])
    real = segments < n_valid  # (segments,)
    if valid is not None:
        # a segment is clean when no sample in [start, start + nperseg) is flagged
        flagged = jnp.cumsum(~valid, axis=-1, dtype=jnp.int32)
        flagged = jnp.concatenate([jnp.zeros_like(flagged[..., :1]), flagged], axis=-1)
        starts = segments * step
        clean = flagged[..., starts + nperseg] == flagged[..., starts]  # (*dets, segments)
        keep = real & clean
        # a detector without a clean segment keeps all the real ones
        keep = jnp.where(keep.any(axis=-1, keepdims=True), keep, real)
    else:
        keep = jnp.broadcast_to(real, periodograms.shape[:-2] + real.shape)
    count = keep.sum(axis=-1, keepdims=True)
    psd = jnp.sum(jnp.where(keep[..., None, :], periodograms, 0), axis=-1) / count
    return frequencies, psd


def draw_stationary(
    key: Key[Array, ''],
    psd: Float[Array, '*channels freq'],
    n_samples: int,
    sample_rate: Float[ArrayLike, ''],
) -> Float[Array, '*channels {n_samples}']:
    r"""A stationary Gaussian realization of `n_samples` samples of each channel, of PSD `psd`.

    The draw is periodic over the samples, its end correlated with its start: its covariance is
    the circulant matrix of the PSD. Each rfft coefficient of frequency $f$ has the variance
    $n f_s \, S(f) / 2$, with $n$ the number of samples, split evenly between its real and
    imaginary parts, but at the zero and Nyquist frequencies, which are real.

    Args:
        key: The random key.
        psd: The one-sided PSD $S(f)$ of each channel, in units² per Hz, at the frequencies
            `jnp.fft.rfftfreq(n_samples, 1 / sample_rate)`, the last axis.
        n_samples: The number of samples of the draw.
        sample_rate: The sample rate $f_s$ of the draw, in Hz.

    Returns:
        The draw, of shape `(*psd.shape[:-1], n_samples)`.

    Raises:
        ValueError: If `psd` does not have the `n_samples // 2 + 1` rfft frequencies.

    Examples:
        A 1/f-like noise of two channels, at 10 Hz:

        >>> f = jnp.fft.rfftfreq(1000, 1 / 10.0)
        >>> psd = 1 + (jnp.maximum(f, 0.01) / jnp.array([[0.1], [1.0]])) ** -2
        >>> draw_stationary(jax.random.key(0), psd, 1000, 10.0).shape
        (2, 1000)
    """
    if psd.shape[-1] != n_samples // 2 + 1:
        raise ValueError(
            f'the PSD of {n_samples} samples has {n_samples // 2 + 1} frequencies, '
            f'got {psd.shape[-1]}'
        )
    variance = variance_per_sample(psd, sample_rate)
    k_real, k_imag = jax.random.split(key)
    coefficients = jax.lax.complex(
        jax.random.normal(k_real, variance.shape, variance.dtype),
        jax.random.normal(k_imag, variance.shape, variance.dtype),
    )
    # the zero and Nyquist coefficients are real, so their real part carries all their variance
    scale = jnp.sqrt(n_samples / rfft_folds(n_samples, variance.shape[-1]))
    return jnp.fft.irfft(coefficients * scale * jnp.sqrt(variance), n=n_samples)


def variance_per_sample(psd: Array, sample_rate: Float[ArrayLike, '']) -> Array:
    """The variance per sample $S(f) f_s/2$ for a one-sided PSD $S(f)$ and sample rate $f_s$."""
    return psd * sample_rate / 2
