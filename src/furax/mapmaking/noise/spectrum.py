"""Noise spectrum estimation."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Bool, Float, Key

from furax.core.utils import rfft_folds


class Periodogram(NamedTuple):
    """The PSD of each channel of a TOD, as [`periodogram`][] returns it."""

    f: Float[Array, ' freq']
    """The frequencies in Hz."""

    psd: Float[Array, '*channels freq']
    """The PSD of each channel."""

    duration: Float[Array, '*#channels']
    """The duration in seconds of each channel's valid samples."""


def periodogram(
    x: Float[Array, '*channels samples'],
    *,
    fs: Float[ArrayLike, ''],
    valid: Bool[Array, '...'] | None = None,
    fill_gaps: bool = True,
) -> Periodogram:
    r"""Compute the periodogram of `x` for each channel.

    The result is a one-sided PSD in units² per Hz (`scaling='density'` in SciPy) on a frequency
    grid with spacing $f_s / N$, where $N$ is the total number of samples (the length of `x`).

    The following choices are made to reduce spectral leakage in the case of a steep $1/f$ spectrum
    (typical of CMB data):

    - **Window.** The samples are multiplied by a Hann window.
    - **Differencing.** Instead of detrending, the function works on differences of consecutive
      samples, then divides the result by $4 \sin^2(\pi f / f_s)$ to undo the differencing. This
      removes a linear drift and flattens the spectrum before the transform. The PSD at zero
      frequency is set to zero, since differencing removes the DC level.
    - **Padding.** Invalid samples before the first valid one or after the last one are left out
      of the window, as if zero-padded. Only the duration $T$ of the valid samples is resolved,
      which is coarser than the frequency spacing: values less than $1/T$ apart are interpolated,
      and therefore correlated estimates.
    - **Gaps.** With `fill_gaps`, flagged samples between the first and last valid ones are
      replaced. Each gap is filled by linear interpolation between the means of the valid
      samples within 32 of each edge, plus white noise at the white level of the channel. The
      fill lacks the correlations of the real noise, so it biases the estimate slightly, the more
      so when a significant fraction of samples is flagged. Without this option, flagged samples
      are used as they are.

    The result unpacks like SciPy's `(f, Pxx)`, with a third entry, `duration`: the time $T$ from
    the first to the last valid sample of each channel. All channels share one frequency grid, set
    by the length $N$ of `x`, so that channels whose valid samples span different durations still
    fit in one array. But each channel resolves only $1 / T$, so the PSD values of a padded
    channel are correlated over about $N / (T f_s)$ neighbours. To treat them as independent,
    average them in bins at least $1 / T$ wide.

    Args:
        x: The measured time series. The periodogram is taken along the last axis.
        fs: The sample rate in Hz.
        valid: Validity mask, broadcastable to `x`. If `None`, all samples are used.
        fill_gaps: Whether to fill the flagged samples between the first and last valid ones.

    Returns:
        The frequencies, the PSD of each channel and the duration of its valid samples.

    Examples:
        Two channels of unit white noise at 10 Hz, the second padded after 600 samples:

        >>> x = jax.random.normal(jax.random.key(0), (2, 1000))
        >>> valid = jnp.arange(1000) < jnp.array([[1000], [600]])
        >>> f, psd, duration = periodogram(x, fs=10.0, valid=valid)
        >>> f.shape, psd.shape
        ((501,), (2, 501))
        >>> duration
        Array([100.,  60.], dtype=float32)

        Both PSDs are flat at the white level $2 \sigma^2 / f_s = 0.2$:

        >>> jnp.mean(psd[:, 1:], axis=-1).round(1)
        Array([0.2, 0.2], dtype=float32)
    """
    n_samples = x.shape[-1]
    flat = x.reshape(-1, n_samples)
    if valid is None:
        valid = jnp.ones(flat.shape, dtype=bool)
    else:
        valid = jnp.broadcast_to(valid, x.shape).reshape(-1, n_samples)
        if fill_gaps:
            flat = _fill_gaps(flat, valid)

    # Hann taper over the valid span; difference t involves samples t and t + 1
    t = jnp.arange(n_samples)
    first = jnp.argmax(valid, axis=-1, keepdims=True)
    last = n_samples - 1 - jnp.argmax(valid[..., ::-1], axis=-1, keepdims=True)
    span = jnp.maximum(last - first, 1)  # the number of differences in the span
    inside = (t >= first) & (t < last)
    taper = jnp.where(inside, jnp.sin(jnp.pi * (t - first + 0.5) / span) ** 2, 0).astype(flat.dtype)

    # a trailing zero keeps n_samples entries, so the frequencies are those of the TOD
    differences = jnp.diff(flat, axis=-1, append=flat[..., -1:])
    mean = jnp.sum(taper * differences, -1, keepdims=True) / jnp.sum(taper, -1, keepdims=True)
    spectrum = jnp.fft.rfft(taper * (differences - mean), axis=-1)
    f = jnp.fft.rfftfreq(n_samples, 1 / fs).astype(flat.dtype)
    folds = rfft_folds(n_samples, f.size).astype(flat.dtype)
    psd = folds * jnp.abs(spectrum) ** 2 / (fs * jnp.sum(taper**2, -1, keepdims=True))
    response = 4 * jnp.sin(jnp.pi * f / fs) ** 2
    psd = jnp.where(f > 0, psd / jnp.where(f > 0, response, 1), 0)
    duration = ((last - first + 1) / fs).astype(flat.dtype)
    lead = x.shape[:-1]
    return Periodogram(f, psd.reshape(*lead, f.size), duration.reshape(lead))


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


_FILL_WIDTH = 64


def _fill_gaps(
    tod: Float[Array, 'channels samples'], valid: Bool[Array, 'channels samples']
) -> Float[Array, 'channels samples']:
    """Return `tod` with its invalid samples filled, as described in [`periodogram`][]."""
    n_samples = tod.shape[-1]
    t = jnp.arange(n_samples)
    # index of the last valid sample at or before each sample, and of the first one at or after
    # it (-1 or n_samples if there is none)
    before = jax.lax.cummax(jnp.where(valid, t, -1), axis=1)
    after = jax.lax.cummin(jnp.where(valid, t, n_samples), axis=1, reverse=True)

    # sum each window directly: differences of a running sum would lose precision
    def window_sum(x: Array) -> Array:
        zero = jnp.zeros((), x.dtype)
        return jax.lax.reduce_window(x, zero, jax.lax.add, (1, _FILL_WIDTH), (1, 1), 'SAME')

    counts = window_sum(valid.astype(tod.dtype))
    local = window_sum(jnp.where(valid, tod, 0)) / jnp.maximum(counts, 1)
    start = jnp.take_along_axis(local, jnp.clip(before, 0, n_samples - 1), axis=1)
    stop = jnp.take_along_axis(local, jnp.clip(after, 0, n_samples - 1), axis=1)
    fraction = ((t - before) / jnp.maximum(after - before, 1)).astype(tod.dtype)
    line = start + fraction * (stop - start)

    # white noise level per sample, from the differences of consecutive valid samples, whose
    # variance is twice the white variance; the median absolute deviation is insensitive to the
    # 1/f part and to outliers
    pairs = valid[:, 1:] & valid[:, :-1]
    differences = jnp.where(pairs, jnp.diff(tod, axis=1), jnp.nan)
    centre = jnp.nanmedian(differences, axis=1, keepdims=True)
    deviation = jnp.nanmedian(jnp.abs(differences - centre), axis=1, keepdims=True)
    # 1.4826 = 1/Φ⁻¹(3/4) converts the MAD of a Gaussian to its standard deviation
    std = jnp.nan_to_num(1.4826 * deviation / jnp.sqrt(2))
    # The noise only needs to be white, so one fixed sequence, indexed from the first valid
    # sample, serves every channel: the fill depends on the data alone, not on the padding of
    # the TOD or on the other channels stacked with it.
    first = jnp.argmax(valid, axis=1, keepdims=True)
    key = jax.random.key(0)
    sequence = jax.vmap(lambda i: jax.random.normal(jax.random.fold_in(key, i), (), tod.dtype))
    # the samples before the first valid one, clipped to it, are left out of the periodogram
    noise = std * sequence(jnp.arange(n_samples))[jnp.maximum(t - first, 0)]
    return jnp.where(valid, tod, line + noise)
