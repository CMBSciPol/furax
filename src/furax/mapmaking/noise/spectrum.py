"""Noise spectrum estimation."""

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike, Bool, Float, Int, Key

from furax.core.utils import rfft_folds


def periodogram(
    x: Float[Array, '*channels samples'],
    *,
    fs: Float[ArrayLike, ''],
    padding: tuple[Int[ArrayLike, '*#channels'], Int[ArrayLike, '*#channels']] = (0, 0),
) -> tuple[Float[Array, ' freq'], Float[Array, '*channels freq']]:
    r"""Compute the periodogram of `x` for each channel.

    The result is a one-sided PSD in units² per Hz (`scaling='density'` in SciPy) on a frequency
    grid with spacing $f_s / N$, where $N$ is the length of the last axis of `x`.

    To reduce spectral leakage in the case of a steep $1/f$ spectrum (typical of CMB data), the
    function multiplies by a Hann window the differences of consecutive samples, then divides the
    PSD by $4 \sin^2(\pi f / f_s)$ to undo the differencing. This removes a linear drift and
    flattens the spectrum before the transform. The PSD at zero frequency is set to zero, since
    differencing removes the DC level. This procedure prevents low-frequency power from leaking
    into the knee and white regions, but biases the very lowest frequencies, as the window averages
    the spectrum over a few $1 / T$ where the response varies, and the drift removed is part of the
    noise: for $1/f$ noise the PSD at $1 / T$ is 25 to 50% low.

    The padding of a channel is not cut off but left out of the window, as if zero-padded. JAX will
    therefore reuse the compiled function as long as `x`'s is the same. Every channel thus keeps
    the $N$ samples and the frequency grid of `x`, but it resolves only the duration $T$ set by its
    padding, which is coarser than the grid: its PSD values less than $1/T$ apart are interpolated,
    and therefore correlated over about $N / (T f_s)$ neighbours. It is advised to average them in
    bins at least $1 / T$ wide (see [`bin_periodogram`][]).

    The samples within the window are all used as they are. Fill the gaps beforehand, for instance
    with [`interpolate_gaps`][] or [`fill_gaps_pca`][]. A fill without noise roughly lowers the
    white part of the PSD by the valid share of the window, given by [`window_valid_fraction`][].

    Args:
        x: The measured time series. The periodogram is taken along the last axis.
        fs: The sample rate in Hz.
        padding: The number of padded samples `(before, after)` the window of each channel, each
            broadcastable to the channels of `x`.

    Returns:
        The frequencies and the PSD of each channel.

    Examples:
        Two channels of unit white noise at 10 Hz, the second padded after 600 samples:

        >>> x = jax.random.normal(jax.random.key(0), (2, 1000))
        >>> f, psd = periodogram(x, fs=10.0, padding=(0, jnp.array([0, 400])))
        >>> f.shape, psd.shape
        ((501,), (2, 501))

        Both PSDs are flat at the white level $2 \sigma^2 / f_s = 0.2$:

        >>> jnp.mean(psd[:, 1:], axis=-1).round(1)
        Array([0.2, 0.2], dtype=float32)
    """
    n_samples = x.shape[-1]
    taper = _hann_taper_of_differences(padding, n_samples, x.dtype)

    # a trailing zero keeps n_samples entries, so the frequencies are those of the TOD
    differences = jnp.diff(x, axis=-1, append=x[..., -1:])
    weight = _positive(jnp.sum(taper, -1, keepdims=True))
    mean = jnp.sum(taper * differences, -1, keepdims=True) / weight
    spectrum = jnp.fft.rfft(taper * (differences - mean), axis=-1)
    f = jnp.fft.rfftfreq(n_samples, 1 / fs).astype(x.dtype)
    folds = rfft_folds(n_samples, f.size).astype(x.dtype)
    power = _positive(jnp.sum(taper**2, -1, keepdims=True))
    psd = folds * jnp.abs(spectrum) ** 2 / (fs * power)
    response = 4 * jnp.sin(jnp.pi * f / fs) ** 2
    psd = jnp.where(f > 0, psd / jnp.where(f > 0, response, 1), 0)
    return f, psd


def window_valid_fraction(
    gaps: Bool[Array, '*channels samples'],
    *,
    padding: tuple[Int[ArrayLike, '*#channels'], Int[ArrayLike, '*#channels']] = (0, 0),
) -> Float[Array, '*channels']:
    """The share of the white noise of each channel that its valid samples hold, in the window.

    A fill of the gaps without noise lowers the white part of the [`periodogram`][] by this factor.

    Args:
        gaps: Whether each sample is a gap, the samples on the last axis. Samples outside the
            window are ignored.
        padding: The number of padded samples `(before, after)` the window of each channel, each
            broadcastable to the channels of `gaps`.

    Returns:
        The share of each channel, 0 for a channel whose window is all gaps.

    Examples:
        One channel with the middle fifth of its window flagged, which holds half the weight of
        the squared Hann window:

        >>> gaps = jnp.zeros(1000, bool).at[400:600].set(True)
        >>> window_valid_fraction(gaps).round(2)
        Array(0.5, dtype=float32)
    """
    taper = _hann_taper_of_differences(padding, gaps.shape[-1], jnp.result_type(float))
    valid = (~gaps).astype(taper.dtype)
    # difference t holds the white noise of samples t and t + 1, half of it each
    shares = (valid + jnp.roll(valid, -1, axis=-1)) / 2
    return jnp.sum(taper**2 * shares, -1) / _positive(jnp.sum(taper**2, -1))


def _hann_taper_of_differences(
    padding: tuple[Int[ArrayLike, '*#channels'], Int[ArrayLike, '*#channels']],
    n_samples: int,
    dtype: Any,
) -> Float[Array, '*#channels samples']:
    """The Hann taper of the differences of each channel; difference t is of samples t and t + 1."""
    before, after = (jnp.asarray(p)[..., None] for p in padding)
    first, last = before, n_samples - 1 - after
    t = jnp.arange(n_samples)
    span = jnp.maximum(last - first, 1)  # the number of differences in the window
    inside = (t >= first) & (t < last)
    return jnp.where(inside, jnp.sin(jnp.pi * (t - first + 0.5) / span) ** 2, 0).astype(dtype)


def _positive(x: Float[ArrayLike, '*shape']) -> Float[Array, '*shape']:
    """`x`, or 1 where it is 0, as over an empty window or a window of gaps only."""
    x = jnp.asarray(x)
    return jnp.where(x > 0, x, 1)


def bin_periodogram(
    f: Float[Array, ' freq'],
    psd: Float[Array, '*channels freq'],
    *,
    duration: Float[ArrayLike, '*#channels'] | None = None,
    keep: Bool[Array, '*#channels freq'] | None = None,
) -> tuple[
    Float[Array, '*channels bins'], Float[Array, '*channels bins'], Float[Array, '*channels bins']
]:
    r"""Average the PSD of each channel in bins of frequency.

    With $T$ the `duration` of the window of a channel, the bins are one frequency resolution
    $1 / T$ wide up to $100 / T$, and 1% wide in frequency above: about a thousand bins whatever
    the length of the TOD. A smooth spectrum, such as a power law, varies little across one bin,
    while the variance of a bin average is that of one ordinate divided by the number of
    independent ordinates it holds.

    A periodogram of a padded TOD samples the spectrum more finely than $1 / T$, with correlated
    ordinates. The bins are set on the resolution of each channel, and the weight of a bin is the
    number of independent ordinates it holds: the count of its kept ordinates times the ratio of
    their spacing to $1 / T$. Ordinates below half a resolution, which only a padded TOD has, are
    left out, as is the zero frequency.

    A bin without kept ordinates has zero weight and a zero PSD. Its frequency is the mean of the
    frequencies in its band, or the highest frequency for the top bins of a padded TOD, which
    hold none.

    Args:
        f: The frequencies in Hz.
        psd: The PSD of each channel at the frequencies `f`.
        duration: The duration in seconds of the window of each channel. If `None`, $1 / f_1$.
        keep: Whether each ordinate is averaged, broadcastable to the PSD. If `None`, all are.

    Returns:
        The mean frequency, the mean PSD and the weight of each bin, the bins on the last axis.
        All channels have the same number of bins.

    Examples:
        Unit white noise at 10 Hz, of 100 000 samples, binned in 725 bins instead of 50 001
        frequencies:

        >>> x = jax.random.normal(jax.random.key(0), (2, 100_000))
        >>> f, psd, weight = bin_periodogram(*periodogram(x, fs=10.0))
        >>> f.shape
        (2, 725)

        A bin near 2 Hz is 1% wide and holds about 200 independent ordinates:

        >>> i = jnp.argmin(jnp.abs(f[0] - 2.0))
        >>> weight[0, i].round()
        Array(199., dtype=float32)

        The bins are flat at the white level $2 \sigma^2 / f_s = 0.2$:

        >>> jnp.mean(psd[:, 1:], axis=-1).round(1)
        Array([0.2, 0.2], dtype=float32)
    """
    duration = 1 / f[1] if duration is None else duration
    keep = jnp.ones(f.shape, dtype=bool) if keep is None else keep
    return _bin_channel(f, psd, keep, duration)


# Bins one frequency resolution wide up to this many resolutions,
_LINEAR_BINS = 100
# then of this relative width, across which a power law of index 3 varies by 3%
_BIN_WIDTH = 0.01


@partial(jnp.vectorize, signature='(n),(n),(n),()->(k),(k),(k)')
def _bin_channel(
    f: Float[Array, ' freq'],
    psd: Float[Array, ' freq'],
    keep: Bool[Array, ' freq'],
    duration: Float[Array, ''],
) -> tuple[Float[Array, ' bins'], Float[Array, ' bins'], Float[Array, ' bins']]:
    """The bins of [`bin_periodogram`][] for one channel."""
    # a transform no longer than the duration has the most bins
    n_bins = int(_bin_index(np.float64(f.size - 1), np)) + 1
    bins = jnp.minimum(_bin_index(f * duration, jnp), n_bins - 1)  # if rounding lifts the last
    keep = keep & (bins > 0)

    def total(x):
        return jax.ops.segment_sum(x, bins, n_bins)

    count = total(keep.astype(f.dtype))
    psd_bin = total(jnp.where(keep, psd, 0)) / jnp.maximum(count, 1)
    f_weight = jnp.where(count[bins] > 0, keep, 1).astype(f.dtype)
    f_count = total(f_weight)
    f_bin = jnp.where(f_count > 0, total(f_weight * f) / jnp.maximum(f_count, 1), f[-1])
    return f_bin, psd_bin, count * f[1] * duration


def _bin_index(u: Any, xp: Any) -> Any:
    """Return the bin of the frequency `u`, in units of the resolution, with `xp` numpy or jnp."""
    steps = xp.floor(xp.log(xp.maximum(u, _LINEAR_BINS) / _LINEAR_BINS) / np.log1p(_BIN_WIDTH))
    return xp.where(u < _LINEAR_BINS, xp.round(u), _LINEAR_BINS + steps).astype(int)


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
