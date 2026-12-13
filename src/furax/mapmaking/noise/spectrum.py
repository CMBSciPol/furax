"""Noise spectrum estimation."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike, Bool, Float, Int, Key

from furax.core.utils import rfft_folds

from ._chirp_z import chirp_z_dft


def periodogram(
    x: Float[Array, '*channels samples'],
    *,
    fs: Float[ArrayLike, ''],
    padding: tuple[Int[ArrayLike, ''], Int[ArrayLike, '']] = (0, 0),
) -> tuple[Float[Array, ' freq'], Float[Array, '*channels freq'], Bool[Array, ' freq']]:
    r"""Compute the periodogram of `x` for each channel.

    The shapes of the result depend only on the length $N$ of `x`, not on its `padding`, so JAX
    compiles the function once for a given TOD length, whatever the padding. The padded samples are
    ignored: only the _window_ of the $n$ unpadded samples is used for the computation. Its
    $n$-point DFT is computed by a chirp-z transform (Bluestein's algorithm) with FFT size fixed by
    $N$ even though $n$ is known only at run time. The result is a one-sided PSD in units² per Hz
    (`scaling='density'` in SciPy), on the grid of the window, of spacing $f_s / n$.

    That grid has $\lfloor n / 2 \rfloor + 1$ frequencies, up to the Nyquist frequency of the
    window, but the returned array has $\lfloor N / 2 \rfloor + 1$ (statically known). The entries
    past the end of the grid are clamped there: they repeat its highest frequency, with a zero PSD.
    The returned mask marks which frequencies should be kept downstream (e.g. in a fit).

    The samples within the window are all used as they are. Fill any gaps beforehand, for instance
    with [`interpolate_gaps`][] or [`fill_gaps_pca`][]. A fill without noise roughly lowers the
    white part of the PSD by the valid share of the window, given by [`window_valid_fraction`][].

    To reduce spectral leakage in the case of a steep $1/f$ spectrum (typical of CMB data), the
    function multiplies by a Hann window the differences of consecutive samples, then divides the
    PSD by $4 \sin^2(\pi f / f_s)$ to undo the differencing. This removes a linear drift and
    flattens the spectrum before the transform. The PSD at zero frequency is set to zero, since
    differencing removes the DC level. This procedure prevents low-frequency power from leaking
    into the knee and white regions, but biases the very lowest frequencies, as the window averages
    the spectrum over a few $1 / T$ where the response varies, and the drift removed is part of the
    noise: for $1/f$ noise the PSD at $1 / T$ is 25 to 50% low.

    Args:
        x: The measured time series. The periodogram is taken along the last axis.
        fs: The sample rate in Hz.
        padding: The number of padded samples `(before, after)` the window.

    Returns:
        The frequencies, the PSD of each channel, and the frequency mask.

    Examples:
        Two channels of 12 samples at 8 Hz, the last 4 of them padding. The window of 8 samples
        has the grid of 5 frequencies:

        >>> jnp.fft.rfftfreq(8, 1 / 8.0)
        Array([0., 1., 2., 3., 4.], dtype=float32)

        The result has the 7 frequencies of 12 samples, the grid then its highest frequency
        repeated. The mask leaves out the repeats and the zero frequency:

        >>> x = jax.random.normal(jax.random.key(0), (2, 12))
        >>> f, psd, keep = periodogram(x, fs=8.0, padding=(0, 4))
        >>> f
        Array([0., 1., 2., 3., 4., 4., 4.], dtype=float32)
        >>> keep
        Array([False,  True,  True,  True,  True, False, False], dtype=bool)
        >>> psd.shape
        (2, 7)
    """
    n_samples = x.shape[-1]
    before, after = (jnp.asarray(p) for p in padding)
    window = jnp.maximum(n_samples - before - after, 1)
    taper = _hann_taper_of_differences(padding, n_samples, x.dtype)

    # a trailing zero keeps n_samples entries, so the frequencies are those of the TOD
    differences = jnp.diff(x, axis=-1, append=x[..., -1:])
    weight = _positive_or_one(jnp.sum(taper, -1, keepdims=True))
    mean = jnp.sum(taper * differences, -1, keepdims=True) / weight
    # the shift of the window by `before` changes the phases of the spectrum, not its power
    k = jnp.arange(n_samples // 2 + 1)
    spectrum = chirp_z_dft(taper * (differences - mean), window, k.size)
    f = (jnp.minimum(k, window // 2) * fs / window).astype(x.dtype)
    folds = rfft_folds(window, k.size).astype(x.dtype)
    power = _positive_or_one(jnp.sum(taper**2, -1, keepdims=True))
    psd = folds * jnp.abs(spectrum) ** 2 / (fs * power)
    response = 4 * jnp.sin(jnp.pi * f / fs) ** 2
    keep = (k > 0) & (k <= window // 2)
    psd = jnp.where(keep, psd / jnp.where(keep, response, 1), 0)
    return f, psd, keep


def window_valid_fraction(
    gaps: Bool[Array, '*channels samples'],
    *,
    padding: tuple[Int[ArrayLike, ''], Int[ArrayLike, '']] = (0, 0),
) -> Float[Array, '*channels']:
    r"""The share of the white noise left in a [`periodogram`][] estimate.

    This assumes that gaps are filled without noise. The periodogram weights each difference of
    consecutive samples by the square of its Hann taper, so a gap costs the white noise it would
    have held in proportion to that weight: a gap in the middle of the window lowers the white
    level more than a gap of the same length at its edges, where the taper vanishes. The share is
    $\sum_t w_t^2 s_t / \sum_t w_t^2$, with $w_t$ the taper of difference $t$ and $s_t$ the part
    of its white noise that comes from valid samples: 1, $1/2$ at the edge of a gap, or 0.

    Args:
        gaps: Whether each sample is a gap, the samples on the last axis. Samples outside the
            window are ignored.
        padding: The number of padded samples `(before, after)` the window.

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
    return jnp.sum(taper**2 * shares, -1) / _positive_or_one(jnp.sum(taper**2, -1))


def _hann_taper_of_differences(
    padding: tuple[Int[ArrayLike, ''], Int[ArrayLike, '']],
    n_samples: int,
    dtype: Any,
) -> Float[Array, ' samples']:
    """The Hann taper of the differences; difference t is of samples t and t + 1."""
    before, after = (jnp.asarray(p) for p in padding)
    first, last = before, n_samples - 1 - after
    t = jnp.arange(n_samples)
    span = jnp.maximum(last - first, 1)  # the number of differences in the window
    inside = (t >= first) & (t < last)
    return jnp.where(inside, jnp.sin(jnp.pi * (t - first + 0.5) / span) ** 2, 0).astype(dtype)


def _positive_or_one(x: Float[Array, '*shape']) -> Float[Array, '*shape']:
    """`x` where it is positive, and 1 elsewhere."""
    return jnp.where(x > 0, x, 1)


def bin_periodogram(
    f: Float[Array, ' freq'],
    psd: Float[Array, '*channels freq'],
    keep: Bool[Array, '*#channels freq'] | None = None,
) -> tuple[
    Float[Array, '*channels bins'], Float[Array, '*channels bins'], Float[Array, '*channels bins']
]:
    r"""Average the PSD of each channel in bins of frequency.

    A long TOD has hundreds of thousands of frequencies, but a smooth spectrum such as a power law
    does not need that many to be fitted. Binning keeps the fit cheap: whatever the length of the
    TOD, there are about a thousand bins. The first 100 frequencies above zero each get a bin of
    their own, where the spectrum changes fastest; above, each bin spans 1% in frequency, and so
    holds more and more frequencies. Averaging $n$ ordinates divides their variance by $n$, which
    is returned as the weight of the bin.

    The input must be the output of [`periodogram`][]: the bins are assigned by position, the
    $k$-th entry being taken to lie at $k / T$, with $T$ the duration of the window. The zero
    frequency is left out.

    A bin whose ordinates are all left out by `keep` has a zero weight and a zero PSD, and its
    frequency is the mean of all those in its band.

    Args:
        f: The frequencies in Hz.
        psd: The PSD of each channel at the frequencies `f`.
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

        A bin near 2 Hz is 1% wide and holds about 200 ordinates:

        >>> i = jnp.argmin(jnp.abs(f[0] - 2.0))
        >>> weight[0, i].round()
        Array(199., dtype=float32)

        The bins are flat at the white level $2 \sigma^2 / f_s = 0.2$:

        >>> jnp.mean(psd[:, 1:], axis=-1).round(1)
        Array([0.2, 0.2], dtype=float32)
    """
    keep = jnp.ones(f.shape, dtype=bool) if keep is None else keep
    # The bin of each ordinate, shared by the channels and known when the function is traced;
    # bin 0 holds the zero frequency alone, left out.
    bins = _bin_index(np.arange(f.size))
    n_bins = int(bins[-1]) + 1
    kept = jnp.broadcast_to(keep & (bins > 0), psd.shape)

    def bin_sum(x):
        # The sum of `x` over each bin, the frequencies on the last axis
        return jnp.zeros((*x.shape[:-1], n_bins), x.dtype).at[..., bins].add(x)

    weight = bin_sum(kept.astype(f.dtype))  # the number of kept ordinates of each bin
    psd_bin = bin_sum(jnp.where(kept, psd, 0)) / jnp.maximum(weight, 1)

    # The frequency of a bin is the mean of its kept frequencies, or of all of them if none is
    # kept. Every bin holds at least one ordinate.
    averaged = jnp.where(weight[..., bins] > 0, kept, True).astype(f.dtype)
    f_bin = bin_sum(averaged * f) / bin_sum(averaged)
    return f_bin, psd_bin, weight


# The bins are one resolution wide up to the ordinate _LINEAR_BINS
# then _BIN_WIDTH wide in relative frequency
_LINEAR_BINS = 100
_BIN_WIDTH = 0.01


def _bin_index(k: Int[np.ndarray, ' freq']) -> Int[np.ndarray, ' freq']:
    """The bin of each ordinate `k`, the frequency in units of the resolution."""
    steps = np.floor(np.log(np.maximum(k, _LINEAR_BINS) / _LINEAR_BINS) / np.log1p(_BIN_WIDTH))
    return np.where(k < _LINEAR_BINS, k, _LINEAR_BINS + steps).astype(int)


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
