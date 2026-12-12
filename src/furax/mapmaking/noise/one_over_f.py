"""1/f noise, correlated in time (not across channels)."""

import logging
from dataclasses import dataclass
from typing import Any, Self

import cadre
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike, Bool, Float, Key, PyTree

from ..config import NoiseFitConfig
from ._base import NoiseModel
from .spectrum import _positive, bin_periodogram, draw_stationary
from .white import WhiteNoiseModel, _approximate_white_noise

_logger = logging.getLogger(__name__)


@jax.tree_util.register_dataclass
@dataclass
class OneOverFNoiseModel(NoiseModel):
    r"""A model of $1/f^\alpha$ noise, correlated in time.

    Each channel has the PSD

    $$S(f) = \sigma^2 \frac{f^\alpha + f_k^\alpha}{f^\alpha + f_0^\alpha}, \qquad \alpha > 0.$$

    Well above the knee frequency $f_k$, the spectrum is white at the level $\sigma^2$. Between
    $f_0$ and $f_k$ it follows the power law $\sigma^2 (f_k / f)^\alpha$, and below $f_0$ it
    flattens out, reaching $\sigma^2 (f_k / f_0)^\alpha$ at zero frequency.

    The model has no `covariance` or `inverse_covariance` methods: its covariance correlates
    every pair of samples, so any operator on a TOD is an approximation, and choosing one is up to
    the caller. A banded Toeplitz one, for instance, is built by [`toeplitz_inverse_covariance`][].
    """

    sigma: Float[Array, '*channels']
    """The white noise level of each channel (plateau of the spectrum at high frequency)."""
    alpha: Float[Array, '*channels']
    """The spectral index of the 1/f part, positive for a spectrum that rises at low frequency."""
    fk: Float[Array, '*channels']
    """The knee frequency in Hz, where the 1/f part reaches the white level."""
    f0: Float[Array, '*channels']
    """The frequency in Hz below which the spectrum flattens, so that it stays finite at zero."""

    @classmethod
    def from_net(
        cls,
        net: Float[Array, '*channels'],
        alpha: Float[Array, '*channels'],
        fk: Float[Array, '*channels'],
        f0: Float[Array, '*channels'],
    ) -> Self:
        """Alternative constructor that takes the NET of each channel instead of `sigma`."""
        return cls(jnp.sqrt(2) * net, alpha, fk, f0)

    def psd(self, f: Float[Array, ' a']) -> Float[Array, '... a']:
        shape = _log_shape(
            self.alpha[..., None], jnp.log(self.fk[..., None]), jnp.log(self.f0[..., None]), f
        )
        return self.sigma[..., None] ** 2 * jnp.exp(shape)

    def draw(
        self,
        key: Key[Array, ''],
        in_structure: PyTree[jax.ShapeDtypeStruct],
        sample_rate: Float[ArrayLike, ''],
    ) -> PyTree[Array]:
        """A stationary realization of the noise, each channel drawn independently from its PSD.

        It is periodic over the TOD (see [`draw_stationary`][]).
        """
        # a TOD is one array, possibly wrapped, as the streams of a Stokes TOD
        (leaf,), treedef = jax.tree.flatten(in_structure)
        n = leaf.shape[-1]
        psd = self.psd(jnp.fft.rfftfreq(n, 1 / sample_rate))
        draw = draw_stationary(key, psd, n, sample_rate).astype(leaf.dtype)
        return jax.tree.unflatten(treedef, [draw])

    def white(self) -> WhiteNoiseModel:
        return WhiteNoiseModel(sigma=self.sigma)

    @classmethod
    def fit(
        cls,
        f: Float[Array, ' freq'],
        psd: Float[Array, '*channels freq'],
        *,
        duration: Float[ArrayLike, '*#channels'] | None = None,
        keep: Bool[Array, ' freq'] | None = None,
        valid_fraction: Float[ArrayLike, '*#channels'] = 1.0,
        config: NoiseFitConfig | None = None,
    ) -> Self:
        r"""Fit the 1/f model of each channel to its PSD, by maximum Whittle likelihood.

        The likelihood uses the frequencies in `keep`, except zero and those where the PSD is zero.

        All four parameters are fitted, within bounds: `sigma` positive, `alpha` between 0 and 6,
        `fk` below the Nyquist frequency, and `f0` above a hundredth of the lowest frequency used,
        or of the frequency resolution $1 / T$ of the channel if higher. The optimizer works on
        unbounded variables mapped smoothly onto these ranges.

        The starting `sigma` is the white level, the square root of the mean PSD above
        `config.high_freq_nyquist` of the Nyquist frequency (the highest frequency of the
        periodogram). The starting `alpha` and `fk` come from a power law fitted to the excess of
        the PSD over the white level, below `config.low_freq_nyquist` of the Nyquist frequency,
        with `alpha` at least 1. The optimizer runs from three starting values of `f0`, log-spaced
        between the lowest frequency used and the starting `fk`, and the fit of highest likelihood
        is kept. A channel without noise, whose PSD is zero, gets `sigma = alpha = 0`.

        The fit runs on the bins of [`bin_periodogram`][], each weighted by the number of
        independent ordinates it holds, which keeps its cost to about a thousand bins whatever the
        length of the TOD.

        Gaps filled without noise lower the white part of the PSD by the `valid_fraction` $\rho$,
        and leave its $1/f$ part. That PSD is still of the form of the model, with
        $\sigma'^2 = \rho \sigma^2$ and $f_k'^\alpha = f_0^\alpha + (f_k^\alpha - f_0^\alpha)
        / \rho$: the fit returns $\sigma$ and $f_k$ from those.

        Args:
            f: The frequencies in Hz.
            psd: The PSD of each channel at the frequencies `f`.
            duration: The duration $T$ in seconds of the window of each channel. If `None`,
                $1 / f_1$.
            keep: Whether each frequency is used in the fit. If `None`, all of them are.
            valid_fraction: The factor by which filling the gaps without noise lowered the white
                part of the PSD of each channel.
            config: Fit options.
        """
        keep = jnp.ones(f.shape, dtype=bool) if keep is None else keep
        duration = 1 / f[1] if duration is None else duration
        duration = jnp.broadcast_to(jnp.asarray(duration, psd.dtype), psd.shape[:-1]).reshape(-1)
        result = _fit_one_over_f_model(f, psd.reshape(-1, f.size), keep, duration, config)
        sigma, alpha, fk, f0 = result['fit'].T.reshape(4, *psd.shape[:-1])
        rho = _positive(jnp.asarray(valid_fraction, psd.dtype))
        # a channel without noise has alpha = 0, and keeps its fk
        exponent = jnp.where(alpha > 0, alpha, 1)
        knee = (f0**exponent + rho * (fk**exponent - f0**exponent)) ** (1 / exponent)
        return cls(sigma / jnp.sqrt(rho), alpha, jnp.where(alpha > 0, knee, fk), f0)


# The fitted f0 stays above this fraction of the lowest frequency fitted (or of the resolution
# 1/T, if higher), so that the model stops rising not far below the data
_F0_MIN = 0.01


def _fit_one_over_f_model(
    f: Float[Array, ' freqs'],
    Pxx: Float[Array, 'channels freqs'],
    keep: Bool[Array, ' freqs'],
    duration: Float[Array, ' channels'],
    config: NoiseFitConfig | None = None,
) -> dict[str, Any]:
    """The fit of [`OneOverFNoiseModel.fit`][], with its diagnostics.

    Returns:
        `fit`, the parameters `(sigma, alpha, fk, f0)` of each channel, `(channel, 4)`; `loss`, the
        Whittle negative log-likelihood at the fit, corrected for the correlations of the Hann
        window, `(channel,)`; `num_iter`, the optimizer iterations, `(channel,)`; `inv_fisher`, the
        inverse Fisher matrix of the fitted parameters, `(channel, 4, 4)`; and `num_freq`, the
        number of frequencies kept.
    """
    config = config or NoiseFitConfig()
    nyquist = f[-1]
    keep = keep & (f > 0)
    lowest = jnp.min(jnp.where(keep, f, jnp.inf))

    # binning is cheap enough to run on all channels at once; the fit is not (see below)
    binned = bin_periodogram(f, Pxx, duration=duration, keep=keep & (Pxx > 0))

    def fit_channel(args):
        f_bin, psd_bin, weight, duration = args
        return _fit_psd_model_masked(
            f_bin,
            psd_bin,
            weight=weight,
            f0_min=_F0_MIN * jnp.maximum(lowest, 1 / duration),
            fk_max=nyquist,
            low_f_threshold=nyquist * config.low_freq_nyquist,
            high_f_threshold=nyquist * config.high_freq_nyquist,
            max_iter=config.max_iter,
            tol=config.tol,
        )

    # one channel at a time: under vmap, every channel would iterate as long as the slowest,
    # and the optimizer state of all of them would be held at once
    results = jax.lax.map(fit_channel, (*binned, duration))
    results['num_freq'] = jnp.sum(keep)

    def fit_details(results: dict[str, Any]) -> None:
        _logger.debug(
            'PSD fit, per channel: loss per bin %s, iterations %s',
            np.asarray(results['loss']) / results['num_freq'],
            np.asarray(results['num_iter']),
        )

    # Decided when the fit is traced: no host callback unless the record would be logged
    if _logger.isEnabledFor(logging.DEBUG):
        jax.debug.callback(fit_details, results)

    return results


# The fitted spectral index stays below this value: the data can only bound it from below when
# the spectrum flattens just under the knee frequency, where a steeper index fits as well
_ALPHA_MAX = 6.0
# The number of values of f0 the fit starts from
_F0_STARTS = 3


def _fit_psd_model_masked(
    f: Float[Array, ' freqs'],
    Pxx: Float[Array, ' freqs'],
    weight: Float[Array, ' freqs'],
    f0_min: Float[Array, ''],
    fk_max: Float[ArrayLike, ''],
    low_f_threshold: Float[ArrayLike, ''],
    high_f_threshold: Float[ArrayLike, ''],
    max_iter: int = 100,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """The fit of one channel (see [`_fit_one_over_f_model`][]), over the weighted frequencies.

    `weight` is the number of independent ordinates each entry of `Pxx` averages, zero for those
    left out.
    """
    log_f0_min = jnp.log(f0_min)
    log_fk_max = jnp.log(fk_max)
    mask = weight > 0
    # masked bins are evaluated at a harmless value, so that they add zero, not NaN, to gradients
    log_Pxx = jnp.log(jnp.where(mask, Pxx, 1))

    # a channel with no noise has no shape to fit: it runs on placeholder data and returns zeros
    sigma = _approximate_white_noise(f, Pxx, mask, high_f_threshold=high_f_threshold)
    noisy = sigma > 0
    mask = mask & noisy
    sigma = jnp.where(noisy, sigma, 1)
    log_sigma, alpha, log_fk = _approximate_fit(sigma, f, Pxx, mask, low_f_threshold)

    # The optimizer works on unbounded variables (log sigma, a, c, b), mapped smoothly onto
    # the range of each parameter so that the gradient is defined everywhere: the logarithms keep
    # sigma positive, alpha = _ALPHA_MAX * sigmoid(a), log fk = log fk_max - softplus(c) and
    # log f0 = log f0_min + softplus(b). Unbounded, fk runs away with alpha going to 0 when the
    # spectrum flattens just under the knee.
    def natural(x: Float[Array, '4']) -> Float[Array, '4']:
        """`(log sigma, alpha, log fk, log f0)` from the parameters of the optimizer."""
        return jnp.array(
            [
                x[0],
                _ALPHA_MAX * jax.nn.sigmoid(x[1]),
                log_fk_max - jax.nn.softplus(x[2]),
                log_f0_min + jax.nn.softplus(x[3]),
            ]
        )

    def loss_fn(x: Float[Array, '4']) -> Float[Array, '']:
        return _whittle_loss(natural(x), f, log_Pxx, weight, mask)

    # the starting alpha, kept off the bounds, where the sigmoid has no gradient
    alpha = jnp.clip(alpha, 0.1, _ALPHA_MAX - 0.1)
    a = jnp.log(alpha / (_ALPHA_MAX - alpha))
    log_lowest = jnp.log(jnp.min(jnp.where(mask, f, jnp.max(f))))
    log_highest = jnp.log(jnp.max(jnp.where(mask, f, jnp.min(f))))
    top = jnp.maximum(jnp.minimum(log_fk, log_highest), log_lowest + 1)
    c = _inverse_softplus(log_fk_max - log_fk)
    b = _inverse_softplus(jnp.linspace(log_lowest, top, _F0_STARTS) - log_f0_min)
    starts = jax.vmap(lambda b: jnp.array([log_sigma, a, c, b]))(b)

    def minimize(x0: Float[Array, '4']) -> tuple[Float[Array, '4'], Float[Array, ''], Array]:
        x, state = cadre.minimize(
            loss_fn, x0, solver_name='optax_lbfgs', max_iter=max_iter, atol=0, rtol=tol
        )
        return x, loss_fn(x), state.iter_num

    xs, losses, iterations = jax.lax.map(minimize, starts)
    best = jnp.argmin(jnp.where(jnp.isnan(losses), jnp.inf, losses))
    log_params = natural(xs[best])
    params = jnp.exp(log_params).at[1].set(log_params[1])

    # Fisher information of (sigma, alpha, fk, f0), from the Hessian of the negative
    # log-likelihood
    def natural_loss(params: Float[Array, '4']) -> Float[Array, '']:
        sigma, alpha, fk, f0 = params
        log_params = jnp.array([jnp.log(sigma), alpha, jnp.log(fk), jnp.log(f0)])
        return _whittle_loss(log_params, f, log_Pxx, weight, mask)

    fisher = jax.hessian(natural_loss)(params)

    return {
        'fit': jnp.where(noisy, params, jnp.array([0, 0, 1, f0_min])),
        'loss': losses[best],
        'num_iter': jnp.sum(iterations).astype(int),
        'inv_fisher': jnp.linalg.pinv(fisher, rtol=1e-12),
    }


def _inverse_softplus(y: Float[Array, '*shape']) -> Float[Array, '*shape']:
    """The inverse of softplus, `y + log(1 - exp(-y))`, with `y` kept off zero."""
    y = jnp.maximum(y, 1e-3)
    return y + jnp.log(-jnp.expm1(-y))


# The variance of a sum of many neighbouring ordinates of a Hann-windowed periodogram, relative to
# independent ones: n Σw⁴ / (Σw²)² = 35/18, whatever the padding of the transform
_HANN_VARIANCE = 35 / 18


def _whittle_loss(
    log_params: Float[Array, '4'],
    f: Float[Array, ' freqs'],
    log_Pxx: Float[Array, ' freqs'],
    weight: Float[Array, ' freqs'],
    mask: Bool[Array, ' freqs'],
) -> Float[Array, '']:
    """The Whittle negative log-likelihood of `(log sigma, alpha, log fk, log f0)`.

    It counts the ordinates as independent, but the Hann window of the periodogram correlates
    neighbours: a sum of many has `_HANN_VARIANCE` times the variance of independent ones, and the
    likelihood is divided by that factor.
    """
    log_sigma, alpha, log_fk, log_f0 = log_params
    log_psd = 2 * log_sigma + _log_shape(alpha, log_fk, log_f0, f)
    # Whittle -log L = sum(log S + P / S), offset by sum(log P) so that each bin adds >= 1;
    # over a mean of K ordinates, the Gamma likelihood is the same, K times
    r = log_Pxx - log_psd
    return jnp.sum(jnp.where(mask, weight * (jnp.exp(r) - r), 0)) / _HANN_VARIANCE


def _approximate_fit(
    sigma: Float[Array, ''],
    f: Float[Array, ' a'],
    Pxx: Float[Array, ' a'],
    mask: Bool[Array, ' a'],
    low_f_threshold: Float[ArrayLike, ''],
) -> Float[Array, '3']:
    """Return the starting point `(log sigma, alpha, log fk)` of the fit of one channel.

    `alpha` and `fk` come from a straight-line fit, in log-log, to the excess `Pxx - sigma**2`
    at the low frequencies where it is positive, with `alpha` at least 1: when the spectrum
    flattens within the band, the line is nearly flat, and a start from it puts `fk` far above
    the knee, from where the optimizer can run off to `alpha = 0`. If that excess does not fall
    with frequency, the fit starts instead from a $1/f$ spectrum whose knee is at the lowest
    frequency used.
    """
    low = mask & (f < low_f_threshold) & (Pxx > sigma**2)
    weight = low / jnp.maximum(jnp.sum(low), 1)
    log_f = jnp.log(jnp.where(low, f, 1))
    log_excess = jnp.log(jnp.where(low, Pxx - sigma**2, 1))
    mean_log_f = jnp.sum(weight * log_f)
    mean_log_excess = jnp.sum(weight * log_excess)
    var = jnp.sum(weight * (log_f - mean_log_f) ** 2)
    cov = jnp.sum(weight * (log_f - mean_log_f) * (log_excess - mean_log_excess))
    slope = cov / jnp.where(var > 0, var, 1)

    # the excess is sigma**2 (fk / f)**alpha, whose log falls linearly in log f, of slope -alpha
    falling = (jnp.sum(low) >= 2) & (slope < 0)
    alpha = jnp.where(falling, jnp.maximum(-slope, 1.0), 1.0)
    log_fk_power_law = mean_log_f + (mean_log_excess - 2 * jnp.log(sigma)) / alpha
    # the highest frequency stands in when nothing is fitted, to keep the start finite
    log_lowest = jnp.log(jnp.min(jnp.where(mask, f, jnp.max(f))))
    log_fk = jnp.where(falling, log_fk_power_law, log_lowest)
    return jnp.array([jnp.log(sigma), alpha, log_fk])


def _log_shape(
    alpha: Float[Array, '*#channels'],
    log_fk: Float[Array, '*#channels'],
    log_f0: Float[Array, '*#channels'],
    f: Float[Array, ' a'],
) -> Float[Array, '*channels a']:
    r"""Return $\log(S(f) / \sigma^2)$ for the PSD $S$ of [`OneOverFNoiseModel`][].

    The sums of powers are computed as log-sum-exps, so that they neither overflow nor underflow
    over the dynamic range of a steep spectrum. At $f = 0$, $f^\alpha$ is replaced by its limit,
    which is 0 for $\alpha > 0$.
    """
    positive = f > 0
    # the inner where keeps log(0) out of the gradient, which the outer one would turn into NaN
    alpha_log_f = jnp.where(positive, alpha * jnp.log(jnp.where(positive, f, 1)), -jnp.inf)
    return jnp.logaddexp(alpha_log_f, alpha * log_fk) - jnp.logaddexp(alpha_log_f, alpha * log_f0)
