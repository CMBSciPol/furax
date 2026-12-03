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
from .spectrum import draw_stationary
from .white import WhiteNoiseModel, _approximate_white_noise

_logger = logging.getLogger(__name__)


@jax.tree_util.register_dataclass
@dataclass
class OneOverFNoiseModel(NoiseModel):
    r"""A model of $1/f^\alpha$ noise (correlated in time).

    The PSD of each channel is $S(f) = \sigma^2 (1 + ((f + f_0) / f_k)^\alpha)$.

    The model has no `covariance` or `inverse_covariance` methods: its covariance correlates
    every pair of samples, so any operator on a TOD is an approximation, and choosing one is up
    to the caller. A banded Toeplitz one, for instance, is built by
    [`toeplitz_inverse_covariance`][furax.mapmaking.noise.toeplitz_inverse_covariance].
    """

    sigma: Float[Array, '*channels']
    """The white noise level of each channel (plateau of the spectrum at high frequency)."""
    alpha: Float[Array, '*channels']
    """The spectral index of the 1/f part (negative for a spectrum that rises at low frequency)."""
    fk: Float[Array, '*channels']
    """The knee frequency in Hz, where the 1/f part reaches the white level."""
    f0: Float[Array, '*channels']
    """A frequency offset in Hz, which keeps the PSD finite at zero frequency."""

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
        ratio = (f + self.f0[..., None]) / self.fk[..., None]
        return jnp.where(
            self.sigma[..., None] > 0,
            self.sigma[..., None] ** 2 * (1 + ratio ** self.alpha[..., None]),
            0,
        )

    def draw(
        self,
        key: Key[Array, ''],
        in_structure: PyTree[jax.ShapeDtypeStruct],
        sample_rate: Float[ArrayLike, ''],
    ) -> PyTree[Array]:
        """A stationary realization of the noise, each channel drawn independently from its PSD.

        It is periodic over the TOD (see [`draw_stationary`][furax.mapmaking.noise.draw_stationary]).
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
        keep: Bool[Array, ' freq'] | None = None,
        config: NoiseFitConfig | None = None,
    ) -> Self:
        """The 1/f model of each channel, from its PSD, by maximum Whittle likelihood.

        The likelihood is taken over the kept frequencies. The fit starts from a power law fitted
        to the low frequencies above the white level, as set by `config.low_freq_nyquist` and
        `config.high_freq_nyquist` of the Nyquist frequency, the highest frequency of `f`.

        Args:
            f: The frequencies of the PSD, in Hz, as
                [`padding_aware_welch`][furax.mapmaking.noise.padding_aware_welch] returns them.
            psd: The Welch PSD of each channel, the frequencies last.
            keep: Whether each frequency enters the fit; `None` keeps them all.
            config: Fit options.
        """
        keep = jnp.ones(f.shape, dtype=bool) if keep is None else keep
        result = _fit_one_over_f_model(f, psd.reshape(-1, f.size), keep, config)
        params = result['fit'].T.reshape(4, *psd.shape[:-1])
        return cls(*params)


def _fit_one_over_f_model(
    f: Float[Array, ' freqs'],
    Pxx: Float[Array, 'channels freqs'],
    keep: Bool[Array, ' freqs'],
    config: NoiseFitConfig | None = None,
) -> dict[str, Any]:
    """The fit of [`OneOverFNoiseModel.fit`][], with its diagnostics.

    Returns:
        `fit`, the parameters `(sigma, alpha, fk, f0)` of each channel, `(channel, 4)`; `loss`, the
        Whittle negative log-likelihood at the fit, `(channel,)`; `num_iter`, the optimizer
        iterations, `(channel,)`; `inv_fisher`, the inverse Fisher matrix of the parameters,
        `(channel, 4, 4)`; and `num_freq`, the number of frequencies fitted.
    """
    config = config or NoiseFitConfig()
    nyquist = f[-1]

    # one channel at a time: under vmap, every channel would iterate as long as the slowest,
    # and the optimizer state of all of them would be held at once
    results = jax.lax.map(
        lambda psd: _fit_psd_model_masked(
            f,
            psd,
            mask=keep,
            low_f_threshold=nyquist * config.low_freq_nyquist,
            high_f_threshold=nyquist * config.high_freq_nyquist,
            max_iter=config.max_iter,
            tol=config.tol,
        ),
        Pxx,
    )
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


def _fit_psd_model_masked(
    f: Float[Array, ' freqs'],
    Pxx: Float[Array, ' freqs'],
    mask: Bool[Array, ' freqs'],
    low_f_threshold: Float[ArrayLike, ''],
    high_f_threshold: Float[ArrayLike, ''],
    max_iter: int = 100,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """The fit of one channel (see [`_fit_one_over_f_model`][]), over the unmasked frequencies.

    Args:
        f: Frequency array (Hz). Shape: (n_freq,)
        Pxx: Power spectral density values. Shape: (n_freq,)
        mask: Whether each frequency enters the fit.
        low_f_threshold: Frequency below which the PSD is assumed to be dominated by 1/f noise.
            Used in choosing the starting point for alpha and f_knee
        high_f_threshold: Frequency above which the PSD is assumed to be dominated by white noise
            Used in choosing the starting point for sigma
        max_iter: Maximum number of optimizer iterations.
        tol: Convergence tolerance for the optimizer.

    Returns:
        One channel's entries of [`_fit_one_over_f_model`][], but `num_freq`.
    """
    # 1. Initial parameter estimate (sigma, alpha, f_knee, f0)
    init_params = _approximate_fit(
        f, Pxx, mask, low_f_threshold=low_f_threshold, high_f_threshold=high_f_threshold
    )

    # 2. Loss function in scaled variables (scaled = params / init_params)
    def loss_fn(scaled_params: Array) -> Array:
        params = scaled_params * init_params
        return _compute_whittle_neglnlike(params, f, Pxx, mask)

    # 3. Run optimisation with bounds on scaled parameters
    lo = jnp.array([1e-3, 1e-3, 1e-3, 1e-10])
    up = jnp.array([1e3, 1e3, 1e3, 1e3])
    scaled_params, state = cadre.minimize(
        loss_fn,
        jnp.ones_like(init_params),
        solver_name='optax_lbfgs',
        max_iter=max_iter,
        atol=0,
        rtol=tol,
        lower_bound=lo,
        upper_bound=up,
    )

    # 4. Extract results
    params = scaled_params * init_params
    loss_final = loss_fn(scaled_params)
    num_iter = state.iter_num

    # 5. Fisher information matrix
    scaled_fisher = 0.5 * jax.hessian(loss_fn)(scaled_params)
    inv_fisher = (
        jnp.linalg.pinv(scaled_fisher, rtol=1e-12) * init_params[None, :] * init_params[:, None]
    )

    return {
        'fit': params,
        'loss': loss_final,
        'num_iter': jnp.array(num_iter, dtype=int),
        'inv_fisher': inv_fisher,
    }


def _approximate_fit(
    f: Float[Array, ' a'],
    Pxx: Float[Array, ' a'],
    mask: Bool[Array, ' a'],
    low_f_threshold: Float[ArrayLike, ''],
    high_f_threshold: Float[ArrayLike, ''],
) -> Float[Array, '4']:
    # Obtain an approximate fit for all parameters:
    # sigma: estimated from high-frequency > high_f_threshold
    # f0: set to be the minimum non-zero frequency
    # alpha, fk: fit power-law to (P-sigma**2) as a function of (f+f0) from low_frequency < low_f_threshold

    sigma = _approximate_white_noise(f, Pxx, mask, high_f_threshold=high_f_threshold)
    f0 = jnp.min(jnp.where(jnp.logical_and(mask, f > 0), f, jnp.inf))

    return _approximate_fit_given_two_parameters(sigma, f0, f, Pxx, mask, low_f_threshold)


def _approximate_fit_given_two_parameters(
    sigma: Float[Array, '1'],
    f0: Float[Array, '1'],
    f: Float[Array, ' a'],
    Pxx: Float[Array, ' a'],
    mask: Bool[Array, ' a'],
    low_f_threshold: Float[ArrayLike, ''],
) -> Float[Array, '4']:
    # Given sigma and f0, obtain an approximate fit for alpha and fk
    # by fitting power-law to (P-sigma**2) as a function of (f+f0).

    mask = jnp.logical_and(mask, f < low_f_threshold)
    mask = jnp.logical_and(mask, Pxx > sigma**2)

    # TODO: ensure sum(mask) >= 2 required for this method to work
    weight = (jnp.sum(mask) > 0) * (1 / jnp.sum(mask))
    mean_logf = jnp.sum(jnp.where(mask, jnp.log(f + f0), 0)) * weight
    mean_logP = jnp.sum(jnp.where(mask, jnp.log(Pxx - sigma**2), 0)) * weight

    nom = jnp.sum(
        jnp.where(mask, (jnp.log(f + f0) - mean_logf) * (jnp.log(Pxx - sigma**2) - mean_logP), 0)
    )
    denom = jnp.sum(jnp.where(mask, (jnp.log(f + f0) - mean_logf) ** 2, 0))

    bf_alpha = nom * (denom > 0) * (1 / denom)
    bf_log_gamma = mean_logP - mean_logf * bf_alpha
    bf_fk = jnp.exp((jnp.log(sigma**2) - bf_log_gamma) * (bf_alpha > 0) * (1 / bf_alpha))

    return jnp.array([sigma, bf_alpha, bf_fk, f0])


def _one_over_f_model(params: Float[Array, '4'], x: Float[Array, ' a']) -> Float[Array, ' a']:
    sigma, alpha, fk, f0 = params
    return jnp.where(sigma > 0, sigma**2 * (1 + ((x + f0) / fk) ** alpha), 0)


def _compute_whittle_neglnlike(
    params: Float[Array, '4'],
    f: Float[Array, ' a'],
    Pxx: Float[Array, ' a'],
    mask: Bool[Array, ' a'],
) -> Float[Array, '1']:
    # Computes -2logL up to a constant, using Whittle's approximation
    # Factor of 1/Pxx is included in the log term for better interpretability,
    # even though it results in a constant offset
    Pxx_pred = _one_over_f_model(params, f)
    return jnp.sum(jnp.where(mask, jnp.log(Pxx_pred / Pxx) + (Pxx / Pxx_pred), 0))
