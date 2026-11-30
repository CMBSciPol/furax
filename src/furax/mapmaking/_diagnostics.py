r"""Goodness-of-fit statistics of the solution of the mapmaker, one detector tile at a time.

The residual of a tile is $r = d - J \hat x$, with $J$ and the data $d$ as the normal system takes
them (see [`Tile.joint`][furax.mapmaking._tile.Tile.joint]), and $\hat x$ every unknown solved
for. Its $\chi^2 = r^\top W' r$ under the weight $W'$ of the system splits over the channels (the
streams of each detector) and, by Parseval, over frequency bands:

$$ \chi^2_c = \frac1n \sum_k w_k \, \mathrm{Re}\big(\hat r_c(f_k)^* \, \widehat{W' r}_c(f_k)\big), $$

over the rfft frequencies $f_k$ of the $n$ samples, with $w_k = 1$ at zero and Nyquist and 2
elsewhere. For a stationary weight equal to the inverse noise, each frequency contributes about
$w_k$ times the fraction of good samples, which normalizes each band.
"""

import itertools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PyTree

from furax import tree
from furax.core.utils import rfft_folds

from ._tile import GAPS, Tile
from .config import DiagnosticsConfig
from .noise import LowRankNoiseModel
from .noise.binned import _bin_bounds
from .templates import TemplateOperator


def tile_statistics(
    tile: Tile, tod: PyTree[Array], unknowns: dict[str, Any], diagnostics: DiagnosticsConfig
) -> dict[str, Array]:
    r"""The residual statistics of one detector tile.

    Args:
        tile: The tile.
        tod: Its TOD.
        unknowns: What was solved for, as the tile reads it: the `'map'` on the whole sky, and its
            amplitudes of each kind it has.
        diagnostics: The statistics to compute.

    Returns:
        `good`, the number of good samples, `(stream, det)`, and those of the statistics turned
        on: `chi2`, `(stream, det)`; `bands`, the $\chi^2$ of each band, `(band, stream, det)`,
        and `band_samples`, its expected value; `map`, the residual binned under the white-noise
        weight, before its normalization by the white pixel system. Under a low-rank noise model,
        the $\chi^2$ are those under the diagonal weight, and `modes` and `low` give their
        correction (see [`statistics_correction`][]).
    """
    J, weight = tile.joint(), tile.system_weight()
    # with explicit gaps, the gap amplitudes stand for the flagged samples, under N⁻¹ unmasked
    data = tod if tile.gaps is None else tile.M(tod)
    residual = tree.sub(data, J(unknowns))
    fmt = tile.tod_format
    out = {'good': jnp.sum(fmt.as_array(tile.M(fmt.ones())) != 0, axis=-1)}
    if diagnostics.residual_map:
        out['map'] = tile.H.T(tile.white_weight()(residual))
    if not (diagnostics.chi2 or diagnostics.bands):
        return out
    if isinstance(tile.noise_model, LowRankNoiseModel):
        # under the low-rank weight P D⁻¹ P, the statistics pair P r with D⁻¹ P r, as its
        # correction does (the χ² is that of the weight, but the frequencies of the flagged
        # samples are not)
        T, inverse_diagonal, P = tile.low_rank_weight()
        residual = P(residual)
        weighted = inverse_diagonal(residual)
        # the correlated modes are marginalized once the whole observation is summed (see
        # `statistics_correction`)
        out['modes'] = T.T(weighted)
        out['low'] = jnp.fft.rfft(fmt.as_array(residual))[..., : T.in_structure.shape[0]]
    else:
        weighted = weight(residual)
    r, wr = fmt.as_array(residual), fmt.as_array(weighted)
    if diagnostics.chi2:
        out['chi2'] = jnp.sum(r * wr, axis=-1)
    if diagnostics.bands:
        n = r.shape[-1]
        product = jnp.real(jnp.conj(jnp.fft.rfft(r)) * jnp.fft.rfft(wr))
        out['bands'] = _band_sums(product, tile.sample_rate, n, diagnostics.bands)
        # the expected χ² of a band: its frequencies, times the fraction of the samples that are good
        ones = jnp.ones(n // 2 + 1)
        share = _band_sums(ones, tile.sample_rate, n, diagnostics.bands)[:, None, None]
        out['band_samples'] = share * out['good']
    return out


def observation_statistics(
    tile: Tile, tod: PyTree[Array], unknowns: dict[str, Any], diagnostics: DiagnosticsConfig
) -> dict[str, Array]:
    r"""The residual statistics of a tile that holds its whole observation.

    They are the mapmaker's (see [`tile_statistics`][]): under a low-rank noise model, the
    $\chi^2$ are those of each channel once the correlated modes are fitted out, and
    `modes_chi2` and `modes_samples` those of the modes (see [`modes_statistics`][]). They are sums
    over the samples: the tables of [`MapMakingResults`][furax.mapmaking.MapMakingResults] divide
    those of the channels by `good`, and that of the modes by `modes_samples`.

    Args:
        tile: The tile, such as that of [`observation_tile`][furax.mapmaking.observation_tile].
        tod: Its TOD.
        unknowns: What was solved for, as the tile reads it (see
            [`MapMakingRun.tile_unknowns`][furax.mapmaking.MapMakingRun.tile_unknowns]).
        diagnostics: The statistics to compute, such as `DiagnosticsConfig(bands=(0.003, 0.01))`
            for the $\chi^2$ in the bands below 0.003 Hz, from 0.003 to 0.01 Hz, and above.
    """
    out = tile_statistics(tile, tod, unknowns, diagnostics)
    if 'modes' not in out:
        return out
    assert tile.modes_core is not None  # a low-rank noise model, its core set
    z = tile.modes_core(out.pop('modes'))
    correction = statistics_correction(tile, out.pop('low'), z, diagnostics)
    model = tile.noise_model
    modes = modes_statistics(
        z[None], model.core[None], model, tile.tod_format.n_samples, tile.bin_rate
    )
    return (
        out
        | {name: value[0] for name, value in modes.items()}
        | {name: out[name] - value for name, value in correction.items()}
    )


def residual_components(
    tile: Tile, tod: PyTree[Array], unknowns: dict[str, Any]
) -> dict[str, PyTree[Array]]:
    r"""The TOD of a tile, split into what the solution fits of it and the rest.

    The data $d$ is the sum of the TODs of the unknowns, $J \hat x$ (see
    [`Tile.joint`][furax.mapmaking._tile.Tile.joint]), split by block, and of the residual. With
    explicit gaps, the data is masked: the gap amplitudes stand for the flagged samples. Under a
    low-rank noise model, the residual on the samples of the weight, $P r$, is split further into
    its correlated modes $T z$, $z = K T^\top D^{-1} P r$, which the weight marginalizes over the
    observation, and the rest, whose $\chi^2$ under $D^{-1}$ is that of the channels.

    Args:
        tile: The tile, such as that of [`observation_tile`][furax.mapmaking.observation_tile],
            the core of its modes that of its whole observation.
        tod: Its TOD.
        unknowns: What was solved for, as the tile reads it (see
            [`MapMakingRun.tile_unknowns`][furax.mapmaking.MapMakingRun.tile_unknowns]).

    Returns:
        TODs keyed `'data'`; `'map'`, the scanned sky; each template by its name, and `'gaps'`
        with explicit gaps; `'modes'` under a low-rank noise model; and `'residual'`, what none
        of them fits.
    """
    # with explicit gaps, the data and every block but the gaps' are masked (see `Tile.joint`)
    mask = (lambda x: x) if tile.gaps is None else tile.M
    H = tile.H if tile.H_S is None else tile.H_S
    components = {'data': mask(tod), 'map': mask(H(unknowns['map']))}
    for kind, bundle in tile.explicit.items():
        # each template by its own operator, the blocks of the operator of its kind
        operator = bundle.operator
        assert isinstance(operator, TemplateOperator)  # built by kind (see `assemble_templates`)
        for name, template in operator.blocks.items():
            components[name] = mask(template(unknowns[kind][name]))
    if (gaps := tile.templates(GAPS)) is not None:
        components[GAPS] = gaps.operator(unknowns[GAPS])
    residual = components['data']
    for name, component in components.items():
        if name != 'data':
            residual = tree.sub(residual, component)
    if isinstance(tile.noise_model, LowRankNoiseModel):
        assert tile.modes_core is not None  # set with the low-rank noise model
        T, _, P = tile.low_rank_weight()
        residual = P(residual)
        components['modes'] = T(tile.modes_core(tile.modes()(residual)))
        residual = tree.sub(residual, components['modes'])
    return components | {'residual': residual}


def statistics_correction(
    tile: Tile, low: Array, z: Array, diagnostics: DiagnosticsConfig
) -> dict[str, Array]:
    r"""What the correlated modes of a low-rank noise model take from the statistics of a tile.

    Under $N^{-1} = D^{-1} - D^{-1} T K T^\top D^{-1}$, the $\chi^2$ of a residual $r$ splits into
    that of the residual less the fitted modes, $(P r - T z)^\top D^{-1} (P r - T z)$, which is per
    channel, and that of the modes, $z^\top z$ (see [`modes_statistics`][]), with
    $z = K T^\top D^{-1} P r$ summed over the tiles of the observation. The first is the $\chi^2$
    under $D^{-1}$ less $(2 P r - T z)^\top D^{-1} T z$, which lives below the last coupled bin
    edge, where `low` holds the coefficients of $P r$.

    Args:
        tile: The tile.
        low: The rfft coefficients of $P r$ below the last coupled bin edge, `(stream, det, freq)`.
        z: $K$ of the sums of the observation, on the amplitudes of its modes.
        diagnostics: The statistics to correct.

    Returns:
        The corrections of `chi2`, `(stream, det)`, and of the band sums `bands`, `(band, stream,
        det)`, of those turned on.
    """
    T, inverse_diagonal, _ = tile.low_rank_weight()
    fmt = tile.tod_format
    n_low = low.shape[-1]
    # the TOD T z keeps only the real parts of its coefficients at the zero and Nyquist frequencies
    real_only = rfft_folds(fmt.n_samples, n_low) == 1
    fitted = T.coefficients(z)
    fitted = jnp.where(real_only, fitted.real, fitted).reshape(low.shape)
    # D⁻¹ is diagonal in each bin: its product with T z is that of its modes
    weighted = T.weighted_by(inverse_diagonal.diagonal).coefficients(z)
    weighted = jnp.where(real_only, weighted.real, weighted).reshape(low.shape)
    product = jnp.real(jnp.conj(2 * low - fitted) * weighted)
    sums = _band_sums(product, tile.sample_rate, fmt.n_samples, diagnostics.bands)
    out = {}
    if diagnostics.chi2:
        out['chi2'] = jnp.sum(sums, axis=0)
    if diagnostics.bands:
        out['bands'] = sums
    return out


def modes_statistics(
    z: Float[Array, 'segment frequency mode 2'],
    core: Float[Array, 'segment coupled mode mode'],
    model: LowRankNoiseModel,
    n_samples: int,
    sample_rate: float,
) -> dict[str, Array]:
    r"""The $\chi^2$ of the correlated modes of a low-rank noise model, per observation.

    The amplitudes $z$ of the modes fitted to the residual (see [`statistics_correction`][]) have
    the identity for prior covariance, so their $\chi^2$ is $z^\top z$. With that of the channels,
    once the modes are fitted out of them, it makes the $\chi^2$ of the observation under $N^{-1}$.

    Args:
        z: The amplitudes of the modes of each observation.
        core: The mode covariance $G_b$ of each observation.
        model: The model of the observations, for its bins.
        n_samples: The number of samples of their TODs.
        sample_rate: The sample rate in Hz at which the bins of the model are placed.

    Returns:
        `modes_chi2`, and `modes_samples`, the number of real amplitudes of the modes of nonzero
        power, which bounds its expected value from above; each `(segment,)`.
    """
    n_coupled = core.shape[1]
    bounds = _bin_bounds(model.edges, sample_rate, n_samples)[: n_coupled + 1]
    # a real and an imaginary part per frequency, but at the zero and Nyquist frequencies
    folds = np.asarray(rfft_folds(n_samples, bounds[-1]))
    amplitudes_per_mode = np.array([folds[a:b].sum() for a, b in itertools.pairwise(bounds)])
    active = jnp.diagonal(core, axis1=-2, axis2=-1) > 0  # (segment, coupled, mode)
    # TODO: normalize by the expected value, tr(1 - K), rather than by the number of amplitudes
    return {
        'modes_chi2': jnp.sum(z**2, axis=(1, 2, 3)),
        'modes_samples': jnp.sum(active, axis=-1) @ amplitudes_per_mode,
    }


def _band_sums(product: Array, sample_rate: Array, n: int, bands: tuple[float, ...]) -> Array:
    r"""The $\chi^2$ of each band, `(band, ...)`, from the products of the rfft coefficients.

    The products are those of the first frequencies of `n` samples, by Parseval.
    """
    n_frequencies = product.shape[-1]
    frequencies = jnp.arange(n_frequencies) * sample_rate / n
    weights = jnp.asarray(rfft_folds(n, n_frequencies), product.dtype)
    band = jnp.searchsorted(jnp.asarray(bands), frequencies, side='right')
    in_band = jax.nn.one_hot(band, len(bands) + 1, dtype=product.dtype) * weights[:, None]
    return jnp.moveaxis(product @ in_band, -1, 0) / n
