"""The noise model of a detector tile: precomputed, or fitted to its TOD."""

from typing import Any

import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Bool, Float, Int, PyTree

from furax.obs import TODFormat

from ._observation import ReaderField, _sample_rate
from .config import MapMakingConfig, NoiseFitConfig, NoiseSource, WeightingMode
from .gap_filling import fill_gaps_pca, interpolate_gaps
from .noise import (
    NoiseModel,
    OneOverFNoiseModel,
    WhiteNoiseModel,
    periodogram,
    window_valid_fraction,
)


def tile_noise_model(
    data: Any,
    config: MapMakingConfig,
    tod_format: TODFormat,
    n_samples: Int[Array, ''],
    valid: Bool[Array, 'det samp'],
    kept: Bool[Array, ' det'],
) -> tuple[PyTree[NoiseModel], Array]:
    """The noise model and the sample rate of a tile, given its fields.

    A fitted model ignores the samples past `n_samples`, which pad the TOD, and fills those that
    are not `valid` as `NoiseFitConfig.fill` says. It uses no frequency above the low-pass cutoff
    of the TOD, when the data record one. The detectors not `kept` do not change the fit
    of the others.
    """
    fs = _sample_rate(data[ReaderField.TIMESTAMPS])
    # One noise model covers every stream of a demodulated TOD: its per-detector parameters carry
    # the leading stream axis.
    lead = (
        tod_format.det_shape
        if tod_format.stokes is None
        else (tod_format.n_streams, *tod_format.det_shape)
    )
    if config.weighting.mode == WeightingMode.IDENTITY:
        return WhiteNoiseModel.from_std(jnp.ones(lead, dtype=tod_format.dtype), fs), fs
    if config.weighting.source != NoiseSource.FIT:
        fits = data[ReaderField.NOISE_MODEL_FITS]  # (*lead, 4), already a plain array
        noise_model = OneOverFNoiseModel(*jnp.moveaxis(fits, -1, 0))
        return (noise_model.white() if config.binned else noise_model), fs

    fit_config = config.weighting.fitting
    shape = (*lead, tod_format.n_samples)
    samples = tod_format.as_array(data[ReaderField.SAMPLE_DATA]).reshape(shape)
    # the flags of a detector apply to its streams
    valid = jnp.broadcast_to(valid, shape)
    padding = (0, tod_format.n_samples - n_samples)
    if fit_config.fill is None:
        # the flagged samples hold data, with their share of the white noise
        f, psd, in_window = periodogram(samples, fs=fs, padding=padding)
        fraction = 1.0
    else:
        # without noise: the fits divide out the share of the white noise the gaps lack
        f, psd, in_window = periodogram(
            interpolate_gaps(samples, valid, fs), fs=fs, padding=padding
        )
        fraction = window_valid_fraction(~valid, padding=padding)
    fhwp = _hwp_frequency(data[ReaderField.TIMESTAMPS], data[ReaderField.HWP_ANGLES])
    cutoff = data.get(ReaderField.FREQUENCY_CUTOFF, jnp.inf)
    keep = in_window & _fit_frequencies(f, fs, fhwp, cutoff, fit_config)
    if fit_config.fill == 'pca':
        # the modes weight the detectors by their inverse white variance, from the linear fill;
        # a detector of zero level, or not kept, is left out of the modes
        white = WhiteNoiseModel.fit(f, psd, keep=keep, valid_fraction=fraction, config=fit_config)
        sigma = white.sigma
        weights = jnp.where(kept, 1 / jnp.where(sigma > 0, sigma, jnp.inf) ** 2, 0)
        filled = fill_gaps_pca(samples, valid, weights, fs, n_modes=fit_config.pca_modes)
        f, psd, _ = periodogram(filled, fs=fs, padding=padding)
    model_class = WhiteNoiseModel if config.binned else OneOverFNoiseModel
    model = model_class.fit(f, psd, keep=keep, valid_fraction=fraction, config=fit_config)
    return model, fs


def _fit_frequencies(
    f: Float[Array, ' freq'],
    sample_rate: Float[Array, ''],
    hwp_frequency: Float[Array, ''],
    cutoff: Float[ArrayLike, ''],
    config: NoiseFitConfig,
) -> Bool[Array, ' freq']:
    """The frequencies a noise fit uses: in the range of `config`, below `cutoff`, unmasked.

    `cutoff` is the low-pass cutoff of the TOD, in Hz: no frequency above it is white.

    The masked bands, `config.freq_mask_width` wide, are those of the 1st, 2nd and 4th harmonics
    of the HWP and of the 1st and 2nd of the pulse tube cooler, as `config` selects them.
    """
    nyquist = sample_rate / 2
    keep = (f >= nyquist * config.min_freq_nyquist) & (f < nyquist * config.max_freq_nyquist)
    keep &= f < cutoff
    centres = []
    if config.mask_hwp_harmonics:
        centres += [n * jnp.abs(hwp_frequency) for n in (1, 2, 4)]
    if config.mask_ptc_harmonics:
        centres += [n * config.ptc_freq for n in (1, 2)]
    half_width = config.freq_mask_width / 2
    for centre in centres:
        keep &= (f < centre - half_width) | (f >= centre + half_width)
    return keep


def _hwp_frequency(
    timestamps: Float[Array, ' ...'], hwp_angles: Float[Array, ' ...']
) -> Float[Array, '']:
    """The rotation frequency of the HWP, from its angles at `timestamps`."""
    # Note that the reader extrapolates hwp_angles in the padded region, keeping hwp freq constant
    return (jnp.unwrap(hwp_angles)[-1] - hwp_angles[0]) / jnp.ptp(timestamps) / (2 * jnp.pi)
