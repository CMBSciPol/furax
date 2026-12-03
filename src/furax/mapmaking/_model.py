import functools
from dataclasses import dataclass, field
from typing import Any, Final, Literal, Self

import jax
import jax.numpy as jnp
from fastquat import Quaternion
from jax.tree_util import register_dataclass
from jaxtyping import Array, Bool, Float, Int, PyTree

from furax import (
    AbstractLinearOperator,
    IdentityOperator,
    MaskOperator,
    SymmetricBandToeplitzOperator,
    tree,
)
from furax.obs import TODFormat
from furax.obs.landscapes import StokesLandscape
from furax.obs.stokes import Stokes, ValidStokesLiteral

from ._gaps import GapSplineOperator, GapSplines
from ._observation import ReaderField, _sample_rate, real_extent
from .acquisition import build_acquisition_operator
from .config import (
    GapTreatment,
    MapMakingConfig,
    NoiseFitConfig,
    NoiseSource,
    TemplatesConfig,
    WeightingConfig,
    WeightingMode,
)
from .noise import (
    NoiseModel,
    OneOverFNoiseModel,
    WhiteNoiseModel,
    padding_aware_welch,
    toeplitz_inverse_covariance,
)
from .noise.toeplitz import apodization_window
from .templates import TemplateOperator, build_templates
from .templates.gram import BlockGram, factor, template_gram
from .templates.pomme import PommeProjectionOperator
from .weight import MarginalizedWeightOperator, NestedWeightOperator, WeightOperator

DROP_REASONS = ('over_flagged', 'over_gap_budget')
"""Why a detector is dropped: each names the field of [`TileModel`][] marking the detectors
dropped for it, and the columns that report them in `MapMakingResults`."""


@register_dataclass
@dataclass
class TileModel:
    """The model of the TOD of one detector tile: a subset of the detectors of an observation.

    It holds the acquisition operator, the weight with the mask of the good samples, the noise
    model, and the detectors dropped. Stacked over the tiles of a bucket, the array fields carry a
    leading tile axis, while the static fields (structures, chunk sizes) are shared.
    """

    H: AbstractLinearOperator
    """Acquisition operator"""

    W: WeightOperator | NestedWeightOperator
    """Weighting operator (noise weights + mask)"""

    F: AbstractLinearOperator
    """Pomme filter/deprojector (identity when not enabled)"""

    noise_model: PyTree[NoiseModel]
    """Noise model"""

    sample_rate: Array
    """Data sampling rate"""

    over_flagged: Bool[Array, ' det']
    """Per detector, whether it is dropped for having too many of its samples flagged"""

    over_gap_budget: Bool[Array, ' det']
    """Per detector, whether it is dropped for needing more gap amplitudes than `gaps` holds"""

    n_samples: Int[Array, '']
    """The number of samples of the observation, before those padding it to its bucket"""

    gaps: GapSplines | None = field(default=None, metadata={'static': True})
    """The spline model of the gaps, whose amplitudes are solved for with the map; `None`
    unless the gaps are explicit"""

    @classmethod
    def create(
        cls,
        data: Any,
        padding: Any,
        config: MapMakingConfig,
        landscape: StokesLandscape,
        use: Bool[Array, ''] | bool = True,
        gaps: GapSplines | None = None,
    ) -> Self:
        """Build the model of a tile from the fields read for its detectors.

        Args:
            data: The fields read for the tile's detectors.
            padding: Their padding widths, as returned by the reader.
            config: The mapmaking configuration.
            landscape: The landscape of the maps.
            use: Whether the tile contributes: false for a padding tile or a tile of a failed
                observation, whose samples are then all masked, and none of its detectors
                reported dropped.
            gaps: The spline model of the gaps, when they are explicit; a detector needing more
                amplitudes than its budget is dropped.
        """
        H = acquisition_operator(data, config, landscape)
        tod_format = _tod_format(H)
        mask = _sample_mask(data, config) & jnp.asarray(use)
        n_detectors, n_samples = real_extent(padding, mask.shape)
        # a padding tile or a failed observation has no detectors to drop
        n_detectors = jnp.where(use, n_detectors, 0)
        over_flagged = _over_flagged(mask, n_detectors, n_samples, config.gaps.max_flagged_fraction)
        over_gap_budget = jnp.zeros_like(over_flagged)
        if gaps is not None:
            kept = mask & ~over_flagged[:, None]
            over_gap_budget = ~over_flagged & (gaps.counts(kept, n_samples) > gaps.budget)
        valid_detectors = ~(over_flagged | over_gap_budget)[:, None]
        M = _mask_projector(mask, valid_detectors, tod_format=tod_format)
        noise_model, sample_rate = _noise_model(data, config, tod_format, n_samples)
        white = noise_model.white().inverse_covariance(tod_format.structure, sample_rate)
        if config.weighting.diagonal_matrix:
            Ninv = white
        else:
            Ninv = toeplitz_inverse_covariance(
                noise_model, tod_format.structure, sample_rate, config.weighting.correlation_length
            )
        W: WeightOperator | NestedWeightOperator
        if config.gap_treatment == GapTreatment.NESTED:
            # Nested treatment => correlated weight (Toeplitz)
            assert isinstance(Ninv, SymmetricBandToeplitzOperator)
            W = NestedWeightOperator.create(Ninv, M, config.gaps.nested, white)
        else:
            # Plain masked weight (exact with diagonal W, explicit gap treatment possible)
            W = WeightOperator.create(Ninv, M)
        F = (
            PommeProjectionOperator(config.pomme_tau, in_structure=tod_format.structure)
            if config.pomme_tau is not None
            else IdentityOperator(in_structure=tod_format.structure)
        )
        return cls(
            H, W, F, noise_model, sample_rate, over_flagged, over_gap_budget, n_samples, gaps
        )

    @staticmethod
    def required_reader_fields(config: MapMakingConfig) -> set[str]:
        """Reader fields needed to build an [`TileModel`][] via [`create`][]."""
        fields: set[str] = {
            ReaderField.Q_SKY_BORE,
            ReaderField.Q_BORE_DET,
            ReaderField.VALID_SAMPLE_MASKS,
            ReaderField.TIMESTAMPS,
        }
        if not config.demodulated:
            # FIXME: this does not handle the case of a telescope without HWP
            fields.add(ReaderField.HWP_ANGLES)
        if config.scanning_mask:
            fields.add(ReaderField.VALID_SCANNING_MASKS)
        if config.weighting.mode != WeightingMode.IDENTITY:
            if config.weighting.source == NoiseSource.FIT:
                fields.update({ReaderField.SAMPLE_DATA, ReaderField.HWP_ANGLES})
            else:
                fields.add(ReaderField.NOISE_MODEL_FITS)
        if config.gap_treatment == GapTreatment.FILL:
            fields.add(ReaderField.METADATA)
        return fields

    @property
    def tod_format(self) -> TODFormat:
        """The format of the tile's TOD."""
        return _tod_format(self.H)

    @property
    def map_structure(self) -> PyTree[jax.ShapeDtypeStruct]:
        return self.H.in_structure

    @property
    def M(self) -> MaskOperator:
        return self.W.mask

    def gap_basis(self) -> GapSplineOperator:
        """The basis $C$ of the explicit gaps, from the mask."""
        assert self.gaps is not None
        return self.gaps.basis(self.M, self.n_samples)

    @property
    def rhs_operator(self) -> AbstractLinearOperator:
        return (self.H.T @ self.W @ self.F).reduce()

    @property
    def rhs_operator_prefilled(self) -> AbstractLinearOperator:
        """RHS operator for gap-filled data: the data-side mask is dropped.

        Gap-filling already replaced the flagged samples with a constrained realization so that
        ``N⁻¹`` applies cleanly across the gaps; re-zeroing them with the inner mask of ``W`` would
        defeat the fill. Keep the outer mask (applied after ``N⁻¹``) and skip the inner one.

        Only reached under ``GapTreatment.FILL``, where ``W`` is the plain inner-mask weight.
        """
        assert isinstance(self.W, WeightOperator)
        return (self.H.T @ self.M @ self.W.weight @ self.F).reduce()

    def covariance(self, weighting: WeightingConfig) -> AbstractLinearOperator:
        """The noise covariance of the TOD, in the representation of the `weighting`."""
        if weighting.diagonal_matrix:
            return self.noise_model.white().covariance(self.tod_format.structure, self.sample_rate)
        inverse = toeplitz_inverse_covariance(
            self.noise_model,
            self.tod_format.structure,
            self.sample_rate,
            weighting.correlation_length,
        )
        return inverse.banded_inverse(apodization_window(weighting.correlation_length))

    def diag_W(self) -> WeightOperator:
        """The weight of the tile under the white part of its noise, with its mask."""
        white = self.noise_model.white()
        inv = white.inverse_covariance(self.tod_format.structure, self.sample_rate)
        return WeightOperator.create(inv, self.M)

    def deprojected_weight(
        self, implicit: 'TemplateBundle | None' = None
    ) -> AbstractLinearOperator:
        r"""The weight of the normal system: $W F$, with $F$ the Pomme deprojector.

        With implicit templates $T$, their amplitudes are marginalized:
        $W' = W F - W F T G^{-1} T^\top W F$, with $G^{-1}$ the inverse of their Gram (see
        [`MarginalizedWeightOperator`][furax.mapmaking.weight.MarginalizedWeightOperator]).

        Args:
            implicit: The implicit templates, if any.
        """
        weight = (self.W @ self.F).reduce()
        if implicit is None:
            return weight
        return MarginalizedWeightOperator.create(weight, implicit.operator, implicit.gram_inverse)


def acquisition_operator(
    data: Any, config: MapMakingConfig, landscape: StokesLandscape
) -> AbstractLinearOperator:
    """The acquisition operator of a tile, from the sky of `landscape` to its TOD."""
    return build_acquisition_operator(
        landscape,
        Quaternion.from_array(data[ReaderField.Q_SKY_BORE]),
        Quaternion.from_array(data[ReaderField.Q_BORE_DET]),
        data.get(ReaderField.HWP_ANGLES),
        demodulated=config.demodulated,
        pointing_on_the_fly=config.pointing.on_the_fly,
        pointing_batch_samples=config.pointing.batch_samples,
        pointing_interpolate=config.pointing.interpolation == 'bilinear',
        dtype=config.dtype,
    )


def _noise_model(
    data: Any,
    config: MapMakingConfig,
    tod_format: TODFormat,
    n_samples: Int[Array, ''] | int | None = None,
) -> tuple[PyTree[NoiseModel], Array]:
    """The noise model and the sample rate of a tile.

    The samples past the first `n_samples`, padding, are left out of a fit; all count without it.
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
    if config.weighting.source == NoiseSource.FIT:
        fit_config = config.weighting.fitting
        noise_model_class = WhiteNoiseModel if config.binned else OneOverFNoiseModel
        fhwp = _hwp_frequency(data[ReaderField.TIMESTAMPS], data[ReaderField.HWP_ANGLES])

        nsamp = tod_format.n_samples
        samples = tod_format.as_array(data[ReaderField.SAMPLE_DATA]).reshape(-1, nsamp)
        sample_padding = 0 if n_samples is None else nsamp - n_samples
        # the segments that hold a flagged sample are left out of the estimate, for every stream
        valid = jnp.broadcast_to(_sample_mask(data, config), (*lead, nsamp)).reshape(-1, nsamp)
        f, psd = padding_aware_welch(
            samples,
            sample_padding,
            fs=fs,
            nperseg=fit_config.nperseg,
            valid=valid,
        )
        keep = _fit_frequencies(f, fs, fhwp, fit_config)
        psd = psd.reshape(*lead, f.size)
        noise_model = noise_model_class.fit(f, psd, keep=keep, config=fit_config)
    else:
        fits = data[ReaderField.NOISE_MODEL_FITS]  # (*lead, 4), already a plain array
        noise_model = OneOverFNoiseModel(*jnp.moveaxis(fits, -1, 0))
        if config.binned:
            noise_model = noise_model.white()
    return noise_model, fs


def _sample_mask(data: Any, config: MapMakingConfig) -> Array:
    """The valid-sample mask, `(ndet, nsamp)`, combining the sample and scanning masks.

    For Pomme, every tau-interval with a masked sample is masked whole, and so is the partial
    interval at the end. The weight is then constant on each interval, which makes it commute with
    the Pomme projector (see [`PommeProjectionOperator`][]). The widening applies to the combined
    mask: an interval straddling a scan boundary is dropped too.
    """
    mask = data[ReaderField.VALID_SAMPLE_MASKS]
    if (scanning := data.get(ReaderField.VALID_SCANNING_MASKS)) is not None:
        mask = jnp.logical_and(mask, scanning)

    if (tau := config.pomme_tau) is not None:
        F = PommeProjectionOperator(tau, in_structure=tree.as_structure(mask))
        # Mask all tau-intervals that are partially masked
        interval_mask = jnp.abs(F(mask)) < 0.5 / tau
        mask = jnp.logical_and(mask, interval_mask)
        # The partial interval at the end is unchanged by Pomme operator
        # -> True samples get interval_mask = False (since 1 > 0.5/tau)
        # -> False samples have mask = False
        # in both cases the logical and eliminates the tail

    return mask


def _over_flagged(
    mask: Bool[Array, 'det samp'],
    n_detectors: Int[Array, ''] | int,
    n_samples: Int[Array, ''] | int,
    max_flagged_fraction: float | None,
) -> Bool[Array, ' det']:
    """The detectors with more than `max_flagged_fraction` of their samples flagged.

    Only the first `n_detectors` and `n_samples` are the observation's, those after them padding.
    """
    if max_flagged_fraction is None:
        return jnp.zeros(mask.shape[0], bool)
    flagged = jnp.sum(~mask & (jnp.arange(mask.shape[-1]) < n_samples), axis=-1)
    return (jnp.arange(mask.shape[0]) < n_detectors) & (flagged > max_flagged_fraction * n_samples)


def _fit_frequencies(
    f: Float[Array, ' freq'],
    sample_rate: Float[Array, ''],
    hwp_frequency: Float[Array, ''],
    config: NoiseFitConfig,
) -> Bool[Array, ' freq']:
    """The frequencies a noise fit uses: in the range of `config`, out of the harmonics it masks.

    The masked bands, `config.freq_mask_width` wide, are those of the 1st, 2nd and 4th harmonics
    of the HWP and of the 1st and 2nd of the pulse tube cooler, as `config` selects them.
    """
    nyquist = sample_rate / 2
    keep = (f >= nyquist * config.min_freq_nyquist) & (f < nyquist * config.max_freq_nyquist)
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
    timestamps: Float[Array, '...'], hwp_angles: Float[Array, '...']
) -> Float[Array, '']:
    # Note that the reader extrapolates hwp_angles in the padded region, keeping hwp freq constant
    return (jnp.unwrap(hwp_angles)[-1] - hwp_angles[0]) / jnp.ptp(timestamps) / (2 * jnp.pi)


def _mask_projector(*valid_masks: Array | None, tod_format: TODFormat) -> MaskOperator:
    """Mask operator combining a series of boolean masks (logical AND)."""
    masks = [mask for mask in valid_masks if mask is not None]
    combined = functools.reduce(jnp.logical_and, masks) if masks else jnp.array(True)
    # A per-sample mask (ndet, nsamp) broadcasts right-aligned over a demodulated Stokes TOD's
    # leading Stokes axis (n, ndet, nsamp), and the sample axis stays last (packed by MaskOperator).
    return MaskOperator.from_boolean_mask(combined, in_structure=tod_format.structure)


def _tod_format(H: AbstractLinearOperator) -> TODFormat:
    """The format of the TOD the acquisition operator `H` maps the sky to."""
    structure = H.out_structure
    if isinstance(structure, Stokes):
        return TODFormat(structure.shape, structure.dtype, structure.stokes)
    return TODFormat(structure.shape, structure.dtype)


@register_dataclass
@dataclass
class TemplateBundle:
    r"""One template operator $T$, its Gram inverse, and any configured ridge.

    The effective weight $W_\text{eff}$ is the diagonal weight $W$, or $W F$ with $F$ the Pomme
    deprojector when the templates are combined with Pomme. The ridge uses the amplitude structure
    and scaling of the Gram factorization.

    The gap amplitudes have a bundle too: the gap basis $C$, the inverse of the diagonal of their
    white-noise Gram, and no ridge (see [`Tile.amplitudes`][furax.mapmaking._bucket.Tile.amplitudes]).
    """

    operator: AbstractLinearOperator
    gram_inverse: AbstractLinearOperator
    ridge: AbstractLinearOperator | None

    @classmethod
    def create(
        cls,
        operator: TemplateOperator,
        weight: AbstractLinearOperator,
        config: TemplatesConfig,
        *,
        pomme_tau: int | None = None,
    ) -> Self:
        r"""Pair a template operator $T$ with its Gram inverse given a weight $W$.

        Args:
            operator: The template operator.
            weight: The diagonal weight matrix.
            config: Supplies the Gram regularization and batch size.
            pomme_tau: Pomme interval length, when the templates are combined with Pomme; the
                Gram is then taken under the effective weight $W F$.
        """
        gram = template_gram(
            operator,
            weight,
            pomme_tau=pomme_tau,
            batch_size=config.gram_batch_size,
        )
        ginv, ridge = factor(gram, regularization=config.regularization)
        return cls(operator, ginv, ridge)


TemplateKind = Literal['templates', 'shared_templates']
"""A kind of template amplitudes solved for with the map: a key of the unknowns of the system."""

TEMPLATES: Final = 'templates'
"""The amplitudes of the explicit templates of each detector, among the unknowns of the system."""

SHARED_TEMPLATES: Final = 'shared_templates'
"""The amplitudes of the explicit templates the detectors of an observation share, among the
unknowns of the system."""

Holder = Literal['tile', 'observation']
"""Where amplitudes are held: in each detector tile, for those of its detectors, or once per
observation, for those its detectors share, their Gram and right-hand side summed over its tiles."""

TEMPLATE_KINDS: dict[TemplateKind, Holder] = {TEMPLATES: 'tile', SHARED_TEMPLATES: 'observation'}
"""The template amplitudes solved for with the map, and where they are held."""


def assemble_templates(
    data: Any,
    config: MapMakingConfig,
    model: TileModel,
    temperature: Float[Array, 'det samp'] | None = None,
) -> tuple[TemplateBundle | None, TemplateBundle | None, tuple[TemplateOperator, BlockGram] | None]:
    """Build one tile's templates.

    The implicit templates, and the explicit ones whose amplitudes are each detector's own, are
    factored here: the weight of the tile needs the Gram inverse of the former. The Gram of the
    templates the observation's detectors share is only assembled, the tile's share of a Gram
    summed over its tiles. The templates the detectors share are taken under the marginalized
    weight, those of each detector under `W`.

    Args:
        data: The fields read for the tile's detectors.
        config: The mapmaking configuration, whose templates are built.
        model: The tile's model.
        temperature: The I timestream, from which the T2P template is built; by default, the
            I stream of the sample data.

    Returns:
        The implicit templates, the explicit templates of each detector, and the operator of the
        templates the observation's detectors share with the tile's share of their Gram, each
        `None` if absent.
    """
    if (tcfg := config.templates) is None:
        raise ValueError('templates config required to build template operators')

    explicit_templates, implicit_templates = build_templates(
        tcfg, data, model.tod_format, temperature=temperature
    )

    # The Grams are taken under the weight of the system (see `deprojected_weight`), from
    # `model.W` and `tau`, when it is diagonal. A correlated weight couples samples, which the
    # Grams cannot take. The templates are then all explicit (see `MapMakingConfig`), so their
    # Grams only precondition the solve and set its ridge: those under the zero-lag white
    # weight serve.
    pomme_tau = config.pomme_tau
    gram_weight = model.W if config.binned else model.diag_W()

    implicit = None
    weight = gram_weight
    if implicit_templates:
        if not all(template.per_detector for template in implicit_templates.values()):
            raise NotImplementedError(
                'implicit templates need amplitudes of each detector alone: those shared '
                'by detectors would couple the tiles of an observation'
            )
        op = TemplateOperator(implicit_templates)
        implicit = TemplateBundle.create(op, model.W, tcfg, pomme_tau=pomme_tau)
        weight = MarginalizedWeightOperator.create(model.W, op, implicit.gram_inverse)

    def by_detectors(per_detector):
        chosen = {n: t for n, t in explicit_templates.items() if t.per_detector == per_detector}
        return TemplateOperator(chosen) if chosen else None

    templates = shared = None
    if (op := by_detectors(True)) is not None:
        templates = TemplateBundle.create(op, gram_weight, tcfg, pomme_tau=pomme_tau)
    if (op := by_detectors(False)) is not None:
        gram = template_gram(op, weight, pomme_tau=pomme_tau, batch_size=tcfg.gram_batch_size)
        shared = (op, gram)
    return implicit, templates, shared


def restrict_streams(
    data: dict[str, Any], tod: Stokes, stokes: ValidStokesLiteral
) -> tuple[dict[str, Any], Stokes]:
    """A tile's sample data, noise fits and TOD, restricted to the streams `stokes`.

    The reader may load more demodulated streams than the map has (see
    [`MapMakingConfig.read_stokes`][furax.mapmaking.config.MapMakingConfig.read_stokes]).
    """
    index = jnp.array([tod.stokes.index(s) for s in stokes])

    def select(x: Stokes) -> Stokes:
        return Stokes.class_for(stokes).from_array(x.data[index])

    data = {**data, ReaderField.SAMPLE_DATA: select(data[ReaderField.SAMPLE_DATA])}
    if (fits := data.get(ReaderField.NOISE_MODEL_FITS)) is not None:
        data[ReaderField.NOISE_MODEL_FITS] = fits[index]  # one row per stream
    return data, select(tod)
