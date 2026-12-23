r"""A detector tile of an observation: the model of its TOD, its templates, and its operators.

The operators are those of the tile's block of the normal system: the joint operator $J_t$ from
the unknowns to the TOD, the weight $W'_t$, and their products.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Final, Literal, Self

import jax
import jax.numpy as jnp
from fastquat import Quaternion
from jax.tree_util import register_dataclass
from jaxtyping import Array, Bool, PyTree

from furax import (
    AbstractLinearOperator,
    IdentityOperator,
    MaskOperator,
    SymmetricBandToeplitzOperator,
    tree,
)
from furax.core import BlockRowOperator
from furax.obs import TODFormat
from furax.obs.landscapes import LocalStokesLandscape, StokesLandscape
from furax.obs.pointing import PointingOperator
from furax.obs.stokes import Stokes, ValidStokesLiteral

from ._gaps import GapBasisOperator, gap_amplitude_counts, gap_preconditioner, knot_spacing
from ._injection import unpadded
from ._observation import ReaderField, real_extent
from ._tile_noise import tile_noise_model
from .acquisition import _acquisition_factors
from .config import GapTreatment, MapMakingConfig, NoiseSource, TemplatesConfig, WeightingMode
from .noise import NoiseModel, toeplitz_inverse_covariance
from .templates import TemplateOperator, build_templates
from .templates.gram import BlockGram, factor, template_gram
from .templates.pomme import PommeProjectionOperator
from .weight import MarginalizedWeightOperator, NestedWeightOperator, WeightOperator

AmplitudeKind = Literal['templates', 'shared_templates', 'gaps']
"""A kind of amplitudes solved for with the map: a key of the unknowns besides the `'map'`."""

TEMPLATES: Final = 'templates'
"""The amplitudes of the explicit templates of each detector."""

SHARED_TEMPLATES: Final = 'shared_templates'
"""The amplitudes of the explicit templates the detectors of an observation share."""

GAPS: Final = 'gaps'
"""The gap amplitudes of each detector."""

AMPLITUDE_STRIDES: Final[dict[AmplitudeKind, Literal[1, 'segment']]] = {
    TEMPLATES: 1,
    SHARED_TEMPLATES: 'segment',
    GAPS: 1,
}
"""How the tiles hold each kind of amplitudes: per tile (stride 1), or per observation
(`'segment'`)."""

DROP_REASONS: Final = ('over_flagged', 'over_gap_budget')
"""Why a detector is dropped: for having too many of its samples flagged, or for needing more gap
amplitudes than its buffers hold."""


@register_dataclass
@dataclass(frozen=True)
class AmplitudeBlock:
    r"""A kind of amplitudes of a tile: their operator, the inverse of their Gram, and its ridge.

    The Gram of the templates is under the weight of the tile, or its white part if the weight is
    correlated. That of the gap amplitudes is the diagonal of their white-noise Gram.
    """

    operator: AbstractLinearOperator
    """The operator $T$ from the amplitudes to the TOD."""
    gram_inverse: AbstractLinearOperator | None
    """The inverse of their Gram $T^\top W T$; `None` until it is factored."""
    ridge: AbstractLinearOperator | None
    """The ridge the Gram was factored with, a term of the system; `None` without
    regularization."""

    @classmethod
    def create(
        cls,
        operator: TemplateOperator,
        weight: AbstractLinearOperator,
        config: TemplatesConfig,
        *,
        pomme_tau: int | None = None,
    ) -> Self:
        r"""The block of the templates `operator`, their Gram under `weight` factored.

        Args:
            operator: The template operator $T$.
            weight: The weight $W$ the Gram $T^\top W T$ is taken under.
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


@register_dataclass
@dataclass(frozen=True)
class Tile:
    """A detector tile of an observation: the model of its TOD, and its templates.

    The templates are partitioned by their `explicit` config flag: the amplitudes of the implicit
    ones are marginalized in the weight, those of the explicit ones solved for with the map.
    """

    R: AbstractLinearOperator
    """The response $R$ of the detectors, from the TOD the pointing gives to theirs."""

    P: PointingOperator
    """The pointing $P$, from the sky to the TOD; the acquisition is $H = R P$."""

    W: AbstractLinearOperator
    """The weight $W$: the inverse noise, with the mask $M$ of the good samples. With explicit gaps,
    it is the inverse noise $N^{-1}$ unmasked: the gap amplitudes stand for the flagged samples."""

    F: AbstractLinearOperator
    """The Pomme deprojector $F$; the identity without Pomme."""

    noise_model: PyTree[NoiseModel]
    """The noise model of the TOD."""

    sample_rate: Array
    """The sample rate of the TOD."""

    dropped: dict[str, Bool[Array, ' det']]
    """Per detector, whether it is dropped, by reason (see `DROP_REASONS`)."""

    implicit: AmplitudeBlock | None = None
    """The implicit templates, whose amplitudes are each detector's own, marginalized."""

    explicit: dict[AmplitudeKind, AmplitudeBlock] = field(default_factory=dict)
    """What is solved for with the map, by the kind of its amplitudes: the explicit templates and
    the explicit gaps, only the kinds the tile has."""

    @classmethod
    def create(
        cls,
        data: Any,
        padding: Any,
        config: MapMakingConfig,
        landscape: StokesLandscape,
        use: Bool[Array, ''],
        gap_budget: int,
        nominal_rate: float | None,
    ) -> Self:
        """The tile of the fields read for its detectors, without templates.

        Args:
            data: The fields read for the tile's detectors.
            padding: Their padding widths.
            config: The mapmaking configuration.
            landscape: The landscape of the maps.
            use: Whether the tile contributes; if not, all its samples are masked, and none of its
                detectors is dropped.
            gap_budget: The most amplitudes the gaps of a detector can have when they are explicit;
                a detector needing more is dropped.
            nominal_rate: The sample rate, in Hz, that sets the knot spacing of explicit gaps.
        """
        R, P = acquisition_factors(data, config, landscape)
        tod_format = _tod_format(R.out_structure)
        mask = _sample_mask(data, config) & use
        _, n_samples = real_extent(padding, mask.shape)
        over_flagged = _over_flagged(mask, padding, use, config)
        over_gap_budget = jnp.zeros_like(over_flagged)
        explicit_gaps = config.gap_treatment == GapTreatment.EXPLICIT
        spacing = 1
        if explicit_gaps:
            assert nominal_rate is not None  # checked when the run is planned
            spacing = knot_spacing(config.gaps.explicit.resolution, nominal_rate)
            # a detector already dropped for its flags is not counted against the budget
            counts = gap_amplitude_counts(mask & ~over_flagged[:, None], n_samples, spacing)
            over_gap_budget = ~over_flagged & (counts > gap_budget)
        kept = ~(over_flagged | over_gap_budget)
        # a per-sample mask (det, samp) broadcasts right-aligned over the leading Stokes axis of a
        # demodulated TOD (stokes, det, samp)
        M = MaskOperator.from_boolean_mask(mask & kept[:, None], in_structure=tod_format.structure)
        noise_model, sample_rate = tile_noise_model(data, config, tod_format, n_samples, mask, kept)
        white = noise_model.white().inverse_covariance(tod_format.structure, sample_rate)
        W = _weight_operator(noise_model, white, M, config, sample_rate)
        F = (
            PommeProjectionOperator(config.pomme_tau, in_structure=tod_format.structure)
            if config.pomme_tau is not None
            else IdentityOperator(in_structure=tod_format.structure)
        )
        explicit: dict[AmplitudeKind, AmplitudeBlock] = {}
        if explicit_gaps:
            C = GapBasisOperator.create(M, n_samples, spacing, gap_budget)
            explicit[GAPS] = AmplitudeBlock(C, gap_preconditioner(C, white), None)
        dropped = {'over_flagged': over_flagged, 'over_gap_budget': over_gap_budget}
        return cls(R, P, W, F, noise_model, sample_rate, dropped, explicit=explicit)

    def with_templates(self, data: Any, config: MapMakingConfig) -> tuple[Self, BlockGram | None]:
        """The tile with the templates `config` enables, built from its fields.

        The Grams of the implicit templates, and of the explicit ones of each detector, are
        factored. That of the templates the detectors of the observation share needs all its tiles:
        the tile holds these templates without its inverse, and its share of the Gram is returned,
        `None` without them. It is taken under the weight with the implicit templates marginalized.

        Args:
            data: The fields read for the tile's detectors.
            config: The mapmaking configuration.
        """
        if config.templates is None or config.templates.empty:
            return self, None
        tcfg, pomme_tau = config.templates, config.pomme_tau
        explicit_templates, implicit_templates = build_templates(tcfg, data, self.tod_format)

        # The Grams need a weight that does not couple samples: the white weight, the same as `W`
        # when that is diagonal. Under a correlated weight, the templates are all explicit (see
        # `MapMakingConfig`), so their Grams only precondition the solve and set its ridge.
        white_weight = self.white_weight()
        implicit = None
        shared_weight: AbstractLinearOperator = white_weight
        if implicit_templates:
            if not all(template.per_detector for template in implicit_templates.values()):
                raise NotImplementedError(
                    'implicit templates need amplitudes of each detector alone: those shared '
                    'by detectors would couple the tiles of an observation'
                )
            op = TemplateOperator(implicit_templates)
            implicit = AmplitudeBlock.create(op, self.W, tcfg, pomme_tau=pomme_tau)
            assert implicit.gram_inverse is not None  # set by `create`
            shared_weight = MarginalizedWeightOperator.create(self.W, op, implicit.gram_inverse)

        explicit = dict(self.explicit)
        shared_gram = None
        own = {n: t for n, t in explicit_templates.items() if t.per_detector}
        shared = {n: t for n, t in explicit_templates.items() if not t.per_detector}
        if own:
            op = TemplateOperator(own)
            explicit[TEMPLATES] = AmplitudeBlock.create(op, white_weight, tcfg, pomme_tau=pomme_tau)
        if shared:
            op = TemplateOperator(shared)
            shared_gram = template_gram(
                op, shared_weight, pomme_tau=pomme_tau, batch_size=tcfg.gram_batch_size
            )
            explicit[SHARED_TEMPLATES] = AmplitudeBlock(op, None, None)
        return replace(self, implicit=implicit, explicit=explicit), shared_gram

    @staticmethod
    def required_reader_fields(config: MapMakingConfig) -> set[str]:
        """The reader fields [`create`][furax.mapmaking._tile.Tile.create] needs."""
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
                fields.update(
                    {ReaderField.SAMPLE_DATA, ReaderField.HWP_ANGLES, ReaderField.FREQUENCY_CUTOFF}
                )
            else:
                fields.add(ReaderField.NOISE_MODEL_FITS)
        return fields

    def selected(self, pixels: LocalStokesLandscape) -> Self:
        r"""The tile whose map is that of the selected `pixels`: its acquisition is $H_t S^\top$.

        Its pointing reads and bins those pixels alone, so that no map of the full sky is made in
        the normal system.
        """
        return replace(self, P=self.P.with_landscape(pixels))

    def joint(self) -> AbstractLinearOperator:
        r"""The joint operator $J_t$, from the unknowns to the TOD.

        The unknowns are a dictionary of the `'map'` and of the amplitudes of each kind the tile
        has (see [`kinds`][furax.mapmaking._tile.Tile.kinds]): $J_t = [H_t, T_t, T_{s,t}]$. With
        explicit gaps, whose amplitudes stand for the flagged samples, the other blocks are masked:
        $J_t = [M_t H_t, M_t T_t, M_t T_{s,t}, C_t]$. Its weight in the normal system is
        [`system_weight`][furax.mapmaking._tile.Tile.system_weight].
        """
        blocks = {'map': self.H} | {k: block.operator for k, block in self.explicit.items()}
        if GAPS in blocks:
            blocks = {k: block if k == GAPS else self.M @ block for k, block in blocks.items()}
        return BlockRowOperator(blocks)

    def system_weight(self) -> AbstractLinearOperator:
        r"""The weight $W'_t$ of the tile in the normal system.

        It is $W F$, with $F$ the Pomme deprojector. With implicit templates $T$, their
        amplitudes are marginalized: $W' = W F - W F T G^{-1} T^\top W F$, with $G^{-1}$ the
        inverse of their Gram (see
        [`MarginalizedWeightOperator`][furax.mapmaking.weight.MarginalizedWeightOperator]).
        """
        weight = (self.W @ self.F).reduce()
        if self.implicit is None:
            return weight
        implicit = self.implicit
        assert implicit.gram_inverse is not None  # implicit templates are factored per tile
        return MarginalizedWeightOperator.create(weight, implicit.operator, implicit.gram_inverse)

    @property
    def H(self) -> AbstractLinearOperator:
        """The acquisition operator $H$, from the sky to the TOD."""
        return self.R @ self.P

    def masked_acquisition(self) -> AbstractLinearOperator:
        """$M_t H_t$: from a sky on the full grid to the good samples of the TOD it gives."""
        return self.M @ self.H

    def map_block(self) -> AbstractLinearOperator:
        r"""The map block $H_t^\top W_t F_t H_t$, with $W_t$ the white weight of the tile.

        The implicit templates are left out. Under a diagonal weight, the white weight is that of
        the system.
        """
        return self.H.T @ (self.white_weight() @ self.F).reduce() @ self.H

    @property
    def kinds(self) -> tuple[AmplitudeKind, ...]:
        """The kinds of amplitudes the tile has, each a key of the unknowns besides the `'map'`."""
        return tuple(kind for kind in AMPLITUDE_STRIDES if kind in self.explicit)

    def white_weight(self) -> WeightOperator:
        """The weight of the tile under the white part of its noise, with its mask."""
        white = self.noise_model.white()
        inv = white.inverse_covariance(self.tod_format.structure, self.sample_rate)
        return WeightOperator.create(inv, self.M)

    @property
    def tod_format(self) -> TODFormat:
        """The format of the tile's TOD."""
        return _tod_format(self.R.out_structure)

    @property
    def M(self) -> MaskOperator:
        """The mask $M$ of the good samples."""
        if (gaps := self.explicit.get(GAPS)) is not None:
            assert isinstance(gaps.operator, GapBasisOperator)
            return gaps.operator.mask
        assert isinstance(self.W, WeightOperator | NestedWeightOperator)
        return self.W.mask


def acquisition_factors(
    data: Any, config: MapMakingConfig, landscape: StokesLandscape
) -> tuple[AbstractLinearOperator, PointingOperator]:
    """The response $R$ and pointing $P$ of the acquisition $H = R P$ of a tile."""
    return _acquisition_factors(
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


def restrict_streams(data: dict[str, Any], stokes: ValidStokesLiteral) -> dict[str, Any]:
    """The fields read for a tile, its sample data and noise fits restricted to the streams `stokes`.

    The reader may load more demodulated streams than the map has (see
    [`MapMakingConfig.read_stokes`][furax.mapmaking.config.MapMakingConfig.read_stokes]).
    """
    tod = data[ReaderField.SAMPLE_DATA]
    index = jnp.array([tod.stokes.index(s) for s in stokes])
    restricted = Stokes.class_for(stokes).from_array(tod.data[index])
    data = {**data, ReaderField.SAMPLE_DATA: restricted}
    if (fits := data.get(ReaderField.NOISE_MODEL_FITS)) is not None:
        data[ReaderField.NOISE_MODEL_FITS] = fits[index]  # one row per stream
    return data


def _tod_format(structure: PyTree[jax.ShapeDtypeStruct]) -> TODFormat:
    """The format of a TOD of structure `structure`."""
    if isinstance(structure, Stokes):
        return TODFormat(structure.shape, structure.dtype, structure.stokes)
    return TODFormat(structure.shape, structure.dtype)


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


def _weight_operator(
    noise_model: PyTree[NoiseModel],
    white: AbstractLinearOperator,
    M: MaskOperator,
    config: MapMakingConfig,
    sample_rate: Array,
) -> AbstractLinearOperator:
    """The weight of a tile: its inverse noise covariance, diagonal or banded, with its mask.

    `white` is the inverse covariance of the white part of the noise. With explicit gaps, the
    weight is not masked.
    """
    if config.weighting.diagonal_matrix:
        Ninv = white
    else:
        Ninv = toeplitz_inverse_covariance(
            noise_model, white.in_structure, sample_rate, config.weighting.correlation_length
        )
    if config.gap_treatment == GapTreatment.NESTED:
        # Nested treatment => correlated weight (Toeplitz)
        assert isinstance(Ninv, SymmetricBandToeplitzOperator)
        return NestedWeightOperator.create(Ninv, M, config.gaps.nested, white)
    if config.gap_treatment == GapTreatment.EXPLICIT:
        return Ninv
    # Plain masked weight (exact with diagonal W)
    return WeightOperator.create(Ninv, M)


def _over_flagged(
    mask: Bool[Array, 'det samp'],
    padding: Any,
    use: Bool[Array, ''],
    config: MapMakingConfig,
) -> Bool[Array, ' det']:
    """The detectors dropped for having too many of their samples flagged.

    The samples and the detectors that pad the observation do not count. A tile that is not used
    drops none: its samples are all flagged.
    """
    _, n_samples = real_extent(padding, mask.shape)
    flagged = jnp.sum(~mask & unpadded(padding, mask.shape), axis=-1)
    return use & (flagged > config.gaps.max_flagged_fraction * n_samples)
