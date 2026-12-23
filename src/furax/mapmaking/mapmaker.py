import logging
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.experimental import multihost_utils as mhu
from jaxtyping import Array, Bool, Float, Integer

import furax.linalg
from furax.obs.landscapes import (
    HealpixLandscape,
    LocalStokesLandscape,
    StokesLandscape,
    WCSLandscape,
)
from furax.obs.stokes import StokesType

from . import _report
from ._bucket import block_jacobi
from ._dataset import Dataset
from ._injection import load_sky
from ._landscape import explicit_wcs_geometry, scan_wcs_footprint
from ._model import build_model
from ._observation import AbstractLazyObservation
from ._provenance import provenance
from ._solve import MapMakingSystem
from .config import InjectionMode, MapMakingConfig
from .layout import TileLayout
from .results import CONFIG_FILE, PROVENANCE_FILE, MapMakingResults, write_json

logger = logging.getLogger(__name__)


class MultiObservationMapMaker:
    """Maps observations together under one configuration.

    A mapmaker is defined by its configuration alone: the same instance can make maps of
    different datasets through successive calls of [`run`][furax.mapmaking.MultiObservationMapMaker.run]
    or [`make_maps`][furax.mapmaking.MultiObservationMapMaker.make_maps].

    Examples:
        >>> maker = MultiObservationMapMaker(config)
        >>> maker.run(observations, 'maps/season1')
        >>> maker.run(other_observations, 'maps/season2')
    """

    def __init__(self, config: MapMakingConfig | None = None) -> None:
        self.config = config or MapMakingConfig()

    def run[T](
        self,
        observations: Sequence[AbstractLazyObservation[T]],
        out_dir: str | Path,
        resume: bool = False,
    ) -> MapMakingResults:
        """Maps the observations and returns the results after saving them to the given directory.

        The configuration and the provenance are written to `out_dir` before the maps are
        computed.

        Args:
            observations: The observations to map together.
            out_dir: Directory of the products, and of the checkpoints of the solves.
            resume: Resume the solves from the checkpoints in `out_dir`, if any.
        """
        # Rank 0 alone saves the configuration and run provenance (versions etc.)
        is_writer = jax.process_index() == 0
        out_dir = Path(out_dir).resolve()
        if is_writer:
            out_dir.mkdir(parents=True, exist_ok=True)
            self.config.dump_yaml(out_dir / CONFIG_FILE)
            write_json(out_dir / PROVENANCE_FILE, provenance())
            logger.info(f'Saved mapmaking configuration and provenance to {out_dir}')

        prepared = self.prepare(observations)
        prepared.data.log_layout()
        results = prepared.make_maps(checkpoint_dir=out_dir, resume=resume)

        # Rank 0 saves the replicated outputs
        if is_writer:
            results.save(out_dir)
            logger.info(f'Saved results to {out_dir}')

        # Barrier so other ranks don't race ahead while rank 0 is still writing.
        mhu.sync_global_devices('mapmaker.run.save_done')

        return results

    def make_maps[T](
        self,
        observations: Sequence[AbstractLazyObservation[T]],
        checkpoint_dir: str | Path | None = None,
        resume: bool = False,
    ) -> MapMakingResults:
        """Computes the maps and other products of the observations, without saving them.

        See [`MapMakingRun.make_maps`][furax.mapmaking.MapMakingRun.make_maps] for the arguments.
        """
        return self.prepare(observations).make_maps(checkpoint_dir, resume)

    def prepare[T](self, observations: Sequence[AbstractLazyObservation[T]]) -> 'MapMakingRun[T]':
        """Probes the observations and lays them out over the devices, ready to be mapped."""
        return MapMakingRun(observations, self.config)


class MapMakingRun[T]:
    """One dataset under one configuration: probed, laid out over the devices, ready to solve.

    Built by [`MultiObservationMapMaker.prepare`][furax.mapmaking.MultiObservationMapMaker.prepare].
    """

    def __init__(
        self,
        observations: Sequence[AbstractLazyObservation[T]],
        config: MapMakingConfig,
    ) -> None:
        self.observations = observations
        self.config = config
        # Build the landscape, plan and readers up front, outside a mesh context
        self.landscape = self.build_landscape()
        self.data = Dataset.create(observations, config)

    def make_maps(
        self, checkpoint_dir: str | Path | None = None, resume: bool = False
    ) -> MapMakingResults:
        """Computes the mapmaker results (maps and other products).

        Args:
            checkpoint_dir: Directory where the CG solves save their iterate every
                [`SolverConfig.checkpoint_every`][furax.mapmaking.config.SolverConfig.checkpoint_every]
                steps. A solve that converges deletes its checkpoint; one that runs out of steps
                saves its last iterate, to be resumed with more steps.
            resume: Start the solves from the checkpoints in `checkpoint_dir`, if any. A checkpoint
                of a system of other shapes, e.g. from other observations, is ignored.
        """
        config, data = self.config, self.data
        # Loaded before the pass over the data, so that a bad injection fails early
        scanned_sky, response_sky = self._load_injected_sky()

        with jax.set_mesh(data.placement.mesh):
            start = time.perf_counter()
            model = build_model(data.buckets, config, self.landscape, scanned_sky)
            jax.block_until_ready((model.tiles, model.hit_map, model.rhs))
            logger.info(f'Finished the pass over the data in {time.perf_counter() - start:.0f} s')
            observations, detectors = _report.tables(data, model.tiles, config)

            BJ = block_jacobi(model.tiles)
            icov = BJ.blocks.block_until_ready()
            logger.info('Computed the block-Jacobi preconditioner')
            valid_pixels = select_pixels(model.hit_map, icov, config)
            pixels = LocalStokesLandscape.from_boolean_mask(self.landscape, valid_pixels)
            n_observed = jnp.sum(model.hit_map > 0)
            logger.info(
                f'Selected {pixels.nlocal} pixels ({n_observed} seen, {valid_pixels.size} total)'
            )

            system = MapMakingSystem.create(model.tiles, model.rhs, pixels, BJ, response_sky)
            # any tile, for the structure of the templates: the tiles on the full sky are not held
            # through the solve, as a precomputed pointing is stored again on the selected pixels
            tile = model.tiles[0].template
            model = replace(model, tiles=[])
            if (two_level := config.solver.two_level) is not None:
                system = system.deflate(two_level)
            solved = system.solve(
                config.solver,
                data.placement,
                None if checkpoint_dir is None else Path(checkpoint_dir),
                resume,
            )
            amplitudes = _report.template_amplitudes(tile, solved.x, data.placement)

        injected = solved.injected_sky
        # Built only now, so that their copies are not held through the solve
        return MapMakingResults(
            map=pixels.promote(solved.x['map']),  # all sky pixels, zero where not estimated
            icov=jnp.moveaxis(icov, [-2, -1], [0, 1]),  # (*pixels, ns, ns) → (ns, ns, *pixels)
            hit_map=jnp.where(valid_pixels, model.hit_map, 0),  # excluded pixels have zero hits
            solver_stats=solved.solver_stats,
            landscape=self.landscape,
            template_amplitudes=amplitudes or None,
            injected_map=None if injected is None else pixels.promote(injected),
            observations=observations,
            detectors=detectors,
        )

    def build_landscape(self) -> StokesLandscape:
        """Build the sky grid a run solves on.

        The grid comes from the config alone for HEALPix and for a WCS with an explicit geometry. For
        a WCS without one, the observations are scanned for their combined footprint.
        """
        landscape = self.config.landscape
        stokes, dtype = landscape.stokes, self.config.dtype
        if (hp := landscape.healpix) is not None:
            return HealpixLandscape(
                nside=hp.nside,
                stokes=stokes,
                dtype=dtype,
                nested=hp.ordering == 'nest',
            )
        assert landscape.wcs is not None  # LandscapeConfig sets exactly one of healpix and wcs
        if landscape.wcs.has_geometry:
            shape, wcs = explicit_wcs_geometry(landscape.wcs)
        else:
            shape, wcs = scan_wcs_footprint(self.observations, landscape.wcs)
        return WCSLandscape.from_wcs(shape, wcs, stokes, dtype)

    @property
    def layout(self) -> TileLayout:
        """How the observations are bucketed, split into tiles and laid out over the devices."""
        return self.data.plan.layout

    def _load_injected_sky(self) -> tuple[StokesType | None, StokesType | None]:
        """Load the simulated sky, if one is injected: as the one scanned, or the one solved for.

        A sky scanned into the TOD has the Stokes components that are read; one solved for as a
        response, those of the map.
        """
        if (injection := self.config.injection) is None:
            return None, None
        if injection.mode == InjectionMode.RESPONSE:
            return None, load_sky(injection, self.landscape)
        return load_sky(injection, self.landscape.with_stokes(self.config.read_stokes)), None


def select_pixels(
    hits: Integer[Array, ' *pixels'],
    weights: Float[Array, '*pixels stokes stokes'],
    config: MapMakingConfig,
) -> Bool[Array, ' *pixels']:
    """The pixels to estimate, by the hit and condition number cuts of the configuration."""
    # Cut pixels with low number of samples
    hits_quantile = jnp.quantile(hits[hits > 0], q=0.95)
    valid = hits > config.hits_cut * hits_quantile

    if config.cond_cut > 0:
        eigs = furax.linalg.eigvalsh(weights)
        valid = jnp.logical_and(valid, eigs[..., 0] > config.cond_cut * eigs[..., -1])

    return valid
