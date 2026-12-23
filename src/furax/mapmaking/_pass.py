"""A pass over the data: what it computes on a tile and an observation, and how it is run.

A pass is described by a [`TilePass`][]: functions of one detector tile and of one observation,
which know nothing of how the run splits the data. [`BucketData.run`][] runs it over the
observations of a bucket, one tile per device at a time, and [`run_on_observation`][] on a single
observation read whole.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
from jaxtyping import PyTree

from furax.core import Policy, StackedEnsemble, lift, map_reduce

from ._reader import ObservationReader, tile_reads
from .layout import TileBucket, TilePlacement


class Contribution(NamedTuple):
    """What a tile gives to a pass: the field an output is in says how it combines over the tiles.

    Each field is a pytree of arrays, `None` if the pass has no such output.
    """

    total: PyTree[Any] = None
    """Summed over all the tiles."""
    summed: PyTree[Any] = None
    """Summed over the tiles of an observation."""
    common: PyTree[Any] = None
    """The same for every tile of an observation."""
    tile: PyTree[Any] = None
    """The tile's own. The arrays that do not depend on the tile are found and held once per
    observation, or once for the bucket."""


_REDUCTIONS = Contribution('sum', 'segment_sum', 'segment', 'auto')
"""How `map_reduce` combines each field, the segments being the observations."""


@dataclass(frozen=True)
class TilePass:
    """A computation over the data, as functions of one tile and of one observation."""

    kernel: Callable[..., Contribution]
    """From `(read, inputs, *shared)` to what the tile gives. `read` is the triple `(data, padding,
    use)`: the fields read for the detectors of the tile, their padding widths, and whether the
    tile contributes. `inputs` is the tile's entry of the results of an earlier pass, `None`
    without; `shared` is the same for every tile."""

    finish: Callable[[Any, Any], Any]
    """From the `summed` and `common` fields of an observation to its result. It is not called when
    the tiles give neither."""

    join: Callable[[Any, Any], Any]
    """From the `tile` field of a tile and the result of its observation to the tile's result. It
    is not called when the observations have none."""


class PassResult(NamedTuple):
    """The results of a pass.

    Those of a bucket are ensembles over its tiles, which can be the `inputs` of another pass over
    it. Those of a single observation are plain values.
    """

    total: Any
    """The sum over the tiles."""
    observation: Any
    """What [`TilePass.finish`][] gives for each observation; `None` if it was not called."""
    tiles: Any
    """What each tile gives, once joined with the result of its observation."""


@dataclass(frozen=True)
class BucketData:
    """The data of a bucket: its observations, read each time a pass is run over them."""

    bucket: TileBucket
    """How the observations are split into tiles and laid out over the devices."""
    reader: ObservationReader[Any]
    """The reader of the observations, in the order of their indices."""
    sample_rate: float | None
    """The sample rate of the run, in Hz: the lowest probed; `None` if none was."""
    placement: TilePlacement
    """The placement of the tiles on the devices."""
    prefetch: bool
    """Whether to read the next observations while the devices compute on the current ones."""

    def run(
        self, tile_pass: TilePass, *shared: Any, inputs: StackedEnsemble | None = None
    ) -> PassResult:
        """Run a pass over the tiles of the bucket.

        Each device evaluates one tile at a time. An observation is read once, when its first tile
        is, and held on the host until its last tile has been read, so only one observation per
        device is in memory at a time. The processes need not keep in step until the sum over the
        devices at the end. The results land sharded over the tiles and the observations.

        This method must run under `jax.set_mesh(placement.mesh)`.

        Args:
            tile_pass: The pass.
            *shared: The arguments its kernel receives whole for every tile.
            inputs: What its kernel receives for each tile: the `tiles` or the `observation` of an
                earlier pass over this bucket.
        """
        self.reader.reset_failures()  # fresh pass: drop failures recorded by any previous read
        members = tile_reads(self.bucket, self.reader, self.placement.axis, self.prefetch)
        if inputs is not None:
            members = members.zip(inputs.stacked, inputs.axes, inputs.strides)

        def kernel(member, *shared):
            read, entry = (member, None) if inputs is None else member
            return tile_pass.kernel(read, entry, *shared)

        outputs, resolved = map_reduce(kernel, members, _REDUCTIONS, *shared)
        # the kinds the leaves resolved to are their strides
        tiles = self._ensemble(outputs.tile, resolved.tile)
        if not jax.tree.leaves((outputs.summed, outputs.common)):
            return PassResult(outputs.total, None, tiles)
        observation = self._finish(tile_pass, outputs.summed, outputs.common)
        # structural if `join` is: the tiles then keep their leaves and strides
        return PassResult(outputs.total, observation, lift(tile_pass.join, tiles, observation))

    def _finish(self, tile_pass: TilePass, summed: Any, common: Any) -> StackedEnsemble:
        """The result of each observation, computed on the device that holds it.

        It is an ensemble over the tiles, each tile reading the entry of its observation.
        """
        segments = StackedEnsemble(
            self.bucket.n_segments, (summed, common), policy=Policy(axis=self.placement.axis)
        )
        results, kinds = map_reduce(lambda member: tile_pass.finish(*member), segments, 'auto')
        # stacked over the segments, a result is one per observation among the tiles; the shared
        # leaves, of kind None, stay None
        return self._ensemble(results, jax.tree.map(lambda _: 'segment', kinds))

    def _ensemble(self, stacked: Any, strides: Any) -> StackedEnsemble:
        """An ensemble over the tiles of the bucket."""
        return StackedEnsemble(
            self.bucket.n_tiles,
            stacked,
            strides,
            policy=Policy(axis=self.placement.axis),
            owner=self.placement.shard(self.bucket.owner),
            segments=self.bucket.n_segments,
        )


def run_on_observation(
    tile_pass: TilePass, read: tuple[Any, Any, Any], *shared: Any, inputs: Any = None
) -> PassResult:
    """Run a pass on one observation, its detectors in a single tile.

    Args:
        tile_pass: The pass.
        read: The observation, as [`ObservationReader.read`][] returns it.
        *shared: The shared arguments of the kernel.
        inputs: The result of an earlier pass on this observation.
    """
    output = tile_pass.kernel(read, inputs, *shared)
    if not jax.tree.leaves((output.summed, output.common)):
        return PassResult(output.total, None, output.tile)
    observation = tile_pass.finish(output.summed, output.common)
    return PassResult(output.total, observation, tile_pass.join(output.tile, observation))
