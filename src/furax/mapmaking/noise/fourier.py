"""Exact operators of the noise models that are constant in frequency bins."""

import jax
from jaxtyping import PyTree

from furax.core import LowRankFourierOperator

from .binned import BinnedNoiseModel, _fourier_operator
from .lowrank import LowRankNoiseModel


def fourier_covariance(
    model: BinnedNoiseModel | LowRankNoiseModel,
    in_structure: PyTree[jax.ShapeDtypeStruct],
    sample_rate: float,
) -> LowRankFourierOperator:
    r"""The covariance $N = D + V G V^\dagger$ of `model` in each frequency bin, periodic over the TOD.

    The covariance is exact: its operator is diagonal in Fourier space, with the low-rank coupling
    of the channels of a [`LowRankNoiseModel`][furax.mapmaking.noise.LowRankNoiseModel]. A
    [`BinnedNoiseModel`][furax.mapmaking.noise.BinnedNoiseModel] couples no channels.

    Args:
        model: The noise model.
        in_structure: The structure of the TOD.
        sample_rate: The sample rate of the TOD, in Hz. It places the bins, so it must be concrete.
    """
    if isinstance(model, LowRankNoiseModel):
        modes, core = model.modes, model.core
    else:
        modes = core = None
    return _fourier_operator(model.diagonal, modes, core, model.edges, sample_rate, in_structure)


def fourier_inverse_covariance(
    model: BinnedNoiseModel | LowRankNoiseModel,
    in_structure: PyTree[jax.ShapeDtypeStruct],
    sample_rate: float,
) -> LowRankFourierOperator:
    """The inverse covariance $N^{-1}$ of `model`, exactly, periodic over the TOD.

    It is the inverse of [`fourier_covariance`][], from the Woodbury identity in each bin.

    Args:
        model: The noise model.
        in_structure: The structure of the TOD.
        sample_rate: The sample rate of the TOD, in Hz. It places the bins, so it must be concrete.
    """
    if isinstance(model, BinnedNoiseModel):
        # no modes: the inverse of each bin is that of its diagonal
        diagonal = model.diagonal
        return _fourier_operator(
            diagonal, None, None, model.edges, sample_rate, in_structure, inverse=True
        )
    return fourier_covariance(model, in_structure, sample_rate).inverse()
