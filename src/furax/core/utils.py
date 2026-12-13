import dataclasses
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, TypeVar

import jax.numpy as jnp
from jax._src.tree_util import GetAttrKey, register_pytree_with_keys
from jaxtyping import Array, ArrayLike, Float, Int

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

T = TypeVar('T')


class DefaultIdentityDict(dict[T, T]):
    """A dict whose default factory is the identity.

    Examples:
        >>> d = DefaultIdentityDict({'a': 'b'})
        >>> d['c']
        'c'
    """

    def __getitem__(self, key: T) -> T:
        try:
            return super().__getitem__(key)
        except KeyError:
            return key


def register_dataclass_with_keys[T: DataclassInstance](cls: type[T]) -> type[T]:
    """Register a dataclass as a pytree node, bypassing __init__ during unflatten.

    The motivation to reimplement jax.tree_util.register_dataclass comes from the fact that it does not handle
    dataclasses with an __init__ constructor that does not match the fields of the dataclass.
    """
    fields = dataclasses.fields(cls)
    data_fields = tuple(f.name for f in fields if not f.metadata.get('static', False))
    meta_fields = tuple(f.name for f in fields if f.metadata.get('static', False))

    def flatten_with_keys(obj: T) -> tuple[list[tuple[GetAttrKey, Any]], tuple[Any, ...]]:
        data = [(GetAttrKey(name), getattr(obj, name)) for name in data_fields]
        meta = tuple(getattr(obj, name) for name in meta_fields)
        return data, meta

    def unflatten(meta: tuple[Any, ...], data: Iterable[Any]) -> T:
        obj = object.__new__(cls)
        for name, value in zip(data_fields, data):
            object.__setattr__(obj, name, value)
        for name, value in zip(meta_fields, meta):
            object.__setattr__(obj, name, value)
        return obj

    def flatten(obj: T) -> tuple[list[Any], tuple[Any, ...]]:
        data = [getattr(obj, name) for name in data_fields]
        meta = tuple(getattr(obj, name) for name in meta_fields)
        return data, meta

    register_pytree_with_keys(cls, flatten_with_keys, unflatten, flatten)
    return cls


def rfft_folds(
    n_samples: Int[ArrayLike, ''], n_frequencies: int
) -> Float[Array, ' {n_frequencies}']:
    r"""How many times each of the first `n_frequencies` rfft coefficients of a real signal counts.

    The zero and Nyquist frequencies count once, the others twice: with these weights $w_f$, the
    inner product of two real signals of $n$ samples is
    $\frac1n \sum_f w_f \, \mathrm{Re}(\bar{\hat x}_f \hat y_f)$. The number of samples
    may be known at run time only.
    """
    f = jnp.arange(n_frequencies)
    return jnp.where((f == 0) | (2 * f == n_samples), 1.0, 2.0)
