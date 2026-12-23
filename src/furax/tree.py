import itertools
import operator
from collections.abc import Callable, Sequence
from functools import partial
from math import prod
from typing import Any, Literal

import jax
import numpy as np
from jax import Array
from jax import numpy as jnp
from jax.core import Tracer
from jax.sharding import AbstractMesh, NamedSharding
from jax.tree_util import PyTreeDef
from jaxtyping import Key, Num, PyTree, ScalarLike

from furax.exceptions import StructureError

__all__ = [
    'as_promoted_dtype',
    'as_structure',
    'full_like',
    'normal_like',
    'nbytes',
    'size',
    'ones_like',
    'zeros_like',
    'is_leaf',
    'is_array',
    'partition',
    'combine',
    'add',
    'sub',
    'mul',
    'truediv',
    'power',
    'dot',
    'norm',
    'matvec',
    'vecmat',
    'matmat',
    'stack',
    'unstack',
    'ravel',
    'unravel',
    'stacked_zeros_like',
    'stacked_get',
    'stacked_set',
    'stacked_map',
    'stacked_combine',
    'stacked_dot',
    'stacked_gram',
]


type ArrayPyTree = PyTree[Num[Array, '...']] | PyTree[jax.ShapeDtypeStruct]


def as_promoted_dtype[P: ArrayPyTree](x: P) -> P:
    """Promotes the data type of the leaves of a pytree to a common data type.

    Args:
        x: The pytree to promote.

    Examples:
        >>> as_promoted_dtype({'a': jnp.ones(2, jnp.float16), 'b': jnp.ones(2, jnp.float32)})
        {'a': Array([1., 1.], dtype=float32), 'b': Array([1., 1.], dtype=float32)}
    """
    leaves = jax.tree.leaves(x)
    promoted_dtype = jnp.result_type(*leaves)
    result: P = jax.tree.map(
        lambda leaf: (
            jax.ShapeDtypeStruct(leaf.shape, promoted_dtype)
            if isinstance(leaf, jax.ShapeDtypeStruct)
            else jnp.astype(leaf, promoted_dtype)
        ),
        x,
    )
    return result


def as_structure[P: ArrayPyTree](x: P) -> P:
    """Returns the pytree of ShapedDtypeStruct leaves associated with x.

    Args:
        x: The pytree whose structure will be returned.

    Examples:
        >>> as_structure(jnp.ones(10))
        ShapeDtypeStruct(shape=(10,), dtype=float32)

        >>> as_structure({'a': [jnp.zeros((2, 3)), jnp.array(2)]})
        {'a': [ShapeDtypeStruct(shape=(2, 3), dtype=float32),
        ShapeDtypeStruct(shape=(), dtype=int32, weak_type=True)]}
    """
    result: P = jax.eval_shape(lambda _: _, x)
    return result


def nbytes[P: ArrayPyTree](x: P) -> int:
    """Returns the total byte size of a pytree.

    Args:
        x: The pytree of array-like leaves (or ``ShapeDtypeStruct`` leaves), whose total byte
            size will be computed.

    Examples:
        >>> nbytes(jnp.ones(10))
        40

        >>> nbytes({'a': [jnp.zeros((2, 3)), jnp.array(2)]})
        28
    """
    # Cast each dim to a Python int before prod: some callers' shapes carry fixed-width numpy
    # int32 (e.g. from np.unique-derived probe shapes), which silently overflows on large arrays
    # instead of promoting to Python's arbitrary-precision int.
    sizes = jax.tree.map(lambda leaf: leaf.dtype.itemsize * prod(int(d) for d in leaf.shape), x)
    return sum(jax.tree.leaves(sizes))


def size[P: ArrayPyTree](x: P) -> int:
    """Returns the total number of elements of the leaves of a pytree.

    Args:
        x: The pytree of array-like leaves (or ``ShapeDtypeStruct`` leaves), whose elements will
            be counted.

    Examples:
        >>> size(jnp.ones(10))
        10

        >>> size({'a': [jnp.zeros((2, 3)), jnp.array(2)]})
        7
    """
    return sum(prod(int(d) for d in leaf.shape) for leaf in jax.tree.leaves(x))


def empty_like[P: ArrayPyTree](x: P) -> P:
    """Returns a pytree of uninitialized arrays with the same structure as x.

    Args:
        x: The pytree of array-like leaves with ``shape`` and ``dtype`` attributes, whose structure
            will be used to construct the output pytree.

    Examples:
        >>> empty_like({'a': jax.ShapeDtypeStruct((2,), jnp.int32)}).keys()
        dict_keys(['a'])
    """
    result: P = jax.tree.map(lambda leaf: jnp.empty_like(leaf), x)
    return result


def zeros_like[P: ArrayPyTree](x: P) -> P:
    """Returns a pytrees of zeros with the same structure as x.

    Args:
        x: The pytree of array-like leaves with ``shape`` and ``dtype`` attributes, whose structure
            will be used to construct the output pytree of zeros.

    Examples:
        >>> zeros_like({'a': jnp.ones(2, dtype=jnp.int32)})
        {'a': Array([0, 0], dtype=int32)}

        >>> zeros_like({'a': jax.ShapeDtypeStruct((2,), jnp.int32)})
        {'a': Array([0, 0], dtype=int32)}
    """
    return full_like(x, 0)


def ones_like[P: ArrayPyTree](x: P) -> P:
    """Returns a pytrees of ones with the same structure as x.

    Args:
        x: The pytree of array-like leaves with ``shape`` and ``dtype`` attributes, whose structure
            will be used to construct the output pytree of ones.

    Examples:
        >>> ones_like({'a': jnp.zeros(2, dtype=jnp.int32)})
        {'a': Array([1, 1], dtype=int32)}

        >>> ones_like({'a': jax.ShapeDtypeStruct((2,), jnp.int32)})
        {'a': Array([1, 1], dtype=int32)}
    """
    return full_like(x, 1)


def full_like[P: ArrayPyTree](x: P, fill_value: ScalarLike) -> P:
    """Returns a pytrees of a specified value with the same structure as x.

    Args:
        x: The pytree of array-like leaves with ``shape`` and ``dtype`` attributes, whose structure
            will be used to construct the output pytree of the specified value..
        fill_value: The value to fill with.

    Examples:
        >>> full_like({'a': jnp.array(1, jnp.int32), 'b': jnp.array(2, jnp.float32)}, 3)
        {'a': Array(3, dtype=int32), 'b': Array(3., dtype=float32)}

        >>> full_like({'a': jax.ShapeDtypeStruct((2,), jnp.int32),
        ...          'b': jax.ShapeDtypeStruct((), jnp.float32)}, 3)
        {'a': Array([3, 3], dtype=int32), 'b': Array(3., dtype=float32)}
    """
    result: P = jax.tree.map(lambda leaf: jnp.full_like(leaf, fill_value), x)
    return result


def _sample_like(sample: Callable[..., Array], leaf: Any, key: Key[Array, '']) -> Array:
    """Return `sample(key, shape, dtype, ...)` with the sharding of leaf.

    That is under tracing its abstract sharding, otherwise the sharding of a committed array or of a
    `ShapeDtypeStruct`. An explicit abstract sharding needs a mesh context, without which JAX raises.
    """
    shape, dtype = leaf.shape, leaf.dtype
    if isinstance(leaf, Tracer):
        sharding = jax.typeof(leaf).sharding
    elif getattr(leaf, '_committed', True):  # a ShapeDtypeStruct has no `_committed`
        sharding = getattr(leaf, 'sharding', None)
    else:
        sharding = None
    if sharding is None:
        return sample(key, shape, dtype)
    if isinstance(sharding, NamedSharding) and isinstance(sharding.mesh, AbstractMesh):
        return sample(key, shape, dtype, out_sharding=sharding)
    return jax.jit(lambda key: sample(key, shape, dtype), out_shardings=sharding)(key)


def normal_like[P: ArrayPyTree](x: P, key: Key[Array, '']) -> P:
    """Returns a pytrees of a normal values with the same structure as x.

    Each leaf of the output has the sharding of the matching leaf of x. The structure of an array
    sharded over explicit mesh axes does not hold the devices: it needs the mesh to be set with
    `jax.set_mesh`, and raises a `ValueError` otherwise.

    Args:
        x: The pytree of array-like leaves with ``shape`` and ``dtype`` attributes, whose structure
            will be used to construct the output pytree of pseudo-random values.
        key: The random key to use.

    Examples:
        >>> normal_like({'a': jnp.array(1, jnp.float16),
        ...            'b': jnp.array(2, jnp.float32)}, jax.random.key(0))
        {'a': Array(-1.34, dtype=float16), 'b': Array(-1.2515389, dtype=float32)}

        >>> normal_like({'a': jax.ShapeDtypeStruct((2,), jnp.float16),
        ...            'b': jax.ShapeDtypeStruct((), jnp.float32)}, jax.random.key(0))
        {'a': Array([-1.34  ,  0.1431], dtype=float16), 'b': Array(-1.2515389, dtype=float32)}
    """
    key_leaves = jax.random.split(key, len(jax.tree.leaves(x)))
    keys = jax.tree.unflatten(jax.tree.structure(x), key_leaves)
    result: P = jax.tree.map(lambda leaf, key: _sample_like(jax.random.normal, leaf, key), x, keys)
    return result


def uniform_like[P: ArrayPyTree](
    x: P, key: Key[Array, ''], low: float = 0.0, high: float = 1.0
) -> P:
    """Returns a pytrees of a uniform values with the same structure as x.

    Each leaf of the output has the sharding of the matching leaf of x. The structure of an array
    sharded over explicit mesh axes does not hold the devices: it needs the mesh to be set with
    `jax.set_mesh`, and raises a `ValueError` otherwise.

    Args:
        x: The pytree of array-like leaves with ``shape`` and ``dtype`` attributes, whose structure
            will be used to construct the output pytree of pseudo-random values.
        key: The random key to use.
        low: The minimum value of the uniform distribution.
        high: The maximum value of the uniform distribution.

    Examples:
        >>> uniform_like({'a': jnp.array(1, jnp.float16),
        ...            'b': jnp.array(2, jnp.float32)}, jax.random.key(0))
        {'a': Array(0.08984, dtype=float16), 'b': Array(0.10536897, dtype=float32)}

        >>> uniform_like({'a': jax.ShapeDtypeStruct((2,), jnp.float16),
        ...            'b': jax.ShapeDtypeStruct((), jnp.float32)}, jax.random.key(0))
        {'a': Array([0.08984, 0.5566 ], dtype=float16),'b': Array(0.10536897, dtype=float32)}
    """
    key_leaves = jax.random.split(key, len(jax.tree.leaves(x)))
    keys = jax.tree.unflatten(jax.tree.structure(x), key_leaves)
    result: P = jax.tree.map(
        lambda leaf, key: _sample_like(
            partial(jax.random.uniform, minval=low, maxval=high), leaf, key
        ),
        x,
        keys,
    )
    return result


def is_leaf(x: Any) -> bool:
    """Returns true if the input is a Pytree leaf."""
    treedef = jax.tree.structure(x)
    return jax.tree_util.treedef_is_leaf(treedef)


def partition(
    tree: PyTree[Any], predicate: Callable[[Any], bool]
) -> tuple[PyTree[Any], PyTree[Any]]:
    """Splits a pytree in two by a predicate on its leaves.

    Both parts keep the structure of `tree`: a leaf goes to the first part when `predicate` holds
    for it, to the second otherwise, and is replaced by `None` in the other part. The typical use
    separates the arrays a JAX transformation takes as arguments from the leaves it closes over;
    [`combine`][furax.tree.combine] puts the parts back together.

    Args:
        tree: The pytree to split.
        predicate: The test applied to each leaf.

    Returns:
        The leaves for which `predicate` holds, and the others.

    Examples:
        >>> arrays, others = partition({'a': jnp.ones(2), 'b': 'label'}, is_array)
        >>> arrays, others
        ({'a': Array([1., 1.], dtype=float32), 'b': None}, {'a': None, 'b': 'label'})
        >>> combine(arrays, others)
        {'a': Array([1., 1.], dtype=float32), 'b': 'label'}
    """
    flags = jax.tree.map(predicate, tree)
    selected = jax.tree.map(lambda leaf, flag: leaf if flag else None, tree, flags)
    others = jax.tree.map(lambda leaf, flag: None if flag else leaf, tree, flags)
    return selected, others


def combine(*trees: PyTree[Any]) -> PyTree[Any]:
    """Merges pytrees of the same structure, taking each leaf from the first that is not `None`.

    The inverse of [`partition`][furax.tree.partition].

    Args:
        trees: The pytrees to merge, with the same structure once `None` counts as a leaf.

    Returns:
        The merged pytree, `None` where every input is `None`.
    """

    def first(*leaves: Any) -> Any:
        return next((leaf for leaf in leaves if leaf is not None), None)

    return jax.tree.map(first, *trees, is_leaf=lambda leaf: leaf is None)


def is_array(leaf: Any) -> bool:
    """Returns true if the leaf is a JAX or NumPy array."""
    return isinstance(leaf, jax.Array | np.ndarray)


def apply(
    operation: Callable[[Any, Any], Any], a: PyTree[Array], b: PyTree[Array]
) -> PyTree[Array]:
    def func_a_treedef(a_leaf, b_leaf):
        if a_leaf is None or b_leaf is None:
            return None
        if is_leaf(b_leaf):
            return operation(a_leaf, b_leaf)
        return jax.tree.map(lambda b_inner_leaf: operation(a_leaf, b_inner_leaf), b_leaf)

    def func_b_treedef(a_leaf, b_leaf):
        if a_leaf is None or b_leaf is None:
            return None
        if is_leaf(a_leaf):
            return operation(a_leaf, b_leaf)
        return jax.tree.map(lambda a_inner_leaf: operation(a_inner_leaf, b_leaf), a_leaf)

    a_leaves, treedef = jax.tree.flatten(a)
    try:
        b_leaves = treedef.flatten_up_to(b)
        func = func_a_treedef
    except ValueError:
        b_leaves, treedef = jax.tree.flatten(b)
        try:
            a_leaves = treedef.flatten_up_to(a)
        except ValueError as exc:
            raise StructureError(str(exc)) from exc
        func = func_b_treedef
    return treedef.unflatten(func(*xs) for xs in zip(a_leaves, b_leaves))


def add(a: PyTree[Array], b: PyTree[Array]) -> PyTree[Array]:
    return apply(operator.add, a, b)


def sub(a: PyTree[Array], b: PyTree[Array]) -> PyTree[Array]:
    return apply(operator.sub, a, b)


def mul(a: PyTree[Array], b: PyTree[Array]) -> PyTree[Array]:
    return apply(operator.mul, a, b)


def truediv(a: PyTree[Array], b: PyTree[Array]) -> PyTree[Array]:
    return apply(operator.truediv, a, b)


def power(a: PyTree[Array], b: PyTree[Array]) -> PyTree[Array]:
    return apply(operator.pow, a, b)


def dot(x: PyTree[Num[Array, '...']], y: PyTree[Num[Array, '...']]) -> Num[Array, '']:
    """Scalar product of two Pytrees.

    If one of the leaves is complex, the hermitian scalar product is returned.

    Args:
        x: The first Pytree.
        y: The second Pytree.

    Examples:
        >>> import furax as fx
        >>> x = {'a': jnp.array([1., 2, 3]), 'b': jnp.array([1, 0])}
        >>> y = {'a': jnp.array([2, -1, 1]), 'b': jnp.array([2, 0])}
        >>> fx.tree.dot(x, y)
        Array(5., dtype=float32)
    """
    # No `jnp.vdot`: it lowers to `dot_general`, which under explicit-axis sharding refuses
    # to pick an output sharding when the contracting axis is sharded (raises ShardingTypeError).
    #
    # Instead, simply use the reduction `sum(conj(x) * y)` for which JAX auto-inserts the
    # all-reduce,so the dot is well-defined when sharded.
    #
    # Trade-off: we lose `dot_general`'s fused high-precision accumulation (vdot can pass
    # `precision=HIGHEST`); a plain `jnp.sum` accumulates in the leaf dtype.
    xy = jax.tree.map(lambda a, b: jnp.sum(jnp.conj(a) * b), x, y)
    return sum(jax.tree.leaves(xy), start=jnp.array(0))


def norm(x: PyTree[Num[Array, '...']]) -> Num[Array, '']:
    """Compute the norm of a PyTree.

    The norm is defined as sqrt(dot(x, x)).

    Args:
        x: The Pytree.

    Examples:
        >>> import furax as fx
        >>> x = {'a': jnp.array([3., 4.]), 'b': jnp.array([0.])}
        >>> fx.tree.norm(x)
        Array(5., dtype=float32)
    """
    # `dot(x, x) = sum(|x|^2)` is already real-valued
    # explicit `.real` keeps the result real-dtyped for complex inputs
    return jnp.sqrt(dot(x, x).real)


# Stacked pytrees: k vectors with the same structure, stacked along a new leading axis of every
# leaf. The leading axis is never sharded; reductions over the other axes use the same
# `sum(conj(x) * y)` form as `dot`, so they stay valid when those axes are sharded.


def stack[P: ArrayPyTree](xs: Sequence[P]) -> P:
    """Stacks pytrees with the same structure along a new leading axis of every leaf.

    Args:
        xs: The pytrees to stack.

    Examples:
        >>> stack([{'a': jnp.array([1., 2.])}, {'a': jnp.array([3., 4.])}])
        {'a': Array([[1., 2.],
               [3., 4.]], dtype=float32)}
    """
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *xs)


def unstack[P: ArrayPyTree](X: P) -> list[P]:
    """Splits a stacked pytree into the list of pytrees along the leading axis of its leaves.

    Args:
        X: The stacked pytree.

    Raises:
        StructureError: If the leaves do not share the same leading dimension.

    Examples:
        >>> unstack({'a': jnp.array([[1., 2.], [3., 4.]])})
        [{'a': Array([1., 2.], dtype=float32)}, {'a': Array([3., 4.], dtype=float32)}]
    """
    return [stacked_get(X, i) for i in range(_stack_size(X))]


def _stack_size(X: PyTree[Num[Array, 'k ...']]) -> int:
    """Return the common leading dimension of the leaves of a stacked pytree."""
    shapes = [leaf.shape for leaf in jax.tree.leaves(X)]
    sizes = {shape[0] for shape in shapes if shape}
    if len(sizes) != 1 or not all(shapes):
        raise StructureError(f'The leaves do not share a leading stack axis: {shapes}')
    return sizes.pop()


def ravel(
    x: PyTree[Num[Array, '...']], batch_ndim: int = 0, trailing_ndim: int = 0
) -> Num[Array, '...']:
    """Flattens the leaves of a pytree between kept outer axes, and concatenates them.

    Every batch element gets one vector: the axes of the leaves between the batch axes and the
    trailing axes flattened, the leaves concatenated in order.
    [`unravel`][furax.tree.unravel] is the inverse.

    Args:
        x: The pytree, whose leaves share their first `batch_ndim` axes and their last
            `trailing_ndim` axes.
        batch_ndim: The number of leading axes kept.
        trailing_ndim: The number of trailing axes kept.

    Returns:
        An array of shape `(*batch, n, *trailing)`, with `n` the number of flattened entries.

    Examples:
        >>> ravel({'a': jnp.ones((2, 3)), 'b': jnp.zeros(2)}, batch_ndim=1)
        Array([[1., 1., 1., 0.],
               [1., 1., 1., 0.]], dtype=float32)

        Keeping the last axis of the leaves:

        >>> ravel((jnp.ones((2, 3)), jnp.zeros(3)), trailing_ndim=1)
        Array([[1., 1., 1.],
               [1., 1., 1.],
               [0., 0., 0.]], dtype=float32)
    """
    flats = [
        leaf.reshape(*leaf.shape[:batch_ndim], -1, *leaf.shape[leaf.ndim - trailing_ndim :])
        for leaf in jax.tree.leaves(x)
    ]
    return jnp.concatenate(flats, axis=batch_ndim)


def unravel(
    structure: ArrayPyTree,
    flat: Num[Array, '...'],
    batch_ndim: int = 0,
    trailing_ndim: int = 0,
) -> PyTree[Num[Array, '...']]:
    """The inverse of [`ravel`][furax.tree.ravel]: splits each vector back into leaves.

    Args:
        structure: The pytree whose leaves, arrays or `ShapeDtypeStruct`, give the shapes, their
            first `batch_ndim` axes being the batch axes and their last `trailing_ndim` axes the
            trailing axes.
        flat: The vectors, of shape `(*batch, n, *trailing)`; the batch and trailing axes need not
            be those of `structure`.
        batch_ndim: The number of leading batch axes of the leaves of `structure`.
        trailing_ndim: The number of trailing axes of the leaves of `structure`.

    Returns:
        The pytree of `structure`, in the dtype of `flat`, its leaves of shape
        `(*batch, ..., *trailing)`.

    Examples:
        >>> unravel({'a': jnp.ones(3), 'b': jnp.ones(())}, jnp.arange(4.0))
        {'a': Array([0., 1., 2.], dtype=float32), 'b': Array(3., dtype=float32)}
    """
    leaves, treedef = jax.tree.flatten(structure)
    shapes = [leaf.shape[batch_ndim : len(leaf.shape) - trailing_ndim] for leaf in leaves]
    ends = list(itertools.accumulate(prod(shape) for shape in shapes))
    axis = flat.ndim - 1 - trailing_ndim
    chunks = jnp.split(flat, ends[:-1], axis=axis)
    out = [
        c.reshape(*flat.shape[:axis], *shape, *flat.shape[axis + 1 :])
        for c, shape in zip(chunks, shapes, strict=True)
    ]
    return treedef.unflatten(out)


def stacked_zeros_like[P: ArrayPyTree](x: P, k: int) -> P:
    """Returns k zero pytrees with the structure of x, stacked along a new leading axis.

    The leaves have the dtype of the leaves of x and are placed like `zeros_like(x)`, with the
    new leading axis replicated.

    Args:
        x: The pytree of array-like leaves with `shape` and `dtype` attributes, whose structure
            is repeated.
        k: The number of stacked pytrees.

    Examples:
        >>> stacked_zeros_like({'a': jax.ShapeDtypeStruct((2,), jnp.float32)}, 3)
        {'a': Array([[0., 0.],
               [0., 0.],
               [0., 0.]], dtype=float32)}
    """
    return jax.tree.map(lambda z: jnp.broadcast_to(z, (k, *z.shape)), zeros_like(x))


def stacked_get[P: ArrayPyTree](X: P, i: int | slice | Array) -> P:
    """Returns the pytree at index i of a stacked pytree, or a stacked pytree for several indices.

    Args:
        X: The stacked pytree.
        i: An index along the leading axis, which may be traced, or a slice or an integer array
            of indices, which return a stacked pytree.

    Examples:
        >>> X = {'a': jnp.array([[1., 2.], [3., 4.], [5., 6.]])}
        >>> stacked_get(X, 1)
        {'a': Array([3., 4.], dtype=float32)}
        >>> stacked_get(X, jnp.array([2, 0]))
        {'a': Array([[5., 6.],
               [1., 2.]], dtype=float32)}
    """
    return jax.tree.map(lambda leaf: leaf[i], X)


def stacked_set[P: ArrayPyTree](
    X: P,
    i: int | slice | Array,
    x: PyTree[Num[Array, '...']],
    *,
    mode: Literal['promise_in_bounds', 'clip', 'drop'] | None = None,
) -> P:
    """Returns a copy of a stacked pytree with the pytree at index i replaced by x.

    Args:
        X: The stacked pytree.
        i: An index along the leading axis, which may be traced, or a slice or an integer array
            of indices, for which x is a stacked pytree.
        x: The pytree to store, with the structure of the pytrees in X, or a stacked pytree
            when i selects several indices.
        mode: How out-of-bounds indices are handled, as in `jax.numpy.ndarray.at`. With
            `'drop'`, an out-of-bounds index leaves X unchanged. By default, indices are assumed
            to be in bounds.

    Examples:
        >>> stacked_set({'a': jnp.zeros((2, 2))}, 0, {'a': jnp.array([1., 2.])})
        {'a': Array([[1., 2.],
               [0., 0.]], dtype=float32)}
        >>> stacked_set({'a': jnp.zeros((2, 2))}, 2, {'a': jnp.array([1., 2.])}, mode='drop')
        {'a': Array([[0., 0.],
               [0., 0.]], dtype=float32)}
    """
    return jax.tree.map(lambda leaf, x_leaf: leaf.at[i].set(x_leaf, mode=mode), X, x)


def stacked_map(
    f: Callable[..., PyTree[Any]],
    *Xs: PyTree[Num[Array, 'k ...']],
    batch_size: int | None = None,
) -> PyTree[Any]:
    """Applies a function to each pytree of stacked pytrees, stacking the outputs.

    Args:
        f: The function, called with the pytrees at the same index of each stack. Values shared
            by all the calls are closed over by f.
        *Xs: The stacked pytrees, with the same number of pytrees.
        batch_size: The number of pytrees processed together, the batches being processed in
            sequence. By default, one at a time. Larger batches share the work of f that does not
            depend on its inputs, such as the pointing of an operator, but hold the intermediate
            values of the whole batch in memory. To process all of them at once, use
            `jax.vmap(f)(*Xs)`.

    Returns:
        The outputs of f, stacked along a new leading axis.

    Raises:
        StructureError: If the leaves of Xs do not share the same leading dimension.

    Examples:
        >>> X = {'a': jnp.array([[1., 2.], [3., 4.], [5., 6.]])}
        >>> stacked_map(lambda x: x['a'].sum(), X)
        Array([ 3.,  7., 11.], dtype=float32)
        >>> stacked_map(lambda x, y: x['a'] @ y['a'], X, X, batch_size=2)
        Array([ 5., 25., 61.], dtype=float32)
    """
    _ = _stack_size(Xs)  # fail here instead of inside lax.map
    return jax.lax.map(lambda xs: f(*xs), Xs, batch_size=batch_size)


def stacked_combine(
    X: PyTree[Num[Array, 'k ...']], c: Num[Array, ' k'] | Num[Array, 'k l']
) -> PyTree[Num[Array, '...']]:
    r"""Linear combinations of the pytrees of a stacked pytree.

    For coefficients $c$ of shape `(k,)`, returns the pytree $\sum_i c_i X_i$. For coefficients
    of shape `(k, l)`, returns the stacked pytree of the $l$ combinations
    $Y_j = \sum_i c_{ij} X_i$, i.e. the matrix product $X C$ with the pytrees as columns.

    Args:
        X: The stacked pytree of k pytrees.
        c: The coefficients, of shape `(k,)` or `(k, l)`.

    Examples:
        >>> X = {'a': jnp.array([[1., 0.], [0., 1.]])}
        >>> stacked_combine(X, jnp.array([2., 3.]))
        {'a': Array([2., 3.], dtype=float32)}
        >>> stacked_combine(X, jnp.array([[1., 1.], [1., -1.]]))
        {'a': Array([[ 1.,  1.],
               [ 1., -1.]], dtype=float32)}
    """
    # The contraction runs over the leading axis, which is never sharded.
    return jax.tree.map(lambda leaf: jnp.tensordot(c, leaf, axes=(0, 0)), X)


def stacked_dot(X: PyTree[Num[Array, 'k ...']], y: PyTree[Num[Array, '...']]) -> Num[Array, ' k']:
    """Scalar products of the pytrees of a stacked pytree with a pytree.

    Returns the array of `dot(X_i, y)`, the hermitian scalar product if a leaf is complex.

    Args:
        X: The stacked pytree of k pytrees.
        y: The pytree, with the structure of the pytrees in X.

    Examples:
        >>> X = {'a': jnp.array([[1., 0.], [1., 1.]])}
        >>> stacked_dot(X, {'a': jnp.array([2., 3.])})
        Array([2., 5.], dtype=float32)
    """
    Xy = jax.tree.map(
        lambda X_leaf, y_leaf: jnp.sum(
            jnp.conj(X_leaf) * y_leaf, axis=tuple(range(1, X_leaf.ndim))
        ),
        X,
        y,
    )
    return sum(jax.tree.leaves(Xy), start=jnp.array(0))


def stacked_gram(
    X: PyTree[Num[Array, 'k ...']], Y: PyTree[Num[Array, 'l ...']]
) -> Num[Array, 'k l']:
    """Matrix of the scalar products of the pytrees of two stacked pytrees.

    Returns the `(k, l)` array of `dot(X_i, Y_j)`, i.e. the matrix product $X^H Y$ with the
    pytrees as columns. With `Y = stacked_map(A, X)`, this is the projection $X^H A X$ of an
    operator $A$.

    Args:
        X: The stacked pytree of k pytrees.
        Y: The stacked pytree of l pytrees, with the same structure as X.

    Examples:
        >>> X = {'a': jnp.array([[1., 0.], [1., 1.]])}
        >>> stacked_gram(X, X)
        Array([[1., 1.],
               [1., 2.]], dtype=float32)
    """

    def gram(X_leaf: Array, Y_leaf: Array) -> Array:
        # The broadcast product is fused into the reduction: no (k, l, ...) temporary.
        product = jnp.conj(X_leaf)[:, None] * Y_leaf[None]
        return jnp.sum(product, axis=tuple(range(2, product.ndim)))

    XY = jax.tree.map(gram, X, Y)
    return sum(jax.tree.leaves(XY), start=jnp.array(0))


def matvec(
    outer_treedef: PyTreeDef | PyTree[Any], a: PyTree[Array], x: PyTree[Array]
) -> PyTree[Array]:
    """Generalized matrix-vector operation, where the matrix and the vector are pytrees.

    The structure of the generalized matrix is the tree product of an outer tree structure
    representing the rows and an inner tree structure that represents the columns. A tree product
    of two tree structures is formed by replacing each leaf of the first tree with a copy of
    the second. The leaves of the generalized matrix must be broadcastable when they belong to
    same inner tree (elements of the same row). There is no such requirement for leaves of different
    inner trees (elements of different rows).

    Args:
        outer_treedef: The outer structure of the generalized matrix.
        a: The generalized matrix, i.e. a pytree whose structure follows the tree product of
            an outer and inner tree structures, with leaves given by the elements of the
            generalized matrix.
        x: The generalized vector, with a structure matching the inner tree structure of `a`.

    Returns:
        A pytree with the same structure as the generalized matrix outer tree structure.

    Examples:
        To represent with pytrees the sparse tensor
            [ a11 a12 ]
            [ a21 a22 ] of shape (2, 2, 100) where a11, a12 and a21 are arrays of 100 elements and
        a22 is zero:

        >>> from numpy.testing import assert_array_equal
        >>> a11, a12, a21 = jax.random.normal(jax.random.key(0), (3, 100))
        >>> a22 = 0
        >>> a = {
        ...     'row1': {'col1': a11, 'col2': a12},
        ...     'row2': {'col1': a21, 'col2': a22},
        ... }
        >>> x = {'col1': 1., 'col2': 2.}
        >>> y = matvec({'row1': 0, 'row2': 0}, a, x)
        >>> assert_array_equal(y['row1'], a11 * x['col1'] + a12 * x['col2'])
        >>> assert_array_equal(y['row2'], a21 * x['col1'] + a22 * x['col2'])
    """
    if not isinstance(outer_treedef, PyTreeDef):
        outer_treedef = jax.tree.structure(outer_treedef)
    outer_leaves = outer_treedef.flatten_up_to(a)
    leaves = []
    for outer_leaf in outer_leaves:
        leaf = sum(jax.tree.leaves(mul(outer_leaf, x)))
        leaves.append(leaf)
    return outer_treedef.unflatten(leaves)


def vecmat(
    x: PyTree[Array], outer_treedef: PyTreeDef | PyTree[Any], a: PyTree[Array]
) -> PyTree[Array]:
    """Generalized vector-matrix operation, where the matrix and the vector are pytrees.

    The structure of the generalized matrix is the tree product of an outer tree structure
    representing the rows and an inner tree structure that represents the columns. A tree product
    of two tree structures is formed by replacing each leaf of the first tree with a copy of
    the second. The leaves of the generalized matrix must be broadcastable when they belong to
    same inner tree (elements of the same row). There is no such requirement for leaves of different
    inner trees (elements of different rows).

    Args:
        outer_treedef: The outer structure of the generalized matrix.
        a: The generalized matrix, i.e. a pytree whose structure follows the tree product of
            an outer and inner tree structures, with leaves given by the elements of the
            generalized matrix.
        x: The generalized vector, with a structure matching the outer tree structure of `a`.

    Returns:
        A pytree with the same structure as the generalized matrix inner tree structure.

    Examples:
        To represent with pytrees the sparse tensor
            [ a11 a12 ]
            [ a21 a22 ] of shape (2, 2, 100) where a11, a12 and a21 are arrays of 100 elements and
        a22 is zero:

        >>> from numpy.testing import assert_array_equal
        >>> a11, a12, a21 = jax.random.normal(jax.random.key(0), (3, 100))
        >>> a22 = 0
        >>> a = {
        ...     'row1': {'col1': a11, 'col2': a12},
        ...     'row2': {'col1': a21, 'col2': a22},
        ... }
        >>> x = {'row1': 1., 'row2': 2.}
        >>> y = vecmat(x, {'row1': 0, 'row2': 0}, a)
        >>> assert_array_equal(y['col1'], a11 * x['row1'] + a21 * x['row2'])
        >>> assert_array_equal(y['col2'], a12 * x['row1'] + a22 * x['row2'])
    """
    if not isinstance(outer_treedef, PyTreeDef):
        outer_treedef = jax.tree.structure(outer_treedef)
    inner_treedef = jax.tree.structure(outer_treedef.flatten_up_to(a)[0])
    transposed_a = jax.tree.transpose(outer_treedef, inner_treedef, a)
    return matvec(inner_treedef, transposed_a, x)


def matmat(
    a_outer_treedef: PyTreeDef | PyTree[Any],
    a: PyTree[Array],
    b_outer_treedef: PyTreeDef | PyTree[Any],
    b: PyTree[Array],
) -> PyTree[Array]:
    """Generalized matrix-matrix operation, where the matrices are pytrees.

    The structure of the generalized matrices is the tree product of an outer tree structure
    representing the rows and an inner tree structure that represents the columns. A tree product
    of two tree structures is formed by replacing each leaf of the first tree with a copy of
    the second. The leaves of the generalized matrix must be broadcastable when they belong to
    same inner tree (elements of the same row). There is no such requirement for leaves of different
    inner trees (elements of different rows).

    Args:
        a_outer_treedef: The outer structure of the first generalized matrix.
        a: The first generalized matrix, i.e. a pytree whose structure follows the tree product of
            an outer and inner tree structures, with leaves given by the elements of the
            generalized matrix.
        b_outer_treedef: The outer structure of the second generalized matrix.
        b: The second generalized matrix.

    Returns:
        A pytree whose structure is the tree product of the outer structure of `a` and the inner
        structure of `b`.
    """
    if not isinstance(a_outer_treedef, PyTreeDef):
        a_outer_treedef = jax.tree.structure(a_outer_treedef)
    if not isinstance(b_outer_treedef, PyTreeDef):
        b_outer_treedef = jax.tree.structure(b_outer_treedef)
    a_outer_leaves = a_outer_treedef.flatten_up_to(a)
    leaves = []
    for a_outer_leaf in a_outer_leaves:
        leaf = vecmat(a_outer_leaf, b_outer_treedef, b)
        leaves.append(leaf)
    return a_outer_treedef.unflatten(leaves)


def _get_outer_treedef(inner_treedef: PyTreeDef | PyTree[Any], tree: PyTree[Array]) -> PyTreeDef:
    """Return the outer structure of a tree-product pytree, given the inner structure.

    The pytree's structure is the tree product of an outer and an inner structure.
    """
    if not isinstance(inner_treedef, PyTreeDef):
        inner_treedef = jax.tree.structure(inner_treedef)

    def is_inner(node: Any) -> bool:
        return jax.tree.structure(node) == inner_treedef

    outer_tree = jax.tree.map(lambda x: 0, tree, is_leaf=is_inner)
    return jax.tree.structure(outer_tree)


def _tree_to_dense(
    outer_treedef: PyTreeDef | PyTree[Any],
    inner_treedef: PyTreeDef | PyTree[Any],
    tree: PyTree[Array],
) -> Array:
    """Dense representation of a pytree matrix."""
    if not isinstance(outer_treedef, PyTreeDef):
        outer_treedef = jax.tree.structure(outer_treedef)
    if not isinstance(inner_treedef, PyTreeDef):
        inner_treedef = jax.tree.structure(inner_treedef)
    leaves = jax.tree.leaves(tree)
    promoted_dtype = jnp.result_type(*leaves)
    broadcast_shape = jnp.broadcast_shapes(*(jnp.shape(leaf) for leaf in leaves))
    tree_shape = (outer_treedef.num_leaves, inner_treedef.num_leaves)
    dense = jnp.empty(broadcast_shape + (prod(tree_shape),), dtype=promoted_dtype)
    for i, leaf in enumerate(leaves):
        dense = dense.at[..., i].set(leaf)
    dense_shape = broadcast_shape + tree_shape
    return dense.reshape(dense_shape)


def _dense_to_tree(
    outer_treedef: PyTreeDef | PyTree[Any], inner_treedef: PyTreeDef | PyTree[Any], dense: Array
) -> PyTree[Array]:
    """Pytree representation of a dense tensor."""
    if not isinstance(outer_treedef, PyTreeDef):
        outer_treedef = jax.tree.structure(outer_treedef)
    if not isinstance(inner_treedef, PyTreeDef):
        inner_treedef = jax.tree.structure(inner_treedef)
    outer_num_leaves = outer_treedef.num_leaves
    inner_num_leaves = inner_treedef.num_leaves
    return jax.tree.unflatten(
        outer_treedef,
        [
            jax.tree.unflatten(inner_treedef, [dense[..., i, j] for j in range(inner_num_leaves)])
            for i in range(outer_num_leaves)
        ],
    )
