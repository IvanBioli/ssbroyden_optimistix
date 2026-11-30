"""Collocation points in boxes."""

import jax
import jax.numpy as jnp


def uniform_box(key, lower, upper, n: int):
    """`n` points drawn uniformly in the box ``[lower, upper]``, shape ``(n, d)``."""
    lower, upper = jnp.asarray(lower, dtype=float), jnp.asarray(upper, dtype=float)
    return jax.random.uniform(key, (n, lower.shape[0]), minval=lower, maxval=upper)


def box_boundary(key, lower, upper, n: int, faces=None):
    """`n` points drawn uniformly on the boundary of the box ``[lower, upper]``.

    A face is chosen with probability proportional to its (d-1)-dimensional measure.
    `faces` optionally restricts the faces to a list of ``(dim, side)`` pairs, with
    ``side`` 0 (lower) or 1 (upper), e.g. ``[(0, 0)]`` for the initial time when
    coordinate 0 is time.
    """
    lower, upper = jnp.asarray(lower, dtype=float), jnp.asarray(upper, dtype=float)
    d = lower.shape[0]
    lengths = upper - lower
    if faces is None:
        faces = [(i, s) for i in range(d) for s in (0, 1)]
    areas = jnp.array([jnp.prod(jnp.delete(lengths, i)) if d > 1 else 1.0 for i, _ in faces])
    k_face, k_pts = jax.random.split(key)
    idx = jax.random.choice(k_face, len(faces), (n,), p=areas / areas.sum())
    x = uniform_box(k_pts, lower, upper, n)
    dims = jnp.array([f[0] for f in faces])[idx]
    values = jnp.where(jnp.array([f[1] for f in faces])[idx] == 0, lower[dims], upper[dims])
    return x.at[jnp.arange(n), dims].set(values)


def grid(lower, upper, n_per_dim):
    """Tensor grid with `n_per_dim` points per dimension (an int or one per dimension)."""
    lower, upper = jnp.asarray(lower, dtype=float), jnp.asarray(upper, dtype=float)
    d = lower.shape[0]
    if isinstance(n_per_dim, int):
        n_per_dim = [n_per_dim] * d
    axes = [jnp.linspace(lower[i], upper[i], n_per_dim[i]) for i in range(d)]
    mesh = jnp.meshgrid(*axes, indexing="ij")
    return jnp.stack([m.ravel() for m in mesh], axis=-1)
