"""Relative errors on a set of evaluation points (Monte Carlo or grid)."""

import jax
import jax.numpy as jnp


def _batched(f, x, batch_size):
    if batch_size is None or x.shape[0] <= batch_size:
        return jax.vmap(f)(x)
    n = x.shape[0]
    pad = (-n) % batch_size
    xp = jnp.concatenate([x, jnp.repeat(x[-1:], pad, axis=0)]) if pad else x
    out = jax.lax.map(jax.vmap(f), xp.reshape(-1, batch_size, *x.shape[1:]))
    return out.reshape(-1, *out.shape[2:])[:n]


def relative_error(pred, ref):
    """``||pred - ref|| / ||ref||`` in the Euclidean norm of the flattened arrays."""
    return jnp.linalg.norm((pred - ref).ravel()) / jnp.linalg.norm(ref.ravel())


def relative_l2_error(u, u_star, x, batch_size: int | None = 4096):
    """Relative L2 error of ``u(x)`` against ``u_star(x)`` on the points `x`.

    `u` and `u_star` take one point; with uniform points this is a Monte Carlo
    estimate of ``||u - u*||_L2 / ||u*||_L2``.
    """
    return relative_error(_batched(u, x, batch_size), _batched(u_star, x, batch_size))


def relative_h1_error(u, u_star, x, batch_size: int | None = 4096):
    """Relative H1 error, ``(||e||^2 + ||grad e||^2)^(1/2) / (||u*||^2 + ||grad u*||^2)^(1/2)``."""
    def stack(f):
        def g(x):
            return jnp.concatenate([jnp.atleast_1d(f(x)).ravel(), jax.jacfwd(f)(x).ravel()])
        return g

    return relative_error(_batched(stack(u), x, batch_size), _batched(stack(u_star), x, batch_size))
