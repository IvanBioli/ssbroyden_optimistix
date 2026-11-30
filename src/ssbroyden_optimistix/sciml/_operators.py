"""Differential operators of a function ``u(params, x)`` with respect to ``x``.

Each operator takes ``u`` and returns a function with the same signature
``(params, x) -> value`` at one point ``x`` of shape ``(d,)``.
"""

import jax
import jax.numpy as jnp


def gradient(u, argnum: int = 1):
    """``(params, x) -> grad_x u``; for vector-valued ``u`` the Jacobian ``(k, d)``."""
    return jax.jacfwd(u, argnums=argnum)


def partial(u, i: int, argnum: int = 1):
    """``(params, x) -> d u / d x_i`` (forward mode, one JVP)."""

    def du(*args):
        x = args[argnum]
        e = jnp.zeros_like(x).at[i].set(1.0)

        def f(x):
            a = list(args)
            a[argnum] = x
            return u(*a)

        return jax.jvp(f, (x,), (e,))[1]

    return du


def laplacian(u, argnum: int = 1, dims=None):
    """``(params, x) -> sum_i d^2 u / d x_i^2`` over `dims` (default: all coordinates).

    Use `dims` to exclude time in space-time problems, e.g. ``dims=(1, 2, 3)``.
    """

    def lap(*args):
        H = jax.hessian(u, argnums=argnum)(*args)
        diag = jnp.diagonal(H, axis1=-2, axis2=-1)
        if dims is not None:
            diag = diag[..., jnp.asarray(dims)]
        return jnp.sum(diag, axis=-1)

    return lap


def divergence(v, argnum: int = 1):
    """``(params, x) -> div_x v`` for a vector field ``v(params, x)`` of shape ``(d,)``."""

    def div(*args):
        return jnp.trace(jax.jacfwd(v, argnums=argnum)(*args))

    return div
