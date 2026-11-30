"""Reference models: multilayer perceptron, DeepONet and latent dynamics network.

Each model is a small, immutable description of the architecture with two methods:
``init(key)`` returns the parameters, a plain pytree of arrays, and
``model(params, ...)`` evaluates it. Keeping the parameters separate from the
architecture means they can be passed directly to any Optimistix minimiser (and to
the natural gradient preconditioners of randngd, which flatten them with
``jax.flatten_util.ravel_pytree``). Models written with Equinox or Flax work as well,
after splitting their trainable arrays from the rest.
"""

from collections.abc import Callable, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp


def num_params(params) -> int:
    """Number of scalar parameters in a pytree."""
    return sum(x.size for x in jax.tree_util.tree_leaves(params))


class MLP(eqx.Module):
    """Multilayer perceptron with layer widths ``sizes`` (input, hidden..., output).

    ``init`` draws Glorot-normal weights and zero biases; ``model(params, x)`` takes one
    input ``x`` of shape ``(sizes[0],)`` and returns shape ``(sizes[-1],)``.
    """

    sizes: tuple[int, ...] = eqx.field(static=True)
    activation: Callable = eqx.field(static=True, default=jnp.tanh)

    def __init__(self, sizes: Sequence[int], activation: Callable = jnp.tanh):
        self.sizes = tuple(int(s) for s in sizes)
        self.activation = activation

    def init(self, key, dtype=None):
        dtype = jnp.result_type(float) if dtype is None else dtype
        keys = jax.random.split(key, len(self.sizes) - 1)
        return [
            (
                jax.random.normal(k, (m, n), dtype) * jnp.sqrt(2.0 / (n + m)).astype(dtype),
                jnp.zeros(m, dtype),
            )
            for k, n, m in zip(keys, self.sizes[:-1], self.sizes[1:])
        ]

    def __call__(self, params, x):
        for W, b in params[:-1]:
            x = self.activation(W @ x + b)
        W, b = params[-1]
        return W @ x + b


class DeepONet(eqx.Module):
    """Deep operator network ``G(u)(y) = sum_k b_k(u) t_k(y) + b_0``.

    ``branch`` maps the input function sampled at ``m`` sensors, shape ``(m,)``, to
    ``p`` coefficients; ``trunk`` maps a query point ``y`` to ``p`` basis functions.
    ``model(params, u, y)`` returns a scalar.
    """

    branch: MLP
    trunk: MLP

    def __init__(self, branch_sizes: Sequence[int], trunk_sizes: Sequence[int],
                 activation: Callable = jnp.tanh):
        if branch_sizes[-1] != trunk_sizes[-1]:
            raise ValueError("branch and trunk must have the same output width")
        self.branch = MLP(branch_sizes, activation)
        self.trunk = MLP(trunk_sizes, activation)

    def init(self, key, dtype=None):
        kb, kt = jax.random.split(key)
        dtype = jnp.result_type(float) if dtype is None else dtype
        return {
            "branch": self.branch.init(kb, dtype),
            "trunk": self.trunk.init(kt, dtype),
            "bias": jnp.zeros((), dtype),
        }

    def __call__(self, params, u, y):
        b = self.branch(params["branch"], u)
        t = self.trunk(params["trunk"], y)
        return jnp.dot(b, t) + params["bias"]


class LDNet(eqx.Module):
    """Latent dynamics network (Regazzoni et al., Nat. Commun. 15, 1834, 2024).

    A dynamics network evolves ``num_latent`` latent states from zero with forward
    Euler, ``z_{n+1} = z_n + dt * f(z_n, u_n)``, driven by the inputs ``u_n`` (constant
    parameters or time-dependent signals); a reconstruction network maps the latent
    state and a space point to the output fields, ``y(x, t_n) = g(z_n, x)``.

    - ``dynamics_sizes``: hidden widths of ``f`` (its input and output widths follow
      from ``num_latent`` and ``num_inputs``).
    - ``reconstruction_sizes``: hidden widths of ``g``.
    - ``dt``: time step, in the time units of the network (``dt / dt_ref`` when time
      is normalised by a reference time ``dt_ref``).
    - ``equilibrium``: use ``f(z, u) - f(0, 0)``, so that zero inputs keep the latent
      state at rest.
    - ``signals_to_reconstruction``: also pass the inputs to the reconstruction,
      ``y(x, t_n) = g(z_n, u_n, x)``.
    """

    dynamics: MLP
    reconstruction: MLP
    num_latent: int = eqx.field(static=True)
    dt: float = eqx.field(static=True)
    equilibrium: bool = eqx.field(static=True)
    signals_to_reconstruction: bool = eqx.field(static=True)

    def __init__(self, num_inputs: int, num_latent: int, space_dim: int, num_fields: int,
                 dynamics_sizes: Sequence[int], reconstruction_sizes: Sequence[int],
                 dt: float, activation: Callable = jnp.tanh, *, equilibrium: bool = False,
                 signals_to_reconstruction: bool = False):
        self.num_latent = int(num_latent)
        self.dt = float(dt)
        self.equilibrium = bool(equilibrium)
        self.signals_to_reconstruction = bool(signals_to_reconstruction)
        self.dynamics = MLP([num_latent + num_inputs, *dynamics_sizes, num_latent], activation)
        rec_in = num_latent + space_dim + (num_inputs if signals_to_reconstruction else 0)
        self.reconstruction = MLP([rec_in, *reconstruction_sizes, num_fields], activation)

    def init(self, key, dtype=None):
        kd, kr = jax.random.split(key)
        return {
            "dynamics": self.dynamics.init(kd, dtype),
            "reconstruction": self.reconstruction.init(kr, dtype),
        }

    def _inputs(self, inputs, num_times):
        inputs = jnp.asarray(inputs)
        if inputs.ndim == 1:
            inputs = jnp.broadcast_to(inputs, (num_times, inputs.shape[0]))
        return inputs

    def latent(self, params, inputs, num_times: int):
        """Latent states at ``num_times`` times, shape ``(num_times, num_latent)``.

        ``inputs`` has shape ``(num_inputs,)`` (constant in time) or
        ``(num_times, num_inputs)`` (signals sampled at the times)."""
        inputs = self._inputs(inputs, num_times)
        z0 = jnp.zeros(self.num_latent, inputs.dtype)
        f = lambda z, u: self.dynamics(params["dynamics"], jnp.concatenate([z, u]))
        f0 = f(z0, jnp.zeros_like(inputs[0])) if self.equilibrium else 0.0

        def euler(z, u):
            z_new = z + self.dt * (f(z, u) - f0)
            return z_new, z_new

        _, zs = jax.lax.scan(euler, z0, inputs[:-1])
        return jnp.concatenate([z0[None], zs])

    def __call__(self, params, inputs, x, num_times: int):
        """Output fields at the points ``x`` and ``num_times`` times, shape
        ``(num_times, num_points, num_fields)``. ``x`` has shape
        ``(num_points, space_dim)`` (same points at every time) or
        ``(num_times, num_points, space_dim)`` (different points at each time)."""
        inputs = self._inputs(inputs, num_times)
        z = self.latent(params, inputs, num_times)
        x = jnp.asarray(x)
        if x.ndim == 2:
            x = jnp.broadcast_to(x, (num_times, *x.shape))

        def at_time(zn, un, xn):
            head = jnp.concatenate([zn, un]) if self.signals_to_reconstruction else zn
            return jax.vmap(lambda xi: self.reconstruction(
                params["reconstruction"], jnp.concatenate([head, xi])))(xn)

        return jax.vmap(at_time)(z, inputs, x)
