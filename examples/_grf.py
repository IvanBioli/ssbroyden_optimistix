"""Input functions for the DeepONet examples: a Gaussian random field on [0, 1] with
squared-exponential covariance, sampled through its Karhunen-Loeve factor on a grid
(the construction of deeponet_antiderivative.py)."""

import jax
import jax.numpy as jnp


def grf_sampler(n_grid=1001, length_scale=0.2):
    grid = jnp.linspace(0.0, 1.0, n_grid)
    cov = jnp.exp(-0.5 * (grid[:, None] - grid[None, :]) ** 2 / length_scale**2)
    evals, evecs = jnp.linalg.eigh(cov)
    keep = evals > 1e-12 * evals[-1]
    kl = evecs[:, keep] * jnp.sqrt(evals[keep])

    def sample(key, n_funcs):
        """(n_funcs, n_grid) samples."""
        return (kl @ jax.random.normal(key, (kl.shape[1], n_funcs))).T

    return grid, sample
