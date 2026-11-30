"""Zoom line search: behaviour when the search fails."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ssbroyden_optimistix as sso


def _rosenbrock(x):
    return jnp.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)


@pytest.mark.parametrize("solver_cls", [sso.BFGS, sso.SSBroyden, sso.LBFGS])
@pytest.mark.parametrize("max_steps", [1, 3])
def test_failed_search_never_increases_the_loss(solver_cls, max_steps):
    """With few line search iterations the search often fails before any trial step
    satisfies the decrease condition. The iterate must then stay where it is; before
    version 0.2 the next trial step was accepted without any check, and the loss of the
    accepted iterate could increase (by a factor of about 7e10 here) or become NaN."""
    solver = solver_cls(rtol=0.0, atol=0.0, search=sso.Zoom(line_search_max_steps=max_steps))

    def fn(y, args):
        return _rosenbrock(y), None

    y = -1.2 * jnp.ones(4)
    tags = frozenset()
    state = solver.init(fn, y, None, {}, jax.ShapeDtypeStruct((), y.dtype), None, tags)
    step = eqx.filter_jit(lambda y, s: solver.step(fn, y, None, {}, s, tags)[:2])

    losses, failures = [], 0
    for _ in range(60):
        y, state = step(y, state)
        search = state.search_state
        failed_without_decrease = bool(search.failed & (search.safe_stepsize <= 0.0))
        failures += failed_without_decrease
        losses.append(float(state.f_info.f))
        assert np.all(np.isfinite(np.asarray(y)))
    losses = np.array(losses)
    assert failures > 0  # the case under test does occur
    assert np.all(np.diff(losses) <= 0.0), losses
    assert losses[-1] <= float(_rosenbrock(-1.2 * jnp.ones(4)))
