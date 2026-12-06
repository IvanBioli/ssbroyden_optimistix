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


def _steep_quadratic(c=1e14, n=3):
    """f = c/2 ||x||^2 from x0 = ones: along -grad f, f decreases only for step sizes
    below 2/c, which the default first trial (1) and 30 trials of Zoom do not reach."""
    return (lambda x: 0.5 * c * jnp.sum(x**2)), jnp.ones(n), c


def test_scale_first_step_first_trial():
    f, x0, c = _steep_quadratic()
    solver = sso.BFGS(rtol=0.0, atol=0.0, search=sso.Zoom(scale_first_step=True))

    def fn(y, args):
        return f(y), None

    tags = frozenset()
    state = solver.init(fn, x0, None, {}, jax.ShapeDtypeStruct((), x0.dtype), None, tags)
    _, state, _ = solver.step(fn, x0, None, {}, state, tags)
    expected = 1.0 / float(jnp.linalg.norm(jax.grad(f)(x0)))
    np.testing.assert_allclose(float(state.search_state.y_eval_stepsize), expected, rtol=1e-14)
    # small gradients: the first trial stays at max_stepsize (1)
    x_small = 1e-20 * jnp.ones(3)
    state = solver.init(fn, x_small, None, {}, jax.ShapeDtypeStruct((), x0.dtype), None, tags)
    _, state, _ = solver.step(fn, x_small, None, {}, state, tags)
    assert float(state.search_state.y_eval_stepsize) == 1.0


@pytest.mark.parametrize("solver_cls", [sso.SSBFGS, sso.LBFGS])
def test_scale_first_step_large_gradient(solver_cls):
    """Without the option the first search fails with no decrease and contrib.run stops
    at the starting point; with it the solvers converge. (Plain BFGS gets past the first
    search but keeps the identity in the directions not explored yet, so a later search
    can fail in the same way: the option only scales the first trial step.)"""
    from ssbroyden_optimistix.contrib import run

    f, x0, _ = _steep_quadratic()
    plain = run(solver_cls(rtol=0.0, atol=0.0), f, x0, maxiter=100)
    assert plain.stop_reason == "linesearch_failed"
    assert float(plain.final_loss) == float(f(x0))
    scaled = run(solver_cls(rtol=1e-10, atol=1e-10, search=sso.Zoom(scale_first_step=True)),
                 f, x0, maxiter=100)
    assert scaled.stop_reason != "linesearch_failed"
    assert float(scaled.final_loss) < 1e-10 * float(f(x0))


def test_scale_first_step_off_by_default():
    assert sso.Zoom().scale_first_step is False
