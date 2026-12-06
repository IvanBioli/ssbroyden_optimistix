"""The training loop of ``ssbroyden_optimistix.contrib``."""

import jax.numpy as jnp
import optax
import optimistix as optx
import pytest

import ssbroyden_optimistix as sso
from ssbroyden_optimistix.contrib import NEXT_STAGE, ValidationStopping, run, run_stages


def rosenbrock(y):
    return jnp.sum(100.0 * (y[1:] - y[:-1] ** 2) ** 2 + (1.0 - y[:-1]) ** 2)


Y0 = jnp.zeros(6)


def test_budget_of_accepted_steps_and_history():
    res = run(sso.SSBroyden(rtol=0.0, atol=0.0), rosenbrock, Y0, maxiter=20, log_every=5)
    assert res.num_iters == 20
    assert res.num_steps >= 20
    assert res.stop_reason == "maxiter"
    h = res.history
    assert h.iteration == [0, 5, 10, 15, 20]
    assert h.loss[0] == pytest.approx(float(rosenbrock(Y0)))
    assert h.loss[-1] == pytest.approx(res.final_loss)
    assert all(a <= b for a, b in zip(h.time, h.time[1:]))
    assert all(a <= b for a, b in zip(h.num_steps, h.num_steps[1:]))
    assert res.time > 0 and res.compile_time > 0


def test_convergence_metrics_and_final_point():
    res = run(sso.SSBroyden(rtol=1e-10, atol=1e-10), rosenbrock, Y0, maxiter=1000,
              metrics=lambda y: {"err": jnp.max(jnp.abs(y - 1.0))})
    assert res.stop_reason == "converged"
    assert res.history.metrics[-1]["err"] < 1e-6
    assert res.history.iteration == [0, res.num_iters]


def test_same_iterates_as_without_logging():
    a = run(sso.BFGS(rtol=0.0, atol=0.0), rosenbrock, Y0, maxiter=15)
    b = run(sso.BFGS(rtol=0.0, atol=0.0), rosenbrock, Y0, maxiter=15, log_every=1, warmup=0)
    assert jnp.array_equal(a.params, b.params)


def test_callback_old_signature_stops():
    seen = []

    def cb(it, params, state, loss):
        seen.append((it, loss))
        return it == 3

    res = run(sso.LBFGS(rtol=0.0, atol=0.0), rosenbrock, Y0, maxiter=100, callback=cb)
    assert res.stop_reason == "callback" and res.num_iters == 3
    assert [s[0] for s in seen] == [1, 2, 3]


def test_max_time():
    res = run(sso.SSBroyden(rtol=0.0, atol=0.0), rosenbrock, Y0, maxiter=10**6, max_time=0.2)
    assert res.stop_reason == "max_time"
    assert 0.2 <= res.time < 5.0


def test_optax_every_step_accepted():
    adam = optx.OptaxMinimiser(optax.adam(1e-2), rtol=0.0, atol=0.0)
    res = run(adam, rosenbrock, Y0, maxiter=50)
    assert res.num_iters == res.num_steps == 50


def test_stages_are_cumulative():
    adam = optx.OptaxMinimiser(optax.adam(1e-2), rtol=0.0, atol=0.0)
    res = run_stages([(adam, 30), (sso.SSBroyden(rtol=0.0, atol=0.0), 20)], rosenbrock, Y0,
                     log_every=10)
    h = res.history
    assert res.num_iters == 50
    assert h.iteration == [0, 10, 20, 30, 40, 50]
    assert h.stage == [0, 0, 0, 0, 1, 1]
    assert all(a <= b for a, b in zip(h.time, h.time[1:]))
    assert res.final_loss < float(rosenbrock(Y0))


def test_nonfinite_stops():
    def bad(y):
        return jnp.sum(y**2) + jnp.where(jnp.sum(y) < -0.5, jnp.nan, 0.0)

    adam = optx.OptaxMinimiser(optax.sgd(1.0), rtol=0.0, atol=0.0)
    res = run(adam, bad, jnp.full(2, 1.0), maxiter=10, log_every=1)
    assert res.stop_reason == "nonfinite"


@pytest.mark.parametrize("solver_cls", [sso.BFGS, sso.SSBroyden, sso.LBFGS])
def test_stops_when_the_line_search_fails(solver_cls):
    """With one line search iteration the search soon fails with no step decreasing the
    loss; the run stops there, at the last accepted iterate. Without the stop, the
    iterate does not move any more and every later search fails in the same way."""
    solver = solver_cls(rtol=0.0, atol=0.0, search=sso.Zoom(line_search_max_steps=1))
    y0 = -1.2 * jnp.ones(4)
    res = run(solver, rosenbrock, y0, maxiter=200, log_every=1)
    assert res.stop_reason == "linesearch_failed"
    assert res.stalled_searches == 1 and res.failed_searches >= 1
    assert res.final_loss == pytest.approx(float(rosenbrock(res.params)))
    assert res.final_loss < float(rosenbrock(y0))

    cont = run(solver, rosenbrock, y0, maxiter=200, stop_on_search_failure=False)
    assert cont.stop_reason == "maxiter"
    assert cont.stalled_searches > 1
    assert jnp.array_equal(cont.params, res.params)


def test_no_search_failure_on_an_easy_problem():
    res = run(sso.BFGS(rtol=0.0, atol=0.0), lambda y: jnp.sum((y - 1.0) ** 2), Y0, maxiter=5)
    assert res.failed_searches == res.stalled_searches == 0


def _overfit_problem():
    """Training loss (y - 1)^2, validation loss (y - 0.5)^2 + 0.01 per entry: along the
    path from 0 to 1 the validation loss decreases until y = 0.5, then increases."""
    def train(y):
        return jnp.sum((y - 1.0) ** 2)

    def val(y):
        return jnp.mean((y - 0.5) ** 2) + 0.01

    return train, val, jnp.zeros(3)


def test_validation_stopping_ratio():
    train, val, y0 = _overfit_problem()
    stop = ValidationStopping(val, every=2, max_ratio=2.0)
    sgd = optx.OptaxMinimiser(optax.sgd(0.01), rtol=0.0, atol=0.0)
    res = run(sgd, train, y0, maxiter=10**4, callback=stop)
    assert res.stop_reason == "callback" and stop.stop_reason == "ratio"
    assert all(it % 2 == 0 for it, _ in stop.history)
    assert stop.best_value == pytest.approx(0.01, abs=1e-4)
    assert stop.best_value == min(v for _, v in stop.history)
    assert float(val(stop.best_params)) == stop.best_value
    assert stop.history[-1][1] > 2.0 * stop.best_value
    assert stop.best_iteration < res.num_iters
    assert float(val(res.params)) > stop.best_value


def test_validation_stopping_patience_and_stages():
    train, val, y0 = _overfit_problem()
    stop = ValidationStopping(val, max_ratio=None, patience=5)
    sgd = optx.OptaxMinimiser(optax.sgd(0.01), rtol=0.0, atol=0.0)
    res = run_stages([(sgd, 20), (sgd, 10**4)], train, y0, callback=stop)
    assert res.stop_reason == "callback" and stop.stop_reason == "patience"
    its = [it for it, _ in stop.history]
    assert its == list(range(1, res.num_iters + 1))  # cumulative across the stages
    assert res.num_iters - stop.best_iteration == 5
    stop.reset()
    assert stop.history == [] and stop.best_params is None


def test_validation_stopping_arguments():
    with pytest.raises(ValueError):
        ValidationStopping(jnp.sum, max_ratio=0.5)
    with pytest.raises(ValueError):
        ValidationStopping(jnp.sum, every=0)


def test_callback_next_stage_hands_over():
    """A callback returning NEXT_STAGE ends only the current stage: Adam stops when the
    loss falls below a threshold, and SSBroyden continues from there."""
    adam = optx.OptaxMinimiser(optax.adam(1e-2), rtol=0.0, atol=0.0)
    ssb = sso.SSBroyden(rtol=0.0, atol=0.0)
    switched = []

    def cb(it, params, state, loss):
        if not switched and loss < 3.0:
            switched.append(it)
            return NEXT_STAGE
        return False

    res = run_stages([(adam, 10**4), (ssb, 30)], rosenbrock, Y0, callback=cb, log_every=1)
    h = res.history
    n0 = switched[0]
    assert 0 < n0 < 10**4
    assert h.stage.count(0) == n0 + 1 and h.stage.count(1) == 30
    assert h.loss[n0] < 3.0 <= h.loss[n0 - 1]
    assert res.num_iters == n0 + 30 and res.stop_reason == "maxiter"
    # run alone reports the signal; True still stops the whole sequence
    one = run(adam, rosenbrock, Y0, maxiter=10**4, callback=lambda *a: NEXT_STAGE)
    assert one.stop_reason == "next_stage" and one.num_iters == 1
    both = run_stages([(adam, 10**4), (ssb, 30)], rosenbrock, Y0, callback=lambda *a: True)
    assert both.stop_reason == "callback" and both.num_iters == 1
