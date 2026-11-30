"""Natural gradient descent from randngd on a LeastSquaresProblem (skipped without randngd)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

randngd = pytest.importorskip("randngd")

import ssbroyden_optimistix as sso  # noqa: E402
from ssbroyden_optimistix import sciml  # noqa: E402
from ssbroyden_optimistix.contrib import run, run_stages  # noqa: E402


def _poisson():
    net = sciml.MLP([1, 6, 1])
    u = lambda p, x: net(p, x)[0]  # noqa: E731
    xi = jnp.linspace(0, 1, 20)[1:-1, None]
    xb = jnp.array([[0.0], [1.0]])
    p0 = net.init(jax.random.PRNGKey(0))
    prob = sciml.LeastSquaresProblem([
        (lambda p, x: -sciml.laplacian(u)(p, x) - jnp.pi**2 * jnp.sin(jnp.pi * x[0]), xi),
        (u, xb),
    ], p0)
    return prob, p0


def test_metric_matches_jacobians():
    prob, p0 = _poisson()
    G = prob.metric("full")(p0)
    dense = np.asarray(G.full())
    flat, unravel = jax.flatten_util.ravel_pytree(p0)
    expected = 0.0
    for r, x, w in prob.terms:
        J = jax.jacfwd(lambda f: jax.vmap(r, (None, 0))(unravel(f), x))(flat)
        expected = expected + w * J.T @ J
    np.testing.assert_allclose(dense, expected, rtol=1e-10, atol=1e-12)


def test_ngd_runs_through_contrib_and_after_ssbroyden():
    prob, p0 = _poisson()
    ngd = randngd.ngd_solver(randngd.NGDFull(prob.metric("full")))
    res = run(ngd, prob.loss, p0, maxiter=20)
    assert res.num_iters == 20
    assert res.final_loss < 1e-2 * float(prob.loss(p0))
    res2 = run_stages([(sso.SSBroyden(rtol=0.0, atol=0.0), 20), (ngd, 10)], prob.loss, p0)
    assert res2.num_iters == 30 and res2.history.stage[-1] == 1
