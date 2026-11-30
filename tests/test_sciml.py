"""The building blocks of ``ssbroyden_optimistix.sciml``."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ssbroyden_optimistix as sso
from ssbroyden_optimistix import sciml
from ssbroyden_optimistix.contrib import run


def test_sampling():
    key = jax.random.PRNGKey(0)
    x = sciml.uniform_box(key, [0, -1], [1, 2], 500)
    assert x.shape == (500, 2)
    assert jnp.all(x >= jnp.array([0, -1])) and jnp.all(x <= jnp.array([1, 2]))
    b = sciml.box_boundary(key, [0, 0, 0], [1, 2, 3], 300)
    on_face = jnp.isclose(b, 0.0) | jnp.isclose(b, jnp.array([1.0, 2.0, 3.0]))
    assert jnp.all(jnp.any(on_face, axis=1))
    b0 = sciml.box_boundary(key, [0, 0], [1, 1], 50, faces=[(0, 0)])
    assert jnp.all(b0[:, 0] == 0.0)
    assert sciml.grid([0, 0], [1, 1], [3, 4]).shape == (12, 2)


def test_operators():
    def u(p, x):
        return p * jnp.sin(x[0]) * x[1] ** 2

    x = jnp.array([0.3, 0.7])
    assert sciml.laplacian(u)(2.0, x) == pytest.approx(2.0 * (-jnp.sin(0.3) * 0.49 + 2 * jnp.sin(0.3)))
    assert sciml.laplacian(u, dims=(1,))(2.0, x) == pytest.approx(4.0 * jnp.sin(0.3))
    assert sciml.partial(u, 0)(2.0, x) == pytest.approx(2.0 * jnp.cos(0.3) * 0.49)
    np.testing.assert_allclose(sciml.gradient(u)(2.0, x),
                               [2.0 * jnp.cos(0.3) * 0.49, 4.0 * jnp.sin(0.3) * 0.7])
    v = lambda p, x: jnp.array([x[0] ** 2, x[0] * x[1]])  # noqa: E731
    assert sciml.divergence(v)(None, x) == pytest.approx(2 * 0.3 + 0.3)


def test_errors():
    x = jnp.linspace(0.0, 1.0, 101)[:, None]
    u_star = lambda x: jnp.sin(x[0])  # noqa: E731
    u = lambda x: 1.01 * jnp.sin(x[0])  # noqa: E731
    assert sciml.relative_l2_error(u, u_star, x) == pytest.approx(0.01)
    assert sciml.relative_l2_error(u, u_star, x, batch_size=7) == pytest.approx(0.01)
    assert sciml.relative_h1_error(u, u_star, x) == pytest.approx(0.01)


def test_problem_loss_and_weights():
    pts = jnp.arange(6.0).reshape(3, 2)
    prob = sciml.LeastSquaresProblem([
        (lambda p, x: p * x[0] - x[1], pts),
        (lambda p, x: p - 1.0, pts[:1], 4.0),
    ])
    p = 2.0
    r1 = p * pts[:, 0] - pts[:, 1]
    expected = 0.5 / 3 * jnp.sum(r1**2) + 0.5 * 4.0 * (p - 1.0) ** 2
    assert prob.loss(p) == pytest.approx(float(expected))
    assert sum(prob.term_losses(p)) == pytest.approx(float(expected))
    assert prob.num_points == 4


def test_models_shapes_and_counts():
    key = jax.random.PRNGKey(0)
    mlp = sciml.MLP([3, 5, 2])
    assert mlp(mlp.init(key), jnp.ones(3)).shape == (2,)
    assert sciml.num_params(mlp.init(key)) == 3 * 5 + 5 + 5 * 2 + 2
    don = sciml.DeepONet([10, 8, 4], [1, 8, 4])
    assert don(don.init(key), jnp.ones(10), jnp.ones(1)).shape == ()
    with pytest.raises(ValueError):
        sciml.DeepONet([10, 3], [1, 4])
    # The LDNet of test case 1a of Regazzoni et al.: 164 + 188 parameters.
    ld = sciml.LDNet(3, 2, 1, 1, [9, 9], [11, 11], dt=0.1)
    q = ld.init(key)
    assert sciml.num_params(q) == 352
    out = ld(q, jnp.ones(3), jnp.zeros((7, 1)), num_times=5)
    assert out.shape == (5, 7, 1)
    z = ld.latent(q, jnp.ones(3), 5)
    assert jnp.all(z[0] == 0.0)
    # Time-dependent inputs give the same result when they are constant.
    np.testing.assert_allclose(ld.latent(q, jnp.ones((5, 3)), 5), z)
    # Points that change with time: the same points at every time give the same output.
    x = jax.random.uniform(key, (7, 1))
    np.testing.assert_allclose(ld(q, jnp.ones(3), jnp.broadcast_to(x, (5, 7, 1)), 5),
                               ld(q, jnp.ones(3), x, 5))


def test_ldnet_options():
    key = jax.random.PRNGKey(1)
    # Equilibrium: zero signals keep the latent state at zero.
    ld = sciml.LDNet(2, 4, 1, 1, [8], [6], dt=0.1, equilibrium=True)
    q = ld.init(key)
    np.testing.assert_allclose(ld.latent(q, jnp.zeros((6, 2)), 6), 0.0, atol=1e-14)
    assert jnp.any(ld.latent(q, jnp.ones((6, 2)), 6) != 0.0)
    # Signals passed to the reconstruction: input width latent + signals + space.
    ld = sciml.LDNet(1, 1, 2, 2, [7, 7], [24], dt=0.1, signals_to_reconstruction=True)
    q = ld.init(key)
    assert q["reconstruction"][0][0].shape == (24, 1 + 1 + 2)  # (out, in)
    out = ld(q, jnp.linspace(0, 1, 5)[:, None], jnp.zeros((3, 2)), 5)
    assert out.shape == (5, 3, 2)


def test_mlp_fit_with_problem():
    """A small regression solved by SSBroyden through LeastSquaresProblem."""
    key = jax.random.PRNGKey(0)
    x = jnp.linspace(-1, 1, 40)[:, None]
    data = jnp.concatenate([x, jnp.sin(3 * x)], axis=1)
    net = sciml.MLP([1, 10, 1])
    prob = sciml.LeastSquaresProblem([(lambda p, d: net(p, d[:1])[0] - d[1], data)])
    p0 = net.init(key)
    res = run(sso.SSBroyden(rtol=0.0, atol=0.0), prob.loss, p0, maxiter=300)
    assert res.final_loss < 1e-3 * float(prob.loss(p0))


def test_pinn_poisson_1d():
    """-u'' = pi^2 sin(pi x) on (0, 1), u(0) = u(1) = 0."""
    net = sciml.MLP([1, 8, 1])
    u = lambda p, x: net(p, x)[0]  # noqa: E731
    xi = jnp.linspace(0, 1, 30)[1:-1, None]
    xb = jnp.array([[0.0], [1.0]])
    prob = sciml.LeastSquaresProblem([
        (lambda p, x: -sciml.laplacian(u)(p, x) - jnp.pi**2 * jnp.sin(jnp.pi * x[0]), xi),
        (u, xb),
    ])
    res = run(sso.SSBroyden(rtol=0.0, atol=0.0), prob.loss, net.init(jax.random.PRNGKey(1)),
              maxiter=500)
    err = sciml.relative_l2_error(lambda x: u(res.params, x),
                                  lambda x: jnp.sin(jnp.pi * x[0]),
                                  jnp.linspace(0, 1, 200)[:, None])
    assert err < 1e-2
