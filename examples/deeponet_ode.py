"""DeepONet for a nonlinear ODE solution operator u -> s, s' = -s^2 + u, s(0) = 0 on [0, 1].

The nonlinear dynamic system of Lu, Jin, Pang, Zhang, Karniadakis, "Learning nonlinear
operators via DeepONet based on the universal approximation theorem of operators",
Nat. Mach. Intell. 3, 218-229 (2021). Input functions u are samples of a Gaussian
random field (squared-exponential covariance, length scale 0.2) on a grid of 1,001
points, seen by the branch network at 101 equispaced sensors; s is computed with the
classical Runge-Kutta method with step 0.002 (u at the grid points), giving s on 501
points. For some samples the solution blows up in finite time (s' = -s^2 + u with u
negative enough); samples with max |s| > 10 (about 0.3%) are discarded and redrawn.
1,000 training functions with 10 random query points each, 1,000 test
functions with 100 query points each. Branch 101-40-40, trunk 1-40-40 (tanh), as in
the antiderivative example. All data is generated from the seed.

    python examples/deeponet_ode.py          # results/deeponet_ode/seed0.json
    python examples/deeponet_ode.py --quick
"""

import jax
import jax.numpy as jnp

import ssbroyden_optimistix  # noqa: F401  (enables float64)
from ssbroyden_optimistix import sciml

from _common import benchmark, neural_methods, parser, save
from _grf import grf_sampler

args = parser(__doc__.splitlines()[0], budget=360.0).parse_args()
max_time = 5.0 if args.quick else args.max_time
key = jax.random.PRNGKey(args.seed)
k_net, k_train, k_test = jax.random.split(key, 3)

grid, sample = grf_sampler(1001, 0.2)
H = 2 * (grid[1] - grid[0])
x_sol = grid[::2]  # 501 points where s is computed


def solve(u):
    """RK4 with step H for s' = -s^2 + u, u given at the grid points; u: (n_funcs, 1001)."""
    g = lambda s, ui: -s**2 + ui

    def step(s, i):
        u0, u1, u2 = u[:, 2 * i], u[:, 2 * i + 1], u[:, 2 * i + 2]
        k1 = g(s, u0)
        k2 = g(s + 0.5 * H * k1, u1)
        k3 = g(s + 0.5 * H * k2, u1)
        k4 = g(s + H * k3, u2)
        s = s + H / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return s, s

    s0 = jnp.zeros(u.shape[0])
    _, s = jax.lax.scan(step, s0, jnp.arange(len(x_sol) - 1))
    return jnp.concatenate([s0[:, None], s.T], axis=1)  # (n_funcs, 501)


def data(key, n_funcs, n_query):
    k_u, k_y = jax.random.split(key)
    u = sample(k_u, 2 * n_funcs)
    s = solve(u)
    ok = jnp.all(jnp.abs(s) <= 10.0, axis=1)  # NaN/inf also fail this test
    u, s = u[ok][:n_funcs], s[ok][:n_funcs]
    idx = jax.random.randint(k_y, (n_funcs, n_query), 0, len(x_sol))
    return u[:, ::10], x_sol[idx], jnp.take_along_axis(s, idx, axis=1)


u_tr, y_tr, s_tr = data(k_train, 1000, 10)
u_te, y_te, s_te = data(k_test, 1000, 100)
m = u_tr.shape[1]

net = sciml.DeepONet([m, 40, 40], [1, 40, 40])
params0 = net.init(k_net)

rows = jnp.concatenate([jnp.repeat(u_tr, y_tr.shape[1], axis=0), y_tr.reshape(-1, 1),
                        s_tr.reshape(-1, 1)], axis=1)
problem = sciml.LeastSquaresProblem(
    [(lambda p, r: net(p, r[:m], r[m:m + 1]) - r[m + 1], rows)], params0)


def metrics(params):
    pred = jax.vmap(lambda u, y: jax.vmap(lambda yi: net(params, u, yi[None]))(y))(u_te, y_te)
    rel = jnp.linalg.norm(pred - s_te, axis=1) / jnp.linalg.norm(s_te, axis=1)
    return {"test_rel_l2": jnp.mean(rel)}


results = benchmark(neural_methods(adam_lr=1e-3, adam_iters=1000, names=args.methods), problem.loss, params0,
                    max_time=max_time, log_every=1 if args.quick else 50, metrics=metrics, only=args.methods)
save("deeponet_ode", {
    "problem": "DeepONet, nonlinear ODE",
    "num_params": sciml.num_params(params0),
    "num_train_pairs": int(rows.shape[0]),
    "max_time": max_time,
    "seed": args.seed,
    "results": results,
}, args)
