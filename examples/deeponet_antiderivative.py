"""DeepONet for the antiderivative operator u -> s, s(y) = int_0^y u(t) dt on [0, 1].

Input functions u are samples of a Gaussian random field with squared-exponential
covariance (length scale 0.2), drawn on a grid of 1,001 points and seen by the branch
network at 101 equispaced sensors; s is computed with the cumulative trapezoidal rule
on the same grid. 1,000 training functions with 10 random query points each, 1,000
test functions with 100 query points each. Branch 101-40-40, trunk 1-40-40 (tanh).
All data is generated from the seed, nothing is downloaded.

    python examples/deeponet_antiderivative.py         # results/deeponet_antiderivative/seed0.json
    python examples/deeponet_antiderivative.py --quick
"""

import jax
import jax.numpy as jnp

import ssbroyden_optimistix  # noqa: F401  (enables float64)
from ssbroyden_optimistix import sciml

from _common import benchmark, neural_methods, parser, save

args = parser(__doc__.splitlines()[0], budget=360.0).parse_args()
max_time = 5.0 if args.quick else args.max_time
key = jax.random.PRNGKey(args.seed)
k_net, k_train, k_test = jax.random.split(key, 3)

n_grid, sensor_stride, length_scale = 1001, 10, 0.2
grid = jnp.linspace(0.0, 1.0, n_grid)
cov = jnp.exp(-0.5 * (grid[:, None] - grid[None, :]) ** 2 / length_scale**2)
evals, evecs = jnp.linalg.eigh(cov)
keep = evals > 1e-12 * evals[-1]
kl = evecs[:, keep] * jnp.sqrt(evals[keep])  # Karhunen-Loeve factor


def data(key, n_funcs, n_query):
    k_u, k_y = jax.random.split(key)
    u = (kl @ jax.random.normal(k_u, (kl.shape[1], n_funcs))).T  # (n_funcs, n_grid)
    h = grid[1] - grid[0]
    s = jnp.concatenate([jnp.zeros((n_funcs, 1)),
                         jnp.cumsum(0.5 * h * (u[:, 1:] + u[:, :-1]), axis=1)], axis=1)
    idx = jax.random.randint(k_y, (n_funcs, n_query), 0, n_grid)
    sensors = u[:, ::sensor_stride]
    y = grid[idx]
    target = jnp.take_along_axis(s, idx, axis=1)
    return sensors, y, target


u_tr, y_tr, s_tr = data(k_train, 1000, 10)
u_te, y_te, s_te = data(k_test, 1000, 100)
m = u_tr.shape[1]

net = sciml.DeepONet([m, 40, 40], [1, 40, 40])
params0 = net.init(k_net)

# One "point" per (function, query) pair: [u at the sensors, y, s(y)].
rows = jnp.concatenate([
    jnp.repeat(u_tr, y_tr.shape[1], axis=0),
    y_tr.reshape(-1, 1),
    s_tr.reshape(-1, 1),
], axis=1)
problem = sciml.LeastSquaresProblem(
    [(lambda p, r: net(p, r[:m], r[m:m + 1]) - r[m + 1], rows)], params0)


def predict(params, u, y):
    return jax.vmap(lambda yi: net(params, u, yi[None]))(y)


def metrics(params):
    pred = jax.vmap(predict, (None, 0, 0))(params, u_te, y_te)
    rel = jnp.linalg.norm(pred - s_te, axis=1) / jnp.linalg.norm(s_te, axis=1)
    return {"test_rel_l2": jnp.mean(rel)}


results = benchmark(neural_methods(adam_lr=1e-3, adam_iters=1000, names=args.methods), problem.loss, params0,
                    max_time=max_time, log_every=1 if args.quick else 50, metrics=metrics, only=args.methods)
save("deeponet_antiderivative", {
    "problem": "DeepONet, antiderivative operator",
    "num_params": sciml.num_params(params0),
    "num_train_pairs": int(rows.shape[0]),
    "max_time": max_time,
    "seed": args.seed,
    "results": results,
}, args)
