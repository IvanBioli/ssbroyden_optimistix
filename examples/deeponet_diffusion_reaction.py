"""DeepONet for a diffusion-reaction solution operator u -> s(x, t).

    s_t = D s_xx + k s^2 + u(x),  x in (0, 1), t in (0, 1],  s = 0 at t = 0, x = 0, x = 1,

with D = k = 0.01: the diffusion-reaction system of Lu, Jin, Pang, Zhang, Karniadakis,
"Learning nonlinear operators via DeepONet based on the universal approximation
theorem of operators", Nat. Mach. Intell. 3, 218-229 (2021). Source terms u are samples
of a Gaussian random field (squared-exponential covariance, length scale 0.2), seen by
the branch network at 101 equispaced sensors; s is computed on a 101 x 101 grid in
(x, t) with central differences in space, Crank-Nicolson for the diffusion and the
reaction and source terms explicit. 1,000 training functions with 10 random query
points (x, t) each, 1,000 test functions with 100 query points each. Branch 101-40-40,
trunk 2-40-40 (tanh). All data is generated from the seed.

    python examples/deeponet_diffusion_reaction.py          # results/deeponet_diffusion_reaction/seed0.json
    python examples/deeponet_diffusion_reaction.py --quick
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

D, K = 0.01, 0.01
grid, sample = grf_sampler(1001, 0.2)
x = grid[::10]  # 101 points: sensors and solution grid
nx = len(x)
t = jnp.linspace(0.0, 1.0, 101)
dx, dt = x[1] - x[0], t[1] - t[0]
lap = (jnp.diag(-2.0 * jnp.ones(nx - 2)) + jnp.diag(jnp.ones(nx - 3), 1)
       + jnp.diag(jnp.ones(nx - 3), -1)) / dx**2
A_inv = jnp.linalg.inv(jnp.eye(nx - 2) - 0.5 * dt * D * lap)
B = jnp.eye(nx - 2) + 0.5 * dt * D * lap


def solve(u):
    """u: (n_funcs, nx) -> s: (n_funcs, nt, nx), Dirichlet zero at both ends."""
    ui = u[:, 1:-1]

    def step(s, _):
        s = (s @ B.T + dt * (K * s**2 + ui)) @ A_inv.T
        return s, s

    s0 = jnp.zeros_like(ui)
    _, s = jax.lax.scan(step, s0, None, length=len(t) - 1)
    s = jnp.concatenate([s0[None], s], axis=0).transpose(1, 0, 2)
    return jnp.pad(s, ((0, 0), (0, 0), (1, 1)))


def data(key, n_funcs, n_query):
    k_u, k_y = jax.random.split(key)
    u = sample(k_u, n_funcs)[:, ::10]
    s = solve(u).reshape(n_funcs, -1)
    idx = jax.random.randint(k_y, (n_funcs, n_query), 0, len(t) * nx)
    xt = jnp.stack([x[idx % nx], t[idx // nx]], axis=-1)
    return u, xt, jnp.take_along_axis(s, idx, axis=1)


u_tr, y_tr, s_tr = data(k_train, 1000, 10)
u_te, y_te, s_te = data(k_test, 1000, 100)
m = u_tr.shape[1]

net = sciml.DeepONet([m, 40, 40], [2, 40, 40])
params0 = net.init(k_net)

rows = jnp.concatenate([jnp.repeat(u_tr, y_tr.shape[1], axis=0), y_tr.reshape(-1, 2),
                        s_tr.reshape(-1, 1)], axis=1)
problem = sciml.LeastSquaresProblem(
    [(lambda p, r: net(p, r[:m], r[m:m + 2]) - r[m + 2], rows)], params0)


def metrics(params):
    pred = jax.vmap(lambda u, y: jax.vmap(lambda yi: net(params, u, yi))(y))(u_te, y_te)
    rel = jnp.linalg.norm(pred - s_te, axis=1) / jnp.linalg.norm(s_te, axis=1)
    return {"test_rel_l2": jnp.mean(rel)}


results = benchmark(neural_methods(adam_lr=1e-3, adam_iters=1000, names=args.methods), problem.loss, params0,
                    max_time=max_time, log_every=1 if args.quick else 50, metrics=metrics, only=args.methods)
save("deeponet_diffusion_reaction", {
    "problem": "DeepONet, diffusion-reaction",
    "num_params": sciml.num_params(params0),
    "num_train_pairs": int(rows.shape[0]),
    "max_time": max_time,
    "seed": args.seed,
    "results": results,
}, args)
