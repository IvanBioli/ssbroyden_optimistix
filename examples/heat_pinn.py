"""PINN for the heat equation in 3+1 dimensions, with natural gradient from randngd.

    u_t - (1/4) Delta u = 0   in (0, 1) x (0, 1)^3,
    u = u* on the lateral boundary and at t = 0,
    u*(t, x) = exp(-pi^2 t / 4) (cos(pi x_1) + cos(pi x_2) + cos(pi x_3)),

the space-time setting of the heat3p1d example of randngd (time is coordinate 0;
boundary and initial points are drawn together on the parabolic boundary; boundary
residual 2 (u - u*)). MLP 4-32-32-1 (tanh), 5,000 interior and 800 boundary points,
as in the Poisson example. Every method gets the same wall-clock budget from the same
initial parameters.

    python examples/heat_pinn.py            # writes examples/results/heat_pinn/seed0.json
    python examples/heat_pinn.py --quick    # smoke test
"""

import jax
import jax.numpy as jnp

import ssbroyden_optimistix  # noqa: F401  (enables float64)
from ssbroyden_optimistix import sciml

from _common import benchmark, neural_methods, parser, save

args = parser(__doc__.splitlines()[0], budget=360.0).parse_args()
max_time = 5.0 if args.quick else args.max_time

dim = 4  # (t, x_1, x_2, x_3)
lo, hi = [0.0] * dim, [1.0] * dim
parabolic = [(0, 0)] + [(i, s) for i in range(1, dim) for s in (0, 1)]
key = jax.random.PRNGKey(args.seed)
k_net, k_in, k_bd, k_ev = jax.random.split(key, 4)
x_in = sciml.uniform_box(k_in, lo, hi, 5000)
x_bd = sciml.box_boundary(k_bd, lo, hi, 800, faces=parabolic)
x_ev = sciml.uniform_box(k_ev, lo, hi, 50_000)

net = sciml.MLP([dim, 32, 32, 1])
params0 = net.init(k_net)


def u(params, z):
    return net(params, z)[0]


def u_star(z):
    return jnp.exp(-jnp.pi**2 * z[0] / 4) * jnp.sum(jnp.cos(jnp.pi * z[1:]))


problem = sciml.LeastSquaresProblem(
    [
        (lambda p, z: sciml.partial(u, 0)(p, z) - 0.25 * sciml.laplacian(u, dims=(1, 2, 3))(p, z),
         x_in),
        (lambda p, z: 2.0 * (u(p, z) - u_star(z)), x_bd),
    ],
    params0,
)


def metrics(params):
    return {
        "l2": sciml.relative_l2_error(lambda z: u(params, z), u_star, x_ev),
        "h1": sciml.relative_h1_error(lambda z: u(params, z), u_star, x_ev),
    }


methods = neural_methods(adam_lr=1e-3, adam_iters=1000, names=args.methods)
try:
    import randngd

    methods["NGD (randngd)"] = [(randngd.ngd_solver(randngd.NGDFull(problem.metric("full"))), 10**7)]
except ImportError:
    print("randngd not installed: natural gradient descent skipped")

results = benchmark(methods, problem.loss, params0, max_time=max_time,
                    log_every=1 if args.quick else 50, metrics=metrics, only=args.methods)
save("heat_pinn", {
    "problem": "Heat 3+1D PINN",
    "num_params": sciml.num_params(params0),
    "num_points": problem.num_points,
    "max_time": max_time,
    "seed": args.seed,
    "results": results,
}, args)
