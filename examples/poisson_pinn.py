"""PINN for the Poisson equation in the unit cube, with natural gradient from randngd.

    -Delta u = 3 pi^2 prod_i sin(pi x_i)  in (0, 1)^3,   u = 0 on the boundary,

exact solution u* = prod_i sin(pi x_i); MLP 3-32-32-1 (tanh), 5,000 interior and 800
boundary collocation points (as in example.py of version 0.1). Every method gets the
same wall-clock budget from the same initial parameters. Natural gradient descent
(randngd, installed separately: pip install randngd) runs on the same
LeastSquaresProblem.

    python examples/poisson_pinn.py            # writes examples/results/poisson_pinn/seed0.json
    python examples/poisson_pinn.py --quick    # smoke test
"""

import jax
import jax.numpy as jnp

import ssbroyden_optimistix  # noqa: F401  (enables float64)
from ssbroyden_optimistix import sciml

from _common import benchmark, neural_methods, parser, save

args = parser(__doc__.splitlines()[0], budget=360.0).parse_args()
max_time = 5.0 if args.quick else args.max_time

dim = 3
key = jax.random.PRNGKey(args.seed)
k_net, k_in, k_bd, k_ev = jax.random.split(key, 4)
x_in = sciml.uniform_box(k_in, [0.0] * dim, [1.0] * dim, 5000)
x_bd = sciml.box_boundary(k_bd, [0.0] * dim, [1.0] * dim, 800)
x_ev = sciml.uniform_box(k_ev, [0.0] * dim, [1.0] * dim, 50_000)

net = sciml.MLP([dim, 32, 32, 1])
params0 = net.init(k_net)


def u(params, x):
    return net(params, x)[0]


def u_star(x):
    return jnp.prod(jnp.sin(jnp.pi * x))


def f(x):
    return dim * jnp.pi**2 * u_star(x)


problem = sciml.LeastSquaresProblem(
    [
        (lambda p, x: sciml.laplacian(u)(p, x) + f(x), x_in),
        (lambda p, x: u(p, x) - u_star(x), x_bd),
    ],
    params0,
)


def metrics(params):
    return {
        "l2": sciml.relative_l2_error(lambda x: u(params, x), u_star, x_ev),
        "h1": sciml.relative_h1_error(lambda x: u(params, x), u_star, x_ev),
    }


methods = neural_methods(adam_lr=1e-3, adam_iters=1000, names=args.methods)
try:
    import randngd

    methods["NGD (randngd)"] = [(randngd.ngd_solver(randngd.NGDFull(problem.metric("full"))), 10**7)]
except ImportError:
    print("randngd not installed: natural gradient descent skipped")

results = benchmark(methods, problem.loss, params0, max_time=max_time,
                    log_every=1 if args.quick else 50, metrics=metrics, only=args.methods)
save("poisson_pinn", {
    "problem": "Poisson 3D PINN",
    "num_params": sciml.num_params(params0),
    "num_points": problem.num_points,
    "max_time": max_time,
    "seed": args.seed,
    "results": results,
}, args)
