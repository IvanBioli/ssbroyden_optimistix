"""PINN for the Kovasznay flow (steady incompressible Navier-Stokes, Re = 40).

    -nu Delta u + (u . grad) u + grad p = 0,  div u = 0   in (-1/2, 1) x (-1/2, 3/2),
    u = u* on the boundary,  nu = 1 / Re,

with Kovasznay's exact solution; the setting of the kovasznay2d example of randngd:
velocity and pressure are separate networks and the parameters are the pair
(params_u, params_p). MLPs 2-32-32-2 and 2-32-32-1 (tanh), 5,000 interior and 800
boundary points, as in the Poisson example. The pressure error is computed after
removing the mean (the pressure is determined up to a constant). Every method gets
the same wall-clock budget from the same initial parameters.

    python examples/kovasznay_pinn.py         # writes examples/results/kovasznay_pinn/seed0.json
    python examples/kovasznay_pinn.py --quick # smoke test
"""

import jax
import jax.numpy as jnp

import ssbroyden_optimistix  # noqa: F401  (enables float64)
from ssbroyden_optimistix import sciml

from _common import benchmark, neural_methods, parser, save

args = parser(__doc__.splitlines()[0], budget=360.0).parse_args()
max_time = 5.0 if args.quick else args.max_time

RE = 40.0
nu = 1.0 / RE
lam = 1.0 / (2.0 * nu) - jnp.sqrt(1.0 / (4.0 * nu**2) + 4.0 * jnp.pi**2)
lo, hi = [-0.5, -0.5], [1.0, 1.5]
key = jax.random.PRNGKey(args.seed)
k_u, k_p, k_in, k_bd, k_ev = jax.random.split(key, 5)
x_in = sciml.uniform_box(k_in, lo, hi, 5000)
x_bd = sciml.box_boundary(k_bd, lo, hi, 800)
x_ev = sciml.uniform_box(k_ev, lo, hi, 50_000)

net_u = sciml.MLP([2, 32, 32, 2])
net_p = sciml.MLP([2, 32, 32, 1])
params0 = (net_u.init(k_u), net_p.init(k_p))


def vel(params, x):
    return net_u(params[0], x)


def pres(params, x):
    return net_p(params[1], x)[0]


def u_star(x):
    e = jnp.exp(lam * x[0])
    return jnp.array([1.0 - e * jnp.cos(2 * jnp.pi * x[1]),
                      lam / (2 * jnp.pi) * e * jnp.sin(2 * jnp.pi * x[1])])


def p_star(x):
    return 0.5 * (1.0 - jnp.exp(2.0 * lam * x[0]))


def momentum(params, x):
    return (-nu * sciml.laplacian(vel)(params, x)
            + sciml.gradient(vel)(params, x) @ vel(params, x)
            + sciml.gradient(pres)(params, x))


problem = sciml.LeastSquaresProblem(
    [
        (momentum, x_in),
        (sciml.divergence(vel), x_in),
        (lambda p, x: vel(p, x) - u_star(x), x_bd),
    ],
    params0,
)


def metrics(params):
    p_pred = jax.vmap(lambda x: pres(params, x))(x_ev)
    p_ref = jax.vmap(p_star)(x_ev)
    p_err = jnp.linalg.norm((p_pred - p_pred.mean()) - (p_ref - p_ref.mean())) / jnp.linalg.norm(
        p_ref - p_ref.mean())
    return {"l2": sciml.relative_l2_error(lambda x: vel(params, x), u_star, x_ev),
            "l2_p": p_err}


methods = neural_methods(adam_lr=1e-3, adam_iters=1000, names=args.methods)
try:
    import randngd

    methods["NGD (randngd)"] = [(randngd.ngd_solver(randngd.NGDFull(problem.metric("full"))), 10**7)]
except ImportError:
    print("randngd not installed: natural gradient descent skipped")

results = benchmark(methods, problem.loss, params0, max_time=max_time,
                    log_every=1 if args.quick else 50, metrics=metrics, only=args.methods)
save("kovasznay_pinn", {
    "problem": "Kovasznay flow PINN",
    "num_params": sciml.num_params(params0),
    "num_points": problem.num_points,
    "max_time": max_time,
    "seed": args.seed,
    "results": results,
}, args)
