"""Unconstrained test problems of More, Garbow and Hillstrom (ACM TOMS 7, 17-41, 1981).

Each problem is a sum of squares f(x) = sum_i f_i(x)^2, minimised from the standard
starting point of the paper. A run stops at the first accepted iterate with
||grad f||_inf <= 1e-6, or after 10,000 accepted iterations.
The solvers of this package (Zoom line search) are compared with the BFGS and L-BFGS
of Optimistix (backtracking Armijo line search). On the problems in SCALE_FIRST_STEP the
Zoom searches use `scale_first_step=True`: there the gradient at the starting point is
so large (about 1e14 for Variably dimensioned) that the first search, starting from the
unit step, finds no decrease within its 30 trials. On the problems in ARMIJO the
solvers of this package use the backtracking Armijo search of Optimistix instead of
Zoom: with Zoom they stop there at a stationary point with a larger value of f than
the one the Armijo search leads to. Small problems run fastest on the CPU, so this
script uses it.

    python examples/test_functions.py        # results/test_functions.json
    python examples/test_functions.py --quick
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import optimistix as optx  # noqa: E402

import ssbroyden_optimistix as sso  # noqa: E402
from ssbroyden_optimistix.contrib import run  # noqa: E402

from _common import parser, save  # noqa: E402


def ext_rosenbrock(x):
    a, b = x[0::2], x[1::2]
    return jnp.concatenate([10.0 * (b - a**2), 1.0 - a])


def ext_powell(x):
    x1, x2, x3, x4 = x[0::4], x[1::4], x[2::4], x[3::4]
    return jnp.concatenate([x1 + 10 * x2, jnp.sqrt(5.0) * (x3 - x4), (x2 - 2 * x3) ** 2,
                            jnp.sqrt(10.0) * (x1 - x4) ** 2])


def wood(x):
    x1, x2, x3, x4 = x
    return jnp.array([10 * (x2 - x1**2), 1 - x1, jnp.sqrt(90.0) * (x4 - x3**2), 1 - x3,
                      jnp.sqrt(10.0) * (x2 + x4 - 2), (x2 - x4) / jnp.sqrt(10.0)])


def trigonometric(x):
    n = x.shape[0]
    i = jnp.arange(1, n + 1)
    return n - jnp.sum(jnp.cos(x)) + i * (1 - jnp.cos(x)) - jnp.sin(x)


def broyden_tridiagonal(x):
    xp = jnp.pad(x, 1)
    return (3 - 2 * x) * x - xp[:-2] - 2 * xp[2:] + 1


def variably_dimensioned(x):
    n = x.shape[0]
    s = jnp.sum(jnp.arange(1, n + 1) * (x - 1))
    return jnp.concatenate([x - 1, jnp.array([s, s**2])])


def penalty_1(x):
    return jnp.concatenate([jnp.sqrt(1e-5) * (x - 1), jnp.array([jnp.sum(x**2) - 0.25])])


def discrete_bvp(x):
    n = x.shape[0]
    h = 1.0 / (n + 1)
    t = h * jnp.arange(1, n + 1)
    xp = jnp.pad(x, 1)
    return 2 * x - xp[:-2] - xp[2:] + h**2 * (x + t + 1) ** 3 / 2


def x0_of(name, n):
    j = jnp.arange(1, n + 1, dtype=float)
    return {
        "Rosenbrock": jnp.array([-1.2, 1.0]),
        "Extended Rosenbrock": jnp.tile(jnp.array([-1.2, 1.0]), n // 2),
        "Extended Powell singular": jnp.tile(jnp.array([3.0, -1.0, 0.0, 1.0]), n // 4),
        "Wood": jnp.array([-3.0, -1.0, -3.0, -1.0]),
        "Trigonometric": jnp.full(n, 1.0 / n),
        "Broyden tridiagonal": -jnp.ones(n),
        "Variably dimensioned": 1 - j / n,
        "Penalty I": j,
        "Discrete boundary value": (j / (n + 1)) * (j / (n + 1) - 1),
    }[name]


PROBLEMS = [  # name, residuals, n
    ("Rosenbrock", ext_rosenbrock, 2),
    ("Extended Rosenbrock", ext_rosenbrock, 100),
    ("Extended Powell singular", ext_powell, 100),
    ("Wood", wood, 4),
    ("Trigonometric", trigonometric, 100),
    ("Broyden tridiagonal", broyden_tridiagonal, 100),
    ("Variably dimensioned", variably_dimensioned, 100),
    ("Penalty I", penalty_1, 10),
    ("Discrete boundary value", discrete_bvp, 100),
]

# Problems on which the Zoom searches scale the first trial step by 1 / ||grad f(x0)||.
SCALE_FIRST_STEP = {"Variably dimensioned"}

# Problems on which the solvers of this package use optx.BacktrackingArmijo().
ARMIJO = {"Broyden tridiagonal"}

SOLVERS = {  # name -> solver, given the line search of this package's solvers
    "SSBroyden": lambda s: sso.SSBroyden(rtol=0.0, atol=0.0, search=s),
    "SSBFGS": lambda s: sso.SSBFGS(rtol=0.0, atol=0.0, search=s),
    "BFGS": lambda s: sso.BFGS(rtol=0.0, atol=0.0, search=s),
    "L-BFGS": lambda s: sso.LBFGS(rtol=0.0, atol=0.0, history_length=10, search=s),
    "BFGS (Optimistix)": lambda s: optx.BFGS(rtol=0.0, atol=0.0),
    "L-BFGS (Optimistix)": lambda s: optx.LBFGS(rtol=0.0, atol=0.0, history_length=10),
}

if __name__ == "__main__":
    args = parser(__doc__.splitlines()[0], budget=60.0).parse_args()
    maxiter = 200 if args.quick else 10_000
    results = {}
    for name, res_fn, n in PROBLEMS:
        f = jax.jit(lambda x, r=res_fn: jnp.sum(r(x) ** 2))
        grad = jax.jit(jax.grad(f))
        x0 = x0_of(name, n)
        tol = 1e-6
        scaled = name in SCALE_FIRST_STEP
        armijo = name in ARMIJO
        if armijo:
            search = optx.BacktrackingArmijo()
        else:
            search = sso.Zoom(initial_guess_strategy="one", scale_first_step=scaled)
        results[name] = {"n": n, "f0": float(f(x0)), "tol": tol,
                         "scale_first_step": scaled, "armijo": armijo, "solvers": {}}
        for sname, make in SOLVERS.items():
            def stop(it, x, state, loss):
                return bool(jnp.max(jnp.abs(grad(x))) <= tol)

            r = run(make(search), f, x0, maxiter=maxiter, callback=stop, max_time=args.max_time)
            ok = r.stop_reason == "callback"
            results[name]["solvers"][sname] = {
                "converged": ok, "num_iters": r.num_iters, "num_steps": r.num_steps,
                "time": r.time, "final_f": r.final_loss, "stop_reason": r.stop_reason,
                "grad_inf_norm": float(jnp.max(jnp.abs(grad(r.params)))),
            }
            print(f"{name:26s} n={n:3d} {sname:18s} {'ok ' if ok else 'NO '} "
                  f"it {r.num_iters:6d} evals {r.num_steps:6d} f {r.final_loss:.2e} "
                  f"time {r.time:.2f}s")
    save("test_functions", {"criterion": "||g||_inf <= 1e-6", "maxiter": maxiter,
                            "results": results}, args)
