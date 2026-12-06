"""Latent dynamics network for a lid-driven cavity flow (incompressible Navier-Stokes).

Test case 2 of Regazzoni, Pagani, Salvador, Dede', Quarteroni, "Learning the intrinsic
dynamics of spatio-temporal processes through Latent Dynamics Networks", Nat. Commun.
15, 1834 (2024), with its data (doi:10.5281/zenodo.10436827, CC-BY-4.0): the velocity
field in a square cavity driven by a time-dependent lid velocity. The architecture
(1 latent state, dynamics 2-7-7-1, reconstruction 4-24-24-24-24-2 taking the latent
state, the lid velocity and the point, output map (o^3 + 0.05 o) / 1.05),
normalisation, time step (0.2, reference time 5.4), 200 random points per sample and
time for training, the loss (mean squared velocity error plus 0.1 times the mean
squared error of the velocity direction) and the data split (80 samples of 20 time
units for training, 20 samples of 20 time units for validation, 10 samples of 40 time
units for testing) follow the JAX port of that test case; Adam runs 1,000 iterations
with learning rate 1e-2 before the quasi-Newton stage, as there. Every method runs for
the whole budget; the errors reported (make_figures.py) are those of the logged
parameters selected by the validation NRMSE of the velocity (_select.py: the lowest
maximum over the point and the 5 logs on each side; on all grid points, as
the test error; the reference script evaluates its validation loss on 200 random
points per sample and time).

The three data files are read from the 7.6 GB Zenodo archive with HTTP range requests
on the first run and stored in examples/data/.

    python examples/ldnet_ns.py          # results/ldnet_ns/seed0.json
    python examples/ldnet_ns.py --quick
"""

import os

import jax
import jax.numpy as jnp
import numpy as np

import ssbroyden_optimistix  # noqa: F401  (enables float64)
from ssbroyden_optimistix import sciml

from _common import benchmark, neural_methods, parser, save
from _zenodo import fetch_many, load_npy_dict

SHA256 = {
    "NS/T20_80samples.npy": "dfac57628fa172b9e7f006090684831d902391c19b379e740eb3222e49fa9f3f",
    "NS/T40_10samples.npy": "b78f1594601aac61cdb1f38565c8dc542fba5e451ea6a4d8455d5175dfaa9833",
    "NS/T20_20samples.npy": "ea19fada9cd7bbe3b5a2ba99efa1444989e62df83059686ca5d3d482e78b1dff",
}
args = parser(__doc__.splitlines()[0], budget=360.0).parse_args()
max_time = 5.0 if args.quick else args.max_time

here = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(here, "data")
hashes = fetch_many(list(SHA256), data_dir)
for m, h in SHA256.items():
    if h is not None and hashes[m] != h:
        raise RuntimeError(f"checksum mismatch for {m}: {hashes[m]}")

DT, DT_REF, SCALE = 0.2, 5.4, 20.0


def load(member):
    d = load_npy_dict(os.path.join(data_dir, member))
    X, Y = np.meshgrid(d["x"], d["y"])
    points = np.stack([X.ravel(), Y.ravel()], axis=1) * 2.0 - 1.0  # [0, 1]^2 -> [-1, 1]^2
    t = np.asarray(d["t"])
    times = np.arange(t[0], t[-1] + DT * 1e-10, DT)
    interp = lambda v: np.apply_along_axis(lambda c: np.interp(times, t, c), 1, v)
    signal = interp(np.asarray(d["velocity_top"]))[..., None] / SCALE           # (S, T, 1)
    fields = np.stack([interp(np.asarray(d["ux"])), interp(np.asarray(d["uy"]))], -1) / SCALE
    return points, signal, fields                                                 # (S, T, P, 2)


points, s_tr, f_tr = load("NS/T20_80samples.npy")
points_te, s_te, f_te = load("NS/T40_10samples.npy")
points_va, s_va, f_va = load("NS/T20_20samples.npy")
S, T, P = f_tr.shape[:3]

# 200 random points per training sample and time.
rng = np.random.default_rng(args.seed)
pick = np.stack([np.stack([rng.choice(P, 200, replace=False) for _ in range(T)])
                 for _ in range(S)])                                            # (S, T, 200)
x_tr = points[pick]                                                             # (S, T, 200, 2)
y_tr = np.take_along_axis(f_tr, pick[..., None], axis=2)                        # (S, T, 200, 2)
del f_tr

net = sciml.LDNet(num_inputs=1, num_latent=1, space_dim=2, num_fields=2,
                  dynamics_sizes=[7, 7], reconstruction_sizes=[24] * 4, dt=DT / DT_REF,
                  signals_to_reconstruction=True)
params0 = net.init(jax.random.PRNGKey(args.seed))


def velocity(q, sig, x, num_times):
    o = net(q, sig, x, num_times)
    return (o**3 + 0.05 * o) / 1.05


def direction(v):
    return v / (1e-4 + jnp.linalg.norm(v, axis=-1, keepdims=True))


# One "point" per training sample: [signal, point coordinates, velocity], flattened.
n_s, n_x = T, T * 200 * 2
rows = jnp.asarray(np.concatenate([s_tr.reshape(S, -1), x_tr.reshape(S, -1),
                                   y_tr.reshape(S, -1)], axis=1))


def split(r):
    return r[:n_s].reshape(T, 1), r[n_s:n_s + n_x].reshape(T, 200, 2), r[n_s + n_x:].reshape(T, 200, 2)


def velocity_residual(q, r):
    sig, x, y = split(r)
    return (velocity(q, sig, x, T) - y).ravel()


def direction_residual(q, r):
    sig, x, y = split(r)
    return (direction(velocity(q, sig, x, T)) - direction(y)).ravel()


problem = sciml.LeastSquaresProblem(
    [(velocity_residual, rows, 2.0 / y_tr.size), (direction_residual, rows, 0.2 / y_tr.size)],
    params0)

sets = {k: (jnp.asarray(s), jnp.asarray(f), jnp.asarray(pts), float(f.max() - f.min()))
        for k, pts, s, f in (("test", points_te, s_te, f_te), ("val", points_va, s_va, f_va))}
del f_te, f_va


def nrmse(q, sig, f, pts, range_f):
    num_times = sig.shape[1]
    sq = jax.lax.map(lambda a: jnp.sum((velocity(q, a[0], pts, num_times) - a[1]) ** 2),
                     (sig, f))
    return jnp.sqrt(jnp.sum(sq) / f.size) / range_f


def metrics(q):
    return {f"{k}_nrmse": nrmse(q, *v) for k, v in sets.items()}


methods = neural_methods(adam_lr=1e-2, adam_iters=1000, names=args.methods)
results = benchmark(methods, problem.loss, params0, max_time=max_time,
                    log_every=1 if args.quick else 50, metrics=metrics, only=args.methods, select="val_nrmse")
save("ldnet_ns", {
    "problem": "LDNet, lid-driven cavity (test case 2)",
    "num_params": sciml.num_params(params0),
    "num_train_samples": int(S),
    "num_val_samples": int(s_va.shape[0]),
    "data_sha256": hashes,
    "max_time": max_time,
    "seed": args.seed,
    "results": results,
}, args)
