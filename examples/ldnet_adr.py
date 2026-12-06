"""Latent dynamics network for an advection-diffusion-reaction equation.

Test case 1a of Regazzoni, Pagani, Salvador, Dede', Quarteroni, "Learning the
intrinsic dynamics of spatio-temporal processes through Latent Dynamics Networks",
Nat. Commun. 15, 1834 (2024), with its data (doi:10.5281/zenodo.10436827, CC-BY-4.0):
1D ADR equation with three parameters (diffusion, transport, reaction). The
architecture, normalisation, time step (0.05, reference time 0.5) and split
(samples 0-99 for training, 100-199 for validation, 200-299 for testing) follow the
JAX port of that test case; the loss is the mean squared error on the normalised
fields. Every method runs for the whole budget; the errors reported (make_figures.py)
are those of the logged parameters selected by the validation NRMSE (_select.py: the
point with the lowest maximum of the validation NRMSE over it and the 5 logs on each
side).

The data file (41 MB) is read from the 7.6 GB Zenodo archive with HTTP range
requests on the first run and stored in examples/data/.

    python examples/ldnet_adr.py          # results/ldnet_adr/seed0.json
    python examples/ldnet_adr.py --quick
"""

import os

import jax.numpy as jnp
import jax
import numpy as np

import ssbroyden_optimistix  # noqa: F401  (enables float64)
from ssbroyden_optimistix import sciml

from _common import benchmark, neural_methods, parser, save
from _zenodo import fetch, load_npy_dict

SHA256 = "2ab44acbad6b3142f1ecfa2b669ed13e0d4226e4b1198bd1c43be84369a6a446"
args = parser(__doc__.splitlines()[0], budget=360.0).parse_args()
max_time = 5.0 if args.quick else args.max_time

here = os.path.dirname(os.path.abspath(__file__))
path, _ = fetch("ADR/data_1a.npy", os.path.join(here, "data", "ADR", "data_1a.npy"), SHA256)
raw = load_npy_dict(path)  # dict: t (51,), x (100,), output, param

DT, DT_REF = 5e-2, 5e-1
p_min, p_max = np.array([0.0, -1e-1, 0.0]), np.array([5e-2, 1e-1, 1e-2])
times = np.arange(raw["t"][0], raw["t"][-1] + DT * 1e-10, DT)  # 101 times


def dataset(idx):
    out = raw["output"][idx]
    out = np.stack([np.stack([np.interp(times, raw["t"], out[i, :, j])
                              for j in range(out.shape[2])], axis=1)
                    for i in range(out.shape[0])])  # linear interpolation in time
    params = (2.0 * raw["param"][idx] - p_min - p_max) / (p_max - p_min)
    return jnp.asarray(params), jnp.asarray(out)  # fields: min -1, max 1 -> unchanged


x = jnp.asarray(raw["x"])[:, None]  # space: min -1, max 1 -> unchanged
p_tr, f_tr = dataset(np.arange(0, 100))
p_va, f_va = dataset(np.arange(100, 200))
p_te, f_te = dataset(np.arange(200, 300))
T = len(times)

net = sciml.LDNet(num_inputs=3, num_latent=2, space_dim=1, num_fields=1,
                  dynamics_sizes=[9, 9], reconstruction_sizes=[11, 11], dt=DT / DT_REF)
params0 = net.init(jax.random.PRNGKey(args.seed))

# One "point" per training sample: [parameters, fields]; weight 2 / (N T Nx) makes the
# loss the mean squared error.
rows = jnp.concatenate([p_tr, f_tr.reshape(p_tr.shape[0], -1)], axis=1)
problem = sciml.LeastSquaresProblem(
    [(lambda q, r: net(q, r[:3], x, T)[..., 0].ravel() - r[3:], rows, 2.0 / f_tr.size)],
    params0)


def nrmse(q, p, f):
    pred = jax.vmap(lambda pp: net(q, pp, x, T)[..., 0])(p)
    return jnp.sqrt(jnp.mean((pred - f) ** 2)) / (jnp.max(f) - jnp.min(f))


def metrics(q):
    return {"test_nrmse": nrmse(q, p_te, f_te), "val_nrmse": nrmse(q, p_va, f_va)}


methods = neural_methods(adam_lr=1e-2, adam_iters=200, names=args.methods)
results = benchmark(methods, problem.loss, params0,
                    max_time=max_time, log_every=1 if args.quick else 5, metrics=metrics, only=args.methods, select="val_nrmse")
save("ldnet_adr", {
    "problem": "LDNet, ADR test case 1a",
    "num_params": sciml.num_params(params0),
    "num_train_samples": int(p_tr.shape[0]),
    "num_val_samples": int(p_va.shape[0]),
    "data_sha256": SHA256,
    "max_time": max_time,
    "seed": args.seed,
    "results": results,
}, args)
