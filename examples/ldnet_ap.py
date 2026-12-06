"""Latent dynamics network for action potential propagation in a 1D cable.

Test case 3 of Regazzoni, Pagani, Salvador, Dede', Quarteroni, "Learning the intrinsic
dynamics of spatio-temporal processes through Latent Dynamics Networks", Nat. Commun.
15, 1834 (2024), with its data (doi:10.5281/zenodo.10436827, CC-BY-4.0): the
transmembrane potential driven by two applied-current signals. The architecture
(12 latent states, dynamics 14-8-12 with equilibrium at zero input, reconstruction
13-17-17-17-17-17-1), normalisation, time step (1, reference time 205), first 501
time steps, every 8th of the 801 space points, 20 random points per sample and time
for training, the weight regularisation (4.7e-3 times the mean squared weight) and
the split (samples 0-99 for training, 100-199 for validation, 200-399 for testing)
follow the JAX port of that test case; Adam runs 1,000 iterations with learning rate
1e-2 before the quasi-Newton stage, as there. Every method runs for the whole budget;
the errors reported (make_figures.py) are those of the logged parameters selected by
the validation NRMSE (_select.py: the lowest maximum over the point and the 5 logs on
each side; on all 101 points, as the test error; the reference script
evaluates its validation loss on 20 random points per sample and time).

The 800 data files are read from the 7.6 GB Zenodo archive with HTTP range requests
on the first run and stored in examples/data/.

    python examples/ldnet_ap.py          # results/ldnet_ap/seed0.json
    python examples/ldnet_ap.py --quick
"""

import csv
import hashlib
import os

import jax
import jax.numpy as jnp
import numpy as np

import ssbroyden_optimistix  # noqa: F401  (enables float64)
from ssbroyden_optimistix import sciml

from _common import benchmark, neural_methods, parser, save
from _zenodo import fetch_many

SHA256 = "e1945caa4cd5034edf6dd6886f1101342475d8a22f87d284cfcd628d6d750a94"  # sha256 of the concatenated sha256 of the data files, in order
SHA256_VAL = "89c23b00df0a106841a9af659d3d25afe1af7a00bc16db51f6c4f1956c7745a3"  # the same for the validation files
args = parser(__doc__.splitlines()[0], budget=360.0).parse_args()
max_time = 5.0 if args.quick else args.max_time

here = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(here, "data")
idx_tr, idx_va, idx_te = np.arange(0, 100), np.arange(100, 200), np.arange(200, 400)


def fetch_checked(idx, expected, what):
    members = [f"AP1D/{kind}{i}.{ext}" for i in idx
               for kind, ext in (("APsetting", "csv"), ("APsolution", "npy"))]
    hashes = fetch_many(members, data_dir)
    digest = hashlib.sha256("".join(hashes[m] for m in members).encode()).hexdigest()
    if expected is not None and digest != expected:
        raise RuntimeError(f"checksum mismatch for the AP1D {what} data: {digest}")
    return digest


digest = fetch_checked(np.concatenate([idx_tr, idx_te]), SHA256, "training and test")
digest_va = fetch_checked(idx_va, SHA256_VAL, "validation")

DT, DT_REF, NUM_TIMES, X_STRIDE = 1.0, 205.0, 501, 8
x_all = np.linspace(0.0, 100.0, 801)[::X_STRIDE]  # 101 points


def load(idx):
    signals, fields = [], []
    for i in idx:
        with open(os.path.join(data_dir, f"AP1D/APsetting{i}.csv")) as f:
            rows = list(csv.DictReader(f))
        t = np.array([float(r["t"]) for r in rows])[:NUM_TIMES]
        sig = np.array([[float(r["u(t)_1"]), float(r["u(t)_2"])] for r in rows])[:NUM_TIMES]
        sol = np.load(os.path.join(data_dir, f"AP1D/APsolution{i}.npy"))[:NUM_TIMES, ::X_STRIDE]
        signals.append(sig)
        fields.append(sol)
    times = np.arange(t[0], t[-1] + DT * 1e-10, DT)
    interp = lambda v: np.stack([np.interp(times, t, v[:, j]) for j in range(v.shape[1])], 1)
    signals = np.stack([interp(s) for s in signals]) / 2.5        # [-2.5, 2.5] -> [-1, 1]
    fields = np.stack([interp(u) for u in fields]) / 0.6 - 1.0    # [0, 1.2] -> [-1, 1]
    return signals, fields


x_norm = x_all / 50.0 - 1.0  # [0, 100] -> [-1, 1]
s_tr, f_tr = load(idx_tr)
s_va, f_va = load(idx_va)
s_te, f_te = load(idx_te)
T = s_tr.shape[1]

# 20 random points per training sample and time.
rng = np.random.default_rng(args.seed)
pick = np.stack([np.stack([rng.choice(len(x_all), 20, replace=False) for _ in range(T)])
                 for _ in range(len(idx_tr))])                     # (100, T, 20)
x_tr = x_norm[pick]                                                 # (100, T, 20)
y_tr = np.take_along_axis(f_tr, pick, axis=2)                      # (100, T, 20)

net = sciml.LDNet(num_inputs=2, num_latent=12, space_dim=1, num_fields=1,
                  dynamics_sizes=[8], reconstruction_sizes=[17] * 5, dt=DT / DT_REF,
                  equilibrium=True)
params0 = net.init(jax.random.PRNGKey(args.seed))

# One "point" per training sample: [signals, point coordinates, fields], flattened.
n_s, n_x = T * 2, T * 20
rows = jnp.asarray(np.concatenate([s_tr.reshape(len(idx_tr), -1), x_tr.reshape(len(idx_tr), -1),
                                   y_tr.reshape(len(idx_tr), -1)], axis=1))


def data_residual(q, r):
    sig, x, y = r[:n_s].reshape(T, 2), r[n_s:n_s + n_x].reshape(T, 20, 1), r[n_s + n_x:]
    return net(q, sig, x, T)[..., 0].ravel() - y


# Regularisation alpha * (mean_l mean(W_l^2) of each network), written as a residual:
# sum_l c_l^2 |W_l|^2 / 2 with c_l = sqrt(2 alpha / (L size(W_l))).
ALPHA = 4.7e-3


def reg_residual(q, _):
    out = []
    for part in ("dynamics", "reconstruction"):
        layers = q[part]
        for W, _b in layers:
            out.append(jnp.sqrt(2.0 * ALPHA / (len(layers) * W.size)) * W.ravel())
    return jnp.concatenate(out)


problem = sciml.LeastSquaresProblem(
    [(data_residual, rows, 2.0 / y_tr.size), (reg_residual, jnp.zeros((1, 1)), 1.0)], params0)

x_ev = jnp.asarray(x_norm[:, None])
sets = {k: (jnp.asarray(s), jnp.asarray(f), float(f.max() - f.min()))
        for k, s, f in (("test", s_te, f_te), ("val", s_va, f_va))}


def nrmse(q, sig, f, range_f):
    pred = jax.lax.map(lambda s: net(q, s, x_ev, T)[..., 0], sig)
    return jnp.sqrt(jnp.mean((pred - f) ** 2)) / range_f


def metrics(q):
    return {f"{k}_nrmse": nrmse(q, *v) for k, v in sets.items()}


methods = neural_methods(adam_lr=1e-2, adam_iters=1000, names=args.methods)
results = benchmark(methods, problem.loss, params0, max_time=max_time,
                    log_every=1 if args.quick else 50, metrics=metrics, only=args.methods, select="val_nrmse")
save("ldnet_ap", {
    "problem": "LDNet, action potential (test case 3)",
    "num_params": sciml.num_params(params0),
    "num_train_samples": int(len(idx_tr)),
    "num_val_samples": int(len(idx_va)),
    "data_sha256": digest,
    "val_data_sha256": digest_va,
    "max_time": max_time,
    "seed": args.seed,
    "results": results,
}, args)
