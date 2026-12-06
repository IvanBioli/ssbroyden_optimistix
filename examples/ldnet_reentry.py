"""Latent dynamics network for cardiac electrophysiology with reentry in 2D.

Test case 4 of Regazzoni, Pagani, Salvador, Dede', Quarteroni, "Learning the intrinsic
dynamics of spatio-temporal processes through Latent Dynamics Networks", Nat. Commun.
15, 1834 (2024), with its data (doi:10.5281/zenodo.10436827, CC-BY-4.0): a field on
the square [0, 100]^2 (vh in the data files), driven by an impulse whose timing and a
diameter vary between samples. The set-up follows the reference script TestCase_4.py
and its data loader (reentry_create_dataset): every 3rd of the 8081 mesh nodes (2694
points), 181 times on [0, 1] (450 ms) resampled with time step 5.56e-3, reference time
0.163; inputs the diameter (constant, normalised from [1, 10]) and the impulse signal
(1 for 2.5 ms from the timing of the sample, else 0);
9 latent states, dynamics 24 (one hidden layer), reconstruction 25-25-25-25-1; output
normalised from [0, 1]; files 1-180 for training, 181-200 for validation, 201-275 for
testing; 50 random points per training sample and time, drawn with replacement as in
the reference; the weight regularisation (1.3e-3 times the mean squared weight). Adam
runs 200 iterations with learning rate 1e-2 before the quasi-Newton stage. Every
method runs for the whole budget; the errors reported (make_figures.py) are those of
the logged parameters selected by the validation NRMSE (_select.py: the lowest
maximum over the point and the 5 logs on each side; on all points, as the test
error; the reference script evaluates its validation loss on 50 random points per
sample and time). Initialisation: Glorot normal (the package default).

The 275 data files (about 3 GB) are read from the 7.6 GB Zenodo archive with HTTP
range requests on the first run and stored in examples/data/.

    python examples/ldnet_reentry.py          # results/ldnet_reentry/seed0.json
    python examples/ldnet_reentry.py --quick
"""

import hashlib
import os

import jax
import jax.numpy as jnp
import numpy as np
import scipy.io

import ssbroyden_optimistix  # noqa: F401  (enables float64)
from ssbroyden_optimistix import sciml

from _common import benchmark, neural_methods, parser, save
from _zenodo import fetch_many

SHA256 = "bcaf05c41dafb68f1044a2b1c7c6544fbf7f4dd4de906bb442565fe869a28da2"  # sha256 of the concatenated sha256 of the data files, in order
args = parser(__doc__.splitlines()[0], budget=360.0).parse_args()
max_time = 5.0 if args.quick else args.max_time

here = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(here, "data")
members = [f"reentry/sample_{k}.mat" for k in range(1, 276)]
hashes = fetch_many(members, data_dir)
digest = hashlib.sha256("".join(hashes[m] for m in members).encode()).hexdigest()
if digest != SHA256:
    raise RuntimeError(f"checksum mismatch for the reentry data: {digest}")

DT, DT_REF, NUM_PTS_TRAIN, ALPHA = 5.56e-3, 1.63e-1, 50, 1.3e-3
t_data = np.arange(0, 1.0001, 1.0 / 180)                    # 181 times (450 ms -> 1)
t_ms = 450 * t_data
times = np.arange(t_data[0], t_data[-1] + DT * 1e-10, DT)  # 180 times
sub = np.arange(0, 8081, 3)                                 # 2694 points


def load(first, last):
    """Files first+1 .. last (as reentry_create_dataset(base, first, last))."""
    inputs, fields = [], []
    for k in range(first + 1, last + 1):
        d = scipy.io.loadmat(os.path.join(data_dir, f"reentry/sample_{k}.mat"))["data_train"]
        vh = d["vh"][0][0][sub]                                  # (2694, 181)
        param = d["param"][0][0]
        timing, diameter = float(param[2][0]), float(param[3][0])
        impulse = ((t_ms >= timing) & (t_ms <= timing + 2.5)).astype(float)
        f = np.stack([np.interp(times, t_data, vh[j]) for j in range(vh.shape[0])], axis=1)
        imp = np.interp(times, t_data, impulse)
        inputs.append(np.stack([np.full_like(times, (2 * diameter - 11.0) / 9.0),
                                2 * imp - 1.0], axis=1))         # [1, 10], [0, 1] -> [-1, 1]
        fields.append(2 * f - 1.0)                               # [0, 1] -> [-1, 1]
    xy = np.stack([d["x"][0][0][0][sub], d["y"][0][0][0][sub]], axis=1)
    return np.stack(inputs), np.stack(fields), xy / 50.0 - 1.0  # [0, 100]^2 -> [-1, 1]^2


s_tr, f_tr, points = load(0, 180)  # the same mesh in every file
s_va, f_va, _ = load(180, 200)
s_te, f_te, _ = load(200, 275)
S, T, P = f_tr.shape

# 50 random points per training sample and time, with replacement.
rng = np.random.default_rng(args.seed)
pick = rng.integers(0, P, size=(S, T, NUM_PTS_TRAIN))
x_tr = points[pick]                                         # (180, T, 50, 2)
y_tr = np.take_along_axis(f_tr, pick, axis=2)               # (180, T, 50)
del f_tr

net = sciml.LDNet(num_inputs=2, num_latent=9, space_dim=2, num_fields=1,
                  dynamics_sizes=[24], reconstruction_sizes=[25] * 4, dt=DT / DT_REF)
params0 = net.init(jax.random.PRNGKey(args.seed))

# One "point" per training sample: [inputs, point coordinates, fields], flattened.
n_s, n_x = T * 2, T * NUM_PTS_TRAIN * 2
rows = jnp.asarray(np.concatenate([s_tr.reshape(S, -1), x_tr.reshape(S, -1),
                                   y_tr.reshape(S, -1)], axis=1))


def data_residual(q, r):
    sig = r[:n_s].reshape(T, 2)
    x = r[n_s:n_s + n_x].reshape(T, NUM_PTS_TRAIN, 2)
    return net(q, sig, x, T)[..., 0].ravel() - r[n_s + n_x:]


# Regularisation alpha * (mean_l mean(W_l^2) of each network), written as a residual:
# sum_l c_l^2 |W_l|^2 / 2 with c_l = sqrt(2 alpha / (L size(W_l))).
def reg_residual(q, _):
    out = []
    for part in ("dynamics", "reconstruction"):
        layers = q[part]
        for W, _b in layers:
            out.append(jnp.sqrt(2.0 * ALPHA / (len(layers) * W.size)) * W.ravel())
    return jnp.concatenate(out)


problem = sciml.LeastSquaresProblem(
    [(data_residual, rows, 2.0 / y_tr.size), (reg_residual, jnp.zeros((1, 1)), 1.0)], params0)

x_ev = jnp.asarray(points)
sets = {k: (jnp.asarray(s), jnp.asarray(f), float(f.max() - f.min()))
        for k, s, f in (("test", s_te, f_te), ("val", s_va, f_va))}
del f_te, f_va


def nrmse(q, sig, f, range_f):
    sq = jax.lax.map(lambda a: jnp.sum((net(q, a[0], x_ev, T)[..., 0] - a[1]) ** 2), (sig, f))
    return jnp.sqrt(jnp.sum(sq) / f.size) / range_f


def metrics(q):
    return {f"{k}_nrmse": nrmse(q, *v) for k, v in sets.items()}


methods = neural_methods(adam_lr=1e-2, adam_iters=200, names=args.methods)
results = benchmark(methods, problem.loss, params0, max_time=max_time,
                    log_every=1 if args.quick else 50, metrics=metrics, only=args.methods,
                    select="val_nrmse")
save("ldnet_reentry", {
    "problem": "LDNet, cardiac reentry (test case 4)",
    "num_params": sciml.num_params(params0),
    "num_train_samples": int(S),
    "num_val_samples": int(s_va.shape[0]),
    "data_sha256": digest,
    "max_time": max_time,
    "seed": args.seed,
    "results": results,
}, args)
