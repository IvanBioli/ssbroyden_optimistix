"""Shared helpers for the example scripts: solver set, benchmark loop, JSON output."""

import argparse
import json
import os
import platform
import time
from importlib.metadata import version

import jax
import optax
import optimistix as optx

import ssbroyden_optimistix as sso
from ssbroyden_optimistix.contrib import run_stages
from _select import WINDOW, select_index

RESULTS = os.environ.get(
    "SSB_RESULTS_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))


def parser(description, budget, quick_budget=5.0):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--max-time", type=float, default=budget,
                   help=f"wall-clock budget per method in seconds (default {budget})")
    p.add_argument("--quick", action="store_true",
                   help=f"smoke test: budget {quick_budget} s, results not saved")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--methods", nargs="+", metavar="NAME",
                   help="run only these methods (e.g. --methods \"Adam + BFGS\" L-BFGS) and add "
                        "them to the existing result file of the same seed, if there is one")
    p.add_argument("--results-dir", default=RESULTS,
                   help="where results/<name>/seed<k>.json go (default: $SSB_RESULTS_DIR "
                        "or examples/results)")
    return p


def zoom():
    """Zoom line search starting from the unit step, the usual choice for quasi-Newton
    methods (the package default since version 0.2; written out for clarity)."""
    return sso.Zoom(initial_guess_strategy="one")


def adam(learning_rate):
    return optx.OptaxMinimiser(optax.adam(learning_rate), rtol=0.0, atol=0.0)


# The methods run by default on the neural-network examples: Adam alone, and the three
# quasi-Newton methods after Adam. The quasi-Newton methods from the initial parameters
# ("SSBroyden", "BFGS", "L-BFGS") are still available with --methods NAME.
NEURAL_METHODS = ["Adam", "Adam + L-BFGS", "Adam + BFGS", "Adam + SSBroyden"]


def neural_methods(adam_lr, adam_iters, maxiter=10**7, names=None):
    """The methods compared on neural-network problems: (name -> stages).

    `names` selects a subset of the seven (default: NEURAL_METHODS); names that are not
    among them (e.g. "NGD (randngd)", added by the PINN examples) are ignored here."""
    lbfgs = sso.LBFGS(rtol=0.0, atol=0.0, history_length=10, search=zoom())
    bfgs = sso.BFGS(rtol=0.0, atol=0.0, search=zoom())
    ssb = sso.SSBroyden(rtol=0.0, atol=0.0, search=zoom())
    methods = {
        "Adam": [(adam(adam_lr), maxiter)],
        "L-BFGS": [(lbfgs, maxiter)],
        "Adam + L-BFGS": [(adam(adam_lr), adam_iters), (lbfgs, maxiter)],
        "BFGS": [(bfgs, maxiter)],
        "Adam + BFGS": [(adam(adam_lr), adam_iters), (bfgs, maxiter)],
        "SSBroyden": [(ssb, maxiter)],
        "Adam + SSBroyden": [(adam(adam_lr), adam_iters), (ssb, maxiter)],
    }
    if names is None:
        names = NEURAL_METHODS
    return {n: methods[n] for n in methods if n in names}


def benchmark(methods, loss, params0, *, max_time, log_every, metrics=None, verbose=True,
              only=None, select=None):
    """Run each method from `params0` with the same wall-clock budget (only the methods
    named in `only`, if given).

    `select`: key of a validation metric returned by `metrics`. Every method still runs
    for the whole budget; the result also records, as "selected", the logged point
    chosen by that metric (_select.select_index: the lowest maximum over the point and
    the WINDOW logs on each side), whose parameters are those reported (make_figures.py
    computes the same from the history)."""
    if only is not None:
        unknown = [n for n in only if n not in methods]
        if unknown:
            raise SystemExit(f"unknown method(s) {unknown}; available: {list(methods)}")
        methods = {n: methods[n] for n in only}
    out = {}
    for name, stages in methods.items():
        if verbose:
            print(f"--- {name}")
        tic = time.perf_counter()
        res = run_stages(stages, loss, params0, max_time=max_time, log_every=log_every,
                         metrics=metrics)
        out[name] = {
            "num_iters": res.num_iters,
            "num_steps": res.num_steps,
            "time": res.time,
            "compile_time": res.compile_time,
            "wall_time": time.perf_counter() - tic,
            "stop_reason": res.stop_reason,
            "failed_searches": res.failed_searches,
            "stalled_searches": res.stalled_searches,
            "final_loss": res.final_loss,
            "final_metrics": res.history.metrics[-1],
            "history": res.history.as_dict(),
            "stages": [type(s).__name__ for s, _ in stages],
        }
        if select is not None:
            h = res.history
            k = select_index([m[select] for m in h.metrics])
            out[name]["selected"] = {"by": select, "window": WINDOW, "iteration": h.iteration[k],
                                     "time": h.time[k], "metrics": h.metrics[k]}
        if verbose:
            m = " ".join(f"{k} {v:.3e}" for k, v in res.history.metrics[-1].items())
            print(f"    {res.num_iters} it, {res.num_steps} steps, {res.time:.1f} s "
                  f"({res.stop_reason}), loss {res.final_loss:.3e} {m}; failed line "
                  f"searches {res.failed_searches} ({res.stalled_searches} with no decrease)")
            if select is not None:
                sel = out[name]["selected"]
                m = " ".join(f"{k} {v:.3e}" for k, v in sel["metrics"].items())
                print(f"    selected by {select} (window {WINDOW}) at iteration {sel['iteration']}: {m}")
    return out


def environment():
    dev = jax.devices()[0]
    return {
        "python": platform.python_version(),
        "jax": jax.__version__,
        "optimistix": version("optimistix"),
        "optax": version("optax"),
        "equinox": version("equinox"),
        "ssbroyden-optimistix": version("ssbroyden-optimistix"),
        "device": f"{dev.platform}: {getattr(dev, 'device_kind', '')}",
        "x64": bool(jax.config.read("jax_enable_x64")),
    }


def save(name, payload, args):
    """Write <results-dir>/<name>/seed<seed>.json, or <results-dir>/<name>.json if the
    payload has no seed (nothing with --quick).

    With --methods, the new methods are added to an existing file of the same seed
    (replacing methods of the same name), after checking that the set-up (budget,
    sizes, data) is the same; each added method records its own date and environment."""
    if args.quick:
        return None
    env, date = environment(), time.strftime("%Y-%m-%d %H:%M")
    if "seed" in payload:
        folder = os.path.join(args.results_dir, name)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"seed{payload['seed']}.json")
    else:
        os.makedirs(args.results_dir, exist_ok=True)
        path = os.path.join(args.results_dir, f"{name}.json")
    if getattr(args, "methods", None) and os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        for k, v in payload.items():
            if k != "results" and old.get(k) != v:
                raise SystemExit(f"{path}: {k} = {old.get(k)!r} in the file, {v!r} now; "
                                 "not merged")
        for k in ("device", "x64"):  # timings on another device are not comparable
            if old["environment"].get(k) != env[k]:
                raise SystemExit(f"{path}: {k} = {old['environment'].get(k)!r} in the file, "
                                 f"{env[k]!r} now; not merged")
        for k in ("jax", "optimistix", "ssbroyden-optimistix"):
            if old["environment"].get(k) != env[k]:
                print(f"warning: {k} is {env[k]!r}, the file has {old['environment'].get(k)!r}")
        for m in payload["results"].values():
            m.update(date=date, environment=env)
        old["results"].update(payload["results"])
        payload = old
    else:
        payload = dict(payload, environment=env, date=date)
    with open(path, "w") as f:
        json.dump(payload, f, indent=1)
    print(f"saved {path}")
    return path
