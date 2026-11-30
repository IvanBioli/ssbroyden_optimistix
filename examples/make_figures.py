"""Figures, tables and numbers of the paper, from the example results.

    python examples/make_figures.py [--results DIR] [--out DIR]

reads <results>/<example>/seed<k>.json (default: $SSB_RESULTS_DIR or examples/results)
and writes to <out> (default examples/figures):
- fig_pinn.pdf, fig_deeponet.pdf, fig_ldnet.pdf
                           error against time (median over the seeds, band between
                           the 25th and 75th percentiles), one panel per example;
- table_pinn.tex, table_deeponet.tex, table_ldnet.tex
                           final error, median [25th, 75th percentile] over the seeds;
- table_test_functions.tex iterations and evaluations on the More-Garbow-Hillstrom set;
- numbers.tex              \\newcommand macros for every number quoted in the text.
Percentiles use numpy's default (linear interpolation between the sorted seeds).
LDNet errors are those of the parameters with the lowest validation error so far
(val_nrmse, among the logged parameters; see SELECT): at time t, the test error of the
logged parameters with the lowest validation error up to t; in the table, up to the end
of the run. Missing result files are skipped.
"""

import argparse
import json
import os

import matplotlib
import matplotlib.ticker  # noqa: F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get("SSB_RESULTS_DIR", os.path.join(HERE, "results"))

# MATLAB's "gem12" colour order (the default since R2025a).
MATLAB_GEM12 = [
    (0.0660, 0.4430, 0.7450), (0.8660, 0.3290, 0.0000), (0.9290, 0.6940, 0.1250),
    (0.5210, 0.0860, 0.8190), (0.2310, 0.6660, 0.1960), (0.1840, 0.7450, 0.9370),
    (0.8190, 0.0150, 0.5450), (1.0000, 0.8390, 0.0390), (0.3960, 0.5090, 0.9920),
    (1.0000, 0.2700, 0.2270), (0.0000, 0.6390, 0.6390), (0.7960, 0.5170, 0.3640),
]
# Colour and marker = the method (the quasi-Newton update, or Adam, or NGD); line
# style = where it starts: solid from the initial parameters, dashed after Adam. The
# order is that of the tables; the legend has one column per method (LEGEND_COLUMNS),
# from the initial parameters above and after Adam below.
_SSB, _BFGS, _LBFGS = MATLAB_GEM12[1], MATLAB_GEM12[8], MATLAB_GEM12[4]
_ADAM = (0.45, 0.45, 0.45)
STYLE = {
    "SSBroyden": dict(color=_SSB, ls="-", marker="v"),
    "BFGS": dict(color=_BFGS, ls="-", marker="s"),
    "L-BFGS": dict(color=_LBFGS, ls="-", marker="D"),
    "Adam": dict(color=_ADAM, ls="-", marker=None),
    "Adam + BFGS": dict(color=_BFGS, ls=(0, (4, 1.5)), marker="s"),
    "Adam + SSBroyden": dict(color=_SSB, ls=(0, (4, 1.5)), marker="v"),
    "Adam + L-BFGS": dict(color=_LBFGS, ls=(0, (4, 1.5)), marker="D"),
    "NGD (randngd)": dict(color=(0.0, 0.0, 0.0), ls="-", marker="o"),
}
ORDER = list(STYLE)
LEGEND_COLUMNS = [("BFGS", "Adam + BFGS"), ("SSBroyden", "Adam + SSBroyden"),
                  ("L-BFGS", "Adam + L-BFGS"), ("Adam", "NGD (randngd)")]

# Figures at the width of the paper's text (elsarticle, preprint, 12pt: 390 pt), in
# its font (Computer Modern through LaTeX if available, else matplotlib's own).
TEXT_WIDTH = 390.0 / 72.27  # inches


def _style():
    import shutil

    usetex = shutil.which("latex") is not None
    plt.rcParams.update({
        "text.usetex": usetex,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"] if usetex else ["DejaVu Serif"],
        "mathtext.fontset": "cm",
        "text.latex.preamble": r"\usepackage{amsmath}",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": 0.6, "lines.linewidth": 1.3, "lines.markersize": 3.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "axes.grid": True, "grid.linewidth": 0.4, "grid.alpha": 0.35,
        "legend.frameon": False, "savefig.dpi": 300,
    })


def load(name):
    path = os.path.join(RESULTS, f"{name}.json")
    if not os.path.exists(path):
        print(f"missing {path}: skipped")
        return None
    with open(path) as f:
        return json.load(f)


def fmt_sci(x, digits=1):
    """1.2e-05 -> 1.2 \\times 10^{-5} (LaTeX, math mode)."""
    if x is None or not np.isfinite(x):
        return "--"
    m, e = f"{x:.{digits}e}".split("e")
    return m if int(e) == 0 else f"{m} \\times 10^{{{int(e)}}}"


def fmt_int(n):
    return f"{int(n):,}".replace(",", "{,}")


FAMILIES = {  # family -> [(result folder, macro tag, panel title)], metric key, metric label
    "pinn": ([("poisson_pinn", "Poisson", "Poisson 3D"),
              ("heat_pinn", "Heat", "Heat 3+1D"),
              ("kovasznay_pinn", "Kovasznay", "Kovasznay flow")],
             "l2", r"relative $L^2$ error"),
    "deeponet": ([("deeponet_antiderivative", "Antiderivative", "Antiderivative"),
                  ("deeponet_diffusion_reaction", "DiffReac", "Diffusion-reaction")],
                 "test_rel_l2", r"test relative $L^2$ error"),
    "ldnet": ([("ldnet_adr", "Adr", "ADR (test case 1a)"),
               ("ldnet_ap", "Ap", "Action potential (test case 3)"),
               ("ldnet_ns", "Ns", "Cavity flow (test case 2)")],
              "test_nrmse", "test NRMSE"),
}


# Families whose errors are those of the parameters with the lowest validation error
# so far (among the logged ones) instead of the current parameters: family -> key of
# the validation metric, with the same definition as the test metric.
SELECT = {"ldnet": "val_nrmse"}
_warned = set()


def selected(history, key, select):
    """Values of `key` along the logs; with `select`, at each log the value of `key` at
    the log with the lowest `select` so far (non-finite values never selected)."""
    v = np.array([m.get(key, np.nan) for m in history["metrics"]], dtype=float)
    if select is None:
        return v
    s = np.array([m.get(select, np.nan) for m in history["metrics"]], dtype=float)
    if np.all(np.isnan(s)):
        return None
    s = np.where(np.isfinite(s), s, np.inf)
    best = np.zeros(len(s), dtype=int)
    for k in range(1, len(s)):
        best[k] = k if s[k] < s[best[k - 1]] else best[k - 1]
    return v[best]


def values(res, key, select, where):
    """Logged values of `key` for one method's result (selected by `select`); falls
    back to the current parameters, with a warning, for results without `select`."""
    v = selected(res["history"], key, select)
    if v is None:
        if where not in _warned:
            print(f"warning: {where}: no {select} in the results, errors of the last "
                  "iterate used")
            _warned.add(where)
        v = selected(res["history"], key, None)
    return v


def load_seeds(name):
    """All results/<name>/seed*.json, sorted by seed."""
    folder = os.path.join(RESULTS, name)
    if not os.path.isdir(folder):
        print(f"missing {folder}: skipped")
        return []
    runs = []
    for f in os.listdir(folder):
        if f.startswith("seed") and f.endswith(".json"):
            with open(os.path.join(folder, f)) as fh:
                runs.append(json.load(fh))
    return sorted(runs, key=lambda r: r["seed"])


def macro(name):
    return (name.replace(" + ", "Then").replace(" (randngd)", "").replace("-", "")
            .replace(" ", ""))


def curve(history, v, grid):
    """Value `v` of the last log at or before each time of `grid` (NaN before the first)."""
    t = np.array(history["time"])
    i = np.searchsorted(t, grid, side="right") - 1
    return np.where(i >= 0, v[np.clip(i, 0, None)], np.nan)


def _sci_tick(v, _pos):
    """Tick label m x 10^e (m = 1 is written 10^e)."""
    e = int(np.floor(np.log10(v) + 1e-9))
    m = round(v / 10.0**e)
    return f"$10^{{{e}}}$" if m == 1 else f"${m} \\times 10^{{{e}}}$"


def figure_family(out, family):
    examples, key, label = FAMILIES[family]
    select = SELECT.get(family)
    data = [(load_seeds(name), title) for name, _tag, title in examples]
    data = [d for d in data if d[0]]
    if not data:
        return
    _style()
    fig, axes = plt.subplots(1, len(data), figsize=(TEXT_WIDTH, 2.3), squeeze=False)
    shown = []
    for j, (runs, title) in enumerate(data):
        ax = axes[0, j]
        grid = np.linspace(0.0, runs[0]["max_time"], 400)
        for k, name in enumerate(ORDER):
            curves = [curve(r["results"][name]["history"],
                            values(r["results"][name], key, select, title), grid)
                      for r in runs if name in r["results"]]
            if not curves:
                continue
            c = np.array(curves)
            st = STYLE[name]
            with np.errstate(all="ignore"):
                med = np.nanmedian(c, 0)
                if len(curves) > 1:
                    ax.fill_between(grid, np.nanpercentile(c, 25, 0),
                                    np.nanpercentile(c, 75, 0), color=st["color"],
                                    alpha=0.13, lw=0, zorder=1)
                # sparse markers, staggered between methods so that they do not
                # cover each other where the curves overlap
                ax.semilogy(grid, med, color=st["color"], ls=st["ls"], marker=st["marker"],
                            markevery=(8 + 6 * k, 64), markerfacecolor="white"
                            if name.startswith("Adam +") else st["color"],
                            markeredgewidth=0.8, zorder=3, label=name)
            if name not in shown:
                shown.append(name)
        ax.set_title(title)
        ax.set_xlabel("time (s)")
        ax.set_xlim(0, runs[0]["max_time"])
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(100))
        lo, hi = ax.get_ylim()
        if hi / lo < 30:  # less than 1.5 decades: also label 2 and 5 times powers of 10
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_sci_tick))
        else:
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=6))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0, 0].set_ylabel(label)
    # one legend under the panels, one column per method (matplotlib fills legends
    # column by column)
    hl = {}
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            hl.setdefault(lab, h)
    cols = [[n for n in pair if n in hl] for pair in LEGEND_COLUMNS]
    cols = [c for c in cols if c]
    names = [n for c in cols for n in c]
    fig.legend([hl[n] for n in names], names, loc="lower center", ncol=len(cols),
               handlelength=2.2, handletextpad=0.5, columnspacing=1.0,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.155, 1, 1), w_pad=0.6)
    fig.savefig(os.path.join(out, f"fig_{family}.pdf"))
    plt.close(fig)


def table_family(out, family, numbers):
    """Median final error over the seeds, with [25th, 75th percentile], per method and
    example."""
    examples, key, _label = FAMILIES[family]
    select = SELECT.get(family)
    data = [(load_seeds(name), tag, title) for name, tag, title in examples]
    data = [d for d in data if d[0]]
    if not data:
        return
    lines = [r"\begin{tabular}{l" + "c" * len(data) + "}", r"\toprule",
             "Method & " + " & ".join(title for _r, _t, title in data) + r" \\",
             r"\midrule"]
    for name in ORDER:
        if not any(name in r["results"] for runs, *_ in data for r in runs):
            continue
        cells = []
        for runs, tag, _title in data:
            vals = [values(r["results"][name], key, select, _title)[-1]
                    for r in runs if name in r["results"]]
            if not vals:
                cells.append("--")
                continue
            med, lo, hi = np.median(vals), np.min(vals), np.max(vals)
            q1, q3 = np.percentile(vals, 25), np.percentile(vals, 75)
            cell = f"${fmt_sci(med)}$"
            if len(vals) > 1:
                cell += rf" {{\scriptsize $[{fmt_sci(q1)}, {fmt_sci(q3)}]$}}"
            cells.append(cell)
            m = macro(name)
            its = [r["results"][name]["num_iters"] for r in runs if name in r["results"]]
            evs = [r["results"][name]["num_steps"] / max(r["results"][name]["num_iters"], 1)
                   for r in runs if name in r["results"]]
            loss = [r["results"][name]["final_loss"] for r in runs if name in r["results"]]
            numbers[f"{tag}{m}Err"] = f"${fmt_sci(med)}$"
            numbers[f"{tag}{m}ErrMin"] = f"${fmt_sci(lo)}$"
            numbers[f"{tag}{m}ErrMax"] = f"${fmt_sci(hi)}$"
            numbers[f"{tag}{m}ErrLowerQuartile"] = f"${fmt_sci(q1)}$"
            numbers[f"{tag}{m}ErrUpperQuartile"] = f"${fmt_sci(q3)}$"
            numbers[f"{tag}{m}Iters"] = fmt_int(np.median(its))
            numbers[f"{tag}{m}EvalsPerIter"] = f"{np.median(evs):.1f}"
            numbers[f"{tag}{m}Loss"] = f"${fmt_sci(np.median(loss))}$"
            numbers[f"{tag}{m}LossMax"] = f"${fmt_sci(np.max(loss))}$"
            # smallest error logged along each run; seeds whose final error is more than
            # ten times that smallest value
            best = [np.nanmin([h.get(key, np.nan) for h in r["results"][name]["history"]["metrics"]])
                    for r in runs if name in r["results"]]
            numbers[f"{tag}{m}ErrBestMax"] = f"${fmt_sci(np.max(best))}$"
            numbers[f"{tag}{m}GrewTenfold"] = str(sum(v > 10 * b for v, b in zip(vals, best)))
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(out, f"table_{family}.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    for runs, tag, _title in data:
        r = runs[0]
        numbers[f"{tag}Seeds"] = str(len(runs))
        numbers[f"{tag}Params"] = fmt_int(r["num_params"])
        numbers[f"{tag}Budget"] = f"{r['max_time']:.0f}"
        for k, macro_key in (("num_points", "Points"), ("num_train_pairs", "TrainPairs"),
                             ("num_train_samples", "TrainSamples")):
            if k in r:
                numbers[f"{tag}{macro_key}"] = fmt_int(r[k])
        numbers["GpuDevice"] = r["environment"]["device"].split(": ")[-1]
        numbers["JaxVersion"] = r["environment"]["jax"]
        numbers["OptimistixVersion"] = r["environment"]["optimistix"]


def table_test_functions(out, numbers):
    res = load("test_functions")
    if res is None:
        return
    solvers = list(next(iter(res["results"].values()))["solvers"])
    lines = [r"\begin{tabular}{lr" + "r" * len(solvers) + "}", r"\toprule",
             "Problem & $n$ & " + " & ".join(solvers) + r" \\", r"\midrule"]
    fails = other = 0
    for name, p in res["results"].items():
        best = min(s["final_f"] for s in p["solvers"].values() if s["converged"])
        cells = []
        for s in p["solvers"].values():
            if not s["converged"]:
                cells.append("--")
                fails += 1
                continue
            mark = ""
            if s["final_f"] > best + 1e-6 * max(1.0, abs(best)):
                mark = r"$^\dagger$"
                other += 1
            cells.append(f"{s['num_iters']}/{s['num_steps']}{mark}")
        lines.append(f"{name} & {p['n']} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(out, "table_test_functions.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    numbers["TfNumProblems"] = str(len(res["results"]))
    numbers["TfMaxIter"] = fmt_int(res["maxiter"])
    numbers["TfFails"] = str(fails)
    numbers["TfOtherStationary"] = str(other)


def check_environments():
    """Stop if the results of the figures come from different devices, precisions, or
    versions of JAX or Optimistix (the paper names one of each, and timings on
    different devices are not comparable); warn if the package version differs."""
    seen = {}
    for examples, _key, _label in FAMILIES.values():
        for name, _tag, _title in examples:
            for r in load_seeds(name):
                envs = [r["environment"]] + [m["environment"] for m in r["results"].values()
                                             if "environment" in m]
                for env in envs:
                    for k in ("device", "x64", "jax", "optimistix", "ssbroyden-optimistix"):
                        seen.setdefault(k, {}).setdefault(env.get(k), []).append(
                            f"{name}/seed{r['seed']}")
    for k, values in seen.items():
        if len(values) > 1:
            where = "; ".join(f"{v!r}: {len(f)} (e.g. {f[0]})" for v, f in values.items())
            if k == "ssbroyden-optimistix":
                print(f"warning: results with different {k} versions: {where}")
            else:
                raise SystemExit(f"results with different {k}: {where}")


def main():
    global RESULTS
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", default=RESULTS)
    p.add_argument("--out", default=os.path.join(HERE, "figures"))
    args = p.parse_args()
    RESULTS, out = args.results, args.out
    os.makedirs(out, exist_ok=True)
    check_environments()
    numbers = {}
    for family in FAMILIES:
        figure_family(out, family)
        table_family(out, family, numbers)
    table_test_functions(out, numbers)
    with open(os.path.join(out, "numbers.tex"), "w") as f:
        f.write("% Generated by examples/make_figures.py; do not edit.\n")
        for k, v in sorted(numbers.items()):
            f.write(f"\\newcommand{{\\num{k}}}{{{v}}}\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
