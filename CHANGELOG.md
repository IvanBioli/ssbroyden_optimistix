# Changelog

## 0.2.1 (2026-12-06)

- Self-scaled family (`SSBroyden`, `Broyden`, `SSDFP`, and their abstract classes):
  `a = b h - 1`, which is >= 0 in exact arithmetic, is raised to machine epsilon. A
  rounding error of about -1e-16 in `a` gave `theta` of about 1e15 and `tau` of about
  1e-16, and the approximation blew up (the next line searches then failed). This
  changes the iterates whenever the computed `a` is below machine epsilon (e.g.
  `examples/test_functions.py`: SSBroyden on Penalty I takes 196 iterations instead of
  73, on Extended Rosenbrock 169 instead of 170); `SSBFGS` (theta = 0) is not affected.
- README: the figures of the PINN, DeepONet and LDNet examples (results of version
  0.2.1, in `docs/`) replace the plot of `example.py` at the top; the Zoom line search
  (conditions, defaults, behaviour when it fails) and the difference from the BFGS and
  L-BFGS of Optimistix (backtracking Armijo line search) are described.
- `contrib`: a callback that returns `contrib.NEXT_STAGE` ends the current stage of
  `run_stages`, which hands over to the next solver (`run` alone stops with
  `stop_reason == "next_stage"`); the switch between solvers can thus be triggered by
  any criterion instead of a number of iterations. Returning `True` still stops the
  whole sequence.
- Citation (README, `CITATION.cff`): the paper describing the package, with all four
  authors and its title (same arXiv identifier, 2603.10599).
- LDNet examples and `make_figures.py`: the reported parameters are the logged ones
  with the lowest maximum of the validation NRMSE over the point and the 5 logged
  points on each side (`examples/_select.py`), instead of the lowest validation NRMSE
  alone. On one run of the ADR example (Adam + SSBroyden) the test NRMSE rose about
  400-fold within 25 iterations while the validation NRMSE stayed at its lowest, and
  the old rule picked a point in that interval.
- `examples/make_figures.py --png`: also writes the figures as PNG;
  `--extra-results DIR` adds the methods of the result files of another folder (same
  examples and seeds).
- `examples/ldnet_reentry.py`: latent dynamics network for test case 4 (reentry, 2D) of
  Regazzoni et al. (2024), set up as their reference script `TestCase_4.py`; its 275
  data files (about 3 GB) are read from Zenodo on the first run and checked
  (SHA-256). `make_figures.py` shows it in the LDNet figure and table in place of the
  action potential (`ldnet_ap.py`, which stays among the examples).
- LDNet examples (`ldnet_adr.py`, `ldnet_ap.py`, `ldnet_ns.py`): also run Adam alone
  (learning rate 1e-2, for the whole budget), as the other neural-network examples.
- Neural-network examples: by default they run Adam alone and the quasi-Newton methods
  after Adam (`Adam + L-BFGS`, `Adam + BFGS`, `Adam + SSBroyden`; NGD on the PINNs as
  before); the quasi-Newton methods from the initial parameters (`SSBroyden`, `BFGS`,
  `L-BFGS`) run only when named with `--methods`. `make_figures.py` shows only the
  methods run by default, those after Adam under the name of the quasi-Newton method
  ("BFGS" for "Adam + BFGS"); in its tables the interquartile range follows the median
  in parentheses, and the lowest median of each example, with the methods whose 25th-75th
  percentile range overlaps with its range, is in bold; numbers are written
  `1.2 \cdot 10^{-5}` (also in the tick labels).
- `examples/test_functions.py`: on Broyden tridiagonal the solvers of this package use
  `optx.BacktrackingArmijo()` instead of Zoom (marked with a dagger in the table of
  `make_figures.py`); with Zoom, SSBroyden, SSBFGS, BFGS and L-BFGS stop there at a
  stationary point with f = 0.397 or 1.32, with Armijo they reach f < 1e-13.
- `Zoom(scale_first_step=True)`: the first line search of a run starts from
  `min(max_stepsize, 1 / ||grad f(x0)||_2)` instead of the unit step (default `False`,
  iterates unchanged). `examples/test_functions.py` uses it on Variably dimensioned,
  where the gradient at the starting point is about 1e14 and the first search found no
  decrease in 30 trials.
- `alpha="search"` in the self-scaled family now raises `ValueError` unless
  `search=Zoom(initial_guess_strategy="keep")`: other searches report the first trial
  step of the next search, not the accepted step size, so the updates were wrong.

## 0.2.0 (2026-11-30)

- New subpackage `ssbroyden_optimistix.sciml`: `LeastSquaresProblem` (losses from
  residual terms, in the format of randngd's Gauss-Newton metrics), reference models
  `MLP`, `DeepONet` and `LDNet` (constant or time-dependent inputs, optional
  equilibrium at zero input, inputs passed to the reconstruction network), collocation
  points, differential operators and relative errors.
- `contrib.run`: budget of wall-clock time (`max_time`), logging of the loss and of
  user metrics (`log_every`, `metrics`, `result.history`), timing without compilation
  (`result.time`, `result.compile_time`), `result.stop_reason`. The signature and the
  fields of v0.1 are unchanged.
- `contrib.run_stages`: several solvers one after the other (e.g. Adam, then SSBroyden).
- `contrib.run` stops when a Zoom line search fails with no step that decreases the
  loss (`stop_reason = "linesearch_failed"`; `stop_on_search_failure=False` to keep
  going) and counts failed line searches (`result.failed_searches`,
  `result.stalled_searches`). In `run_stages`, the iteration passed to the callback is
  cumulative over the stages.
- `contrib.ValidationStopping`: callback for early stopping on a validation loss
  (stops when it exceeds `max_ratio` times its lowest value, or after `patience`
  evaluations without a decrease; keeps the parameters with the lowest value).
- Optional extras `[ngd]` (randngd), `[examples]`; interoperability tests with randngd.
- `examples/requirements.txt`, `requirements-cuda13.txt`, `environment.yml`: the
  pinned environment of the example results, for venv (no conda needed) or conda.
- `examples/`: test problems of Moré, Garbow and Hillstrom; three PINN, three DeepONet
  and three LDNet examples, run over several seeds, with the script that makes the
  figures and tables.
- The Zoom line search starts from the unit step by default
  (`initial_guess_strategy="one"`, was `"keep"`). Iterates of the default solvers
  differ from version 0.1; pass `search=sso.Zoom(initial_guess_strategy="keep")` for
  the previous behaviour.
- Fix: when the Zoom line search reached `line_search_max_steps` without any step
  satisfying the decrease condition, the next trial step was accepted without being
  checked, so the loss could increase (or the iterate become NaN). The search now
  falls back to step size 0 (the iterate does not move, as in optax).
- `LICENSE` renamed `LICENSE.txt`.

## 0.1.1

- README only.

## 0.1.0

- First release on PyPI: builds on the public API of Optimistix 0.0.11 and 0.1 (no
  fork), Zoom line search shipped with the package, `contrib.run`, `LBFGS` with Zoom,
  options `alpha` and `initial_scaling` of the self-scaled family.
