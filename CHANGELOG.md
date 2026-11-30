# Changelog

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
