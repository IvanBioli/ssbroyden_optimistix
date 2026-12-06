"""A host-side optimisation loop that counts iterations as accepted steps.

``optimistix.minimise`` counts every call of ``step``, including the trial points of
the line search, and runs the whole optimisation inside one compiled loop. :func:`run`
drives ``step`` from Python instead, so that

- a budget of iterations and callbacks refer to accepted steps (as in the
  quasi-Newton literature), and the loop can be stopped at any accepted step;
- a budget of wall-clock time can be given, and the time is measured without
  compilation, logging and callbacks;
- the loss and user-defined metrics (e.g. errors) are logged in a :class:`History`.

:func:`run` works with any ``optimistix.AbstractMinimiser``: the solvers of this
package, those of Optimistix, Optax optimisers wrapped in ``optimistix.OptaxMinimiser``
(where every step counts as accepted), and other packages built on Optimistix.
:func:`run_stages` chains several solvers, e.g. Adam followed by a quasi-Newton method;
a callback can end a stage early by returning :data:`NEXT_STAGE`.
:class:`ValidationStopping` is a callback for early stopping on a validation loss.
"""

import time
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix

from ._zoom import ZoomState

#: Return value of a callback that ends the current stage of :func:`run_stages` (the
#: next solver starts from the current parameters); :func:`run` stops with
#: ``stop_reason == "next_stage"``.
NEXT_STAGE = "next_stage"


@dataclass
class History:
    """Values logged during a run. Times exclude compilation, logging and callbacks."""

    iteration: list[int] = field(default_factory=list)  # accepted steps
    num_steps: list[int] = field(default_factory=list)  # calls of `step`
    time: list[float] = field(default_factory=list)  # seconds
    loss: list[float] = field(default_factory=list)
    metrics: list[dict] = field(default_factory=list)
    stage: list[int] = field(default_factory=list)

    def as_dict(self) -> dict:
        """The history as a dictionary of lists (e.g. to save it as JSON)."""
        return {
            "iteration": list(self.iteration),
            "num_steps": list(self.num_steps),
            "time": list(self.time),
            "loss": list(self.loss),
            "metrics": list(self.metrics),
            "stage": list(self.stage),
        }


@dataclass
class RunResult:
    params: Any
    num_iters: int  # accepted steps
    num_steps: int  # calls of `step`
    result: optimistix.RESULTS
    final_loss: float
    stats: Any = None
    time: float = 0.0  # seconds, without compilation, logging and callbacks
    compile_time: float = 0.0  # seconds spent compiling (and in the warm-up steps)
    stop_reason: str = ""  # see `run`
    history: History | None = None
    # Zoom line searches that ended without satisfying the strong Wolfe conditions, and
    # those of them in which no step decreased the loss (the iterate did not move).
    failed_searches: int = 0
    stalled_searches: int = 0


def _num_accepted(state, previous: int, accepted_fallback: bool) -> int:
    if hasattr(state, "num_accepted_steps"):
        return int(state.num_accepted_steps)
    if hasattr(state, "search_state") and hasattr(state.search_state, "accepted"):
        return previous + int(state.search_state.accepted)
    return previous + int(accepted_fallback)


def _search_failure(state):
    """Whether the step that produced ``state`` ended a Zoom line search that failed,
    and whether no step of that search decreased the loss (``False`` for other searches).

    After such a step the search proposes the safe step size (the largest one that
    decreased the loss) or, if there is none, step size 0, and accepts it at the next
    step. Zoom keeps ``failed`` set until the next search starts, so the failure is
    marked by ``failed`` with the step not accepted."""
    search = getattr(state, "search_state", None)
    if not isinstance(search, ZoomState):
        return jnp.array(False), jnp.array(False)
    failed = search.failed & ~search.accepted
    return failed, failed & (search.safe_stepsize <= 0.0)


def run(
    solver: optimistix.AbstractMinimiser,
    loss_fn: Callable[[Any], Any],
    init_params: Any,
    maxiter: int = 1000,
    callback: Callable[[int, Any, Any, float], bool] | None = None,
    verbose: bool = False,
    *,
    max_time: float | None = None,
    log_every: int = 0,
    metrics: Callable[[Any], dict] | None = None,
    warmup: int = 2,
    stop_on_search_failure: bool = True,
    _stage: int = 0,
    _offset: tuple[int, int, float] = (0, 0, 0.0),
    _history: History | None = None,
) -> RunResult:
    """Minimise ``loss_fn(params) -> scalar`` with ``solver`` for ``maxiter`` accepted steps.

    - ``callback(iteration, params, state, loss)`` is called after every accepted
      step; returning ``True`` stops the loop, returning :data:`NEXT_STAGE` stops it
      with ``stop_reason == "next_stage"`` (in :func:`run_stages`: hands over to the
      next solver). ``iteration`` counts accepted steps (across stages in
      :func:`run_stages`). See :class:`ValidationStopping`.
    - ``max_time``: budget of wall-clock seconds, measured around the solver steps
      only (compilation, logging and callbacks excluded).
    - ``log_every``: log the loss and ``metrics(params)`` in ``result.history`` every
      ``log_every`` accepted steps, and at the first and last iterate (``0``: only at
      the first and last iterate).
    - ``metrics``: a function ``params -> dict`` of scalars to log, e.g. errors.
    - ``warmup``: number of steps run before the timed loop to compile ``step``; their
      results are discarded and the timed loop starts again from ``init_params``. The
      default, two, covers solvers whose state after ``init`` differs (e.g. in weak
      types) from the state after a step, which makes JAX compile ``step`` twice.
    - ``stop_on_search_failure``: stop when a Zoom line search fails with no step
      that decreases the loss (``stop_reason = "linesearch_failed"``). The search then
      takes step size 0 and the Hessian approximation is not updated, so the next
      search starts from the same point, gradient and approximation: in exact
      arithmetic it fails in the same way, and the iterate does not move again.
      ``result.params`` is that iterate. Other solvers and searches are not affected.
    - ``verbose``: print the logged values.

    The loop also stops when the solver terminates or when the logged loss is not
    finite. ``result.stop_reason`` is one of ``"maxiter"``, ``"max_time"``,
    ``"converged"``, ``"solver"`` (the solver stopped with an error, see
    ``result.result``), ``"linesearch_failed"``, ``"callback"``, ``"next_stage"`` or
    ``"nonfinite"``.
    ``result.failed_searches`` counts the Zoom line searches that ended without
    satisfying the strong Wolfe conditions, and ``result.stalled_searches`` those of
    them in which no step decreased the loss.
    """

    def fn(y, args):
        return loss_fn(y), None

    options, tags = {}, frozenset()
    leaves = [x for x in jax.tree_util.tree_leaves(init_params) if eqx.is_inexact_array(x)]
    f_struct = jax.ShapeDtypeStruct((), leaves[0].dtype if leaves else jnp.float64)

    @eqx.filter_jit
    def init(y):
        state = solver.init(fn, y, None, options, f_struct, None, tags)
        done, result = solver.terminate(fn, y, None, options, state, tags)
        return state, done, result

    @eqx.filter_jit
    def step(y, state):
        y, state, _ = solver.step(fn, y, None, options, state, tags)
        done, result = solver.terminate(fn, y, None, options, state, tags)
        return y, state, (done, *_search_failure(state)), result

    loss_jit = eqx.filter_jit(loss_fn)
    metrics_jit = None if metrics is None else eqx.filter_jit(metrics)

    # Compilation (and warm-up steps), timed separately.
    tic = time.perf_counter()
    state, done, result = init(init_params)
    y_w, s_w = init_params, state
    for _ in range(warmup):
        y_w, s_w, _, _ = step(y_w, s_w)
    jax.block_until_ready((y_w, s_w))
    jax.block_until_ready(loss_jit(init_params))
    if metrics_jit is not None:
        jax.block_until_ready(metrics_jit(init_params))
    compile_time = time.perf_counter() - tic
    del y_w, s_w

    hist = History() if _history is None else _history
    it0, st0, time0 = _offset

    def log(it, nsteps, elapsed, y):
        lval = float(loss_jit(y))
        vals = {} if metrics_jit is None else {k: float(v) for k, v in metrics_jit(y).items()}
        hist.iteration.append(it0 + it)
        hist.num_steps.append(st0 + nsteps)
        hist.time.append(time0 + elapsed)
        hist.loss.append(lval)
        hist.metrics.append(vals)
        hist.stage.append(_stage)
        if verbose:
            extra = "".join(f"  {k} {v:.3e}" for k, v in vals.items())
            print(f"[{_stage}] iter {it0 + it:7d}  time {time0 + elapsed:9.2f}s  loss {lval:.3e}{extra}")
        return lval

    params = deepcopy(init_params)
    done = bool(done)
    num_iters = num_steps = failed_searches = stalled_searches = 0
    elapsed = 0.0
    if not hist.iteration:  # a later stage continues from the last logged point
        log(0, 0, 0.0, params)
    last_logged = 0
    stop_reason = "maxiter"
    while True:
        if done:
            stop_reason = "converged" if result == optimistix.RESULTS.successful else "solver"
            break
        if num_iters >= maxiter:
            break
        if max_time is not None and elapsed >= max_time:
            stop_reason = "max_time"
            break
        tic = time.perf_counter()
        params, state, flags, result = step(params, state)
        done, failed, stalled = (bool(f) for f in jax.device_get(flags))
        elapsed += time.perf_counter() - tic
        num_steps += 1
        failed_searches += failed
        stalled_searches += stalled
        if stalled and stop_on_search_failure:
            stop_reason = "linesearch_failed"
            break
        accepted = _num_accepted(state, num_iters, True)
        if accepted > num_iters:
            num_iters = accepted
            if log_every and num_iters % log_every == 0:
                lval = log(num_iters, num_steps, elapsed, params)
                last_logged = num_iters
                if not jnp.isfinite(lval):
                    stop_reason = "nonfinite"
                    break
            if callback is not None:
                loss = float(loss_jit(params))
                signal = callback(it0 + num_iters, params, state, loss)
                if isinstance(signal, str) and signal == NEXT_STAGE:
                    stop_reason = "next_stage"
                    break
                if signal:
                    stop_reason = "callback"
                    break

    params, _, stats = solver.postprocess(fn, params, None, None, options, state, tags, result)
    if last_logged != num_iters or not hist.iteration:
        log(num_iters, num_steps, elapsed, params)
    final_loss = hist.loss[-1]
    if not jnp.isfinite(final_loss):
        stop_reason = "nonfinite"
    if verbose and result != optimistix.RESULTS.successful:
        print(f"Solver finished with status: {result}")
    return RunResult(
        params, num_iters, num_steps, result, final_loss, stats,
        elapsed, compile_time, stop_reason, hist, failed_searches, stalled_searches,
    )


def run_stages(
    stages: Sequence[tuple[optimistix.AbstractMinimiser, int]],
    loss_fn: Callable[[Any], Any],
    init_params: Any,
    *,
    max_time: float | None = None,
    **kwargs,
) -> RunResult:
    """Run several solvers one after the other, e.g. ``[(adam, 5000), (lbfgs, 10000)]``.

    Each stage starts from the parameters returned by the previous one; the state of
    the solver is not carried over. Iterations, steps and times in the history are
    cumulative, ``history.stage`` tells the stage of each entry, and ``max_time`` is
    the budget of the whole sequence. Other keyword arguments go to :func:`run`. A
    stage that converges, whose line search fails (``"linesearch_failed"``), or whose
    callback returns :data:`NEXT_STAGE` hands over to the next one, so a stage can end
    on any criterion (e.g. a stagnating loss, or a signal from outside the program)
    instead of a number of iterations; the sequence stops early when a stage stops
    because of ``max_time``, a callback returning ``True`` or a non-finite loss. ``failed_searches`` and
    ``stalled_searches`` are summed over the stages.
    """
    hist = History()
    params = init_params
    it = st = 0
    t = compile_time = 0.0
    res = None
    failed = stalled = 0
    for i, (solver, maxiter) in enumerate(stages):
        remaining = None if max_time is None else max_time - t
        if remaining is not None and remaining <= 0:
            break
        res = run(solver, loss_fn, params, maxiter, max_time=remaining, _stage=i,
                  _offset=(it, st, t), _history=hist, **kwargs)
        params = res.params
        it += res.num_iters
        st += res.num_steps
        t += res.time
        compile_time += res.compile_time
        failed += res.failed_searches
        stalled += res.stalled_searches
        if res.stop_reason in ("nonfinite", "callback", "max_time"):
            break
    return RunResult(params, it, st, res.result, hist.loss[-1], res.stats, t,
                     compile_time, res.stop_reason, hist, failed, stalled)


class ValidationStopping:
    """Early stopping on a validation loss: a ``callback`` for :func:`run` and
    :func:`run_stages`.

    Every ``every`` accepted steps, evaluates ``val_loss(params)`` (a scalar, e.g. the
    loss or an error on data not used for training) and keeps the parameters with the
    lowest value so far. Asks the run to stop when the validation loss

    - exceeds ``max_ratio`` times its lowest value so far (it has increased too much),
    - or, if ``patience`` is given, has not decreased for ``patience`` evaluations in a
      row,
    - or is not finite.

    After the run, ``best_params``, ``best_value`` and ``best_iteration`` give the
    parameters with the lowest validation loss (``result.params`` are the last ones),
    and ``history`` the evaluations as ``(iteration, value)`` pairs. The evaluations
    are not counted in the time budget of :func:`run`, like callbacks in general.
    With :func:`run_stages`, one object watches all the stages. Call :meth:`reset`
    before reusing it for another run.

    ```python
    stop = ValidationStopping(lambda p: loss_on(p, x_val, y_val), every=10, max_ratio=2.0)
    res = run(solver, loss, params, maxiter=10**6, max_time=300.0, callback=stop)
    params = stop.best_params
    ```
    """

    def __init__(
        self,
        val_loss: Callable[[Any], Any],
        every: int = 1,
        max_ratio: float | None = 10.0,
        patience: int | None = None,
    ):
        if every < 1:
            raise ValueError("`every` must be at least 1")
        if max_ratio is not None and max_ratio < 1.0:
            raise ValueError("`max_ratio` must be at least 1")
        if patience is not None and patience < 1:
            raise ValueError("`patience` must be at least 1")
        self.val_loss = eqx.filter_jit(val_loss)
        self.every = every
        self.max_ratio = max_ratio
        self.patience = patience
        self.reset()

    def reset(self) -> None:
        """Forget the evaluations and the best parameters."""
        self.history: list[tuple[int, float]] = []
        self.best_params: Any = None
        self.best_value = np.inf
        self.best_iteration: int | None = None
        self.stop_reason = ""  # "ratio", "patience" or "nonfinite" once stopped
        self._since_best = 0

    def __call__(self, iteration: int, params: Any, state: Any, loss: float) -> bool:
        if iteration % self.every:
            return False
        value = float(self.val_loss(params))
        self.history.append((iteration, value))
        if not np.isfinite(value):
            self.stop_reason = "nonfinite"
            return True
        if value < self.best_value:
            self.best_value, self.best_params, self.best_iteration = value, params, iteration
            self._since_best = 0
            return False
        self._since_best += 1
        if self.max_ratio is not None and value > self.max_ratio * self.best_value:
            self.stop_reason = "ratio"
            return True
        if self.patience is not None and self._since_best >= self.patience:
            self.stop_reason = "patience"
            return True
        return False
