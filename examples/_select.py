"""Selection of the reported parameters by a validation metric (LDNet examples).

Among the logged parameters, the reported ones are those whose validation error is low
together with that of their neighbours: the logged point i that minimises the largest
validation error over the logs i - WINDOW, ..., i + WINDOW (the window is cut at the
first and at the last log). Compared with the lowest validation error alone, this
avoids a point just before the run degrades, where the validation error has not risen
yet. Non-finite values count as +inf; ties go to the earliest point. Used by
make_figures.py (errors against time and final errors) and by _common.benchmark (the
"selected" entry of the result files).
"""

import numpy as np

WINDOW = 5


def _clean(values):
    v = np.asarray(values, dtype=float)
    return np.where(np.isfinite(v), v, np.inf)


def window_max(values, window=WINDOW):
    """Largest value over logs i - window, ..., i + window, for each log i."""
    v = _clean(values)
    if len(v) == 0:
        return v
    padded = np.concatenate([np.full(window, -np.inf), v, np.full(window, -np.inf)])
    return np.lib.stride_tricks.sliding_window_view(padded, 2 * window + 1).max(axis=1)


def select_index(values, window=WINDOW):
    """Index of the selected log among all the logs."""
    return int(np.argmin(window_max(values, window)))


def running_selection(values, window=WINDOW):
    """For each log t, the index selected among the logs 0, ..., t only (windows cut at
    t), so that the errors against time use no later information. The last entry equals
    select_index(values)."""
    v = _clean(values)
    n = len(v)
    full = window_max(v, window)  # windows not cut by t for i <= t - window
    best = np.zeros(n, dtype=int)
    prefix = -1  # argmin of `full` over 0, ..., t - window
    for t in range(n):
        j = t - window
        if j >= 0 and (prefix < 0 or full[j] < full[prefix]):
            prefix = j
        k, kval = prefix, (full[prefix] if prefix >= 0 else np.inf)
        for i in range(max(0, t - window + 1), t + 1):  # windows cut at t
            m = v[max(0, i - window):t + 1].max()
            if m < kval or k < 0:
                k, kval = i, m
        best[t] = k
    return best
