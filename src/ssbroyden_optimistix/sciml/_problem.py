"""Least-squares problems built from residuals."""

from collections.abc import Callable, Sequence
from typing import Any, Literal

import jax
import jax.numpy as jnp


class LeastSquaresProblem:
    """The loss ``L(params) = sum_t w_t / 2 * sum_i |r_t(params, x_ti)|^2``.

    - ``terms``: a sequence of ``(residual, points)`` or ``(residual, points, weight)``.
      ``residual(params, x)`` is the residual at ONE point ``x`` (a scalar or an array);
      ``points`` is an array whose first axis runs over the ``N_t`` points; ``weight``
      defaults to ``1 / N_t``, so that each term is half the mean squared residual.
    - ``params``: the parameters (any pytree of arrays), used for their structure in
      :meth:`metric` only.

    A "point" is whatever the residual needs: a collocation point of a PDE, a row of
    a data set (inputs and target concatenated), or a sample of an operator-learning
    data set. The same class describes a physics-informed loss (interior and boundary
    residuals), a regression on data, or both.

    The terms use the format of ``randngd.metrics.gauss_newton``, so :meth:`metric`
    gives the Gauss-Newton metric of natural gradient descent (randngd, installed
    separately) for the same loss.
    """

    def __init__(self, terms: Sequence[tuple], params: Any = None):
        self.terms = []
        for term in terms:
            if len(term) == 2:
                (residual, points), weight = term, None
            elif len(term) == 3:
                residual, points, weight = term
            else:
                raise ValueError("each term is (residual, points) or (residual, points, weight)")
            points = jnp.asarray(points)
            w = 1.0 / points.shape[0] if weight is None else float(weight)
            self.terms.append((residual, points, w))
        self.params = params

    def residuals(self, params) -> list:
        """The residuals of each term at its points (first axis: the points)."""
        return [jax.vmap(r, (None, 0))(params, x) for r, x, _ in self.terms]

    def loss(self, params, args=None):
        """The loss. The signature ``(params, args)`` also suits ``optimistix.minimise``."""
        res = self.residuals(params)
        return sum(0.5 * w * jnp.sum(r**2) for r, (_, _, w) in zip(res, self.terms))

    def term_losses(self, params) -> list:
        """The value ``w_t / 2 * sum_i |r_t|^2`` of each term."""
        res = self.residuals(params)
        return [0.5 * w * jnp.sum(r**2) for r, (_, _, w) in zip(res, self.terms)]

    def metric(
        self,
        representation: Literal["jacobians", "full", "matfree"] = "jacobians",
        batch_size: int | None = None,
    ) -> Callable:
        """The Gauss-Newton metric ``params -> G = sum_t w_t J_t^T J_t`` of randngd.

        Needs ``randngd`` (``pip install randngd``); see ``randngd.metrics.gauss_newton``
        for ``representation`` and ``batch_size``.
        """
        try:
            import randngd
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError(
                "LeastSquaresProblem.metric needs randngd: pip install randngd"
            ) from e
        if self.params is None:
            raise ValueError("pass `params` to LeastSquaresProblem to build the metric")
        return randngd.metrics.gauss_newton(
            self.terms, self.params, representation=representation, batch_size=batch_size
        )

    @property
    def num_points(self) -> int:
        return sum(x.shape[0] for _, x, _ in self.terms)
