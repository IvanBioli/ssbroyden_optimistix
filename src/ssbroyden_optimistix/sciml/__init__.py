"""Building blocks for scientific machine learning problems.

The solvers of ``ssbroyden_optimistix`` minimise any smooth loss of a pytree of
parameters. This subpackage collects what neural PDE solvers, operator learning and
reduced-order models need on top of that:

- :class:`LeastSquaresProblem`: a loss built from residual terms (PDE residuals,
  boundary conditions, data misfits). The terms have the format of
  ``randngd.metrics.gauss_newton``, so natural gradient descent from the randngd
  package (installed separately) runs on the same problem.
- Reference models with parameters as plain pytrees: :class:`MLP` (e.g. for PINNs),
  :class:`DeepONet` and :class:`LDNet` (latent dynamics networks).
- Collocation points in boxes, differential operators in the space variables, and
  relative errors.

Training loops with budgets of accepted iterations or time, logging and chained
solvers (e.g. Adam, then SSBroyden) are in :mod:`ssbroyden_optimistix.contrib`.
"""

from ._errors import relative_error, relative_h1_error, relative_l2_error
from ._models import DeepONet, LDNet, MLP, num_params
from ._operators import divergence, gradient, laplacian, partial
from ._problem import LeastSquaresProblem
from ._sampling import box_boundary, grid, uniform_box

__all__ = [
    "DeepONet",
    "LDNet",
    "LeastSquaresProblem",
    "MLP",
    "box_boundary",
    "divergence",
    "gradient",
    "grid",
    "laplacian",
    "num_params",
    "partial",
    "relative_error",
    "relative_h1_error",
    "relative_l2_error",
    "uniform_box",
]
