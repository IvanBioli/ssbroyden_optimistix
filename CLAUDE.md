# Instructions for coding agents

This file is for AI coding agents (Claude Code reads `CLAUDE.md`; `AGENTS.md` is a
symlink to it for other agents). Human contributors may find it useful too.

## The package

`ssbroyden-optimistix`: self-scaled Broyden quasi-Newton methods (SSBroyden, SSBFGS,
SSDFP, Broyden, BFGS, DFP, L-BFGS) with a Zoom line search, built on the public API of
Optimistix (0.0.11 and 0.1, no fork); `contrib` (training loop with budgets of accepted
iterations and wall-clock time, logging, early stopping); `sciml` (building blocks for
PINNs, DeepONets and latent dynamics networks). JAX, Equinox, float64 by default.

| Path | Content |
| --- | --- |
| `src/ssbroyden_optimistix/` | the package; `_quasi_newton.py`, `_lbfgs.py` and `_zoom.py` are adapted from Optimistix (Apache-2.0 header and list of changes at the top) |
| `tests/` | pytest suite; `test_oracle_equivalence.py` compares iterates bit for bit with the Optimistix fork of the paper (tag `cmame-2026`) |
| `examples/` | example scripts, `make_figures.py`, pinned environments (`requirements*.txt`, `environment.yml`) |
| `CHANGELOG.md`, `README.md`, `CITATION.cff`, `pyproject.toml` | release metadata and documentation |

## Environment

Do not assume conda: some users cannot install it. Every set-up instruction gives a
venv route (`python3.11 -m venv`, optionally with pyenv) and a conda route.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r examples/requirements.txt      # NVIDIA GPU: examples/requirements-cuda13.txt
pip install -e . --no-deps
# or: conda env create -f examples/environment.yml && conda activate ssbroyden-examples
#     (then the same two pip lines, the first only for the GPU build)
```

Keep the environment files up to date, in the same change:

- `pyproject.toml` holds the supported ranges; `examples/requirements.txt` the exact
  versions the example results were made with (the result files record them), within
  those ranges; `requirements-cuda13.txt` and `environment.yml` follow
  `requirements.txt` (same JAX version, same Python version).
- When a dependency is added, removed or its range changes, update `pyproject.toml`,
  the requirements files, the README (Compatibility, Reproducing the examples) and the
  CI matrix (`.github/workflows/tests.yml`) together.
- Re-pin `requirements.txt` only together with new results made in the new
  environment, and check the install from scratch (fresh venv, `pip install -r ...`,
  `pip check`, tests).

## Tests

```bash
pytest tests                                   # CPU is enough: JAX_PLATFORMS=cpu
OPTX_ORACLE_PATH=/path/to/fork/optimistix pytest tests/test_oracle_equivalence.py
```

- Run the whole suite before every commit that touches `src/`. The oracle tests are
  skipped without `OPTX_ORACLE_PATH` (inner `optimistix/` package of a checkout of
  https://github.com/IvanBioli/optimistix at tag `cmame-2026`); run them whenever the
  solvers or the line search change.
- A change that alters iterates must either keep the oracle tests passing or be
  stated in `CHANGELOG.md` and the README (what changes, and how to get the old
  behaviour if possible).
- A bug fix comes with a test that fails on the old code and passes on the new one;
  check that it really fails on the old code (`tests/conftest.py` puts `src/` first on
  `sys.path`, so copy the old sources and point a conftest at them).
- CI: Python 3.11 and 3.12, Optimistix 0.0.11 and 0.1.

## Code

- Only the public API of Optimistix, Equinox and Lineax; no fork, no private modules.
- Files adapted from Optimistix keep the Apache-2.0 header and list their changes.
- Keep the signatures and fields of version 0.1 working (`contrib.run`, solver
  options); new arguments are keyword-only with defaults.
- Formatting: black and isort (`.pre-commit-config.yaml`).
- Every user-visible change gets an entry in `CHANGELOG.md` (unreleased section) and,
  if it is a feature or changes behaviour, a few lines in the README.

## Writing (README, docstrings, CHANGELOG, commit messages)

- Plain, direct English. No emojis.
- No overclaiming: no "outperforms", "beats", "surpasses", "superior to",
  "state of the art", "breakthrough", "dramatically" or "significantly improves". Say
  what was done and what was measured, with the numbers and conditions.
- Numbers in the documentation come from a script in this repository, not typed by
  hand from memory; never invent numbers or citations.
- Commit messages: plain and descriptive (what changed and why), no AI attribution
  (no "Co-Authored-By" or "Generated with" lines).

## Do not

- Push, tag, publish to PyPI, create releases or open pull requests unless the
  maintainer asks for it explicitly; give the commands instead.
- Rewrite history (`git reset --hard`, rebase of published commits, force push).
- Delete or overwrite files you did not create without asking.
