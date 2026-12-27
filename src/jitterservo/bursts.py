"""Stress a fixed gain with correlated delays while preserving their marginal law."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse.linalg import LinearOperator, eigs

from .control import _balanced, _lifted
from .system import Array, Loop, _scalar, _spectral_radius
from .trace import _initial


def _persistence(repeat: float) -> float:
    r = _scalar(repeat, "repeat", zero_ok=True)
    if r > 1:
        raise ValueError("repeat must lie in [0,1]")
    return r


def _propagate(f: Array, weights: Array, x: Array, r: float) -> Array:
    # X_i = E[z z.T 1{current mode = i}]. First move under i, then draw j.
    moved = f @ x @ f.transpose(0, 2, 1)
    return r * moved + (1 - r) * weights[:, None, None] * moved.sum(axis=0)


def burst_radius(loop: Loop, gain: ArrayLike, repeat: float) -> float:
    """Second-moment radius for P_ij = repeat * I_ij + (1-repeat) * p_j.

    This is a stress model, not a claim that the trace follows this process.
    The stationary distribution is identical at every persistence setting.
    """
    r = _persistence(repeat)
    f, _ = _balanced(loop.closed_loop(gain), loop.probabilities)
    count, d, _ = f.shape
    size = count * d * d
    if r == 1 or count == 1:
        return max(_spectral_radius(m) ** 2 for m in f)
    if r == 0 and d <= 12:
        return _spectral_radius(_lifted(loop, f))
    if size <= 90:
        p = r * np.eye(count) + (1 - r) * loop.probabilities[None, :]
        lift = np.hstack([np.kron(p[i, :, None], np.kron(m, m)) for i, m in enumerate(f)])
        return _spectral_radius(lift)

    def matvec(v: Array) -> Array:
        return _propagate(f, loop.probabilities, v.reshape(f.shape), r).ravel()

    op = LinearOperator((size, size), matvec=matvec, dtype=float)
    initial = loop.probabilities[:, None, None] * np.eye(d)
    values = eigs(op, k=1, which="LR", v0=initial.ravel(), tol=1e-12, return_eigenvectors=False)
    rho = float(np.abs(values[0]))
    if not np.isfinite(rho):
        raise ArithmeticError("non-finite burst radius")
    return rho


def forecast(
    loop: Loop,
    gain: ArrayLike,
    x0: ArrayLike,
    steps: int,
    *,
    repeat: float = 0,
    held: ArrayLike | None = None,
) -> Array:
    """Physical state energy E[x.T Q x] by exact moment recursion, starting at sample 0."""
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    r = _persistence(repeat)
    plant = loop.plant
    f = loop.closed_loop(gain)
    z = _initial(plant, x0, held)
    x = loop.probabilities[:, None, None] * np.outer(z, z)
    energy = np.empty(steps + 1)
    with np.errstate(over="raise", invalid="raise"):
        for i in range(steps + 1):
            energy[i] = np.einsum("kij,ij->", x[:, : plant.n, : plant.n], plant.Q)
            if i < steps:
                x = _propagate(f, loop.probabilities, x, r)
    if not np.isfinite(energy).all() or np.any(energy < -1e-12):
        raise ArithmeticError("energy forecast overflowed, shorten the horizon")
    return np.maximum(energy, 0.0)
