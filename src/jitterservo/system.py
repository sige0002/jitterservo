"""Continuous-time plants, exact zero-order holds, and empirical timing laws."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import block_diag, expm

Array = NDArray[np.float64]


def _array(value: ArrayLike, name: str, ndim: int = 2) -> Array:
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf" or raw.ndim != ndim or not raw.size:
        raise ValueError(f"{name} must be a nonempty {ndim}-D real numeric array")
    data = np.array(raw, dtype=float, order="C", copy=True)
    if not np.isfinite(data).all():
        raise ValueError(f"{name} must be finite")
    data.setflags(write=False)
    return data


def _scalar(value: float, name: str, *, zero_ok: bool = False) -> float:
    result = float(_array(value, name, 0))
    if result < 0 or (not zero_ok and result == 0):
        raise ValueError(f"{name} must be {'nonnegative' if zero_ok else 'positive'}")
    return result


def _square(value: ArrayLike, name: str, size: int, *, semidefinite: bool = False) -> Array:
    data = _array(value, name)
    if data.shape != (size, size) or not np.allclose(data, data.T, atol=1e-13, rtol=1e-12):
        raise ValueError(f"{name} must be symmetric with shape ({size}, {size})")
    data = (data + data.T) * 0.5
    smallest = np.linalg.eigvalsh(data)[0]
    if smallest < 0 or (not semidefinite and smallest == 0):
        raise ValueError(
            f"{name} must be positive {'semidefinite' if semidefinite else 'definite'}"
        )
    data.setflags(write=False)
    return data


@dataclass(frozen=True, eq=False, init=False)
class Plant:
    """A continuous-time model dx/dt = A x + B u, with sample-based costs.

    Q and R weight the physical state and the newly selected input. S
    optionally penalizes command changes. W maps a discrete impulse into
    the physical state for H2 analysis. It defaults to the identity.
    """

    A: Array
    B: Array
    Q: Array
    R: Array
    S: Array
    W: Array

    def __init__(
        self,
        A: ArrayLike,
        B: ArrayLike,
        Q: ArrayLike,
        R: ArrayLike,
        S: ArrayLike | None = None,
        W: ArrayLike | None = None,
    ) -> None:
        a, b = _array(A, "A"), _array(B, "B")
        n, m = b.shape
        if a.shape != (n, n):
            raise ValueError("A must be square and have as many rows as B")
        w = _array(np.eye(n) if W is None else W, "W")
        if w.shape[0] != n:
            raise ValueError("W must have as many rows as A")
        for name, value in (
            ("A", a),
            ("B", b),
            ("Q", _square(Q, "Q", n)),
            ("R", _square(R, "R", m)),
            ("S", _square(np.zeros((m, m)) if S is None else S, "S", m, semidefinite=True)),
            ("W", w),
        ):
            object.__setattr__(self, name, value)

    @property
    def n(self) -> int:
        """Physical state dimension."""
        return self.B.shape[0]

    @property
    def m(self) -> int:
        """Input dimension."""
        return self.B.shape[1]

    @property
    def d(self) -> int:
        """State dimension after appending the held command."""
        return self.n + self.m

    @property
    def cost(self) -> Array:
        """Quadratic stage cost matrix, ordered as x, u_held, u_next."""
        c = block_diag(self.Q, self.S, self.R + self.S)
        c[self.n : self.d, self.d :] = -self.S
        c[self.d :, self.n : self.d] = -self.S
        return c

    def as_dict(self) -> dict:
        return {key: getattr(self, key).tolist() for key in ("A", "B", "Q", "R", "S", "W")}


def joint(
    inertia: float = 1.0,
    damping: float = 0.0,
    *,
    position_weight: float = 1.0,
    velocity_weight: float = 0.001,
    effort_weight: float = 1e-6,
    change_weight: float = 0.0,
) -> Plant:
    """Single gravity-compensated axis with effort input, position and speed states."""
    inertia = _scalar(inertia, "inertia")
    damping = _scalar(damping, "damping", zero_ok=True)
    return Plant(
        [[0.0, 1.0], [0.0, -damping / inertia]],
        [[0.0], [1 / inertia]],
        np.diag([position_weight, velocity_weight]),
        [[effort_weight]],
        [[change_weight]],
    )


def _holds(plant: Plant, seconds: Array) -> tuple[Array, Array]:
    """Return Phi(h), Gamma(h) without ever inverting a possibly singular A."""
    a, b, n, m = plant.A, plant.B, plant.n, plant.m
    h = seconds.reshape(-1, 1, 1)
    if np.array_equal(a, np.triu(a, 1)) and np.all(
        a @ a == 0
    ):  # Exact finite series for the common double integrator.
        phi, gamma = np.eye(n) + h * a, h * b + (h**2 / 2) * (a @ b)
    else:
        block = np.zeros((n + m, n + m))
        block[:n, :n], block[:n, n:] = a, b
        matrices = np.stack([expm(block * t) for t in seconds])
        phi, gamma = matrices[:, :n, :n], matrices[:, :n, n:]
    if not (np.isfinite(phi).all() and np.isfinite(gamma).all()):
        raise ValueError("non-finite ZOH dynamics, check plant scales and delay units")
    return phi, gamma


def _validate_timing(delays: Array, period_s: float | None) -> None:
    if period_s is None:
        if np.any(delays <= 0):
            raise ValueError("round-trip delays must be strictly positive")
    elif np.any((delays < 0) | (delays > period_s)):
        raise ValueError("fixed-period mode requires all delays in [0, period_s]")


def _transitions(plant: Plant, delays: Array, period_s: float | None) -> Array:
    # Outgoing maps [x; held; next] to [x_next; next]. Commands issued at
    # a sample can only affect the physical state after their delivery.
    n, d, m = plant.n, plant.d, plant.m
    out = np.zeros((delays.size, d, d + m))
    out[:, n:, d:] = np.eye(m)
    if period_s is None:
        out[:, :n, :n], out[:, :n, n:d] = _holds(plant, delays)
    else:
        phi, gamma = _holds(plant, np.array([period_s]))
        _, new = _holds(plant, period_s - delays)
        out[:, :n, :n], out[:, :n, n:d], out[:, :n, d:] = phi, gamma - new, new
    return out


class Loop:
    """Finite i.i.d. delay model, in seconds, retaining every observed support value.

    period_s=None uses one in-flight command. Sampling coincides with each
    delivery. A positive period_s selects periodic sampling, with every
    command delivered before or exactly at the next sample.
    """

    def __init__(
        self,
        plant: Plant,
        delays_s: ArrayLike,
        *,
        probabilities: ArrayLike | None = None,
        period_s: float | None = None,
    ) -> None:
        self.plant = plant
        self.period_s = None if period_s is None else _scalar(period_s, "period_s")
        delays = _array(delays_s, "delays_s", 1)
        _validate_timing(delays, self.period_s)
        p = (
            np.ones(delays.size)
            if probabilities is None
            else _array(probabilities, "probabilities", 1)
        )
        if p.shape != delays.shape or np.any(p <= 0):
            raise ValueError("supply one strictly positive weight per delay")
        unique, groups = np.unique(delays, return_inverse=True)
        weights = np.bincount(groups, weights=p / p.max())
        self.delays_s = unique
        self.probabilities = weights / weights.sum()
        if np.any(self.probabilities <= 0):
            raise ValueError("weight underflow, rescale or remove the offending sample explicitly")
        self.transitions = _transitions(plant, unique, self.period_s)
        for x in (self.delays_s, self.probabilities, self.transitions):
            x.setflags(write=False)

        # A small system with a long trace needs only E[D_ia D_jb] in each
        # Riccati step. For large systems avoid storing a fourth-order tensor.
        self._moment: Array | None = None
        count, d, width = self.transitions.shape
        if count > d and d * width <= 512:
            flat = self.transitions.reshape(count, -1)
            gram = (flat.T * self.probabilities) @ flat
            self._moment = gram.reshape(d, width, d, width).transpose(1, 3, 0, 2).reshape(-1, d * d)

    @property
    def mean_delay_s(self) -> float:
        return float(self.delays_s @ self.probabilities)

    def mean_only(self) -> Loop:
        """A deterministic baseline with identical timing semantics at the mean delay."""
        h = self.mean_delay_s
        if self.period_s is not None:
            h = min(h, self.period_s)  # possible rounding at the endpoint
        return Loop(self.plant, [h], period_s=self.period_s)

    def _expectation(self, p: Array) -> Array:
        """E[D.T @ P @ D]. This includes state/input correlations in periodic mode."""
        if self._moment is not None:
            width = self.transitions.shape[2]
            return (self._moment @ p.ravel()).reshape(width, width)
        d = self.transitions
        terms = d.transpose(0, 2, 1) @ p @ d
        return np.einsum("k,kij->ij", self.probabilities, terms)

    def _feedback(self, gain: ArrayLike) -> Array:
        k = _array(gain, "gain")
        if k.shape != (self.plant.m, self.plant.d):
            raise ValueError(f"expected gain shape {(self.plant.m, self.plant.d)}")
        return np.vstack((np.eye(self.plant.d), -k))

    def closed_loop(self, gain: ArrayLike) -> Array:
        """Transition F per distinct delay, where u_next = -gain @ [x; u_held]."""
        return self.transitions @ self._feedback(gain)


def _spectral_radius(matrix: Array) -> float:
    values = np.linalg.eigvals(matrix)
    result = float(np.abs(values).max())
    if not math.isfinite(result):
        raise ArithmeticError("non-finite spectral radius")
    return result
