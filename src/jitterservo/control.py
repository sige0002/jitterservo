"""Stochastic Riccati synthesis and separate fixed-gain moment analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import eigvalsh, matrix_balance
from scipy.sparse.linalg import LinearOperator, eigs, gmres

from .system import Array, Loop, _array, _scalar, _spectral_radius


class DesignError(RuntimeError):
    """No numerically verified controller was returned."""


@dataclass(frozen=True)
class Analysis:
    """Stability and performance under the specified i.i.d. timing law only."""

    status: str
    rho_mean: float
    rho_second: float
    h2: float | None
    lyapunov_residual: float | None

    @property
    def stable(self) -> bool:
        return self.status == "stable"


@dataclass(frozen=True, eq=False)
class Controller:
    """Full-state feedback. The sign convention is u_next = -K @ [state, held]."""

    K: Array
    P: Array
    iterations: int
    riccati_residual: float
    analysis: Analysis

    def command(self, state: ArrayLike, held: ArrayLike) -> Array:
        """Compute an unconstrained recommendation, with no clipping or I/O."""
        x, u = _array(state, "state", 1), _array(held, "held", 1)
        if (u.size, x.size + u.size) != self.K.shape:
            raise ValueError("state or held input dimension mismatch")
        result = -self.K @ np.concatenate((x, u))
        if not np.isfinite(result).all():
            raise ArithmeticError("feedback calculation overflowed")
        return result


def _balanced(f: Array, probabilities: Array) -> tuple[Array, Array]:
    """Common similarity for all modes, to avoid squaring poor physical scales."""
    rms = np.sqrt(np.einsum("k,kij,kij->ij", probabilities, f, f))
    _, (scale, _) = matrix_balance(rms, permute=False, separate=True)
    return f * (scale[None, :] / scale[:, None]), scale


def _lifted(loop: Loop, f: Array) -> Array:
    """Row-major operator for E[F X F.T]."""
    count, d, _ = f.shape
    flat = f.reshape(count, d * d)
    gram = (flat.T * loop.probabilities) @ flat
    return gram.reshape(d, d, d, d).transpose(0, 2, 1, 3).reshape(d * d, d * d)


def _fixed_gain(loop: Loop, gain: ArrayLike) -> tuple[Analysis, Array | None]:
    plant, p = loop.plant, loop.probabilities
    n, d = plant.n, plant.d
    g = loop._feedback(gain)
    f, scale = _balanced(loop.transitions @ g, p)
    cost = (g.T @ plant.cost @ g) * np.outer(scale, scale)
    mean = _spectral_radius(np.einsum("k,kij->ij", p, f))

    def adjoint(v: Array) -> Array:
        x = v.reshape(d, d)
        return np.einsum("k,kij->ij", p, f.transpose(0, 2, 1) @ x @ f).ravel()

    if d <= 12:
        lift_t = _lifted(loop, f).T
        rho = _spectral_radius(lift_t)
    else:
        # Positive maps have a real Perron root. A positive definite starting
        # matrix overlaps the dominant cone even for a highly non-normal F.
        op = LinearOperator((d * d, d * d), matvec=adjoint, dtype=float)
        values = eigs(
            op, k=1, which="LR", v0=np.eye(d).ravel(), return_eigenvectors=False, tol=1e-12
        )
        rho = float(np.abs(values[0]))

    if not np.isfinite(rho):
        raise ArithmeticError("non-finite moment radius")
    # Guard the unit circle against small numerical perturbations.
    if rho >= 1 - 1e-8:
        status = "unstable" if rho > 1 + 1e-8 else "boundary"
        return Analysis(status, mean, rho, None, None), None
    if d <= 12:
        matrix = np.eye(d * d) - lift_t
        gram = np.linalg.solve(matrix, cost.ravel()).reshape(d, d)
    else:
        matrix_op = LinearOperator((d * d, d * d), matvec=lambda v: v - adjoint(v), dtype=float)
        result, info = gmres(matrix_op, cost.ravel(), rtol=1e-11, atol=0, restart=100)
        if info:
            raise ArithmeticError("Lyapunov iteration did not converge")
        gram = result.reshape(d, d)
    gram = (gram + gram.T) * 0.5
    residual = float(
        np.linalg.norm(gram - cost - adjoint(gram).reshape(d, d)) / np.linalg.norm(cost)
    )
    eigenvalues = eigvalsh(gram)
    if residual > 1e-6 or eigenvalues.min() < -1e-9 * np.linalg.norm(gram):
        raise ArithmeticError("ill-conditioned Lyapunov solution, rescale state or weights")
    gram = gram / np.outer(scale, scale)
    energy = float(np.trace(plant.W.T @ gram[:n, :n] @ plant.W))
    if not np.isfinite(energy) or energy < 0:
        raise ArithmeticError("invalid H2 energy")
    return Analysis("stable", mean, rho, float(np.sqrt(energy)), residual), gram


def analyze(loop: Loop, gain: ArrayLike) -> Analysis:
    """Evaluate an existing gain. Pass a zero held-input block for static x feedback."""
    return _fixed_gain(loop, gain)[0]


def _step(loop: Loop, cost: Array, value: Array) -> tuple[Array, Array]:
    d = loop.plant.d
    h = cost + loop._expectation(value)
    h = 0.5 * (h + h.T)
    uu, ux = h[d:, d:], h[d:, :d]
    np.linalg.cholesky(uu)
    k = np.linalg.solve(uu, ux)
    p = h[:d, :d] - ux.T @ k
    return (p + p.T) * 0.5, k


def design(loop: Loop, *, tolerance: float = 1e-11, max_iterations: int = 20000) -> Controller:
    """Solve the i.i.d. generalized Riccati equation by finite-horizon iteration.

    A successful result must pass a separate closed-loop moment stability test
    and agree with the solution to the fixed-policy Lyapunov equation.
    """
    tol = _scalar(tolerance, "tolerance")
    if tol > 1e-6 or type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("use tolerance <= 1e-6 and a positive integer iteration budget")
    p = np.zeros((loop.plant.d, loop.plant.d))
    cost = loop.plant.cost
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for iteration in range(1, max_iterations + 1):
                new, k = _step(loop, cost, p)
                residual = float(np.linalg.norm(new - p) / np.linalg.norm(new))
                p = new
                if residual <= tol:
                    step = iteration
                    break
            else:
                raise DesignError(
                    f"Riccati equation did not converge in {max_iterations} iterations"
                )
            assessment, gram = _fixed_gain(loop, k)
            if gram is None:
                raise DesignError(f"closed-loop moment test failed ({assessment.status})")
            if np.linalg.norm(gram - p) > max(1e-6, 50 * tol) * np.linalg.norm(gram):
                raise DesignError("value and Lyapunov solutions disagree, reduce tolerance")
            updated, _ = _step(loop, cost, p)
            residual = float(np.linalg.norm(updated - p) / np.linalg.norm(p))
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        raise DesignError(f"numerical failure during synthesis: {exc}") from exc
    k.setflags(write=False)
    p.setflags(write=False)
    return Controller(k, p, step, residual, assessment)
