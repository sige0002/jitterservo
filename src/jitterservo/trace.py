"""Chronological trace input and deterministic closed-loop replay."""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from .system import Array, Loop, Plant, _array


def read_delays(path: str | Path, columns: Sequence[str] = ("delay_ms",)) -> Array:
    """Read one or more additive delay columns in milliseconds. Return seconds."""
    if isinstance(columns, str):
        columns = (columns,)
    if not columns or len(set(columns)) != len(columns) or not all(columns):
        raise ValueError("supply distinct nonempty delay column names")
    delays = []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        if len(header) != len(set(header)) or not set(columns).issubset(header):
            raise ValueError(f"expected unique headers including {', '.join(columns)}")
        indices = [header.index(name) for name in columns]
        for row in reader:
            try:
                if len(row) != len(header):
                    raise ValueError("wrong number of fields")
                values = [float(row[i]) for i in indices]
                if any(not math.isfinite(x) or x < 0 for x in values):
                    raise ValueError("all components must be finite and nonnegative")
                delays.append(math.fsum(values) / 1000)
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"{path}, line {reader.line_num}: {exc}") from exc
    return _array(delays, "delay rows", 1)


def summarize(delays_s: ArrayLike) -> dict:
    """Timing extremes and lag-one sample correlation, without assuming stationarity."""
    h = _array(delays_s, "delays_s", 1)
    if np.any(h < 0):
        raise ValueError("negative delay")
    lag1 = None
    if h.size >= 3 and np.ptp(h[:-1]) > 0 and np.ptp(h[1:]) > 0:
        lag1 = float(np.corrcoef(h[:-1], h[1:])[0, 1])
    return {
        "count": h.size,
        "mean_ms": float(np.mean(h) * 1000),
        "std_ms": float(np.std(h) * 1000),
        "p50_ms": float(np.median(h) * 1000),
        "p99_ms": float(np.quantile(h, 0.99) * 1000),
        "max_ms": float(h.max() * 1000),
        "lag1": lag1,
    }


def _initial(plant: Plant, x0: ArrayLike, held: ArrayLike | None) -> Array:
    x = _array(x0, "x0", 1)
    u = np.zeros(plant.m) if held is None else _array(held, "held", 1)
    if x.size != plant.n or u.size != plant.m:
        raise ValueError("initial state or held input dimension mismatch")
    return np.concatenate((x, u))


@dataclass(frozen=True, eq=False)
class Replay:
    """At sample k, held[k] is active and held[k+1] is the newly computed command."""

    time_s: Array
    state: Array
    held: Array
    cost: Array
    complete: bool


def replay(
    plant: Plant,
    gain: ArrayLike,
    delays_s: ArrayLike,
    x0: ArrayLike,
    *,
    held: ArrayLike | None = None,
    period_s: float | None = None,
) -> Replay:
    """Process one recorded trace in order. A numerically divergent run is flagged."""
    h = _array(delays_s, "delays_s", 1)
    loop = Loop(plant, h, period_s=period_s)
    lookup = np.searchsorted(loop.delays_s, h)
    g = loop._feedback(gain)
    f, c = loop.transitions @ g, g.T @ plant.cost @ g
    z = np.empty((len(h) + 1, plant.d))
    z[0] = _initial(plant, x0, held)
    costs = np.empty(len(h))
    elapsed = h if period_s is None else np.full_like(h, period_s)
    times = np.concatenate(([0.0], np.cumsum(elapsed)))
    completed = 0
    with np.errstate(over="ignore", invalid="ignore"):
        for i, mode in enumerate(lookup):
            z[i + 1] = f[mode] @ z[i]
            costs[i] = z[i] @ c @ z[i]
            if not (np.isfinite(costs[i]) and np.all(np.abs(z[i + 1]) < 1e120)):
                break
            completed += 1
    end = completed + 1
    return Replay(
        times[:end], z[:end, : plant.n], z[:end, plant.n :], costs[:completed], completed == len(h)
    )
