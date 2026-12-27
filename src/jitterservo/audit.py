"""Separate model fitting from ordered replay and correlated-delay stress tests."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from .bursts import burst_radius, forecast
from .control import analyze, design
from .system import Array, Loop, Plant, _array
from .trace import Replay, _initial, replay, summarize
from .tuning import tune_bursts
from .urdf import RobotProfile


def demo_delays() -> Array:
    """Synthetic delays with identical train and holdout histograms at a 70/30 split."""
    rng = np.random.default_rng(27)
    return np.concatenate([rng.permutation(np.tile([0.01, 0.01, 0.01, 0.1], n)) for n in (70, 30)])


def _trajectory(path: Path, traces: dict[str, Replay], samples: Array) -> None:
    first = next(iter(traces.values()))
    n, m = first.state.shape[1], first.held.shape[1]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "policy",
                "step",
                "time_s",
                "delay_s",
                *(f"x{i}" for i in range(n)),
                *(f"held{i}" for i in range(m)),
                *(f"next{i}" for i in range(m)),
                "stage_cost",
            ]
        )
        for name, trace in traces.items():
            for i, c in enumerate(trace.cost):
                writer.writerow(
                    [
                        name,
                        i,
                        trace.time_s[i],
                        samples[i],
                        *trace.state[i],
                        *trace.held[i],
                        *trace.held[i + 1],
                        c,
                    ]
                )
            writer.writerow(
                [
                    name,
                    len(trace.cost),
                    trace.time_s[-1],
                    "",
                    *trace.state[-1],
                    *trace.held[-1],
                    *([""] * m),
                    "",
                ]
            )


@dataclass(frozen=True)
class Audit:
    """Report data and per-policy replay. write() has no network dependency."""

    result: dict
    traces: dict[str, Replay]
    train_s: Array
    holdout_s: Array

    def write(self, folder: str | Path) -> None:
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        js = json.dumps(self.result, ensure_ascii=True, allow_nan=False)
        template = files("jitterservo").joinpath("report.html").read_text(encoding="utf-8")
        html = template.replace("__AUDIT_DATA__", js.replace("<", r"\u003c"))
        (out / "report.html").write_text(html, encoding="utf-8")
        (out / "audit.json").write_text(
            json.dumps(self.result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        _trajectory(out / "replay.csv", self.traces, self.holdout_s)
        with (out / "delays.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["split", "delay_ms"])
            for name, rows in (("train", self.train_s), ("holdout", self.holdout_s)):
                writer.writerows((name, v * 1000) for v in rows)


def _limits(values: ArrayLike | None, name: str, size: int) -> Array | None:
    if values is None:
        return None
    limits = _array(values, name, 1)
    if limits.size != size or np.any(limits < 0):
        raise ValueError(f"{name} requires {size} nonnegative values in plant order")
    return limits


def _summary(
    trace: Replay,
    profile: RobotProfile | None,
    state_limits: Array | None,
    input_limits: Array | None,
) -> dict:
    info = {
        "complete": trace.complete,
        "steps": len(trace.cost),
        "cost": float(trace.cost.sum()) if trace.complete else None,
        "peak_abs_state": np.max(np.abs(trace.state), axis=0).tolist(),
        "peak_abs_input": np.max(np.abs(trace.held), axis=0).tolist(),
    }
    checks = []
    for kind, samples, limits in (
        ("state", trace.state, state_limits),
        ("input", trace.held, input_limits),
    ):
        if limits is None:
            continue
        for i, limit in enumerate(limits.tolist()):
            step = int(np.argmax(np.abs(samples[:, i])))
            peak = info[f"peak_abs_{kind}"][i]
            checks.append(
                {
                    "kind": kind,
                    "index": i,
                    "limit": limit,
                    "peak": peak,
                    "step": step,
                    "time_s": float(trace.time_s[step]),
                    "exceeded": peak > limit,
                }
            )
    info["peak_checks"] = checks
    if profile is not None:
        n = len(profile.names)
        info["sampled_velocity_exceeded"] = [
            name
            for i, name in enumerate(profile.names)
            if profile.velocity_limits[i] is not None
            and info["peak_abs_state"][n + i] > profile.velocity_limits[i]
        ]
        info["sampled_effort_exceeded"] = [
            name
            for i, name in enumerate(profile.names)
            if profile.effort_limits[i] is not None
            and info["peak_abs_input"][i] > profile.effort_limits[i]
        ]
    return info


def _stress(
    loop: Loop,
    k: Array,
    x0: Array,
    held: Array,
    repeat: float,
    radius: float | None,
    full: bool,
) -> dict:
    # The Markov lift has one d² block per distinct delay. Keep the default
    # report responsive on long traces, without binning or trimming tails.
    lifted_size = loop.plant.d**2 * loop.delays_s.size
    if radius is None and (full or lifted_size <= 4096):
        radius = burst_radius(loop, k, repeat)
    try:
        e = forecast(loop, k, x0, 30, repeat=repeat, held=held)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            relative = (e / e[0]).tolist()
    except ArithmeticError:
        relative = None
    return {"repeat": repeat, "rho_second": radius, "relative_energy": relative}


def audit(
    plant: Plant,
    train_s: ArrayLike,
    holdout_s: ArrayLike,
    *,
    period_s: float | None = None,
    x0: ArrayLike | None = None,
    held: ArrayLike | None = None,
    state_limits: ArrayLike | None = None,
    input_limits: ArrayLike | None = None,
    baseline_gain: ArrayLike | None = None,
    profile: RobotProfile | None = None,
    full_stress: bool = False,
    persistence: float | None = None,
    synthetic: bool = False,
) -> Audit:
    """Design on train_s only, then evaluate fixed gains on holdout_s.

    All delays are seconds. Holdout samples are used twice, first as a timing
    histogram and separately in their original sequence during replay.
    The initial held input defaults to zero for both the replay and forecast.
    Optional state_limits and input_limits are inclusive absolute bounds on
    sampled state and held input, one per component. Inspect replay.peak_checks
    and replay.complete in each policy. The bounds do not alter the gain.
    """
    state_bounds = _limits(state_limits, "state_limits", plant.n)
    input_bounds = _limits(input_limits, "input_limits", plant.m)
    train = _array(train_s, "train_s", 1)
    test = _array(holdout_s, "holdout_s", 1)
    learning = Loop(plant, train, period_s=period_s)
    evaluation = Loop(plant, test, period_s=period_s)
    z0 = _initial(plant, np.eye(1, plant.n)[0] * 0.05 if x0 is None else x0, held)
    state, initial_input = z0[: plant.n], z0[plant.n :]
    energy = float(state @ plant.Q @ state)
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("supply a nonzero initial state with the model's state dimension")
    if profile is not None and (plant.n != 2 * plant.m or plant.m != len(profile.names)):
        raise ValueError("incompatible plant and URDF profile dimensions")

    tuning = None
    checked: dict[float, float] = {}
    if persistence is None:
        candidate = design(learning)
    else:
        search = tune_bursts(learning, persistence)
        candidate = search.controller
        checked = {r: burst_radius(evaluation, candidate.K, r) for r in search.repeats}
        tuning = {
            "tail_mass": search.tail_mass,
            "repeats": list(search.repeats),
            "train_radii": list(search.radii),
            "holdout_radii": list(checked.values()),
        }
    if baseline_gain is not None:
        baseline, label = _array(baseline_gain, "baseline_gain"), "Supplied gain"
    elif tuning is not None:
        baseline, label = design(learning).K, "IID design"
    else:
        baseline, label = design(learning.mean_only()).K, "Mean delay"
    labels = {"baseline": label, "stochastic": "JitterServo"}
    levels = sorted({i / 10 for i in range(11)} | set(checked))
    traces = {}
    policies = {}
    for name, k in (("baseline", baseline), ("stochastic", candidate.K)):
        test_metrics = analyze(evaluation, k)
        trajectory = replay(plant, k, test, state, held=initial_input, period_s=period_s)
        radii = {0.0: test_metrics.rho_second}
        if name == "stochastic":
            radii.update(checked)
        traces[name] = trajectory
        policies[name] = {
            "label": labels[name],
            "K": k.tolist(),
            "train": asdict(analyze(learning, k)),
            "holdout": asdict(test_metrics),
            "replay": _summary(trajectory, profile, state_bounds, input_bounds),
            "stress": [
                _stress(evaluation, k, state, initial_input, r, radii.get(r), full_stress)
                for r in levels
            ],
        }
    result = {
        "schema": "jitterservo/1",
        "synthetic": synthetic,
        "plant": plant.as_dict(),
        "joint": profile.as_dict() if profile else None,
        "feedback": "u_next = -K @ [x; u_held]",
        "x0": state.tolist(),
        "held0": initial_input.tolist(),
        "period_ms": learning.period_s * 1000 if learning.period_s is not None else None,
        "train": summarize(train),
        "holdout": summarize(test),
        "iterations": candidate.iterations,
        "tuning": tuning,
        "riccati_residual": candidate.riccati_residual,
        "policies": policies,
        "K": candidate.K.tolist(),
    }
    return Audit(result, traces, train, test)
