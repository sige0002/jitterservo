"""Fixed-gain search under a finite set of timing-correlation stress scenarios."""

from __future__ import annotations

from dataclasses import dataclass

from .bursts import _persistence, burst_radius
from .control import Analysis, Controller, DesignError, analyze, design
from .system import Loop


@dataclass(frozen=True)
class Tuning:
    """The controller's analysis uses the tilted law. iid uses the original law."""

    controller: Controller
    tail_mass: float
    iid: Analysis
    repeats: tuple[float, ...]
    radii: tuple[float, ...]


def tune_bursts(loop: Loop, persistence: float, *, divisions: int = 20) -> Tuning:
    """Search fixed gains by upweighting the largest observed delay during synthesis.

    Minimize nominal i.i.d. H2 over the candidates that pass all requested
    stress tests. This heuristic evaluates a finite grid, with no guarantee
    between grid points or beyond the observed timing support.
    """
    target = _persistence(persistence)
    if type(divisions) is not int or divisions < 1:
        raise ValueError("divisions must be a positive integer")
    repeats = tuple(sorted({i / 10 for i in range(11) if i / 10 <= target} | {target}))
    choices: list[tuple[float, Controller, Analysis]] = []
    for step in range(divisions + 1):
        fraction = step / divisions
        if step == divisions:
            tilted = Loop(loop.plant, [loop.delays_s[-1]], period_s=loop.period_s)
        else:
            weights = (1 - fraction) * loop.probabilities
            weights[-1] += fraction
            tilted = Loop(loop.plant, loop.delays_s, probabilities=weights, period_s=loop.period_s)
        try:
            controller = design(tilted)
        except DesignError:
            continue
        nominal = analyze(loop, controller.K)
        if nominal.stable:
            choices.append((fraction, controller, nominal))

    # Check the least expensive candidate first. Every comparison uses the
    # original timing histogram, including the unmodified tail frequency.
    for fraction, controller, nominal in sorted(choices, key=lambda entry: entry[2].h2 or 0.0):
        radii = [nominal.rho_second]
        for r in repeats[1:]:
            rho = burst_radius(loop, controller.K, r)
            if rho >= 1 - 1e-8:
                break
            radii.append(rho)
        else:
            return Tuning(controller, fraction, nominal, repeats, tuple(radii))
    raise DesignError("no fixed gain passed all timing scenarios on this search grid")
