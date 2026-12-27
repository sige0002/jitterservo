import json

import numpy as np
import pytest

from jitterservo import Loop, analyze, audit, burst_radius, demo_delays, design, joint, tune_bursts
from jitterservo.cli import main


def test_finite_gain_search_against_full_scan():
    loop = Loop(joint(), [0.01, 0.10], probabilities=[0.75, 0.25])
    tuned = tune_bursts(loop, 0.8)
    expected = []
    for trial in range(21):
        alpha = trial / 20
        tilted = (
            Loop(loop.plant, [0.01, 0.10], probabilities=[0.75 * (1 - alpha), 0.25 + 0.75 * alpha])
            if alpha < 1
            else Loop(loop.plant, [0.10])
        )
        k = design(tilted).K
        radii = [burst_radius(loop, k, r) for r in np.arange(9) / 10]
        if max(radii) < 1 - 1e-8:
            expected.append((analyze(loop, k).h2, alpha))
    best, fraction = min(expected)
    assert tuned.tail_mass == fraction == 0.1
    assert tuned.iid.h2 == pytest.approx(best)
    assert max(tuned.radii) < 0.954
    assert burst_radius(loop, design(loop).K, 0.8) > 1


def test_tuning_does_not_use_the_holdout():
    train = demo_delays()[:280]
    a = audit(joint(), train, [0.01, 0.01, 0.01, 0.1], persistence=0.82)
    b = audit(joint(), train, [0.1, 0.1, 0.1, 0.2], persistence=0.82)
    assert a.result["K"] == b.result["K"]
    assert a.result["tuning"]["repeats"][-1] == 0.82
    for entry in a.result["policies"].values():
        assert [s["repeat"] for s in entry["stress"]][-3:] == [0.82, 0.9, 1]
    assert (
        a.result["policies"]["stochastic"]["stress"][-3]["rho_second"]
        == (a.result["tuning"]["holdout_radii"][-1])
    )
    assert a.result["tuning"]["train_radii"] == b.result["tuning"]["train_radii"]
    assert a.result["tuning"]["holdout_radii"] != b.result["tuning"]["holdout_radii"]


def test_zero_persistence_keeps_iid_solution():
    loop = Loop(joint(), [0.01, 0.015])
    result = tune_bursts(loop, 0, divisions=5)
    assert result.tail_mass == 0
    assert result.repeats == (0.0,)
    with pytest.raises(ValueError):
        tune_bursts(loop, 0.2, divisions=0)


def test_cli_persistence_and_holdout(tmp_path):
    assert main(["demo", "--out", str(tmp_path), "--persistence", "0.8", "--strict"]) == 0
    obj = json.loads((tmp_path / "audit.json").read_text())
    assert max(obj["tuning"]["holdout_radii"]) < 1
    assert obj["policies"]["baseline"]["label"] == "IID design"
