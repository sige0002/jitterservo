"""Small tree enumeration and independent Markov lifts test the correlation model."""

from itertools import product

import numpy as np
import pytest

from jitterservo import Loop, burst_radius, design, forecast, joint, replay


@pytest.mark.parametrize("repeat", [0.0, 0.35, 0.7, 1.0])
def test_forecast_matches_all_binary_delay_paths(repeat):
    plant = joint()
    loop = Loop(plant, [0.01, 0.1], probabilities=[3, 1])
    c = design(loop)
    p = loop.probabilities
    transition = repeat * np.eye(2) + (1 - repeat) * p[None, :]
    x0 = [0.1, -0.05]
    held = [0.3]
    steps = 6
    energies = np.zeros(steps + 1)
    total = 0
    for path in product(range(2), repeat=steps):
        probability = p[path[0]]
        for i in range(1, steps):
            probability *= transition[path[i - 1], path[i]]
        delays = [loop.delays_s[i] for i in path]
        trace = replay(plant, c.K, delays, x0, held=held)
        energies += probability * np.sum((trace.state @ plant.Q) * trace.state, axis=1)
        total += probability
    assert total == pytest.approx(1.0)
    actual = forecast(loop, c.K, x0, steps, repeat=repeat, held=held)
    np.testing.assert_allclose(actual, energies, atol=1e-14, rtol=1e-10)


@pytest.mark.parametrize("count,repeat", [(2, 0.7), (3, 0), (5, 1), (12, 0.53)])
def test_burst_radius_matches_block_kronecker(count, repeat):
    loop = Loop(joint(), np.linspace(0.006, 0.043, count))
    c = design(loop)
    f = loop.closed_loop(c.K)
    p = repeat * np.eye(count) + (1 - repeat) * loop.probabilities
    lift = np.block([[p[i, j] * np.kron(f[i], f[i]) for i in range(count)] for j in range(count)])
    expected = max(abs(np.linalg.eigvals(lift)))
    assert burst_radius(loop, c.K, repeat) == pytest.approx(expected, rel=1e-7)


def test_same_histogram_but_different_stability():
    loop = Loop(joint(), [0.01, 0.1], probabilities=[3, 1])
    c = design(loop)
    assert c.analysis.stable
    assert burst_radius(loop, c.K, 0) == pytest.approx(c.analysis.rho_second)
    assert burst_radius(loop, c.K, 0.7) > 1


def test_synchronous_replay_honors_order():
    p = joint()
    gain = np.array([[2.0, 1.0, 0.4]])
    held = np.array([0.3])
    t = replay(p, gain, [0.04, 0.01], [1, 0], held=held)
    assert t.complete
    np.testing.assert_allclose(t.time_s, [0, 0.04, 0.05])
    np.testing.assert_allclose(t.state[1], [1 + 0.5 * 0.3 * 0.04**2, 0.3 * 0.04])
    assert t.held[1, 0] == pytest.approx(-2.12)
    assert t.state[2, 1] == pytest.approx(0.3 * 0.04 - 0.01 * 2.12)
    opposite = replay(p, gain, [0.01, 0.04], [1, 0], held=held)
    assert not np.allclose(t.state[-1], opposite.state[-1])


def test_periodic_replay_sample_schedule():
    t = replay(joint(), [[1, 0, 0]], [0, 0.01, 0.02], [1, 0], period_s=0.02)
    np.testing.assert_allclose(t.time_s, [0, 0.02, 0.04, 0.06])
    assert t.state[1, 1] == pytest.approx(-0.02)


def test_diverging_replay_is_marked_and_finite():
    t = replay(joint(), [[1e50, 1e50, 1e50]], [1] * 500, [1, 0])
    assert not t.complete
    assert len(t.state) == len(t.cost) + 1
    assert np.isfinite(t.state).all()


def test_bad_scenario():
    model = Loop(joint(), [0.01])
    for r in [-0.01, 1.01, np.nan]:
        with pytest.raises(ValueError):
            burst_radius(model, [[1, 1, 1]], r)
    with pytest.raises(ValueError):
        forecast(model, [[1, 1, 1]], [0, 0], -1)
    with pytest.raises(ValueError):
        replay(joint(), [[0, 0, 0]], [0.01], [0])
