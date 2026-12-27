"""Compare against deterministic DARE, direct Kronecker lifts and the Bellman objective."""

import numpy as np
import pytest
from scipy.linalg import solve_discrete_are
from scipy.signal import cont2discrete

from jitterservo import DesignError, Loop, Plant, analyze, design, joint


@pytest.mark.parametrize("t,h", [(None, 0.05), (0.05, 0.05), (0.05, 0), (0.05, 0.017)])
def test_deterministic_limit_matches_scipy(t, h):
    plant = joint(inertia=0.7, damping=0.2, change_weight=0.005)
    loop = Loop(plant, [h], period_s=t)
    c = design(loop)
    d = plant.d
    a, b = np.hsplit(loop.transitions[0], [d])
    q = plant.cost[:d, :d]
    r = plant.cost[d:, d:]
    cross = plant.cost[:d, d:]
    value = solve_discrete_are(a, b, q, r, s=cross)
    expected = np.linalg.solve(b.T @ value @ b + r, b.T @ value @ a + cross.T)
    np.testing.assert_allclose(c.K, expected, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(c.P, value, rtol=1e-8, atol=1e-10)
    assert c.analysis.rho_second == pytest.approx(c.analysis.rho_mean**2, rel=1e-8)
    assert c.analysis.h2**2 == pytest.approx(np.trace(value[:2, :2]), rel=1e-8)


def test_published_clock_equations_match_independent_zoh():
    plant = Plant([[-1, 2], [0, -2]], [[0.4], [1]], np.eye(2), [[1]])
    delays = [0.003, 0.08, 0.15]
    for tau, d in zip(delays, Loop(plant, delays).transitions, strict=True):
        a, b, *_ = cont2discrete((plant.A, plant.B, np.eye(2), np.zeros((2, 1))), tau)
        np.testing.assert_allclose(d[:2, :2], a)
        np.testing.assert_allclose(d[:2, 2:3], b)
        np.testing.assert_allclose(d[:2, 3], 0)
        np.testing.assert_allclose(d[-1], [0, 0, 0, 1])


def test_h2_matches_impulse_sum_from_kameoka_equations_19_to_22():
    # The input jumps into the physical state only, with zero feedthrough.
    # Advance the output energy directly, independently of the Lyapunov solve.
    w = np.array([[0.5, 0.0], [0.1, 0.2]])
    plant = Plant([[0, 1], [0, -0.2]], [[0], [1.1]], np.diag([1, 0.001]), [[1e-6]], [[2e-6]], w)
    h = [0.04, 0.08]
    p = [0.7, 0.3]
    ctrl = design(Loop(plant, h, probabilities=p))
    feedback = -ctrl.K
    output = np.vstack(
        (
            np.pad(np.sqrt(plant.Q), ((0, 0), (0, 1))),
            np.sqrt(plant.R) @ feedback,
            np.sqrt(plant.S) @ (feedback - [[0, 0, 1]]),
        )
    )
    maps = []
    for duration in h:
        a, b, *_ = cont2discrete((plant.A, plant.B, np.eye(2), np.zeros((2, 1))), duration)
        maps.append(np.vstack((np.hstack((a, b)), feedback)))
    impulse = np.vstack((w, np.zeros((1, 2))))
    second_moment = impulse @ impulse.T
    total = 0.0
    for _ in range(300):
        total += np.trace(output @ second_moment @ output.T)
        second_moment = sum(prob * f @ second_moment @ f.T for prob, f in zip(p, maps, strict=True))
    assert np.linalg.norm(second_moment) < 1e-24
    assert ctrl.analysis.h2**2 == pytest.approx(total, rel=1e-10)


def test_periodic_old_then_new_input():
    # Double integrator. Accelerate by 1 for .25 s, then by 3 for .75 s.
    loop = Loop(joint(), [0.25], period_s=1)
    x, v, held = loop.transitions[0] @ [0, 0, 1, 3]
    assert x == pytest.approx(0.5 * 0.25**2 + 0.25 * 0.75 + 1.5 * 0.75**2)
    assert v == pytest.approx(0.25 + 3 * 0.75)
    assert held == 3


def test_mean_stability_can_hide_second_moment_failure():
    loop = Loop(joint(), [0.01, 0.10], probabilities=[3, 1])
    c = design(loop)
    base = analyze(loop, design(loop.mean_only()).K)
    assert base.rho_mean < 1
    assert base.rho_second == pytest.approx(2.5296667, rel=1e-6)
    assert base.status == "unstable" and base.h2 is None
    assert c.analysis.rho_second == pytest.approx(0.8224148, rel=1e-6)
    assert c.analysis.stable and c.riccati_residual < 1e-10


@pytest.mark.parametrize("period", [None, 0.05])
def test_random_mimo_lifts_and_optimality(period):
    rng = np.random.default_rng(77)
    for _ in range(7):
        n, m = 3, 2
        a = rng.normal(size=(n, n)) * 0.25 - 1.2 * np.eye(n)
        b = rng.normal(size=(n, m))
        w = rng.normal(size=(n, 2))
        plant = Plant(a, b, np.eye(n), 0.1 * np.eye(m), 0.02 * np.eye(m), w)
        delays = rng.uniform(0.005, 0.048, 15)
        loop = Loop(plant, delays, probabilities=rng.uniform(0.3, 1, 15), period_s=period)
        c = design(loop)
        matrices = loop.closed_loop(c.K)
        lift = sum(p * np.kron(f, f) for p, f in zip(loop.probabilities, matrices, strict=True))
        assert c.analysis.rho_second == pytest.approx(max(abs(np.linalg.eigvals(lift))))
        assert c.analysis.h2**2 == pytest.approx(np.trace(w.T @ c.P[:n, :n] @ w), rel=1e-7)
        for _ in range(6):
            z = rng.normal(size=n + m)
            u = c.command(z[:n], z[n:])

            def bellman(control, z=z, loop=loop, plant=plant, c=c):
                arg = np.r_[z, control]
                nxt = loop.transitions @ arg
                return arg @ plant.cost @ arg + sum(
                    pi * (y @ c.P @ y) for pi, y in zip(loop.probabilities, nxt, strict=True)
                )

            assert bellman(u) == pytest.approx(z @ c.P @ z, rel=1e-8)
            assert bellman(u) < bellman(u + rng.normal(size=m))
        baseline = design(loop.mean_only())
        assert c.analysis.h2 <= analyze(loop, baseline.K).h2 + 1e-9


def test_large_system_agrees_with_decoupled_analytic_blocks():
    n = 7
    big = Plant(np.zeros((n, n)), np.eye(n), np.eye(n), 0.1 * np.eye(n))
    small = Plant([[0]], [[1]], [[1]], [[0.1]])
    delays = [0.1, 0.2]
    full = design(Loop(big, delays, period_s=0.2))
    one = design(Loop(small, delays, period_s=0.2))
    np.testing.assert_allclose(full.K, np.kron(one.K, np.eye(n)), atol=1e-8)
    assert full.analysis.h2 == pytest.approx(one.analysis.h2 * np.sqrt(n), rel=1e-8)
    assert full.analysis.rho_second == pytest.approx(one.analysis.rho_second, rel=1e-8)


def test_repeated_support_combines_probabilities():
    a = Loop(joint(), [0.1, 0.3, 0.1], probabilities=[0.1, 0.8, 0.1])
    b = Loop(joint(), [0.1, 0.3], probabilities=[1, 4])
    np.testing.assert_allclose(a.probabilities, b.probabilities)
    np.testing.assert_allclose(design(a).K, design(b).K)


def test_command_includes_previous_held_input():
    c = design(Loop(joint(), [0.01]))
    v = c.command([0, 0], [3])
    np.testing.assert_allclose(v, -3 * c.K[:, 2])
    assert v[0] < 0
    for state, held in (([np.nan, 0], [1]), ([0, 0], [np.inf]), ([0], [0, 1])):
        with pytest.raises(ValueError):
            c.command(state, held)


def test_failures_do_not_return_a_gain():
    with pytest.raises(DesignError):
        design(Loop(joint(), [0.005]), max_iterations=1)
    with pytest.raises(DesignError):
        design(Loop(Plant([[1]], [[0]], [[1]], [[1]]), [1.0]))
    with pytest.raises(ValueError):
        design(Loop(joint(), [0.005]), tolerance=1)
    assert analyze(Loop(joint(), [0.03]), [[0, 0, 0]]).status == "boundary"
    with pytest.raises(ValueError):
        analyze(Loop(joint(), [0.03]), [[1, 1]])


@pytest.mark.parametrize(
    "delays,weights,period",
    [
        ([], None, None),
        ([0], None, None),
        ([np.nan], None, None),
        ([1], [0], None),
        ([1], [np.nan], None),
        ([1, 2, 3], [1, 1, 5e-324], None),
        ([1], [0.5, 0.5], None),
        ([-1], None, 1),
        ([0.5], None, 0.4),
        ([1], None, 0),
        ([1], None, np.inf),
        ([[1]], None, None),
        (["1.0"], None, None),
    ],
)
def test_invalid_timing_laws(delays, weights, period):
    with pytest.raises(ValueError):
        Loop(joint(), delays, probabilities=weights, period_s=period)


@pytest.mark.parametrize(
    "field,value",
    [
        ("A", [[0]]),
        ("A", [[0, np.nan], [0, 0]]),
        ("B", [[0]]),
        ("Q", [[0, 1], [1, 0]]),
        ("Q", [[1, 1], [0, 1]]),
        ("R", [[0]]),
        ("S", [[-1]]),
        ("W", [[1]]),
        ("R", [[1 + 1j]]),
    ],
)
def test_invalid_plant(field, value):
    params = joint().as_dict()
    params[field] = value
    with pytest.raises(ValueError):
        Plant(**params)
