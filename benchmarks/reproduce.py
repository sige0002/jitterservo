"""Reproduce the synthetic audit and independently enumerate short delay sequences."""

from itertools import product
from time import perf_counter

import numpy as np

import jitterservo as js


def enumerate_energy(gain: np.ndarray, repeat: float, steps: int = 10) -> float:
    """No call to the library's dynamics or covariance propagation."""
    distribution = [0.75, 0.25]
    total = 0.0
    for seq in product(range(2), repeat=steps):
        q, v, held = 1.0, 0.0, 0.0
        probability = distribution[seq[0]]
        for i, mode in enumerate(seq):
            if i:
                probability *= (1 - repeat) * distribution[mode] + repeat * (mode == seq[i - 1])
            h = (0.01, 0.10)[mode]
            new = -float(gain[0] @ np.array([q, v, held]))
            q, v, held = q + h * v + 0.5 * h**2 * held, v + h * held, new
        total += probability * (q * q + 0.001 * v * v)
    return total


def main() -> None:
    samples = js.demo_delays()
    train = js.Loop(js.joint(), samples[:280])
    test = js.Loop(js.joint(), samples[280:])
    tuned = js.tune_bursts(train, 0.8)
    choices = {
        "Mean delay": js.design(train.mean_only()),
        "Stochastic": js.design(train),
        "Tuned": tuned.controller,
    }
    print("Controller       Mean rho   Second rho    H2        80% persistence")
    for label, controller in choices.items():
        k = controller.K
        info = js.analyze(test, k)
        h2 = "diverges" if info.h2 is None else f"{info.h2:.6f}"
        print(
            f"{label:<15}  {info.rho_mean:.6f}   {info.rho_second:.6f}      "
            f"{h2:<10}{js.burst_radius(test, k, 0.8):.6f}"
        )
        for r in [0.0, 0.35, 0.8]:
            predicted = js.forecast(test, k, [1, 0], 10, repeat=r)[-1]
            np.testing.assert_allclose(predicted, enumerate_energy(k, r), rtol=1e-10, atol=1e-12)
    print("All nine enumerations agree with the moment calculation.")
    print("Extra probability mass mixed at the longest delay:", tuned.tail_mass)
    times = []
    for _ in range(101):
        start = perf_counter()
        js.design(train)
        times.append((perf_counter() - start) * 1000)
    print(
        f"Design (100 runs after warm-up): median {np.median(times[1:]):.2f} ms, "
        f"p95 {np.quantile(times[1:], 0.95):.2f} ms"
    )


if __name__ == "__main__":
    main()
