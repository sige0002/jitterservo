"""Apply the timing fits from Kameoka et al. to a synthetic robot joint.

Source: https://doi.org/10.1016/j.automatica.2026.113365
Section 4.3, Eq. 26 and Section 5.1. No vehicle model or measured traces
are reproduced. See docs/research.md for the model correspondence.
"""

from math import comb, exp

import numpy as np
from numpy.polynomial.hermite_e import hermegauss

import jitterservo as js

# (log-location, log-scale, offset in seconds). Processing is added once.
STATIONARY = (-3.647, 0.562, 0.054)
BURST = (-2.668, 0.953, 0.058)
PROCESSING_S = 0.001


def timing(fit: tuple[float, float, float], nodes: int = 32) -> js.Loop:
    """Approximate the shifted lognormal law via standard normal quadrature."""
    mu, sigma, offset = fit
    shift = offset + PROCESSING_S
    normal, weights = hermegauss(nodes)
    durations = shift + np.exp(mu + sigma * normal)
    model = js.Loop(js.joint(), durations, probabilities=weights)
    # For this double integrator the hold entries are polynomials in h of
    # degree at most two. Their pairwise products need moments through h⁴.
    for degree in range(1, 5):
        exact = sum(
            comb(degree, j) * shift ** (degree - j) * exp(j * mu + 0.5 * (j * sigma) ** 2)
            for j in range(degree + 1)
        )
        estimate = model.probabilities @ model.delays_s**degree
        np.testing.assert_allclose(estimate, exact, rtol=1e-10, atol=0)
    return model


def main() -> None:
    normal, burst = timing(STATIONARY), timing(BURST)
    print("Synthetic joint under published timing fits. Separate i.i.d. regimes.")
    print(
        f"Mean cycle lengths: {normal.mean_delay_s * 1000:.3f}, {burst.mean_delay_s * 1000:.3f} ms"
    )
    print("Design                Stationary rho2    Burst rho2")
    for label, training in [
        ("Stationary mean", normal.mean_only()),
        ("Stationary fit", normal),
        ("Burst fit", burst),
    ]:
        gain = js.design(training).K
        first, second = js.analyze(normal, gain), js.analyze(burst, gain)
        print(f"{label:<22}{first.rho_second:>15.6f}{second.rho_second:>14.6f}")


if __name__ == "__main__":
    main()
