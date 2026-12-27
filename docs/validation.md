# Validation

## Why the mean can mislead

Consider a unit-inertia joint without damping. Use a zero-order hold, one outstanding command, and sample costs $Q=\operatorname{diag}(1,0.001)$, $R=10^{-6}$, $S=0$. The discrete impulse map is $W=I$. A cycle takes 10 ms with probability 0.75 and 100 ms with probability 0.25. Its average is 32.5 ms.

The [demo generator](../src/jitterservo/audit.py) shuffles 280 training cycles and 120 test cycles separately with seed 27. Both sets intentionally have the same histogram. This isolates the effect of controller design. It does not measure generalization to another delay distribution. All traces included with this repository are synthetic.

Run the following commands from an installed [development checkout](../CONTRIBUTING.md).

```sh
python benchmarks/reproduce.py
jitterservo demo --strict --out demo
jitterservo demo --strict --persistence 0.8 --out tuned
```

| Design method | ρ of the mean map | ρ₂ with independent draws | H₂ with independent draws | ρ₂ at 80% persistence |
|---|---:|---:|---:|---:|
| Constant 32.5 ms sampling | 0.686759 | 2.529667 | Divergent | 4.328348 |
| Empirical stochastic LQR | 0.783343 | 0.822415 | 2.616929 | 1.073409 |
| Fixed gain selected on the persistence grid | 0.809863 | 0.806726 | 2.634104 | 0.952963 |

All three gains have a mean-map radius below one under independent draws. The first gain fails the second-moment test. A finite replay may still decay because rare sequences can dominate an expectation.

At 80% persistence, the next duration is copied from the last one 80% of the time. Otherwise it is redrawn independently. This preserves the histogram and makes the second gain fail as well. No retuning occurs when moving the HTML slider.

The last gain uses synthesis weights $(0.675,0.325)$ from mixing 10% point mass at 100 ms into the original distribution. Evaluation uses the original frequencies. Its nominal H₂ increases by 0.66% relative to stochastic LQR. The [search](method.md#6-optional-fixed-gain-search) checks nine settings from 0 to 0.8 inclusive. This example gives no general bound between settings or above 0.8.

## Replay counterexample

The [replay limits test](../tests/test_limits.py) uses the same training frequencies and two ordered holdouts of 1,600 samples. Each of 60 groups ends in twenty 10 ms cycles. For the first trace the groups start with seven 100 ms cycles in 40 groups and six in the rest. For the second they start with 341 long cycles in the first group and one in each remaining group. Both traces have identical delay counts and adjacent pair counts.

With `--persistence 0.8`, both pass the moment tests and complete the replay. The sampled peak absolute position grows from 0.05 to about 2,005, and the sampled peak absolute input from 4.36 to about 223,461. These extreme values illustrate extrapolation of an unconstrained linear model. This constructed sequence provides no estimate of how often such a run occurs. Adding `--state-limits 0.1 1 --input-limits 5` blocks header export on the second trace.

## Independent checks

[The benchmark](../benchmarks/reproduce.py) enumerates all 1,024 binary sequences of length 10. For every sequence it integrates position and velocity with the previous held input using the scalar double-integrator equations. Starting from position 1, velocity 0 and held input 0, it computes expected final state energy by summing the probability-weighted results. The nine combinations of three gains and persistence 0, 0.35 and 0.8 agree with the library's moment recursion within relative tolerance `1e-10` and absolute tolerance `1e-12`.

The [tests](../tests) also check the deterministic limit against SciPy's discrete algebraic Riccati solver, periodic timing against piecewise analytical integration, large-system eigenvalues against dense calculations, held-input ordering, trace splitting, malformed data, and agreement of compiled C and C++ with Python.

The timing printed at the end of the benchmark measures 100 designs on the same precomputed two-delay model after a warm-up. It excludes report rendering and file I/O. It is useful for local profiling. It gives no real-time execution bound.

## OpenArm v2 model

The [dual-arm example](../examples/openarm.py) uses all fourteen arm axes. The left and right elbows have initial position errors +0.03 and −0.04 rad at different operating angles. Both arms use a shared delay sequence. The example reports the 14 × 42 feedback shape and the simulated peak incremental torque of each joint.

```sh
python examples/openarm.py
```

For an optional independent mass matrix check, install Pinocchio in a separate environment. The normal package has no Pinocchio dependency.

```sh
python -m pip install . "pin==4.1.0"
python benchmarks/check_urdf.py
```

[The script](../benchmarks/check_urdf.py) draws 100 configurations uniformly within the joint limits using seed 617. It checks all entries of each 14 × 14 matrix against Pinocchio's Composite Rigid Body Algorithm with a tolerance of `1e-12` kg m². In a local run with Pinocchio 4.1.0, the largest absolute discrepancy was `6.66e-16` kg m². The check also accepts `--urdf path/to/v2.urdf` for the [upstream description](../NOTICE).

Agreement between two computations on the same parameters only checks the mass matrix implementation. The physical inertias, actuator response, gravity compensation, timing model and safety limits have not been validated on hardware.
