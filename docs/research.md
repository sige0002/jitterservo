# Research and design choices

The practical question is whether timing variation can destabilize a feedback loop that looks fine at its typical update rate. This review focuses on modeling choices and verification. The projects and papers below target different control architectures, so their reported performance figures are not interchangeable.

## Papers

| Source | What we used | Boundary |
|---|---|---|
| Kameoka, Hosoe and Hagiwara, [Stochastic remote control of autonomous vehicles under random communication delays](https://doi.org/10.1016/j.automatica.2026.113365), Automatica, available online December 2026 | The [full text](https://www.sciencedirect.com/science/article/pii/S0005109826005467) describes the timing models and controller design detailed below. [Kyoto University](https://www.t.kyoto-u.ac.jp/ja/research/topics/20261216) summarizes the experiments. | We use the two published delay fits in a separate joint example. We do not replicate the vehicle experiments. |
| Kameoka and Hosoe, [Remote Control of Vehicles in an Environment with Random Communication Delay](https://doi.org/10.9746/sicetr.58.420), 2022 | The available [full text](https://www.jstage.jst.go.jp/article/sicetr/58/9/58_420/_pdf/-char/ja) gives the sampling convention, matrix exponential and prior-input augmentation in Eqs. 3–13. | The current command is unavailable to the plant until the next sample. This is the default clock in JitterServo. |
| Hosoe, [Stochastic Aperiodic Control of Networked Systems with i.i.d. Time-Varying Communication Delays](https://arxiv.org/abs/2203.03207) | Aperiodic control with synchronized sampling and hold, and a mean-square stability criterion. | The paper treats broader distributions. Our finite weighted support cannot characterize an unseen tail. |
| Hosoe, Okamoto and Hagiwara, [H₂ performance analysis and synthesis](https://arxiv.org/abs/2209.03606) | Stochastic Lyapunov evaluation and H₂ interpretation in a discrete i.i.d. setting. | We solve a specific full-state quadratic problem by Riccati iteration. We do not expose general LMI synthesis. |
| Gravell et al., [Robust learning-based control via bootstrapped multiplicative noise](https://proceedings.mlr.press/v120/gravell20a/gravell20a.pdf), section 2 | Generalized quadratic regulation for random linear dynamics motivates keeping matrix second moments. | Our mode matrices come from timing observations. We do not bootstrap unknown dynamics. |
| [Markov jump linear systems](https://www.cds.caltech.edu/~murray/books/AM08/pdf/ncs-markjls_22Jan10.pdf), section 4.2 | Mode-conditioned second-moment propagation and spectral-radius analysis. | The single persistence parameter and tail-weight search are implementation choices. They cannot represent every delay process. |

## Correspondence with Kameoka, Hosoe and Hagiwara

The [Automatica article](https://www.sciencedirect.com/science/article/pii/S0005109826005467) treats a vehicle. We use its sampled-data structure with a different plant and a specialized solver. The following mapping applies to the default round-trip clock.

| Article | JitterServo |
|---|---|
| Section 3.1, Eqs. 10–16. One-step input delay and reduced feedback state | The article's physical state and held command form our `z = [x, held]`. The article's gain `F` equals `-K`. The block row for the physical state has zero dependence on the newly computed command. The held input and controller memory must agree. |
| Section 3.2, Assumptions 1–2 and Eq. 18. Exponential stability in the second moment at sample times | On finite i.i.d. timing support, we test the lifted second-moment operator. Its radius ρ₂ is a stability indicator. It is **not** the root-mean-square decay factor λ from Eq. 18. |
| Section 3.3, Eqs. 19–22. General disturbance and performance channels and H₂ impulse energy | Our disturbance enters through a constant `[W; 0]` with zero direct feedthrough. We choose outputs whose squared norm equals the sample cost. A [regression test](../tests/test_control.py) checks H₂ by summing expected impulse energies independently of the Lyapunov solver. |
| Section 3.3, Theorem 4 and Eqs. 23–25. H₂ synthesis using linear matrix inequalities | For our restricted quadratic full-state problem, `design` uses [Riccati iteration](method.md#3-synthesize-feedback). There is no general LMI solver or vehicle-specific curvature disturbance channel. |
| Section 4.3–4.4, Eq. 26. Two shifted lognormal laws | The [timing example](../examples/kameoka.py) evaluates each fitted regime independently. Normal CSV analysis uses empirical frequencies. The report's persistence slider is our separate Markov stress test. |

### Apply the published timing fits to a robot joint

Run `python examples/kameoka.py`. The example uses the two published fits and 1 ms processing time from Section 5.1. The synthetic unit-inertia joint sees mean cycle durations of 85.529 ms and 168.274 ms. Each column below represents a different i.i.d. timing law.

| Gain design | Stationary ρ₂ | Burst ρ₂ |
|---|---:|---:|
| Stationary mean duration | 0.914782 | 18.052667 |
| Stationary distribution | 0.520731 | 10.492314 |
| Burst distribution | 0.845028 | 0.796340 |

A gain selected for ordinary operation can fail badly when the delay distribution shifts. Passing both columns still leaves switching between the two regimes untested.

The example uses 32-point Gauss–Hermite quadrature. For a double integrator, each transition entry is at most quadratic in the cycle duration, so the second-moment operator depends only on the first four moments. The script checks all four against the analytic shifted lognormal moments. This check is specific to the example. A plant with exponentially growing modes may have infinite matrix second moments under unbounded lognormal timing even when a finite quadrature looks well behaved.

## Open-source implementations reviewed

- [python-control, `dlqr`](https://github.com/python-control/python-control/blob/bfe9380eedcfbc6e57c0a7117e77e633575e3a18/control/statefbk.py) handles deterministic discrete LQR. This is a useful reference case when the trace has only one distinct delay. We compare our deterministic limit against SciPy's DARE solver.
- [ControlLTH/JitterTime](https://github.com/ControlLTH/JitterTime/blob/6de0a68427e92e01cff9d7a72dd3c01dc14cc328/toolbox/jtPassTime.m) propagates control-loop moments and cost through elapsed time. It supports broader timing studies in MATLAB. Here, the focus is the direct path from CSV to a fixed feedback matrix.
- [A-Safi/SPCNCS](https://github.com/A-Safi/SPCNCS/blob/bcf11c4aa945538735d25feefad33fe410a6bc9d/RunThis.m) simulates a network path with delays and dropouts. That architecture illustrates why elapsed-time samples cannot describe every queue.
- [Pinocchio's CRBA](https://github.com/stack-of-tasks/pinocchio/blob/v4.1.0/include/pinocchio/algorithm/crba.hpp) provides an independent joint-space inertia calculation for [validation](validation.md).
- [OpenArm's robot description](https://docs.openarm.dev/api-reference/description/) provides the [pinned URDF source](https://github.com/enactic/openarm_description/blob/1717c4fa8948cb8156fb1eea48307f5634a269e2/assets/robot/openarm_v2.0/urdf/example/v2.urdf). The shipped subset preserves the arm kinematics and inertias and strips hardware interfaces and meshes. See [NOTICE](../NOTICE).

## What would change the design?

If observations are partial, sensing is asynchronous, or several requests overlap, the current state and held input generally do not summarize the queue. Identify the missing state, model the protocol and validate that model separately. If constraints dominate the dynamics, use a constrained controller and a separate safety system. A low H₂ value is evidence only about the chosen disturbance and performance channels.
