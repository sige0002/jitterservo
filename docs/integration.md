# Integration guide

## Timing data

Choose exactly one plant clock. The default round-trip mode allows one in-flight command. In periodic mode every delay must be at most the declared period. See [the equations](method.md) for precise timing.

Each CSV row should correspond to one complete loop. Measure from sensing to application with a shared monotonic clock or explicitly synchronized clocks. Include scheduling and communication time. Sum component columns only if they represent disjoint intervals. Use `--column delay_ms` for a measured end-to-end duration.

```sh
jitterservo analyze examples/timing.csv --period-ms 50 \
  --train-fraction 0.7 --strict --out periodic
```

By default, the CLI reads `delay_ms`. Multiple `--column` options sum the specified fields. Extra columns are ignored. The reader rejects negative or nonfinite values, duplicate headers and malformed row widths. It never removes large delays. A timeout or drop needs a separate model. Deleting those events may make a bad design look stable.

Review the tail and lag-one correlation on the held-out trace. Try multiple sessions and assess changes in payload, computer load and network conditions. The tool cannot detect repeated data across separate CSV files. Keep final validation sessions untouched until selection is complete.

Set `--x0` and `--held` to initialize both the ordered replay and energy forecast. The defaults are 0.05 in the first physical state and zero elsewhere. The initial physical state must have positive weighted energy because the chart normalizes to that value.

```sh
jitterservo demo --x0 0.02 -0.1 --held 0.25 --out nonzero
```

## Replay limits

Use either or both vectors on `demo` or `analyze`. These numbers illustrate the default joint only.

```sh
jitterservo demo --state-limits 0.1 1 --input-limits 5 --out bounded --header
```

- Supply one finite, nonnegative absolute bound per physical state in `--x0` order and per input in `--held` order for each requested vector. Equality passes. A missing vector leaves that group unchecked. Invalid values or dimensions return 2.
- The check covers the initial conditions, every recorded sample and the final state and held input, including the last command. Plant units apply. For a URDF these are position deviations, then velocities, with incremental efforts as inputs. URDF metadata warnings stay separate.
- Either vector enables all strict checks. A candidate violation or truncated candidate replay returns 3 and blocks header export. The baseline is informational. The check never changes the gain or clips commands. It cannot bound motion between samples, other initial conditions or future traces.

Python callers pass `state_limits=[0.1, 1]` and/or `input_limits=[5]` to `audit`. Each policy's `replay.peak_checks` in `audit.json` lists the absolute peak, its first step and sample time, the requested limit and an `exceeded` flag for each checked component. Indices start at zero. A truncated replay has only partial results. Check `complete` before interpreting them. With no limits, the list is empty. The Python API returns these diagnostics for the caller to apply before exporting a gain.

## Plant JSON

```json
{
  "A": [[0.0, 1.0], [0.0, -0.65]],
  "B": [[0.0], [6.5]],
  "Q": [[20.0, 0.0], [0.0, 0.02]],
  "R": [[0.002]],
  "S": [[0.0004]],
  "W": [[0.0], [1.0]]
}
```

`A` and `B` describe continuous deviations from equilibrium. `Q` weights physical state and `R` weights the new command. Optional `S` weights command changes. Optional `W` describes discrete disturbance directions for H₂. The distribution-aware Riccati design uses `Q,R,S`. The optional tuning search ranks gains using `W` as well.

The default example `joint()` is a unit-inertia, undamped double integrator. Its weights are `Q = diag(1, 0.001)`, `R = [[1e-6]]` and `S = 0`. Choose your own model, operating point and actuator units before interpreting results.

## Local URDF models

Use a trusted expanded URDF. Xacro expansion is external. The parser reads link mass, inertia and center of mass, joint placement, axes, viscous damping, and velocity and effort metadata. It never loads meshes, plugins or hardware interfaces.

```python
import jitterservo as js

arm = js.load_urdf(
    "examples/openarm_v2.urdf",
    ["openarm_left_joint4", "openarm_right_joint4"],
    positions={"openarm_left_joint4": 0.45, "openarm_right_joint4": 0.75},
)
print(arm.inertia)  # local 2×2 mass matrix in kg m²
plant = arm.plant()
```

Specify independent revolute or continuous joints in the desired state order. Selected joints are linearized at the specified pose. Other descendants are locked. Omitted positions default to zero and must be within declared limits. The CLI calls each pose coordinate `--lock NAME=VALUE`, with radians for rotation and metres for translation. A selected joint driving a mimic is unsupported. Locked descendant mimic coordinates follow their source.

For each link, compute translational and angular velocity Jacobians at its center of mass. Sum the contributions in the selected coordinates,

$$
M=\sum_{\ell} m_\ell J_{v,\ell}^T J_{v,\ell}
 + J_{\omega,\ell}^T I_\ell J_{\omega,\ell}.
$$

The inertia and angular Jacobian are expressed in matching frames. Missing inertial elements are reported under `massless_links`. Joint coupling within an arm appears in the off-diagonal entries. At a fixed base there is no dynamic coupling between disconnected branches in this model.

The local plant uses $M\ddot q + D\dot q=\tau$, with $D$ from viscous damping. It assumes exact gravity compensation at rest and omits configuration variation, unmodeled payloads, rotor inertia, friction beyond viscous terms, compliance and actuator dynamics. The default cost is $Q=\operatorname{diag}(I,10^{-3} I)$ and $R=10^{-6} M^{-T}M^{-1}$. With negligible damping this normalizes effort by acceleration, so different inertias can yield similar decay rates but different torque gains.

The input order depends on the number of selected axes $m$.

- `state[0:m]` holds position errors in radians, measured minus fixed reference.
- `state[m:2*m]` holds angular velocities in radians per second.
- `held[0:m]` holds the most recently applied incremental torques in N m, excluding gravity compensation.

The shared delay model applies to one joint command vector. Different clocks on two arms require separate models or a new joint timing model. The replay flags sampled speed or effort limit exceedances where URDF limits exist. This check omits inter-sample peaks and gravity effort. There is no saturation and no collision check.

## Host-side feedback

```python
import jitterservo as js

model = js.Loop(js.joint(), [0.012, 0.018, 0.025])
ctrl = js.design(model)
recommended = ctrl.command(state=[0.02, -0.1], held=[0.0])
print(recommended)
```

The most recent **applied** input is part of the measured feedback state. A rejected, delayed or modified packet can differ from the last one sent. Never replace an unknown held input with zero by default.

## C99 and C++

```sh
jitterservo demo --header --out demo
```

This generates `demo/jitterservo_gain.h`. The exported kernel contains one fixed gain, input and output dimension checks, finite-value checks and a stack buffer. Inputs and output may alias. On error it returns zero and leaves the output untouched. Compile with IEEE floating-point semantics and fast-math disabled.

```c
#include "jitterservo_gain.h"

int main(void) {
    const double x[] = {0.02, -0.1};
    const double held[] = {0.0};
    double proposal[JITTERSERVO_M];
    return jitterservo_step(x, 2, held, 1, proposal, JITTERSERVO_M) ? 0 : 1;
}
```

Use `--strict --header` in automated builds. On a failed check the CLI still writes the report but skips header export. An older header in the same folder is left untouched, so use a fresh output folder. Without `--strict` or replay limits, `--header` exports the fitted candidate even if the held-out check fails. Check the CLI exit code with `--strict` and review the report before any integration. By itself, `--strict` tests the selected timing scenarios and numerical replay completion. Model accuracy and hardware suitability require separate validation. Keep `audit.json` and `jitterservo_gain.h` from the same run together. Rebuild both when changing plant, units, state order or timing.
