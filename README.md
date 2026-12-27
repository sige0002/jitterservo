# JitterServo

**Design a feedback gain from a latency trace. See what happens when slow cycles arrive together.**

[![CI](https://github.com/sige0002/jitterservo/actions/workflows/ci.yml/badge.svg)](https://github.com/sige0002/jitterservo/actions/workflows/ci.yml)
[日本語](docs/ja.md) · [Download demo and source (ZIP)](https://github.com/sige0002/jitterservo/archive/refs/heads/main.zip) · [Math](docs/method.md) · [Validation](docs/validation.md)

A controller designed for a 32.5 ms average delay can look stable in the mean while its expected squared error grows. JitterServo fits a gain using the full distribution, tests it against a separate trace, and shows how much the result depends on independent timing.

[![Interactive timing report showing the effect of clustering delays](docs/preview.gif)](https://github.com/sige0002/jitterservo/archive/refs/heads/main.zip)

The animation uses a synthetic joint with 10 ms and 100 ms cycles. Extract the [ZIP](https://github.com/sige0002/jitterservo/archive/refs/heads/main.zip), open `docs/demo.html` offline and drag **Delay persistence** to 80%. Both gains and the delay histogram stay fixed. Only clustering changes.

## Try it

Python 3.10+, NumPy and SciPy. No simulator, robot, ROS installation or GPU required. Run once with [uv](https://docs.astral.sh/uv/).

```sh
uvx --from git+https://github.com/sige0002/jitterservo.git jitterservo demo --out demo
```

For the Python API and both timing experiments, use a fresh virtual environment.

```sh
python -m pip install git+https://github.com/sige0002/jitterservo.git
jitterservo demo --out demo
jitterservo demo --persistence 0.8 --out tuned
```

Open `demo/report.html` and `tuned/report.html` locally. The second run searches for one fixed gain that tolerates the specified burst scenarios. All reported numbers come from the [reproducible experiment](benchmarks/reproduce.py).

| Feedback | Independent delays · ρ₂ | 80% persistence · ρ₂ | Independent delays · H₂ |
|---|---:|---:|---:|
| Designed at the mean delay | 2.530 | 4.328 | Divergent |
| Fitted to the distribution | **0.822** | 1.073 | **2.617** |
| Tuned for persistence up to 80% | **0.807** | **0.953** | 2.634 |

**ρ₂ below one** means the second moment decays at sample times under that model. H₂ measures weighted impulse response energy through its square. In this example, accepting a 0.66% increase in nominal H₂ puts all tested scenarios through 80% persistence below one. These are model calculations on synthetic data.

## Bring a trace

Log the time from a state sample until the command based on that sample takes effect. The default model allows a single outstanding request. The plant holds its previous command during sensing, inference and communication, then takes the next sample at delivery.

```csv
delay_ms
10.4
9.8
84.7
11.2
```

```sh
jitterservo analyze latency.csv --out audit --header --strict
```

The first 70% of rows determine the gain. The remaining rows are evaluated as an empirical distribution and replayed in recorded order. Use `--holdout later.csv` for a separate trace. Short traces like the four rows above illustrate the schema. Collect representative data including rare stalls.

| Your loop | Inputs |
|---|---|
| One request in flight | Default. Supply strictly positive total round-trip durations. |
| Fixed-period sampling | Pass `--period-ms 20` if each new command arrives within that period. Late rows cause an error. |
| Separate timing columns | Repeat `--column` to add components measured in milliseconds. |
| Custom linear system | Pass `--plant model.json` with continuous matrices and cost weights. |
| Existing feedback gain | Pass `--baseline gain.json` containing `{"K":[[...]]}` with the same input and state order. |
| Initial conditions | Set the initial physical state with `--x0` and the input already in effect with `--held`. |
| Replay limits | `--state-limits` and `--input-limits` check absolute peaks in plant order. Either option enables `--strict`. |
| Automated regression | `--strict` returns 3 for a failed candidate moment test, failed requested burst check, truncated candidate replay or exceeded user limit. Invalid inputs and design failures return 2. |

A complete replay can still contain large excursions. Without user limits, `--strict` checks replay completion only for the ordered sequence. For example, try the following **illustrative** position, velocity and input bounds on the synthetic joint.

```sh
jitterservo demo --state-limits 0.1 1 --input-limits 5 --header --out bounded
```

The [sampled peak checks](docs/integration.md#replay-limits) use the initial and final samples too. Exceeding a bound on the candidate returns 3 and skips header export. The gain and the C kernel remain unconstrained.

An asynchronous action queue can keep running during inference. In that architecture, raw model inference latency alone does not describe actuator timing. Check the [timing contracts](docs/method.md) before fitting any trace.

### OpenArm and other URDFs

From a local clone, install with `python -m pip install .` and run the included examples.

```sh
jitterservo analyze examples/timing.csv --period-ms 50 \
  --column capture_ms --column inference_ms --column bus_ms \
  --plant examples/plant.json --out periodic

jitterservo demo --urdf examples/openarm_v2.urdf \
  --joint openarm_left_joint4 --joint openarm_right_joint4 \
  --lock openarm_left_joint4=0.45 --lock openarm_right_joint4=0.75 \
  --out elbows

python examples/openarm.py
```

The [14-axis example](examples/openarm.py) builds a coupled inertia matrix from the [OpenArm v2 model](NOTICE) and produces a 14 × 42 gain. Each arm can have different position errors. All selected joints share one timing signal. The local model assumes gravity compensation, a fixed linearization pose and locked unselected joints. Supply your own [continuous plant](examples/plant.json) for identified actuator dynamics.

## Python API

```python
import jitterservo as js

loop = js.Loop(js.joint(), [0.010, 0.100], probabilities=[0.75, 0.25])
controller = js.design(loop)
print(controller.analysis.rho_second)  # 0.8224...
print(js.burst_radius(loop, controller.K, repeat=0.8))  # 1.0734...

tuned = js.tune_bursts(loop, persistence=0.8)
print(max(tuned.radii))  # 0.9529...
u = tuned.controller.command(state=[0.05, 0.0], held=[0.0])
```

Python uses seconds. CSV timing columns use milliseconds. The gain convention is `u_next = -K @ [state, held]`. The held vector must represent the command actually in effect at the sample.

### What each run writes

- `report.html` contains the interactive analysis. It runs offline.
- `audit.json` records both gains, plant matrices, stability metrics, forecast curves and replay statistics.
- `delays.csv` records the exact split. `replay.csv` records state, held input, next command and stage cost.
- `--header` adds `jitterservo_gain.h`, a standalone double-precision [C99/C++ kernel](docs/integration.md) with input checks and no heap allocation.

With `--strict --header`, failed checks skip the export and leave any older header untouched. Use a separate output directory per experiment. Files at these paths are replaced on a rerun. Reports and traces can contain proprietary robot and timing information.

## Scope

This is an offline design and analysis library. It emits **unconstrained** linear feedback. It has no actuator interface. It does not enforce torque, speed, collision, stopping-distance or human-safety limits. Saturation, nonlinear dynamics, missed packets, overlapping requests and unobserved delays can invalidate the model.

To check a joint trajectory for self-collision or evaluate a powered stop separately, see [Stoplane](https://github.com/sige0002/stoplane) and [QDDstop](https://github.com/sige0002/qddstop). Any clipping or intervention changes the closed-loop model studied here.

The timing model follows [Kameoka and Hosoe](https://doi.org/10.9746/sicetr.58.420) and the augmented controller in [Kameoka, Hosoe and Hagiwara, Automatica](https://doi.org/10.1016/j.automatica.2026.113365). Run `python examples/kameoka.py` to test a synthetic joint with the article's two fitted latency distributions. See [research and differences](docs/research.md) for the equation mapping and our specialized Riccati solver.

[Apache-2.0](LICENSE) · [Contributing and tests](CONTRIBUTING.md)
