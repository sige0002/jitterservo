"""Both OpenArm v2 arms, local dynamics only. No connection or actuator I/O."""

from pathlib import Path

import numpy as np

import jitterservo as js


def main() -> None:
    names = [f"openarm_{side}_joint{i}" for side in ("left", "right") for i in range(1, 8)]
    pose = {
        "openarm_left_joint4": 0.45,
        "openarm_right_joint4": 0.75,
        "openarm_left_joint6": -0.2,
        "openarm_right_joint6": 0.3,
    }
    robot = js.load_urdf(Path(__file__).with_name("openarm_v2.urdf"), names, positions=pose)
    plant = robot.plant()
    # Independent errors at two elbow joints. The arms share one timing trace.
    # x = [14 position errors in rad, 14 angular velocities in rad/s].
    x = np.zeros(plant.n)
    x[3], x[10] = 0.03, -0.04
    trace = js.demo_delays()
    result = js.audit(plant, trace[:280], trace[280:], profile=robot, x0=x, synthetic=True)
    out = Path("jitterservo-report/openarm")
    result.write(out)
    k = np.array(result.result["K"])
    print(f"Fitted K has shape {k.shape} for {len(names)} joints.")
    print("Maximum simulated torque by joint (N m)")
    torques = result.traces["stochastic"].held
    for name, peak in zip(names, np.abs(torques).max(axis=0), strict=True):
        print(f"  {name:<25} {peak:9.5f}")
    print(out / "report.html")


if __name__ == "__main__":
    main()
