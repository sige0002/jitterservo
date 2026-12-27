"""Check projected arm inertias against independent Pinocchio CRBA calculations."""

import argparse
from pathlib import Path

import numpy as np
import pinocchio as pin

import jitterservo as js

URDF = Path(__file__).resolve().parents[1] / "examples/openarm_v2.urdf"


def compare(path: Path, trials: int = 100) -> float:
    model = pin.buildModelFromUrdf(str(path))
    data = model.createData()
    names = [f"openarm_{side}_joint{i}" for side in ("left", "right") for i in range(1, 8)]
    q_indices = [model.idx_qs[model.getJointId(name)] for name in names]
    v_indices = [model.idx_vs[model.getJointId(name)] for name in names]
    rng = np.random.default_rng(617)
    worst = 0.0
    for _ in range(trials):
        q = pin.neutral(model)
        q[q_indices] = rng.uniform(
            model.lowerPositionLimit[q_indices], model.upperPositionLimit[q_indices]
        )
        profile = js.load_urdf(path, names, positions=dict(zip(names, q[q_indices], strict=True)))
        reference = pin.crba(model, data, q)[np.ix_(v_indices, v_indices)]
        residual = float(np.max(np.abs(reference - profile.inertia)))
        worst = max(worst, residual)
        np.testing.assert_allclose(profile.inertia, reference, rtol=0, atol=1e-12)
    return worst


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=URDF)
    args = parser.parse_args()
    print(f"Pinocchio {pin.__version__}, 100 poses, max error {compare(args.urdf):.3g} kg m²")
