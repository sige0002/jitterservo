"""Projection checks using both a hand-computed linkage and an OpenArm subtree."""

from pathlib import Path

import numpy as np
import pytest

from jitterservo import load_urdf

MODEL = Path(__file__).resolve().parents[1] / "examples/openarm_v2.urdf"


@pytest.mark.parametrize(
    "angle,expected",
    [
        (0, 0.10107398524897322),
        (0.4, 0.0985813684398036),
        (-0.77, 0.09570554231348154),
    ],
)
def test_openarm_matches_pinocchio_crba(angle, expected):
    # Independently obtained from Pinocchio 4.1.0, see benchmarks/check_urdf.py.
    profile = load_urdf(MODEL, "openarm_left_joint4", positions={"openarm_left_joint6": angle})
    assert profile.massless_links == ()
    assert profile.inertia == pytest.approx(expected, abs=1e-12)
    assert profile.mass == pytest.approx(2.49373407985)
    assert profile.velocity_limits == (5.4454,) and profile.effort_limits == (27.0,)
    assert profile.plant().B[1, 0] == pytest.approx(1 / expected)


def test_inertia_frame_and_prismatic_lock(tmp_path):
    path = tmp_path / "model.urdf"
    path.write_text("""
    <robot name="inertia">
      <link name="base"/>
      <link name="elbow"/>
      <link name="tip">
        <inertial>
          <origin xyz="1 0 0" rpy="0 1.5707963267948966 0"/>
          <mass value="2"/>
          <inertia ixx="1" iyy="2" izz="3" ixy="0" ixz="0" iyz="0"/>
        </inertial>
      </link>
      <joint name="j" type="continuous">
        <parent link="base"/><child link="elbow"/><axis xyz="0 0 1"/>
        <dynamics damping=".4"/>
      </joint>
      <joint name="tool" type="prismatic">
        <parent link="elbow"/><child link="tip"/>
        <origin xyz="0 1 0" rpy="0 0 1.5707963267948966"/>
      </joint>
    </robot>
    """)
    p = load_urdf(path, "j", positions={"tool": 0.5})
    assert p.massless_links == ("elbow",)
    assert p.inertia == pytest.approx(1 + 2 * 2.5**2)
    assert p.damping == (0.4,)


def test_lock_mimic_and_limits():
    name = "openarm_left_joint4"
    a = load_urdf(MODEL, name)
    b = load_urdf(MODEL, name, positions={"openarm_left_finger_joint1": 0.4})
    assert a.inertia != b.inertia
    for locks in [
        {"openarm_left_joint6": 1.2},
        {"openarm_left_finger_joint2": 0.2},
        {"unknown": 0.1},
        {"openarm_left_joint7": np.inf},
    ]:
        with pytest.raises(ValueError):
            load_urdf(MODEL, name, positions=locks)
    for selected in ("openarm_left_finger_joint1", "openarm_left_finger_joint2", "missing"):
        with pytest.raises(ValueError):
            load_urdf(MODEL, selected)


@pytest.mark.parametrize(
    "text",
    [
        "<robot>",
        '<robot><joint name="a" type="revolute"/></robot>',
        '<robot><link name="x"/><link name="x"/></robot>',
        '<robot><joint name="a" type="revolute"><axis xyz="0 0 0"/></joint></robot>',
    ],
)
def test_malformed_urdf(tmp_path, text):
    path = tmp_path / "bad.xml"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_urdf(path, "a")


def test_full_openarm_independent_frames_and_joint_order():
    from jitterservo import Loop, design

    names = [f"openarm_{side}_joint{i}" for side in ("left", "right") for i in range(1, 8)]
    pose = {"openarm_left_joint4": 0.5, "openarm_right_joint4": 0.8}
    model = load_urdf(MODEL, names, positions=pose)
    flipped = load_urdf(MODEL, names[::-1], positions=pose)
    np.testing.assert_allclose(model.inertia, flipped.inertia[::-1, ::-1], atol=1e-13)
    np.testing.assert_allclose(model.inertia[:7, 7:], 0, atol=1e-15)
    assert abs(model.inertia[0, 3]) > 0.1
    controller = design(Loop(model.plant(), [0.01, 0.1], probabilities=[3, 1]))
    assert controller.K.shape == (14, 42)
    assert controller.analysis.rho_second == pytest.approx(0.8224148, rel=1e-6)
    x = np.eye(1, 28)[0]
    u = controller.command(x, np.zeros(14))
    np.testing.assert_allclose(u[7:], 0, atol=1e-8)


def test_relative_joint_order_and_ignored_pose():
    with pytest.raises(ValueError):
        load_urdf(MODEL, ["openarm_left_joint4", "openarm_left_joint4"])
    with pytest.raises(ValueError):
        load_urdf(MODEL, "openarm_left_joint4", positions={"openarm_right_joint4": 1})
