"""Local inertial reduction from a trusted expanded URDF."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag
from scipy.spatial.transform import Rotation

from .system import Array, Plant, _scalar


@dataclass(frozen=True, eq=False)
class RobotProfile:
    """Projected SI parameters in user-specified joint order at one fixed pose."""

    names: tuple[str, ...]
    inertia: Array
    mass: float
    damping: tuple[float, ...]
    velocity_limits: tuple[float | None, ...]
    effort_limits: tuple[float | None, ...]
    massless_links: tuple[str, ...]
    positions: dict[str, float]

    def plant(self) -> Plant:
        """Gravity-compensated local model with torque inputs and acceleration-scaled costs."""
        count = len(self.names)
        unit = np.eye(count)
        zero = np.zeros_like(unit)
        inverse = np.linalg.solve(self.inertia, unit)
        a = np.block([[zero, unit], [zero, -inverse @ np.diag(self.damping)]])
        b = np.vstack((zero, inverse))
        return Plant(a, b, block_diag(unit, 1e-3 * unit), 1e-6 * inverse.T @ inverse)

    def as_dict(self) -> dict:
        return {**asdict(self), "inertia": self.inertia.tolist()}


def _vector(text: str) -> Array:
    v = np.array([float(x) for x in text.split()])
    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise ValueError("expected a finite URDF 3-vector")
    return v


def _axis(node: ET.Element) -> Array:
    axis = node.find("axis")
    v = _vector("1 0 0" if axis is None else axis.attrib["xyz"])
    length = float(np.linalg.norm(v))
    if not np.isfinite(length) or length < 1e-12:
        raise ValueError("invalid joint axis")
    return v / length


def _origin(node: ET.Element) -> tuple[Array, Array]:
    origin = node.find("origin")
    if origin is None:
        return np.zeros(3), np.eye(3)
    rpy = _vector(origin.get("rpy", "0 0 0"))
    return _vector(origin.get("xyz", "0 0 0")), Rotation.from_euler("xyz", rpy).as_matrix()


def _required(node: ET.Element, name: str) -> ET.Element:
    value = node.find(name)
    if value is None:
        raise ValueError(f"URDF {node.tag} is missing {name}")
    return value


def _inertia(node: ET.Element) -> tuple[float, Array]:
    mass = _scalar(float(_required(node, "mass").attrib["value"]), "mass", zero_ok=True)
    inertia = _required(node, "inertia").attrib
    xx, yy, zz, xy, xz, yz = (float(inertia[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"))
    tensor = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    if not np.all(np.isfinite(tensor)) or np.linalg.eigvalsh(tensor).min() < -1e-12:
        raise ValueError("invalid inertia tensor")
    return mass, tensor


def _extract(
    root: ET.Element,
    names: tuple[str, ...],
    positions: Mapping[str, float],
) -> RobotProfile:
    joints = {e.attrib["name"]: e for e in root.findall("joint")}
    links = {e.attrib["name"]: e for e in root.findall("link")}
    if len(joints) != len(root.findall("joint")) or len(links) != len(root.findall("link")):
        raise ValueError("duplicate joint or link name")
    if not names or len(set(names)) != len(names):
        raise ValueError("select one or more distinct joints")
    if set(names) - set(joints) or set(positions) - set(joints):
        raise ValueError("unknown URDF joint")
    indices = {name: i for i, name in enumerate(names)}
    selected = [joints[name] for name in names]
    for j in selected:
        if j.attrib["type"] not in ("revolute", "continuous") or j.find("mimic") is not None:
            raise ValueError("choose independent revolute or continuous joints")

    children: dict[str, list[str]] = defaultdict(list)
    incoming: dict[str, str] = {}
    for key, j in joints.items():
        parent = _required(j, "parent").attrib["link"]
        child = _required(j, "child").attrib["link"]
        if child in incoming or child not in links or parent not in links:
            raise ValueError("each child needs one joint and both links must exist")
        incoming[child] = key
        children[parent].append(key)
        mimic = j.find("mimic")
        if mimic is not None and mimic.attrib["joint"] in indices:
            raise ValueError("selected joints driving mimic joints are unsupported")

    def independent_root(key: str) -> bool:
        seen = {key}
        while True:
            parent = _required(joints[key], "parent").attrib["link"]
            if parent not in incoming:
                return True
            key = incoming[parent]
            if key in seen:
                raise ValueError("cyclic URDF tree")
            if key in indices:
                return False
            seen.add(key)

    values: dict[str, float] = {}

    def angle(key: str, seen: frozenset[str] = frozenset()) -> float:
        if key in seen:
            raise ValueError("cyclic mimic relationship")
        j = joints[key]
        mimic = j.find("mimic")
        if mimic is not None:
            if key in positions:
                raise ValueError("specify the independent joint instead of a mimic")
            source = angle(mimic.attrib["joint"], seen | {key})
            value = source * float(mimic.get("multiplier", "1")) + float(mimic.get("offset", "0"))
        else:
            value = float(positions.get(key, 0))
        if not np.isfinite(value):
            raise ValueError("non-finite joint position")
        limit = j.find("limit")
        if limit is not None and j.attrib["type"] != "continuous":
            if not float(limit.get("lower", "-inf")) <= value <= float(limit.get("upper", "inf")):
                raise ValueError(f"position outside limits for {key}")
        values[key] = value
        return value

    roots = [key for key in names if independent_root(key)]
    if not roots:
        raise ValueError("no root found in selected joint tree")
    count = len(names)
    matrix = np.zeros((count, count))
    mass = 0.0
    missing: list[str] = []
    visited: set[str] = set()
    # Each disconnected active subtree can use its own fixed root frame.
    # Track active joint origins and axes in that frame, in requested order.
    stack = [
        (key, np.zeros(3), np.eye(3), np.zeros((count, 3)), np.zeros((count, 3))) for key in roots
    ]
    while stack:
        key, p, rotation, pivots, axes = stack.pop()
        if key in visited:
            raise ValueError("URDF subtree must be a tree")
        visited.add(key)
        node = joints[key]
        offset, rpy = _origin(node)
        p = p + rotation @ offset
        rotation = rotation @ rpy
        kind = node.attrib["type"]
        if kind in ("revolute", "continuous"):
            axis = _axis(node)
            if key in indices:
                pivots, axes = pivots.copy(), axes.copy()
                pivots[indices[key]] = p
                axes[indices[key]] = rotation @ axis
            rotation = rotation @ Rotation.from_rotvec(axis * angle(key)).as_matrix()
        elif kind == "prismatic":
            p += rotation @ (_axis(node) * angle(key))
        elif kind != "fixed":
            raise ValueError(f"unsupported descendant joint type {kind!r}")

        link = _required(node, "child").attrib["link"]
        data = links[link].find("inertial")
        if data is None:
            missing.append(link)
        else:
            m, inertia = _inertia(data)
            pc, rc = _origin(data)
            centre = p + rotation @ pc
            linear = np.cross(axes, centre - pivots)
            angular = axes @ (rotation @ rc)
            matrix += m * linear @ linear.T + angular @ inertia @ angular.T
            mass += m
        for child in children[link]:
            stack.append((child, p, rotation, pivots, axes))

    if set(names) - visited or set(positions) - set(values):
        raise ValueError("positions must refer to moving joints in a selected subtree")
    matrix = (matrix + matrix.T) * 0.5
    if not np.isfinite(matrix).all() or np.linalg.eigvalsh(matrix).min() <= 0:
        raise ValueError("the projected inertia must be positive definite")
    matrix.setflags(write=False)

    def optional(j: ET.Element, tag: str, key: str) -> float | None:
        item = j.find(tag)
        if item is None or key not in item.attrib:
            return None
        return _scalar(float(item.attrib[key]), key, zero_ok=True)

    return RobotProfile(
        names,
        matrix,
        mass,
        tuple(optional(j, "dynamics", "damping") or 0.0 for j in selected),
        tuple(optional(j, "limit", "velocity") for j in selected),
        tuple(optional(j, "limit", "effort") for j in selected),
        tuple(sorted(missing)),
        values,
    )


def load_urdf(
    path: str | Path, joints: str | Sequence[str], *, positions: Mapping[str, float] | None = None
) -> RobotProfile:
    """Reduce a trusted expanded URDF to selected revolute joints at a fixed pose.

    Supply descendant positions in radians or metres. Omitted coordinates
    default to zero. Unselected joints are locked. Missing inertials are
    reported as massless. Limits never alter the linear dynamics.
    """
    names = (joints,) if isinstance(joints, str) else tuple(joints)
    try:
        return _extract(ET.parse(path).getroot(), names, positions or {})
    except (ET.ParseError, KeyError) as exc:
        raise ValueError(f"invalid URDF: {exc}") from exc
