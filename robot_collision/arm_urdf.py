"""Procedural URDF generation for an n-DOF articulated test arm."""

from __future__ import annotations

import math
import os


MAX_DOF = 6

# Joint axes cycle yaw / pitch / pitch / roll / pitch / roll so that a 6-DOF
# chain sweeps a genuine 3D workspace instead of staying planar.
JOINT_AXES = (
    (0.0, 0.0, 1.0),
    (0.0, 1.0, 0.0),
    (0.0, 1.0, 0.0),
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (1.0, 0.0, 0.0),
)

# Tapered link lengths; the 6-DOF total reach is ~0.99 m.
DEFAULT_LINK_LENGTHS = (0.26, 0.22, 0.18, 0.14, 0.11, 0.08)

DEFAULT_LINK_RADIUS = 0.05
DEFAULT_BASE_SIZE = 0.16
DEFAULT_JOINT_LIMIT_DEG = 160.0
DEFAULT_DENSITY = 1000.0
DEFAULT_EFFORT = 100.0
DEFAULT_VELOCITY = 1.5


def resolve_link_lengths(dof, link_lengths=None):
    """Validate ``dof`` and return the per-link lengths to use."""
    dof = int(dof)
    if not 1 <= dof <= MAX_DOF:
        raise ValueError(
            f"[ArmURDF] dof must be between 1 and {MAX_DOF}, got {dof}")
    if link_lengths is None:
        return [float(value) for value in DEFAULT_LINK_LENGTHS[:dof]]
    lengths = [float(value) for value in link_lengths]
    if len(lengths) != dof:
        raise ValueError(
            f"[ArmURDF] link_lengths must have exactly {dof} entries, "
            f"got {len(lengths)}")
    if any(value <= 0 for value in lengths):
        raise ValueError("[ArmURDF] every link length must be positive")
    return lengths


def _box_inertial(size, density):
    """Inertial block for a cube centred half a side below the link origin."""
    mass = max(1e-3, density * size ** 3)
    moment = mass * (size ** 2 + size ** 2) / 12.0
    return (
        f'    <inertial>\n'
        f'      <origin xyz="0 0 {-0.5 * size:.6f}"/>\n'
        f'      <mass value="{mass:.6f}"/>\n'
        f'      <inertia ixx="{moment:.6f}" ixy="0" ixz="0" '
        f'iyy="{moment:.6f}" iyz="0" izz="{moment:.6f}"/>\n'
        f'    </inertial>\n')


def _cylinder_inertial(length, radius, density):
    """Inertial block for an X-aligned cylinder spanning [0, length]."""
    mass = max(1e-3, density * math.pi * radius ** 2 * length)
    ixx = 0.5 * mass * radius ** 2
    itr = mass * (3.0 * radius ** 2 + length ** 2) / 12.0
    return (
        f'    <inertial>\n'
        f'      <origin xyz="{0.5 * length:.6f} 0 0"/>\n'
        f'      <mass value="{mass:.6f}"/>\n'
        f'      <inertia ixx="{ixx:.6f}" ixy="0" ixz="0" '
        f'iyy="{itr:.6f}" iyz="0" izz="{itr:.6f}"/>\n'
        f'    </inertial>\n')


def _cylinder_geometry(length, radius):
    """Visual/collision pair for an X-aligned cylinder spanning [0, length].

    URDF cylinders are Z-aligned, so the geometry is pitched by 90 degrees and
    shifted to put its base at the joint origin.
    """
    block = (
        f'      <origin xyz="{0.5 * length:.6f} 0 0" rpy="0 {0.5 * math.pi:.6f} 0"/>\n'
        f'      <geometry><cylinder radius="{radius:.6f}" '
        f'length="{length:.6f}"/></geometry>\n')
    return (
        f'    <visual>\n{block}    </visual>\n'
        f'    <collision>\n{block}    </collision>\n')


def _box_geometry(size):
    block = (
        f'      <origin xyz="0 0 {-0.5 * size:.6f}"/>\n'
        f'      <geometry><box size="{size:.6f} {size:.6f} {size:.6f}"/></geometry>\n')
    return (
        f'    <visual>\n{block}    </visual>\n'
        f'    <collision>\n{block}    </collision>\n')


def build_arm_urdf(
        dof,
        *,
        link_lengths=None,
        link_radius=DEFAULT_LINK_RADIUS,
        base_size=DEFAULT_BASE_SIZE,
        joint_limit_deg=DEFAULT_JOINT_LIMIT_DEG,
        density=DEFAULT_DENSITY,
        effort=DEFAULT_EFFORT,
        velocity=DEFAULT_VELOCITY,
        name=None):
    """Return the URDF XML text for an ``dof``-joint revolute serial arm.

    Links are ``link1..linkN`` joined by revolute ``joint1..jointN`` and capped
    by a geometry-less ``tool0`` frame reached through the fixed ``tool_fixed``
    joint. All geometry is primitive, so ``ArmModel`` can voxelize it into
    collision spheres and PyBullet can load it without external mesh files.
    """
    lengths = resolve_link_lengths(dof, link_lengths)
    dof = len(lengths)
    link_radius = float(link_radius)
    base_size = float(base_size)
    if link_radius <= 0:
        raise ValueError("[ArmURDF] link_radius must be positive")
    if base_size <= 0:
        raise ValueError("[ArmURDF] base_size must be positive")
    joint_limit = math.radians(float(joint_limit_deg))
    if joint_limit <= 0:
        raise ValueError("[ArmURDF] joint_limit_deg must be positive")
    name = name or f"generated_{dof}dof_arm"

    parts = [
        '<?xml version="1.0"?>\n',
        f'<robot name="{name}">\n',
        '  <link name="base_link">\n',
        _box_inertial(base_size, density),
        _box_geometry(base_size),
        '  </link>\n',
    ]
    for index, length in enumerate(lengths):
        axis = JOINT_AXES[index]
        # joint1 sits at the base origin; every later joint sits at the tip of
        # its parent link.
        offset = 0.0 if index == 0 else lengths[index - 1]
        parent = "base_link" if index == 0 else f"link{index}"
        parts.append(
            f'\n  <joint name="joint{index + 1}" type="revolute">\n'
            f'    <parent link="{parent}"/>\n'
            f'    <child link="link{index + 1}"/>\n'
            f'    <origin xyz="{offset:.6f} 0 0"/>\n'
            f'    <axis xyz="{axis[0]} {axis[1]} {axis[2]}"/>\n'
            f'    <limit lower="{-joint_limit:.6f}" upper="{joint_limit:.6f}" '
            f'effort="{float(effort):.6f}" velocity="{float(velocity):.6f}"/>\n'
            '  </joint>\n')
        parts.append(
            f'\n  <link name="link{index + 1}">\n'
            f'{_cylinder_inertial(length, link_radius, density)}'
            f'{_cylinder_geometry(length, link_radius)}'
            '  </link>\n')
    parts.append(
        '\n  <link name="tool0">\n'
        '    <inertial>\n'
        '      <origin xyz="0 0 0"/>\n'
        '      <mass value="0.01"/>\n'
        '      <inertia ixx="0.0001" ixy="0" ixz="0" iyy="0.0001" iyz="0" '
        'izz="0.0001"/>\n'
        '    </inertial>\n'
        '  </link>\n'
        '  <joint name="tool_fixed" type="fixed">\n'
        f'    <parent link="link{dof}"/>\n'
        '    <child link="tool0"/>\n'
        f'    <origin xyz="{lengths[-1]:.6f} 0 0"/>\n'
        '  </joint>\n'
        '</robot>\n')
    return "".join(parts)


def generate_arm_urdf(dof, output_path, **kwargs):
    """Write an ``dof``-joint arm URDF to ``output_path`` and return that path."""
    text = build_arm_urdf(dof, **kwargs)
    output_path = os.path.abspath(os.fspath(output_path))
    directory = os.path.dirname(output_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as stream:
        stream.write(text)
    return output_path
