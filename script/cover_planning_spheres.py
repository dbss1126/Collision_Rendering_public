"""Make a URDF's planning spheres cover its real collision meshes.

The spherical-render / octomap collision checkers only see the spheres in the
URDF's ``<planning_collision_spheres>`` block, while PyBullet (target gate,
simulation) collides the original link meshes. When the spheres miss part of a
mesh -- the UR10e upper arm sticks out by ~3 cm -- a path can be "free" for the
planner yet collide in simulation.

This keeps every existing sphere and greedily adds spheres until every point on
every moving link's collision surface is inside some sphere of that link:

  1. Subdivide the link's collision mesh to edges <= --pitch / 3. Every surface
     point is then within ``guard = max_edge / sqrt(3)`` of a vertex.
  2. A vertex is covered when ``|p - c| + guard <= r`` for some sphere.
  3. Candidate centers are interior grid points c (--candidate-spacing) with
     radius d(c) + --bulge, d(c) = distance from c to the surface. The ball
     B(c, d(c)) is inside the mesh, so a sphere sticks out of the real link by
     at most --bulge. Candidates are picked greedily by how many uncovered
     vertices they cover. Thin leftovers get small surface-centered spheres.

The result is written to a new URDF (default ``<name>_covered.urdf`` next to
the input so relative mesh paths keep working):

    conda run -n 3dgs_un python script/cover_planning_spheres.py \
        output/arm_box_dense/universalUR10e.urdf
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
import sys

import numpy as np
import open3d as o3d
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robot_collision.arm_model import ArmModel, LinkSphere


def moving_links(arm):
    """Links with collision geometry that move with an active joint."""
    active = {spec.joint_id for spec in arm.joints}
    for link_name in arm.urdf.link_map:
        if not arm.model.existFrame(link_name):
            continue
        frame = arm.model.frames[arm.model.getFrameId(link_name)]
        if int(frame.parentJoint) not in active:
            continue
        mesh = arm._link_mesh(link_name, "collision")
        if mesh is not None and len(mesh.faces):
            yield link_name, mesh


def coverage_slack(points, centers, radii, guard):
    """Per point: min over spheres of |p - c| + guard - r (<= 0 means covered)."""
    if not len(centers):
        return np.full(len(points), np.inf)
    slack = np.full(len(points), np.inf)
    for start in range(0, len(points), 8192):
        block = points[start:start + 8192]
        distance = np.linalg.norm(block[:, None, :] - centers[None, :, :], axis=2)
        slack[start:start + len(block)] = np.min(distance + guard - radii[None, :], axis=1)
    return slack


def interior_candidates(mesh, spacing):
    """Grid points inside the watertight mesh and their distance to its surface."""
    lower, upper = mesh.bounds
    axes = [np.arange(lo + 0.5 * spacing, hi, spacing) for lo, hi in zip(lower, upper)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32)),
        o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.uint32)))
    signed = scene.compute_signed_distance(
        o3d.core.Tensor(grid.astype(np.float32))).numpy().astype(np.float64)
    inside = signed < 0.0
    return grid[inside], -signed[inside]


def cover_link(mesh, centers, radii, *, pitch, bulge, candidate_spacing, tolerance):
    """Return (new_centers, new_radii, worst_gap_before_mm, guard) for one link.

    New spheres are centered at interior points c with radius d(c) + bulge,
    where d(c) is the distance from c to the surface. The inscribed ball
    B(c, d(c)) lies inside the mesh, so every new sphere sticks out of the real
    link by at most `bulge`. Centers are chosen greedily to cover the most
    still-uncovered surface samples.
    """
    points, guard = ArmModel._surface_cover_points(mesh, pitch / 3.0)
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 3)
    radii = np.asarray(radii, dtype=np.float64).reshape(-1)
    slack = coverage_slack(points, centers, radii, guard)
    before = float(slack.max())
    uncovered = slack > tolerance

    added_centers, added_radii = [], []
    if np.any(uncovered) and mesh.is_watertight:
        cand, depth = interior_candidates(mesh, candidate_spacing)
        cand_radii = depth + bulge
        targets = points[uncovered]
        # covered_by[j, i]: candidate i covers uncovered surface sample j.
        covered_by = np.zeros((len(targets), len(cand)), dtype=bool)
        for start in range(0, len(targets), 256):
            distance = np.linalg.norm(
                targets[start:start + 256, None, :] - cand[None, :, :], axis=2)
            covered_by[start:start + 256] = distance + guard <= cand_radii[None, :]
        gain = covered_by.sum(axis=0).astype(np.int64)
        open_targets = np.ones(len(targets), dtype=bool)
        while open_targets.any():
            best = int(np.argmax(gain))
            if gain[best] == 0:
                break
            added_centers.append(cand[best])
            added_radii.append(float(cand_radii[best]) + tolerance)
            newly = open_targets & covered_by[:, best]
            gain -= covered_by[newly].sum(axis=0)
            open_targets &= ~newly
        slack[uncovered] = np.where(open_targets, slack[uncovered], -np.inf)
        uncovered = slack > tolerance

    # Fallback for thin features (or a non-watertight mesh): small spheres
    # around the remaining samples, centered on the surface itself.
    while np.any(uncovered):
        remaining = np.flatnonzero(uncovered)
        seed = points[remaining[0]]
        cluster = points[remaining[
            np.linalg.norm(points[remaining] - seed, axis=1) <= bulge]]
        center = cluster.mean(axis=0)
        radius = float(np.linalg.norm(cluster - center, axis=1).max()) + guard + tolerance
        added_centers.append(center)
        added_radii.append(radius)
        slack = np.minimum(slack, np.linalg.norm(points - center, axis=1) + guard - radius)
        uncovered = slack > tolerance
    return (np.asarray(added_centers).reshape(-1, 3), np.asarray(added_radii),
            1000.0 * before, guard)


def sphere_block(spheres, source):
    lines = [f'  <planning_collision_spheres source="{source}">']
    for sphere in spheres:
        xyz = " ".join(f"{value:.6g}" for value in sphere.center_local)
        lines.append(
            f'    <sphere link="{sphere.link_name}" xyz="{xyz}" '
            f'radius="{sphere.radius:.6g}"/>')
    lines.append("  </planning_collision_spheres>")
    return "\n".join(lines)


def write_urdf(source_path, output_path, spheres, source_label):
    text = Path(source_path).read_text(encoding="utf-8")
    block = sphere_block(spheres, source_label)
    pattern = re.compile(
        r"[ \t]*<planning_collision_spheres\b.*?</planning_collision_spheres>",
        re.DOTALL)
    if pattern.search(text):
        text = pattern.sub(lambda _: block, text, count=1)
    else:
        index = text.rindex("</robot>")
        text = text[:index] + block + "\n" + text[index:]
    Path(output_path).write_text(text, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("urdf", type=Path)
    parser.add_argument("--output", type=Path, default=None,
                        help="Output URDF (default: <input>_covered.urdf).")
    parser.add_argument("--end-effector-link", default="tool0")
    parser.add_argument("--pitch", type=float, default=0.03,
                        help="Surface sampling pitch (m); max subdivided edge is pitch/3.")
    parser.add_argument("--bulge", type=float, default=0.04,
                        help="Max distance (m) an added sphere may stick out of the real mesh.")
    parser.add_argument("--candidate-spacing", type=float, default=0.015,
                        help="Grid spacing (m) of interior sphere-center candidates.")
    parser.add_argument("--tolerance", type=float, default=1.0e-6)
    parser.add_argument("--replace", action="store_true",
                        help="Drop the existing spheres and cover from scratch.")
    args = parser.parse_args(argv)

    arm = ArmModel(str(args.urdf), args.end_effector_link)
    try:
        existing = [] if args.replace else list(arm.load_urdf_planning_spheres())
    except ValueError:
        existing = []
    result = list(existing)
    print(f"[Cover] {args.urdf}: {len(existing)} existing spheres")
    for link_name, mesh in moving_links(arm):
        own = [sphere for sphere in existing if sphere.link_name == link_name]
        centers = [sphere.center_local for sphere in own]
        radii = [sphere.radius for sphere in own]
        added_centers, added_radii, before_mm, guard = cover_link(
            mesh, centers, radii, pitch=args.pitch,
            bulge=args.bulge, candidate_spacing=args.candidate_spacing,
            tolerance=args.tolerance)
        result.extend(
            LinkSphere(link_name, tuple(map(float, center)), float(radius), "cover")
            for center, radius in zip(added_centers, added_radii))
        largest = f", max added r={added_radii.max() * 1000:.0f} mm" if len(added_radii) else ""
        print(f"[Cover] {link_name:>16}: {len(own):2d} existing, worst gap "
              f"{max(0.0, before_mm):6.1f} mm -> +{len(added_radii)} spheres{largest}")

    # Audit against the original (unsubdivided) vertices and dense samples.
    for link_name, mesh in moving_links(arm):
        own = [sphere for sphere in result if sphere.link_name == link_name]
        centers = np.asarray([sphere.center_local for sphere in own])
        radii = np.asarray([sphere.radius for sphere in own])
        dense, _ = trimesh.sample.sample_surface_even(mesh, 20000, seed=0)
        samples = np.concatenate([np.asarray(mesh.vertices), dense])
        worst = float(coverage_slack(samples, centers, radii, 0.0).max())
        if worst > args.tolerance:
            raise RuntimeError(f"coverage audit failed on {link_name}: {worst * 1000:.2f} mm")

    output = args.output or args.urdf.with_name(f"{args.urdf.stem}_covered.urdf")
    label = "covered" if args.replace else "original+covered"
    write_urdf(args.urdf, output, result, label)
    print(f"[Cover] {len(result)} spheres ({len(result) - len(existing)} added) -> {output}")
    arm.close()
    return output


if __name__ == "__main__":
    main()
