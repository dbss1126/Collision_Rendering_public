"""Turn a spherized URDF (e.g. Bubblify export) into a planner-ready URDF.

Sphere editors such as Bubblify replace each link's ``<collision>`` meshes with
``<collision><sphere/></collision>`` elements. This pipeline needs both:

  * the original collision meshes -- PyBullet self-collision, the target gate,
    simulation and the scene generator collide them;
  * the spheres in ``<planning_collision_spheres>`` -- the spherical-render /
    octomap planner (sphere_model.source: urdf) only reads that block.

So this copies every collision sphere from the spherized URDF into the base
(original, mesh-collision) URDF's ``<planning_collision_spheres>`` block,
replacing any stale block, and reports how well the spheres cover each moving
link's real collision mesh.

    conda run -n 3dgs_un python script/import_collision_spheres.py \
        output/arm_box_dense/universalUR10e_spherized.urdf \
        --base output/arm_box_dense/universalUR10e.urdf
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
import sys

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if __package__:
    from .cover_planning_spheres import coverage_slack, moving_links, write_urdf
else:
    from cover_planning_spheres import coverage_slack, moving_links, write_urdf
from robot_collision.arm_model import ArmModel, LinkSphere


def collision_spheres(urdf_path):
    """Every <collision><geometry><sphere> as a LinkSphere in its link frame."""
    spheres = []
    for link in ET.parse(urdf_path).getroot().iter("link"):
        for collision in link.findall("collision"):
            sphere = collision.find("geometry/sphere")
            if sphere is None:
                continue
            origin = collision.find("origin")
            xyz = (0.0, 0.0, 0.0) if origin is None else tuple(
                float(value) for value in origin.get("xyz", "0 0 0").split())
            radius = float(sphere.get("radius"))
            if len(xyz) != 3 or not np.all(np.isfinite(xyz)) or not radius > 0.0:
                raise ValueError(f"invalid sphere on link {link.get('name')!r}")
            # A sphere's rpy does not change it; only the origin xyz matters.
            spheres.append(LinkSphere(link.get("name"), xyz, radius, "imported"))
    return spheres


def report_coverage(arm, spheres):
    """Print, per moving link, how far its collision mesh pokes out of its spheres."""
    worst_overall = 0.0
    for link_name, mesh in moving_links(arm):
        own = [sphere for sphere in spheres if sphere.link_name == link_name]
        if not own:
            print(f"[Import] {link_name:>16}: NO spheres (mesh uncovered)")
            worst_overall = float("inf")
            continue
        centers = np.asarray([sphere.center_local for sphere in own])
        radii = np.asarray([sphere.radius for sphere in own])
        dense, _ = trimesh.sample.sample_surface_even(mesh, 20000, seed=0)
        samples = np.concatenate([np.asarray(mesh.vertices), dense])
        slack = coverage_slack(samples, centers, radii, 0.0)
        worst = max(0.0, float(slack.max()))
        worst_overall = max(worst_overall, worst)
        print(f"[Import] {link_name:>16}: {len(own):2d} spheres, "
              f"{100.0 * np.mean(slack <= 0.0):5.1f}% of surface covered, "
              f"worst gap {1000.0 * worst:5.1f} mm")
    return worst_overall


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("spherized", type=Path, help="URDF whose collisions are spheres.")
    parser.add_argument("--base", type=Path, required=True,
                        help="Original URDF with the real collision meshes.")
    parser.add_argument("--output", type=Path, default=None,
                        help="Default: <spherized>_planning.urdf next to the base URDF.")
    parser.add_argument("--end-effector-link", default="tool0")
    args = parser.parse_args(argv)

    spheres = collision_spheres(args.spherized)
    if not spheres:
        raise ValueError(f"{args.spherized} has no <collision><sphere> elements")
    base = ArmModel(str(args.base), args.end_effector_link)
    unknown = sorted({s.link_name for s in spheres} - set(base.urdf.link_map))
    if unknown:
        raise ValueError(f"spheres reference links missing from the base URDF: {unknown}")
    print(f"[Import] {len(spheres)} spheres from {args.spherized}")
    worst = report_coverage(base, spheres)
    if worst > 0.0:
        print("[Import][WARN] the spheres do not fully cover the real collision mesh; "
              "the planner may accept poses that collide in PyBullet. Fill the gaps with:\n"
              "    python script/cover_planning_spheres.py <output>")

    # Next to the base URDF so its relative mesh paths keep resolving.
    output = args.output or args.base.with_name(f"{args.spherized.stem}_planning.urdf")
    write_urdf(args.base, output, spheres, f"imported:{args.spherized.name}")
    base.close()

    check = ArmModel(str(output), args.end_effector_link)
    loaded = check.load_urdf_planning_spheres()
    check.close()
    print(f"[Import] wrote {output} ({len(loaded)} planning spheres, original collision meshes)")
    return output


if __name__ == "__main__":
    main()
