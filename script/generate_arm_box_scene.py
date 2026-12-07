"""Generate a random box scene around a URDF arm for planning benchmarks.

A sequence of joint configurations is sampled from the arm config's URDF: a
random start pose, then repeatedly a random next pose, until --num-poses
(start -> pose1 -> ... -> goal). Reachability and path blocking use the URDF's
real collision meshes (the ones PyBullet collides). The obstacle-free zone at
every pose is those link meshes plus the planner's collision spheres (which
may reach past the mesh, e.g. a tool sphere), inflated by a margin, so each
pose is valid both in PyBullet and for the sphere-based planner.
Randomly colored boxes are placed only inside the arm's free reachable space
(the union of its moving link meshes over sampled self-collision-free
configurations) and outside that zone. Each
segment's straight joint-space line gets at least one "blocker" box, so a
planner has to detour on every leg.

The output directory is a full dataset like generate_data_random.py produces
(scene mesh, images/depth/normal, COLMAP model), plus:

    arm_scene.yaml        target joint sequence, base pose, box list
    robot_arm_scene.yaml  copy of the arm config with planning.targets and
                          visualization.mesh_path filled in

    conda run -n 3dgs_un python script/generate_arm_box_scene.py \
        --arm-config cfg/arm/robot_arm_shelf.yaml
"""

import argparse
import copy
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if __package__:
    from .colmap_reconstruction import check_colmap, reconstruct_colmap
    from .generate_data_random import (
        SceneObject,
        apply_random_vertex_texture,
        axis_angle_rotation,
        build_combined_scene_mesh,
        compute_enclosing_sphere,
        draw_scene,
        make_camera_intrinsics,
        random_color,
        render_images,
        sample_cameras,
    )
else:
    # Supports: python script/generate_arm_box_scene.py
    from colmap_reconstruction import check_colmap, reconstruct_colmap
    from generate_data_random import (
        SceneObject,
        apply_random_vertex_texture,
        axis_angle_rotation,
        build_combined_scene_mesh,
        compute_enclosing_sphere,
        draw_scene,
        make_camera_intrinsics,
        random_color,
        render_images,
        sample_cameras,
    )

from robot_collision.arm_collision import (
    GroundTruthMeshCollision,
    PyBulletArmCollision,
    PyBulletArmSceneCollision,
)
from robot_collision.arm_config import load_arm_config
from robot_collision.arm_model import ArmModel


@dataclass
class Box:
    center: np.ndarray
    extents: np.ndarray
    rotation: np.ndarray  # box frame -> world
    blocker: bool = False
    segment: int | None = None  # pose-sequence segment a blocker sits on
    color: np.ndarray | None = None  # fixed RGB in [0, 1] for --color-mode solid
    texture_seed: int | None = None  # fixed random texture for --color-mode texture

    def to_dict(self):
        return {
            "center": self.center.tolist(),
            "extents": self.extents.tolist(),
            "rotation": self.rotation.tolist(),
            "blocker": self.blocker,
            "segment": self.segment,
            "texture_seed": self.texture_seed,
        }


def obb_point_distance(box: Box, centers: np.ndarray) -> np.ndarray:
    """Distance from each point to the solid oriented box (0 inside)."""
    local = (np.asarray(centers, dtype=np.float64).reshape(-1, 3) - box.center) @ box.rotation
    half = 0.5 * box.extents
    outside = np.abs(local) - half
    return np.linalg.norm(np.maximum(outside, 0.0), axis=1)


def box_clear_of(box: Box, centers: np.ndarray, radii: np.ndarray) -> bool:
    if len(centers) == 0:
        return True
    return bool(np.all(obb_point_distance(box, centers) > radii))


def random_box_rotation(rng: np.random.Generator, max_tilt_deg: float) -> np.ndarray:
    yaw = axis_angle_rotation(np.array([0.0, 0.0, 1.0]), float(rng.uniform(0.0, 2.0 * math.pi)))
    if max_tilt_deg <= 0.0:
        return yaw
    axis = np.array([*rng.normal(size=2), 0.0])
    if np.linalg.norm(axis) < 1e-9:
        return yaw
    tilt = axis_angle_rotation(axis, math.radians(float(rng.uniform(0.0, max_tilt_deg))))
    return tilt @ yaw


def random_box(rng, center, args) -> Box:
    extents = rng.uniform(args.box_size_min, args.box_size_max, size=3)
    # The interactive editor sets axis_aligned: its boxes never rotate.
    rotation = (np.eye(3) if getattr(args, "axis_aligned", False)
                else random_box_rotation(rng, args.max_tilt_deg))
    return Box(
        center=np.asarray(center, dtype=np.float64),
        extents=extents,
        rotation=rotation)


# ---------------------------------------------------------------------------
# Arm
# ---------------------------------------------------------------------------
def build_arm(arm_args):
    if arm_args.urdf_path is None:
        raise ValueError("this generator needs arm.urdf_path (generated arms are not supported)")
    arm = ArmModel(
        arm_args.urdf_path,
        arm_args.end_effector_link,
        base_pose=arm_args.base_pose,
        package_dirs=arm_args.package_dirs,
        nominal_joints=arm_args.nominal_joints,
        locked_joints=arm_args.locked_joints,
        joint_limit_overrides=arm_args.joint_limit_overrides,
        velocity_limit_overrides=arm_args.velocity_limit_overrides)
    # The planner's collision spheres (as robot_arm_gt_plan.py loads them). They
    # can reach past the real mesh (e.g. a tool sphere), so poses must clear
    # them too or the planner rejects its own start/goal.
    arm.generate_spheres(
        pitch=arm_args.sphere_pitch or 0.05,
        max_spheres_per_link=arm_args.max_spheres_per_link,
        source=arm_args.sphere_source,
        overrides=arm_args.sphere_overrides,
        coverage_tolerance=arm_args.sphere_coverage_tolerance)
    self_checker = PyBulletArmCollision(
        arm.bullet_urdf_path,
        arm_args.base_pose,
        clearance=arm_args.self_collision_clearance,
        disabled_pairs=arm_args.self_collision_disabled_pairs)
    return arm, self_checker


class LinkSurface:
    """Surface samples of the URDF collision meshes, posed by forward kinematics.

    These are the same meshes PyBullet and the ground-truth re-check of
    robot_arm_gt_plan.py collide, so every scene decision is made on real geometry.
    Each point carries a tolerance: any surface point lies within it of a sample.
    """

    def __init__(self, arm, points_per_link, *, include_vertices):
        active_joints = {spec.joint_id for spec in arm.joints}
        self.links = []
        for link_name in arm.urdf.link_map:
            if not arm.model.existFrame(link_name):
                continue
            mesh = arm._link_mesh(link_name, "collision")
            if mesh is None or not len(mesh.faces):
                continue
            samples, _ = trimesh.sample.sample_surface_even(mesh, points_per_link, seed=0)
            local = (np.concatenate([np.asarray(mesh.vertices), samples])
                     if include_vertices else np.asarray(samples))
            spacing = math.sqrt(float(mesh.area) / max(1, len(samples)))
            frame_id = arm.model.getFrameId(link_name)
            moving = int(arm.model.frames[frame_id].parentJoint) in active_joints
            self.links.append((frame_id, local, spacing, moving, mesh))

    def _world(self, arm, frame_id):
        world = arm.base_se3 * arm.data.oMf[frame_id]
        return np.asarray(world.rotation), np.asarray(world.translation)

    def points(self, arm, q, *, moving_only=False):
        """World-space surface points and their sampling tolerance."""
        arm._update_fk(q)
        points, tolerance = [], []
        for frame_id, local, spacing, moving, _ in self.links:
            if moving_only and not moving:
                continue
            rotation, translation = self._world(arm, frame_id)
            points.append(local @ rotation.T + translation)
            tolerance.append(np.full(len(local), spacing))
        return np.concatenate(points), np.concatenate(tolerance)

    def meshes(self, arm, q):
        """Posed collision meshes (for visualization)."""
        arm._update_fk(q)
        posed = []
        for frame_id, _, _, _, mesh in self.links:
            rotation, translation = self._world(arm, frame_id)
            transform = np.eye(4)
            transform[:3, :3], transform[:3, 3] = rotation, translation
            posed.append(mesh.copy().apply_transform(transform))
        return posed


def config_is_acceptable(arm, self_checker, coarse, q, args) -> bool:
    if self_checker.in_self_collision(arm.active_to_named(q)):
        return False
    if not args.allow_below_base:
        points, _ = coarse.points(arm, q, moving_only=True)
        if points[:, 2].min() < arm.base_translation[2] - args.below_base_tolerance:
            return False
    return True


def sample_valid_configuration(arm, self_checker, coarse, rng, args, previous=None):
    for _ in range(args.max_config_attempts):
        q = arm.random_configuration(rng)
        if (previous is not None and
                np.linalg.norm(arm.difference(previous, q)) < args.min_joint_distance):
            continue
        if config_is_acceptable(arm, self_checker, coarse, q, args):
            return q
    raise RuntimeError("could not sample a valid configuration")


def sample_pose_sequence(arm, self_checker, coarse, rng, args):
    """Start pose, then repeatedly a random next pose: start -> ... -> goal."""
    poses = [sample_valid_configuration(arm, self_checker, coarse, rng, args)]
    while len(poses) < args.num_poses:
        poses.append(sample_valid_configuration(
            arm, self_checker, coarse, rng, args, poses[-1]))
    return poses


def path_configurations(arm, start, goal, samples):
    return [arm.interpolate(start, goal, t) for t in np.linspace(0.0, 1.0, samples)]


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------
class ReachableSpace:
    """Voxelized union of the arm's link meshes over free (valid) configurations.

    Every voxel is a point some moving link of the arm can occupy without
    self-collision or dipping below the base, i.e. the arm's free reachable
    workspace. Boxes are only accepted when they lie entirely inside it.
    """

    _OFFSET = 1 << 20

    def __init__(self, centers, radii, resolution):
        self.resolution = float(resolution)
        keys = []
        for radius in np.unique(radii):
            cells = int(math.ceil(radius / self.resolution))
            grid = np.arange(-cells, cells + 1) * self.resolution
            offsets = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), -1).reshape(-1, 3)
            offsets = offsets[np.linalg.norm(offsets, axis=1) <= radius]
            chosen = centers[radii == radius]
            points = (chosen[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
            keys.append(np.unique(self._keys(points)))
        self.keys = np.unique(np.concatenate(keys))
        self.points = (self._decode(self.keys) + 0.5) * self.resolution

    def _keys(self, points):
        index = np.floor(np.asarray(points).reshape(-1, 3) / self.resolution).astype(np.int64)
        index += self._OFFSET
        return (index[:, 0] << 42) | (index[:, 1] << 21) | index[:, 2]

    def _decode(self, keys):
        mask = (1 << 21) - 1
        index = np.stack([(keys >> 42) & mask, (keys >> 21) & mask, keys & mask], axis=1)
        return (index - self._OFFSET).astype(np.float64)

    def contains(self, points):
        keys = self._keys(points)
        position = np.clip(np.searchsorted(self.keys, keys), 0, len(self.keys) - 1)
        return self.keys[position] == keys

    def contains_box(self, box):
        """Box corners, edge/face midpoints and center are all reachable."""
        grid = np.stack(np.meshgrid(*[[-0.5, 0.0, 0.5]] * 3, indexing="ij"), -1).reshape(-1, 3)
        points = box.center + (grid * box.extents) @ box.rotation.T
        return bool(np.all(self.contains(points)))

    def sample_point(self, rng):
        jitter = rng.uniform(-0.5, 0.5, size=3) * self.resolution
        return self.points[int(rng.integers(len(self.points)))] + jitter

    @property
    def volume(self):
        return len(self.keys) * self.resolution ** 3


def build_reachable_space(arm, self_checker, coarse, rng, args):
    points, tolerance = [], []
    for _ in range(args.reachable_samples):
        q = arm.random_configuration(rng)
        if config_is_acceptable(arm, self_checker, coarse, q, args):
            sample, spacing = coarse.points(arm, q, moving_only=True)
            points.append(sample)
            tolerance.append(spacing)
    if not points:
        raise RuntimeError("no valid configuration found while mapping the reachable space")
    space = ReachableSpace(
        np.concatenate(points), np.concatenate(tolerance), args.reachable_resolution)
    print(f"[Reach] {len(points)}/{args.reachable_samples} valid samples, "
          f"{len(space.keys)} voxels ({space.volume:.2f} m^3)")
    return space


def box_allowed(box, space, keep_points, keep_radii, args):
    if args.region_min is not None and (
            np.any(box.center < args.region_min) or np.any(box.center > args.region_max)):
        return False
    return space.contains_box(box) and box_clear_of(box, keep_points, keep_radii)


def sphere_radii(arm):
    return np.asarray([sphere.radius for sphere in arm.spheres], dtype=np.float64)


def keep_out_zone(arm, surface, poses, margin):
    """Link-mesh surface points and planning spheres boxes must stay `margin` away from."""
    points, radii = [], []
    for q in poses:
        sample, tolerance = surface.points(arm, q)
        points += [sample, arm.sphere_centers(q)]
        radii += [tolerance + margin, sphere_radii(arm) + margin]
    return np.concatenate(points), np.concatenate(radii)


def sphere_collisions(arm, poses, scene_mesh_path):
    """Pose indices whose planning spheres touch the scene (the planner's view)."""
    mesh = trimesh.load(str(scene_mesh_path), force="mesh")
    checker = GroundTruthMeshCollision(mesh)
    return [index for index, q in enumerate(poses)
            if checker.in_collision(arm.sphere_centers(q), sphere_radii(arm))]


def mesh_collisions(arm, arm_args, poses, scene_mesh_path):
    """Pose indices that collide with the scene mesh in PyBullet."""
    checker = PyBulletArmSceneCollision(
        arm.bullet_urdf_path, arm.base_pose_dict(),
        world_mesh_path=str(scene_mesh_path),
        world_mesh_pose=arm_args.world_mesh_pose)
    try:
        return [index for index, q in enumerate(poses)
                if checker.failure(arm.active_to_named(q)) is not None]
    finally:
        checker.close()


def segment_is_blocked(path_points, boxes):
    """Some link-mesh surface point along the straight segment is inside a box."""
    return any(np.any(obb_point_distance(box, points) <= 0.0)
               for points in path_points for box in boxes)


def straight_path_points(arm, coarse, a, b, samples):
    """Moving-link surface points of each state on the straight joint path a -> b."""
    return [coarse.points(arm, q, moving_only=True)[0]
            for q in path_configurations(arm, a, b, samples)]


def place_segment_blockers(path_points, keep_points, keep_radii, rng, args, space, count):
    """`count` boxes on the straight path of one segment, or None if impossible.

    Each box is anchored on a moving-link surface point of a path state with
    t in [blocker_t_min, blocker_t_max] and must keep the keep-out zone clear.
    """
    ts = np.linspace(0.0, 1.0, len(path_points))
    middle = np.flatnonzero((ts >= args.blocker_t_min) & (ts <= args.blocker_t_max))
    boxes = []
    for _ in range(count):
        for _ in range(args.max_box_attempts):
            points = path_points[int(rng.choice(middle))]
            anchor = points[int(rng.integers(len(points)))]
            box = random_box(rng, anchor, args)
            # Jitter stays inside the box so the anchor surface point is covered.
            box.center = anchor + rng.uniform(-0.4, 0.4, size=3) * box.extents.min()
            if box_allowed(box, space, keep_points, keep_radii, args):
                box.blocker = True
                boxes.append(box)
                break
        else:
            return None
    return boxes


def place_boxes(arm, surface, coarse, poses, rng, args, space):
    """Return boxes, or None if some segment could not be blocked."""
    keep_points, keep_radii = keep_out_zone(arm, surface, poses, args.free_margin)
    segments = [straight_path_points(arm, coarse, a, b, args.path_samples)
                for a, b in zip(poses[:-1], poses[1:])]

    boxes = []
    for segment, path_points in enumerate(segments):
        blockers = place_segment_blockers(
            path_points, keep_points, keep_radii, rng, args, space, args.num_blockers)
        if blockers is None:
            return None
        for box in blockers:
            box.segment = segment
        boxes += blockers

    placed = 0
    for _ in range(args.max_box_attempts * max(1, args.num_boxes)):
        if placed >= args.num_boxes:
            break
        box = random_box(rng, space.sample_point(rng), args)
        if box_allowed(box, space, keep_points, keep_radii, args):
            boxes.append(box)
            placed += 1
    if placed < args.num_boxes:
        print(f"[Scene][WARN] placed only {placed}/{args.num_boxes} free boxes")

    if not all(segment_is_blocked(path_points, boxes) for path_points in segments):
        return None
    return boxes


def subdivide_o3d(mesh, max_edge):
    """Split triangles until no edge exceeds max_edge (vertex colors are per
    vertex, so finer triangles keep a texture's cell edges sharp)."""
    vertices, faces = trimesh.remesh.subdivide_to_size(
        np.asarray(mesh.vertices), np.asarray(mesh.triangles), max_edge=float(max_edge),
        max_iter=20)
    return o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces))


def box_mesh_local(box: Box, rng, color_mode, texture_edge=None):
    """Colored box mesh centered at the origin, axes aligned with the box.

    A box with texture_seed always gets the same texture (pattern is defined in
    box-normalized coordinates, so it also survives moving and resizing).
    texture_edge (m), if set, subdivides the box first so the texture is sharp.
    """
    mesh = o3d.geometry.TriangleMesh.create_box(*box.extents.tolist())
    mesh.translate(-0.5 * box.extents)
    color = None
    if color_mode == "texture" and texture_edge:
        mesh = subdivide_o3d(mesh, texture_edge)
    if color_mode == "texture":
        texture_rng = rng if box.texture_seed is None else np.random.default_rng(box.texture_seed)
        mesh = apply_random_vertex_texture(mesh, texture_rng)
    else:
        color = random_color(rng) if box.color is None else np.asarray(box.color, dtype=np.float64)
        mesh.paint_uniform_color(color.tolist())
    return mesh, color


def box_to_object(box: Box, rng, color_mode, texture_edge=None) -> SceneObject:
    mesh, color = box_mesh_local(box, rng, color_mode, texture_edge)
    mesh.rotate(box.rotation, center=(0.0, 0.0, 0.0))
    mesh.translate(box.center)
    mesh.compute_vertex_normals()
    return SceneObject(mesh=mesh, shape="box", color=color, center=box.center, size=box.extents)


def trimesh_to_o3d_mesh(mesh, color):
    result = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices)),
        o3d.utility.Vector3iVector(np.asarray(mesh.faces)))
    result.paint_uniform_color(color)
    result.compute_vertex_normals()
    return result


def arm_geometries(surface, arm, q, color, *, wireframe=False):
    geometries = []
    for mesh in surface.meshes(arm, q):
        posed = trimesh_to_o3d_mesh(mesh, color)
        if wireframe:
            posed = o3d.geometry.LineSet.create_from_triangle_mesh(posed)
            posed.paint_uniform_color(color)
        geometries.append(posed)
    return geometries


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
def _absolute(config_path, value):
    if value is None:
        return None
    value = os.path.expanduser(os.fspath(value))
    if not os.path.isabs(value):
        value = os.path.join(os.path.dirname(config_path), value)
    return os.path.abspath(value)


def write_planning_config(arm_args, arm, poses, scene_mesh_path, output_path):
    """Copy the arm YAML with the sampled targets; paths become absolute."""
    with open(arm_args.config_path, "r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    config = copy.deepcopy(config)
    config.setdefault("model", {})["model_path"] = _absolute(
        arm_args.config_path, config.get("model", {}).get("model_path"))
    arm_section = config.setdefault("arm", {})
    arm_section["urdf_path"] = arm_args.urdf_path
    arm_section["package_dirs"] = list(arm_args.package_dirs)
    arm_section["base_pose"] = arm.base_pose_dict()
    planning = config.setdefault("planning", {})
    planning["interactive_targets"] = False
    planning["targets"] = [{"joint_angles": arm.active_to_named(q)} for q in poses]
    config.setdefault("visualization", {})["mesh_path"] = str(scene_mesh_path)
    with open(output_path, "w", encoding="utf-8") as stream:
        stream.write(
            "# Generated by script/generate_arm_box_scene.py.\n"
            "# Set model.model_path to the SVRaster model trained on this scene.\n")
        yaml.safe_dump(config, stream, sort_keys=False)


def print_targets(poses, joint_names):
    """[Scene] start/poseN/goal (rad) = [...] lines, then the same targets as a
    planning.targets block ready to paste into an arm config (4 decimals)."""
    for index, q in enumerate(poses):
        label = "start" if index == 0 else "goal" if index == len(poses) - 1 else f"pose{index}"
        print(f"[Scene] {label:>5} (rad) = {np.round(q, 4).tolist()}")
    print("[Scene] planning.targets:")
    for q in poses:
        joints = ", ".join(
            f"{name}: {round(float(value), 4):g}" for name, value in zip(joint_names, q))
        print(f"    - joint_angles: {{{joints}}}")


def export_scene(arm, arm_args, poses, boxes, objects, args, extra_info=None):
    """Write scene_mesh.ply, arm_scene.yaml, robot_arm_scene.yaml and, unless
    args.skip_render, the rendered images + COLMAP model. `objects` starts with
    one SceneObject per box; any further objects (e.g. loaded meshes) follow.
    extra_info is merged into arm_scene.yaml. Returns
    (output_dir, scene_mesh_path, planning_config_path)."""
    scene_mesh = build_combined_scene_mesh(objects)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    scene_mesh_path = output_dir / args.scene_mesh_name
    o3d.io.write_triangle_mesh(str(scene_mesh_path), scene_mesh, write_ascii=False)
    print(f"[Saved] scene mesh: {scene_mesh_path}")

    scene_info = {
        "seed": args.seed,
        "arm_config": str(Path(arm_args.config_path)),
        "urdf_path": arm_args.urdf_path,
        "base_pose": arm.base_pose_dict(),
        "free_margin": args.free_margin,
        "targets": [{"joint_angles": arm.active_to_named(q)} for q in poses],
        "boxes": [
            {**box.to_dict(), "color": None if obj.color is None else obj.color.tolist()}
            for box, obj in zip(boxes, objects)],
        **(extra_info or {}),
    }
    with open(output_dir / "arm_scene.yaml", "w", encoding="utf-8") as stream:
        yaml.safe_dump(scene_info, stream, sort_keys=False)
    planning_config = output_dir / "robot_arm_scene.yaml"
    write_planning_config(arm_args, arm, poses, scene_mesh_path, planning_config)
    print(f"[Saved] {output_dir / 'arm_scene.yaml'}\n[Saved] {planning_config}")

    center, object_radius, _ = compute_enclosing_sphere(objects)
    # Small scenes would put the cameras right on top of the objects.
    camera_radius = max(args.camera_radius_scale * object_radius,
                        float(getattr(args, "camera_min_radius", 0.0) or 0.0))
    cameras = sample_cameras(center=center, radius=camera_radius, num_cameras=args.num_cameras)
    if not args.skip_render:
        intrinsic = make_camera_intrinsics(
            width=args.image_width, height=args.image_height, fov_deg=args.fov_deg)
        image_names = render_images(
            geometries=[obj.mesh for obj in objects],
            cameras=cameras,
            intrinsic=intrinsic,
            output_dir=output_dir)
        reconstruct_colmap(
            output_dir=output_dir,
            executable=args.colmap_executable,
            use_gpu=args.colmap_use_gpu,
            sparse_dir=args.colmap_dir or (output_dir / "sparse" / "0"),
            intrinsic=intrinsic,
            cameras=cameras,
            image_names=image_names)

    return output_dir, scene_mesh_path, planning_config


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arm-config", type=Path, default=REPO_ROOT / "cfg/arm/robot_arm_shelf.yaml",
                        help="Arm config used for planning; its URDF meshes and planning spheres are kept clear.")
    parser.add_argument("--num-boxes", type=int, default=20, help="Random boxes besides the blockers.")
    parser.add_argument("--num-poses", type=int, default=4,
                        help="Poses in the target sequence, including start and goal.")
    parser.add_argument("--num-blockers", type=int, default=1,
                        help="Boxes placed on the straight joint path of each segment.")
    parser.add_argument("--box-size-min", type=float, default=0.1)
    parser.add_argument("--box-size-max", type=float, default=0.5)
    parser.add_argument("--max-tilt-deg", type=float, default=15.0,
                        help="Max tilt from upright; yaw is always random.")
    parser.add_argument("--free-margin", type=float, default=0.15,
                        help="Extra clearance (m) around the arm's collision meshes at every pose.")
    parser.add_argument("--link-surface-points", type=int, default=2000,
                        help="Surface samples per URDF collision mesh for the free zone.")
    parser.add_argument("--coarse-surface-points", type=int, default=200,
                        help="Surface samples per collision mesh for reachability and path checks.")
    parser.add_argument("--reachable-samples", type=int, default=3000,
                        help="Free arm configurations sampled to map the reachable space.")
    parser.add_argument("--reachable-resolution", type=float, default=0.05,
                        help="Voxel size (m) of the reachable-space map.")
    parser.add_argument("--region-min", type=float, nargs=3, default=None,
                        help="Optional extra bound on box centers (inside the reachable space).")
    parser.add_argument("--region-max", type=float, nargs=3, default=None)
    parser.add_argument("--min-joint-distance", type=float, default=1.0,
                        help="Minimum joint-space distance (rad) between consecutive poses.")
    parser.add_argument("--allow-below-base", action="store_true",
                        help="Accept configurations that reach below the base plane.")
    parser.add_argument("--below-base-tolerance", type=float, default=0.05)
    parser.add_argument("--path-samples", type=int, default=64)
    parser.add_argument("--blocker-t-min", type=float, default=0.25)
    parser.add_argument("--blocker-t-max", type=float, default=0.75)
    parser.add_argument("--color-mode", choices=("texture", "solid"), default="texture",
                        help="texture: random-palette procedural pattern (better for COLMAP); "
                             "solid: one random color per box.")
    parser.add_argument("--max-config-attempts", type=int, default=1000)
    parser.add_argument("--max-box-attempts", type=int, default=500)
    parser.add_argument("--max-scene-attempts", type=int, default=50)
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed; a fresh one is drawn (and saved) when omitted.")

    parser.add_argument("--output-dir", type=Path, default=Path("script/generated_arm_scene"))
    parser.add_argument("--scene-mesh-name", type=str, default="scene_mesh.ply")
    parser.add_argument("--num-cameras", type=int, default=80)
    parser.add_argument("--image-width", type=int, default=1280)
    parser.add_argument("--image-height", type=int, default=720)
    parser.add_argument("--fov-deg", type=float, default=60.0)
    parser.add_argument("--camera-radius-scale", type=float, default=1.05)
    parser.add_argument("--colmap-dir", type=Path, default=None)
    parser.add_argument("--colmap-executable", default="colmap")
    parser.add_argument("--colmap-use-gpu", type=int, choices=(0, 1), default=1)
    parser.add_argument("--skip-render", action="store_true",
                        help="Only write the mesh and YAML files (no images / COLMAP).")
    parser.add_argument("--no-show", action="store_true", help="Do not open the Open3D viewer.")
    args = parser.parse_args(argv)
    if args.num_boxes < 0 or args.num_blockers < 0:
        parser.error("--num-boxes and --num-blockers must be >= 0")
    if args.num_poses < 2:
        parser.error("--num-poses must be >= 2")
    if not 0.0 < args.box_size_min <= args.box_size_max:
        parser.error("need 0 < --box-size-min <= --box-size-max")
    if args.free_margin < 0.0:
        parser.error("--free-margin must be >= 0")
    if not 0.0 <= args.blocker_t_min <= args.blocker_t_max <= 1.0:
        parser.error("need 0 <= --blocker-t-min <= --blocker-t-max <= 1")
    if (args.region_min is None) != (args.region_max is None):
        parser.error("set both --region-min and --region-max, or neither")
    if args.reachable_samples <= 0 or args.reachable_resolution <= 0.0:
        parser.error("--reachable-samples and --reachable-resolution must be positive")
    return args


def main(argv=None) -> dict:
    args = parse_args(argv)
    if not args.skip_render:
        if args.num_cameras < 2:
            raise ValueError("COLMAP requires --num-cameras >= 2.")
        args.colmap_executable = check_colmap(args.colmap_executable)

    arm_args = load_arm_config(args.arm_config)
    arm, self_checker = build_arm(arm_args)
    if args.seed is None:
        # Drawn explicitly so the run can be reproduced from arm_scene.yaml.
        args.seed = int(np.random.SeedSequence().entropy % (2 ** 32))
    print(f"[Scene] seed={args.seed}")
    rng = np.random.default_rng(args.seed)
    print(f"[Arm] joints={arm.joint_names}")

    surface = LinkSurface(arm, args.link_surface_points, include_vertices=True)
    coarse = LinkSurface(arm, args.coarse_surface_points, include_vertices=False)
    try:
        space = build_reachable_space(arm, self_checker, coarse, rng, args)
        with tempfile.TemporaryDirectory(prefix="arm_box_scene_") as temp:
            candidate_mesh = Path(temp) / "scene_mesh.ply"
            for attempt in range(1, args.max_scene_attempts + 1):
                poses = sample_pose_sequence(arm, self_checker, coarse, rng, args)
                boxes = place_boxes(arm, surface, coarse, poses, rng, args, space)
                if boxes is None:
                    continue
                objects = [box_to_object(box, rng, args.color_mode) for box in boxes]
                scene_mesh = build_combined_scene_mesh(objects)
                o3d.io.write_triangle_mesh(str(candidate_mesh), scene_mesh, write_ascii=False)
                # Real-mesh collisions, plus the planner's own sphere validity.
                colliding = sorted(set(
                    mesh_collisions(arm, arm_args, poses, candidate_mesh) +
                    sphere_collisions(arm, poses, candidate_mesh)))
                if not colliding:
                    break
                print(f"[Scene] attempt {attempt}: poses {colliding} touch the scene, "
                      "resampling")
            else:
                raise RuntimeError(
                    f"no valid scene after {args.max_scene_attempts} attempts; lower "
                    "--free-margin / --min-joint-distance or raise --max-scene-attempts")
    finally:
        self_checker.close()
    print(f"[Scene] {len(boxes)} boxes ({sum(b.blocker for b in boxes)} blocker), "
          f"scene attempt {attempt}")
    print_targets(poses, arm.joint_names)

    output_dir, scene_mesh_path, planning_config = export_scene(
        arm, arm_args, poses, boxes, objects, args)

    if not args.no_show:
        geometries = [build_combined_scene_mesh(objects)]
        for index, q in enumerate(poses):
            # Real collision meshes: start green, goal red, intermediate poses blue.
            color = ([0.1, 0.8, 0.1] if index == 0 else
                     [0.9, 0.1, 0.1] if index == len(poses) - 1 else [0.1, 0.3, 0.9])
            geometries += arm_geometries(surface, arm, q, color)
        for a, b in zip(poses[:-1], poses[1:]):
            for q in path_configurations(arm, a, b, 6)[1:-1]:
                geometries += arm_geometries(surface, arm, q, [0.6, 0.6, 0.6], wireframe=True)
        geometries.append(o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=0.3, origin=arm.base_translation))
        draw_scene(geometries)

    return {
        "arm": arm, "poses": poses, "boxes": boxes, "space": space,
        "scene_mesh": scene_mesh_path, "planning_config": planning_config,
    }


if __name__ == "__main__":
    main()
