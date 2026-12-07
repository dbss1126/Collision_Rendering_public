"""Interactive arm planning scene authoring in Viser.

- Boxes (axis-aligned: move xyz, scale xyz, no rotation) can be added, edited
  and deleted at any time. Confirmed configurations that a box edit makes
  collide turn red, and export is blocked until they are fixed.
- "Add table" (Table preset) adds a tabletop plus four legs as ordinary boxes.
- "PLY mesh" loads an obstacle mesh (path on this machine, or upload; also
  --ply at start), placed in its file coordinates and moved by an xyz offset.
- "Paint random textures" gives every box its own random texture; the export
  uses exactly those textures.
- Robot: the arm of --arm-config (default: the UR10e of
  cfg/arm/robot_arm_shelf.yaml).
- Set an arm configuration joint by joint and confirm it, at any time.
- After each configuration from the second on, choose whether to
  auto-generate an obstacle on the straight joint path from the previous one
  (generate_arm_box_scene.py's blocker logic). The leg is then checked for
  solvability with the ground-truth OMPL + FCL planner; accept, regenerate or
  remove it.
- "Finish & export" writes the same dataset as generate_arm_box_scene.py
  (scene mesh, arm_scene.yaml, robot_arm_scene.yaml, rendered images + COLMAP
  unless --skip-render), then prints the targets as
  "[Scene] start/poseN/goal (rad) = [...]" plus a planning.targets block.

    conda run -n 3dgs_un python script/interactive_arm_scene.py \\
        --output-dir script/interactive_scene
    # then open http://localhost:7007
"""

from __future__ import annotations

import argparse
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

if __package__:
    from . import generate_arm_box_scene as gen
else:
    # Supports: python script/interactive_arm_scene.py
    import generate_arm_box_scene as gen

from robot_collision.arm_config import load_arm_config
from robot_collision.gt_mesh_planner import MeshCollisionChecker, plan
from robot_collision.viser_target_editor import _rotation_to_wxyz

REPO_ROOT = gen.REPO_ROOT
DEFAULT_ARM_CONFIG = REPO_ROOT / "cfg/arm/robot_arm_shelf.yaml"
# EDIT: boxes and configurations can change. OBSTACLE: an inter-configuration
# obstacle decision is open (generate / accept / skip), everything else waits.
PHASE_EDIT, PHASE_OBSTACLE, PHASE_DONE = "edit", "obstacle", "done"


# ---------------------------------------------------------------------------
# Loaded meshes
# ---------------------------------------------------------------------------
@dataclass
class LoadedMesh:
    """An obstacle mesh from a PLY (or any trimesh-readable) file.

    Kept in its file frame and moved only by an xyz offset (no rotation, like
    boxes). `distance` is an Open3D raycasting scene for fast live checks."""

    name: str
    path: str
    mesh: trimesh.Trimesh
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    texture_seed: int | None = None
    distance: object = None

    def __post_init__(self):
        self.distance = o3d.t.geometry.RaycastingScene()
        self.distance.add_triangles(
            o3d.core.Tensor(np.asarray(self.mesh.vertices, dtype=np.float32)),
            o3d.core.Tensor(np.asarray(self.mesh.faces, dtype=np.uint32)))

    def distances(self, points):
        """Unsigned distance from world points to the mesh surface."""
        query = (np.asarray(points, dtype=np.float64).reshape(-1, 3)
                 - self.offset).astype(np.float32)
        return self.distance.compute_distance(o3d.core.Tensor(query)).numpy()

    def has_colors(self):
        colors = getattr(self.mesh.visual, "vertex_colors", None)
        return (self.mesh.visual.kind == "vertex" and colors is not None
                and len(colors) == len(self.mesh.vertices))

    def to_o3d(self, color_mode, texture_edge=None, max_texture_faces=400_000):
        """World-frame Open3D mesh: random texture if painted (texture mode),
        else the file's vertex colors, else plain gray."""
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(self.mesh.vertices, dtype=np.float64)),
            o3d.utility.Vector3iVector(np.asarray(self.mesh.faces, dtype=np.int32)))
        if color_mode == "texture" and self.texture_seed is not None:
            if texture_edge and len(self.mesh.faces) < max_texture_faces:
                mesh = gen.subdivide_o3d(mesh, texture_edge)
            mesh = gen.apply_random_vertex_texture(
                mesh, np.random.default_rng(self.texture_seed))
        elif self.has_colors():
            colors = np.asarray(self.mesh.visual.vertex_colors, dtype=np.float64)[:, :3] / 255.0
            mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
        else:
            mesh.paint_uniform_color([0.6, 0.6, 0.6])
        mesh.translate(self.offset)
        mesh.compute_vertex_normals()
        return mesh

    def to_object(self, color_mode, texture_edge=None):
        mesh = self.to_o3d(color_mode, texture_edge)
        bounds = np.asarray(self.mesh.bounds) + self.offset
        return gen.SceneObject(mesh=mesh, shape="mesh", color=None,
                               center=bounds.mean(axis=0), size=bounds[1] - bounds[0])

    def to_dict(self):
        return {"name": self.name, "path": self.path, "offset": self.offset.tolist(),
                "texture_seed": self.texture_seed}


def load_mesh_file(path):
    loaded = trimesh.load(str(path), force="mesh")
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise ValueError(f"{path} contains no triangle mesh")
    return loaded


# ---------------------------------------------------------------------------
# Session logic (no UI; tests drive this directly)
# ---------------------------------------------------------------------------
class SceneSession:
    """Boxes, confirmed configurations and the open obstacle decision."""

    def __init__(self, args):
        self.args = args
        self.rng = np.random.default_rng(args.seed)
        self.self_checker = None
        self._load_robot(args.arm_config)
        self.boxes: list[gen.Box] = []   # manual + accepted automatic boxes
        self.pending: list[gen.Box] = []  # automatic obstacle awaiting accept/remove
        self.meshes: list[LoadedMesh] = []  # obstacles loaded from PLY files
        self.poses: list[np.ndarray] = []
        self.invalid: list[int] = []      # confirmed configurations now hitting a box
        self.phase = PHASE_EDIT
        self.last_solve = None
        self._temp = tempfile.TemporaryDirectory(prefix="interactive_arm_scene_")

    def _load_robot(self, arm_config):
        """Arm model, self-collision checker, link surfaces and reachable space."""
        arm_args = load_arm_config(arm_config)
        arm, self_checker = gen.build_arm(arm_args)
        self.arm_args, self.arm, self.self_checker = arm_args, arm, self_checker
        args = self.args
        self.surface = gen.LinkSurface(arm, args.link_surface_points, include_vertices=True)
        self.coarse = gen.LinkSurface(arm, args.coarse_surface_points, include_vertices=False)
        self.space = gen.build_reachable_space(arm, self_checker, self.coarse, self.rng, args)

    def close(self):
        self.self_checker.close()
        self._temp.cleanup()

    def _require(self, phase, action):
        if self.phase != phase:
            hint = (" (accept or skip the inter-config obstacle first)"
                    if self.phase == PHASE_OBSTACLE else "")
            raise RuntimeError(f"cannot {action} now{hint}")

    # -- boxes ---------------------------------------------------------------
    def default_box_center(self):
        return self.arm.base_translation + np.array([0.6, 0.0, 0.3])

    def add_box(self, center=None, size=(0.2, 0.2, 0.2)):
        self._require(PHASE_EDIT, "add boxes")
        box = gen.Box(
            center=np.asarray(self.default_box_center() if center is None else center, float),
            extents=np.asarray(size, float), rotation=np.eye(3),
            color=gen.random_color(self.rng))
        self.boxes.append(box)
        self._recheck()
        return len(self.boxes) - 1

    def add_table(self, center_xy=(0.8, 0.0), size_xy=(0.8, 1.2), top_height=0.0,
                  thickness=0.04, leg_width=0.05, floor_height=-0.75):
        """Table preset: a tabletop (upper surface at top_height) and four legs
        down to floor_height, as five ordinary editable boxes sharing a color."""
        self._require(PHASE_EDIT, "add a table")
        cx, cy = (float(v) for v in center_xy)
        sx, sy = (float(v) for v in size_xy)
        if sx <= 2 * leg_width or sy <= 2 * leg_width:
            raise ValueError("table top must be wider than two legs in x and y")
        if top_height - thickness <= floor_height:
            raise ValueError("table top must be above the floor")
        color = gen.random_color(self.rng)
        parts = [((cx, cy, top_height - 0.5 * thickness), (sx, sy, thickness))]
        leg_height = top_height - thickness - floor_height
        offset_x, offset_y = 0.5 * (sx - leg_width), 0.5 * (sy - leg_width)
        for dx in (-offset_x, offset_x):
            for dy in (-offset_y, offset_y):
                parts.append(((cx + dx, cy + dy, floor_height + 0.5 * leg_height),
                              (leg_width, leg_width, leg_height)))
        first = len(self.boxes)
        for center, size in parts:
            self.boxes.append(gen.Box(center=np.asarray(center, float),
                                      extents=np.asarray(size, float),
                                      rotation=np.eye(3), color=color.copy()))
        self._recheck()
        return list(range(first, len(self.boxes)))

    def update_box(self, index, center=None, size=None):
        self._require(PHASE_EDIT, "edit boxes")
        box = self.boxes[index]
        if size is not None:
            size = np.asarray(size, float)
            if np.any(size <= 0.0):
                raise ValueError("box size must be positive in every axis")
            box.extents = size
        if center is not None:
            box.center = np.asarray(center, float)
        self._recheck()

    def delete_box(self, index):
        self._require(PHASE_EDIT, "delete boxes")
        del self.boxes[index]
        self._recheck()

    def paint_textures(self):
        """Give every box and loaded mesh a fresh random texture (kept for the export)."""
        for item in self.boxes + self.pending + self.meshes:
            item.texture_seed = int(self.rng.integers(2 ** 31))

    # -- loaded meshes -------------------------------------------------------
    def load_mesh(self, path, offset=(0.0, 0.0, 0.0), name=None):
        """Add an obstacle mesh from a PLY (any trimesh format) file, kept in
        its file coordinates plus `offset`."""
        self._require(PHASE_EDIT, "load meshes")
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"mesh file not found: {path}")
        self.meshes.append(LoadedMesh(
            name=name or path.name, path=str(path), mesh=load_mesh_file(path),
            offset=np.asarray(offset, float)))
        self._recheck()
        return len(self.meshes) - 1

    def move_mesh(self, index, offset):
        self._require(PHASE_EDIT, "move meshes")
        self.meshes[index].offset = np.asarray(offset, float)
        self._recheck()

    def delete_mesh(self, index):
        self._require(PHASE_EDIT, "delete meshes")
        del self.meshes[index]
        self._recheck()

    # -- geometry checks -----------------------------------------------------
    def quick_hits(self, q, boxes):
        """Fast analytic check for live feedback: link-mesh surface samples and
        planning spheres against the boxes (no PyBullet)."""
        if not boxes and not self.meshes:
            return False
        points, tolerance = self.surface.points(self.arm, q)
        centers, radii = self.arm.sphere_centers(q), gen.sphere_radii(self.arm)
        if any(np.any(gen.obb_point_distance(box, points) <= tolerance) or
               np.any(gen.obb_point_distance(box, centers) < radii) for box in boxes):
            return True
        # Unsigned distance: a sphere wholly inside a mesh is left to the
        # authoritative PyBullet check at confirm/export time.
        return any(np.any(mesh.distances(points) <= tolerance) or
                   np.any(mesh.distances(centers) < radii) for mesh in self.meshes)

    def _recheck(self):
        boxes = self.boxes + self.pending
        self.invalid = [index for index, q in enumerate(self.poses)
                        if self.quick_hits(q, boxes)]

    def _write_mesh(self, boxes, name="check.ply"):
        """Collision mesh of the given boxes plus every loaded mesh."""
        path = Path(self._temp.name) / name
        objects = [gen.box_to_object(box, self.rng, "solid") for box in boxes]
        objects += [mesh.to_object("solid") for mesh in self.meshes]
        o3d.io.write_triangle_mesh(str(path), gen.build_combined_scene_mesh(objects))
        return path

    def config_failure(self, q, boxes=None):
        """Why q is not allowed (None when valid): limits, self-collision, boxes."""
        q = np.asarray(q, float)
        if np.any(q < self.arm.lower_limits - 1e-9) or np.any(q > self.arm.upper_limits + 1e-9):
            return "outside the joint limits"
        if self.self_checker.in_self_collision(self.arm.active_to_named(q)):
            return "self-collision"
        boxes = self.boxes + self.pending if boxes is None else boxes
        if boxes or self.meshes:
            mesh = self._write_mesh(boxes)
            if gen.mesh_collisions(self.arm, self.arm_args, [q], mesh):
                return "arm mesh touches an obstacle"
            if gen.sphere_collisions(self.arm, [q], mesh):
                return "a planning sphere touches an obstacle"
        return None

    # -- configurations ------------------------------------------------------
    def confirm_config(self, q):
        self._require(PHASE_EDIT, "confirm a configuration")
        failure = self.config_failure(q)
        if failure:
            return False, f"rejected: {failure}"
        self.poses.append(np.asarray(q, float).copy())
        self.last_solve = None
        if len(self.poses) >= 2:
            self.phase = PHASE_OBSTACLE
        return True, f"configuration {len(self.poses)} confirmed"

    def undo_config(self):
        if self.phase == PHASE_DONE or not self.poses:
            return False
        leg = len(self.poses) - 2
        self.poses.pop()
        self.pending = []
        self.boxes = [box for box in self.boxes if not (box.blocker and box.segment == leg)]
        self.phase = PHASE_EDIT
        self.last_solve = None
        self._recheck()
        return True

    # -- inter-configuration obstacle ----------------------------------------
    def generate_obstacle(self, attempts=20):
        """Auto blocker(s) for the last leg; returns (ok, message)."""
        self._require(PHASE_OBSTACLE, "generate an obstacle")
        self.pending = []
        self.last_solve = None
        leg = len(self.poses) - 2
        keep_points, keep_radii = gen.keep_out_zone(
            self.arm, self.surface, self.poses, self.args.free_margin)
        path_points = gen.straight_path_points(
            self.arm, self.coarse, self.poses[-2], self.poses[-1], self.args.path_samples)
        for _ in range(attempts):
            blockers = gen.place_segment_blockers(
                path_points, keep_points, keep_radii, self.rng, self.args, self.space,
                self.args.num_blockers)
            if blockers is None:
                continue
            for box in blockers:
                box.segment = leg
                box.color = gen.random_color(self.rng)
            # Same final gate as the generator: every confirmed pose stays valid.
            if all(self.config_failure(q, self.boxes + blockers) is None for q in self.poses):
                self.pending = blockers
                return True, f"generated {len(blockers)} obstacle box(es) for leg {leg}"
        return False, ("could not place an obstacle on this leg; lower --free-margin or "
                       "pick configurations further apart")

    def check_solvable(self, timeout=None):
        """Plan the last leg on the GT meshes (OMPL + hpp-fcl) with all boxes."""
        mesh = self._write_mesh(self.boxes + self.pending, "solve.ply")
        checker = MeshCollisionChecker(
            self.arm_args.urdf_path, mesh, base_pose=self.arm.base_pose_dict(),
            clearance=self.args.solve_clearance)
        timeout = self.args.solve_timeout if timeout is None else timeout
        try:
            _, _, _, legs = plan(checker, self.poses[-2:], timeout=timeout)
            self.last_solve = {"solved": True, "seconds": legs[0]["solve_seconds"]}
        except (RuntimeError, ValueError) as exc:
            self.last_solve = {"solved": False, "message": str(exc)}
        return self.last_solve

    def accept_obstacle(self):
        self._require(PHASE_OBSTACLE, "accept an obstacle")
        self.boxes += self.pending
        self.pending = []
        self.phase = PHASE_EDIT
        self._recheck()

    def skip_obstacle(self):
        """'No' to the obstacle, or 'Remove obstacle' after generating one."""
        self._require(PHASE_OBSTACLE, "skip the obstacle")
        self.pending = []
        self.last_solve = None
        self.phase = PHASE_EDIT

    # -- export --------------------------------------------------------------
    def export(self):
        self._require(PHASE_EDIT, "export")
        if len(self.poses) < 2:
            raise RuntimeError("confirm at least two configurations before exporting")
        if not self.boxes and not self.meshes:
            raise RuntimeError("the scene has no obstacles")
        failures = {index + 1: self.config_failure(q) for index, q in enumerate(self.poses)}
        failures = {index: reason for index, reason in failures.items() if reason}
        if failures:
            raise RuntimeError(f"configurations collide with obstacles: {failures}; edit the "
                               "scene or undo those configurations")
        # Unpainted boxes get a texture now; loaded meshes keep their own
        # vertex colors unless painted (or they have none).
        for item in self.boxes + [m for m in self.meshes if not m.has_colors()]:
            if item.texture_seed is None:
                item.texture_seed = int(self.rng.integers(2 ** 31))
        edge = self.args.texture_edge
        objects = [gen.box_to_object(box, self.rng, self.args.color_mode, texture_edge=edge)
                   for box in self.boxes]
        objects += [mesh.to_object(self.args.color_mode, texture_edge=edge)
                    for mesh in self.meshes]
        result = gen.export_scene(
            self.arm, self.arm_args, self.poses, self.boxes, objects, self.args,
            extra_info={"meshes": [mesh.to_dict() for mesh in self.meshes]})
        self.phase = PHASE_DONE
        gen.print_targets(self.poses, self.arm.joint_names)
        return result


def _o3d_to_trimesh(mesh):
    colors = (255 * np.asarray(mesh.vertex_colors)).astype(np.uint8)
    return trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles),
                           vertex_colors=colors, process=False)


def box_display_mesh(box, rng, texture_edge=None):
    """Box mesh for Viser in the box frame: textured if painted, else solid."""
    mode = "texture" if box.texture_seed is not None else "solid"
    mesh, _ = gen.box_mesh_local(box, rng, mode, texture_edge)
    return _o3d_to_trimesh(mesh)


def mesh_display(loaded: LoadedMesh, texture_edge=None):
    """Loaded mesh for Viser in its file frame (the offset is the node position)."""
    offset = loaded.offset
    loaded.offset = np.zeros(3)
    try:
        return _o3d_to_trimesh(loaded.to_o3d("texture", texture_edge))
    finally:
        loaded.offset = offset


# ---------------------------------------------------------------------------
# Viser UI
# ---------------------------------------------------------------------------
class InteractiveSceneEditor:
    def __init__(self, session: SceneSession, host="0.0.0.0", port=7007):
        import viser

        self.session = session
        self.arm = session.arm
        self.server = viser.ViserServer(host=host, port=int(port), label="Arm scene editor")
        self.server.scene.set_up_direction("+z")
        self._lock = threading.RLock()
        self._finished = threading.Event()
        self.box_handles = []
        self.pending_handles = []
        self.mesh_handles = []
        self.ghost_handles = []
        self.gizmo = None
        self.mesh_gizmo = None
        self.selected = None
        self.selected_mesh = None
        self.robot_handles = []
        self._syncing = False

        self._add_ground()
        self._add_robot()
        self._add_controls()
        self._refresh()

    # -- scene ---------------------------------------------------------------
    def _add_ground(self):
        base = self.arm.base_translation
        self.server.scene.add_grid("/grid", width=4.0, height=4.0, cell_size=0.1,
                                   section_size=0.5, position=(base[0], base[1], base[2]))
        self.server.scene.add_frame("/origin", axes_length=0.3, axes_radius=0.008)

        @self.server.on_client_connect
        def _(client):
            with client.atomic():
                client.camera.up_direction = np.array([0.0, 0.0, 1.0])
                client.camera.look_at = base + np.array([0.0, 0.0, 0.4])
                client.camera.position = base + np.array([2.4, -2.4, 1.8])

    def _base_matrix(self):
        matrix = np.eye(4)
        matrix[:3, :3] = self.arm.base_rotation
        matrix[:3, 3] = self.arm.base_translation
        return matrix

    def _posed_visuals(self, q):
        self.arm.urdf.update_cfg({**{str(k): float(v) for k, v in self.arm.locked_joints.items()},
                                  **self.arm.active_to_named(q)})
        for node in self.arm.urdf.scene.graph.nodes_geometry:
            local, geometry = self.arm.urdf.scene.graph.get(node)
            yield node, self.arm.urdf.scene.geometry[geometry], self._base_matrix() @ np.asarray(local)

    def _add_robot(self):
        for handle in self.robot_handles:
            handle.remove()
        self.robot_handles = []
        for index, (_, mesh, transform) in enumerate(self._posed_visuals(self.arm.nominal)):
            self.robot_handles.append(self.server.scene.add_mesh_trimesh(
                f"/robot/visual_{index}", mesh,
                wxyz=_rotation_to_wxyz(transform[:3, :3]), position=transform[:3, 3]))

    def _update_robot(self, q):
        for handle, (_, _, transform) in zip(self.robot_handles, self._posed_visuals(q)):
            handle.wxyz = _rotation_to_wxyz(transform[:3, :3])
            handle.position = transform[:3, 3]

    def _draw_ghosts(self):
        for handle in self.ghost_handles:
            handle.remove()
        self.ghost_handles = []
        for index, q in enumerate(self.session.poses):
            color = ((235, 50, 50) if index in self.session.invalid else
                     (40, 200, 70) if index == 0 else (60, 110, 240))
            for part, (_, mesh, transform) in enumerate(self._posed_visuals(q)):
                world = mesh.copy()
                world.apply_transform(transform)
                self.ghost_handles.append(self.server.scene.add_mesh_simple(
                    f"/ghosts/{index}/{part}", vertices=np.asarray(world.vertices, np.float32),
                    faces=np.asarray(world.faces, np.uint32), color=color, opacity=0.3))
            self.ghost_handles.append(self.server.scene.add_label(
                f"/ghosts/{index}/label", f"q{index + 1}",
                position=self.arm.frame_pose(q)[0] + np.array([0.0, 0.0, 0.08])))
        self._update_robot(self._slider_q())

    def _add_box_handle(self, name, box, opacity=None, clickable_index=None):
        if box.texture_seed is not None:
            handle = self.server.scene.add_mesh_trimesh(
                name, box_display_mesh(box, self.session.rng, self.session.args.texture_edge),
                position=box.center)
        else:
            color = (250, 60, 60) if box.color is None else tuple(int(255 * c) for c in box.color)
            handle = self.server.scene.add_box(
                name, color=color, dimensions=(1.0, 1.0, 1.0), scale=tuple(box.extents),
                position=box.center, opacity=opacity)
        if clickable_index is not None:
            def _select(_event, index=clickable_index):
                with self._lock:
                    if self.session.phase == PHASE_EDIT:
                        self._select(index)
            handle.on_click(_select)
        return handle

    def _draw_boxes(self):
        for handle in self.box_handles + self.pending_handles:
            handle.remove()
        self.box_handles = [
            self._add_box_handle(f"/boxes/{index}", box, clickable_index=index)
            for index, box in enumerate(self.session.boxes)]
        self.pending_handles = [
            self._add_box_handle(f"/pending/{index}", box, opacity=0.6)
            for index, box in enumerate(self.session.pending)]

    def _redraw_box(self, index):
        self.box_handles[index].remove()
        self.box_handles[index] = self._add_box_handle(
            f"/boxes/{index}", self.session.boxes[index], clickable_index=index)

    def _draw_meshes(self):
        for handle in self.mesh_handles:
            handle.remove()
        self.mesh_handles = []
        for index, loaded in enumerate(self.session.meshes):
            handle = self.server.scene.add_mesh_trimesh(
                f"/meshes/{index}", mesh_display(loaded, self.session.args.texture_edge),
                position=loaded.offset)

            def _pick(_event, index=index):
                with self._lock:
                    if self.session.phase == PHASE_EDIT:
                        self._select_mesh(index)

            handle.on_click(_pick)
            self.mesh_handles.append(handle)

    def _select_mesh(self, index):
        self.selected_mesh = index
        if self.mesh_gizmo is not None:
            self.mesh_gizmo.remove()
            self.mesh_gizmo = None
        names = [f"{i}: {m.name}" for i, m in enumerate(self.session.meshes)]
        self.mesh_dropdown.options = names or ["(none)"]
        if index is None or index >= len(self.session.meshes):
            self.selected_mesh = None
            self._refresh()
            return
        loaded = self.session.meshes[index]
        self.mesh_dropdown.value = names[index]
        self._syncing = True
        self.offset_input.value = tuple(float(v) for v in loaded.offset)
        self._syncing = False
        # The gizmo sits at the mesh's bounding-box center; dragging it shifts the offset.
        anchor = np.asarray(loaded.mesh.bounds).mean(axis=0)
        self.mesh_gizmo = self.server.scene.add_transform_controls(
            "/mesh_gizmo", scale=0.3, disable_rotations=True, position=anchor + loaded.offset)

        @self.mesh_gizmo.on_update
        def _(_event):
            with self._lock:
                if self.selected_mesh is None or self.session.phase != PHASE_EDIT:
                    return
                offset = np.asarray(self.mesh_gizmo.position, float) - anchor
                self.session.move_mesh(self.selected_mesh, offset)
                self.mesh_handles[self.selected_mesh].position = offset
                self._syncing = True
                self.offset_input.value = tuple(float(v) for v in offset)
                self._syncing = False
                self._after_box_change()

        self._refresh()

    # -- selection / gizmo ---------------------------------------------------
    def _select(self, index):
        self.selected = index
        if self.gizmo is not None:
            self.gizmo.remove()
            self.gizmo = None
        names = [f"box {i}" for i in range(len(self.session.boxes))]
        self.box_dropdown.options = names or ["(none)"]
        if index is None or index >= len(self.session.boxes):
            self.selected = None
            self._refresh()
            return
        box = self.session.boxes[index]
        self.box_dropdown.value = names[index]
        self._syncing = True
        self.center_input.value = tuple(float(v) for v in box.center)
        self.size_input.value = tuple(float(v) for v in box.extents)
        self._syncing = False
        self.gizmo = self.server.scene.add_transform_controls(
            "/gizmo", scale=0.3, disable_rotations=True, position=box.center)

        @self.gizmo.on_update
        def _(_event):
            with self._lock:
                if self.selected is None or self.session.phase != PHASE_EDIT:
                    return
                center = np.asarray(self.gizmo.position, float)
                self.session.update_box(self.selected, center=center)
                self.box_handles[self.selected].position = center
                self._syncing = True
                self.center_input.value = tuple(float(v) for v in center)
                self._syncing = False
                self._after_box_change()

        self._refresh()

    def _after_box_change(self):
        """Re-color confirmed configurations if their validity changed."""
        shown = getattr(self, "_shown_invalid", [])
        if self.session.invalid != shown:
            self._shown_invalid = list(self.session.invalid)
            self._draw_ghosts()
        if self.session.invalid:
            self._status("configuration(s) "
                         f"{[i + 1 for i in self.session.invalid]} now hit a box (red); "
                         "move the box or undo them before exporting")
        else:
            self._refresh()

    # -- GUI -----------------------------------------------------------------
    def _slider_q(self):
        return np.asarray([self.sliders[name].value for name in self.arm.joint_names])

    def _add_controls(self):
        gui = self.server.gui
        gui.set_panel_label("Arm scene editor")
        self.step_md = gui.add_markdown("")
        self.status_md = gui.add_markdown("")

        with gui.add_folder("Boxes"):
            self.add_box_button = gui.add_button("Add box", color="green")
            self.box_dropdown = gui.add_dropdown("Selected", options=["(none)"])
            self.center_input = gui.add_vector3("Center (m)", initial_value=(0.0, 0.0, 0.0), step=0.01)
            self.size_input = gui.add_vector3("Size (m)", initial_value=(0.2, 0.2, 0.2),
                                              min=(0.01, 0.01, 0.01), step=0.01)
            self.delete_box_button = gui.add_button("Delete box")
            self.paint_button = gui.add_button("Paint random textures", color="violet")

        with gui.add_folder("PLY mesh"):
            self.ply_path = gui.add_text("PLY path", initial_value="")
            self.load_ply_button = gui.add_button("Load PLY", color="green")
            self.upload_ply = gui.add_upload_button("Upload PLY", mime_type=".ply,.obj,.stl,.glb")
            self.mesh_dropdown = gui.add_dropdown("Selected mesh", options=["(none)"])
            self.offset_input = gui.add_vector3("Offset (m)", initial_value=(0.0, 0.0, 0.0), step=0.01)
            self.delete_mesh_button = gui.add_button("Delete mesh")

        with gui.add_folder("Table preset"):
            self.table_center = gui.add_vector2("Center xy (m)", initial_value=(0.8, 0.0), step=0.01)
            self.table_size = gui.add_vector2("Top size xy (m)", initial_value=(0.8, 1.2),
                                              min=(0.2, 0.2), step=0.01)
            self.table_height = gui.add_number("Top height (m)", initial_value=0.0, step=0.01)
            self.table_button = gui.add_button("Add table", color="green")

        self.config_folder = gui.add_folder("Configuration")
        self.joints_folder = None
        self._add_sliders()
        with self.config_folder:
            self.confirm_button = gui.add_button("Confirm configuration", color="green",
                                                 order=1.0)
            self.undo_button = gui.add_button("Undo last configuration", order=2.0)

        with gui.add_folder("Inter-config obstacle"):
            self.obstacle_md = gui.add_markdown("")
            self.generate_button = gui.add_button("Generate obstacle", color="green")
            self.accept_button = gui.add_button("Accept", color="blue")
            self.skip_button = gui.add_button("Skip / remove obstacle")

        self.finish_button = gui.add_button("Finish & export", color="red")
        self._wire_callbacks()

    def _add_sliders(self):
        """One slider per active joint of the current robot (rebuilt on switch)."""
        if self.joints_folder is not None:
            self.joints_folder.remove()
        gui = self.server.gui
        self.sliders = {}
        with self.config_folder:
            self.joints_folder = gui.add_folder("Joints", order=0.0)
        with self.joints_folder:
            for index, spec in enumerate(self.arm.joints):
                slider = gui.add_slider(
                    spec.name, min=float(spec.lower), max=float(spec.upper),
                    step=max((spec.upper - spec.lower) / 1000.0, 1e-3),
                    initial_value=float(self.arm.nominal[index]))
                slider.on_update(lambda _event: self._update_robot(self._slider_q()))
                self.sliders[spec.name] = slider

    def _wire_callbacks(self):
        session = self.session

        @self.add_box_button.on_click
        def _(_event):
            with self._lock:
                index = session.add_box()
                self._draw_boxes()
                self._select(index)
                self._after_box_change()

        @self.box_dropdown.on_update
        def _(_event):
            with self._lock:
                value = self.box_dropdown.value
                if value.startswith("box ") and session.phase == PHASE_EDIT:
                    index = int(value.split()[1])
                    if index != self.selected:
                        self._select(index)

        def _edit(_event):
            with self._lock:
                if self._syncing or self.selected is None or session.phase != PHASE_EDIT:
                    return
                old_size = session.boxes[self.selected].extents.copy()
                try:
                    session.update_box(self.selected, center=self.center_input.value,
                                       size=self.size_input.value)
                except ValueError as exc:
                    self._status(str(exc))
                    return
                box = session.boxes[self.selected]
                if box.texture_seed is not None and not np.allclose(old_size, box.extents):
                    self._redraw_box(self.selected)  # textured mesh has baked size
                else:
                    self.box_handles[self.selected].position = box.center
                    if box.texture_seed is None:
                        self.box_handles[self.selected].scale = tuple(box.extents)
                if self.gizmo is not None:
                    self.gizmo.position = box.center
                self._after_box_change()

        self.center_input.on_update(_edit)
        self.size_input.on_update(_edit)

        @self.delete_box_button.on_click
        def _(_event):
            with self._lock:
                if self.selected is not None:
                    session.delete_box(self.selected)
                    self._draw_boxes()
                    self._select(None)
                    self._after_box_change()

        def _loaded(index, source):
            self._draw_meshes()
            self._select_mesh(index)
            loaded = session.meshes[index]
            self._status(f"Loaded {source} ({len(loaded.mesh.faces)} triangles) in its file "
                         "coordinates; drag the gizmo or edit Offset to move it.")
            self._after_box_change()

        @self.load_ply_button.on_click
        def _(_event):
            with self._lock:
                try:
                    index = session.load_mesh(self.ply_path.value.strip())
                except (ValueError, RuntimeError) as exc:
                    self._status(f"Cannot load mesh: {exc}")
                    return
                _loaded(index, self.ply_path.value.strip())

        @self.upload_ply.on_upload
        def _(_event):
            with self._lock:
                upload = self.upload_ply.value
                target = Path(session._temp.name) / "uploads" / Path(upload.name).name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(upload.content)
                try:
                    index = session.load_mesh(target, name=upload.name)
                except (ValueError, RuntimeError) as exc:
                    self._status(f"Cannot load mesh: {exc}")
                    return
                _loaded(index, upload.name)

        @self.mesh_dropdown.on_update
        def _(_event):
            with self._lock:
                value = self.mesh_dropdown.value
                if value != "(none)" and session.phase == PHASE_EDIT:
                    index = int(value.split(":")[0])
                    if index != self.selected_mesh:
                        self._select_mesh(index)

        @self.offset_input.on_update
        def _(_event):
            with self._lock:
                if self._syncing or self.selected_mesh is None or session.phase != PHASE_EDIT:
                    return
                offset = np.asarray(self.offset_input.value, float)
                session.move_mesh(self.selected_mesh, offset)
                self.mesh_handles[self.selected_mesh].position = offset
                if self.mesh_gizmo is not None:
                    anchor = np.asarray(session.meshes[self.selected_mesh].mesh.bounds).mean(axis=0)
                    self.mesh_gizmo.position = anchor + offset
                self._after_box_change()

        @self.delete_mesh_button.on_click
        def _(_event):
            with self._lock:
                if self.selected_mesh is not None:
                    session.delete_mesh(self.selected_mesh)
                    self._draw_meshes()
                    self._select_mesh(None)
                    self._after_box_change()

        @self.table_button.on_click
        def _(_event):
            with self._lock:
                try:
                    indices = session.add_table(
                        center_xy=self.table_center.value, size_xy=self.table_size.value,
                        top_height=float(self.table_height.value))
                except ValueError as exc:
                    self._status(str(exc))
                    return
                self._draw_boxes()
                self._select(indices[0])
                self._status(f"Added a table as boxes {indices[0]}–{indices[-1]} (top + 4 legs); "
                             "each part stays editable.")
                self._after_box_change()

        @self.paint_button.on_click
        def _(_event):
            with self._lock:
                session.paint_textures()
                self._draw_boxes()
                self._draw_meshes()
                self._status("Painted every box and mesh with a random texture; the export "
                             "uses these textures. Press again to re-roll.")

        @self.confirm_button.on_click
        def _(_event):
            with self._lock:
                self._status("Checking configuration…")
                ok, message = session.confirm_config(self._slider_q())
                self._draw_ghosts()
                self._status(message if ok else f"Configuration {message}")

        @self.undo_button.on_click
        def _(_event):
            with self._lock:
                if session.undo_config():
                    self._draw_boxes()
                    self._select(None)
                    self._draw_ghosts()
                    self._status("Removed the last configuration (and its leg's obstacles).")

        @self.generate_button.on_click
        def _(_event):
            with self._lock:
                self._status("Generating obstacle…")
                ok, message = session.generate_obstacle()
                self._draw_boxes()
                if not ok:
                    self._status(message)
                    return
                self._status(f"{message}. Checking solvability (≤ {session.args.solve_timeout:g} s)…")
                result = session.check_solvable()
                self._status(
                    f"{message}. Leg solvable: planned in {result['seconds']:.2f} s."
                    if result["solved"] else
                    f"{message}. WARNING: not solved — {result['message']}. "
                    "Regenerate or remove it.")

        @self.accept_button.on_click
        def _(_event):
            with self._lock:
                if session.pending:
                    session.accept_obstacle()
                    self._draw_boxes()
                    self._select(None)
                    self._status("Obstacle accepted.")

        @self.skip_button.on_click
        def _(_event):
            with self._lock:
                session.skip_obstacle()
                self._draw_boxes()
                self._status("No obstacle for this leg.")

        @self.finish_button.on_click
        def _(_event):
            with self._lock:
                try:
                    self._status("Exporting (rendering can take a while)…")
                    output_dir, _, _ = session.export()
                except RuntimeError as exc:
                    self._status(f"Cannot export: {exc}")
                    return
                except Exception as exc:  # e.g. COLMAP failure; keep editing possible
                    session.phase = PHASE_EDIT
                    self._status(f"Export failed: {type(exc).__name__}: {exc}. The mesh and "
                                 "YAML files may already be written; adjust the scene and "
                                 "press Finish & export again.")
                    return
                self._status(f"Exported to {output_dir}. You can close this tab.")
                self._finished.set()

    # -- state display -------------------------------------------------------
    def _status(self, message):
        self.status_md.content = f"**Status:** {message}"
        self._refresh()

    def _refresh(self):
        session = self.session
        phase = session.phase
        count = len(session.poses)
        if phase == PHASE_OBSTACLE:
            step = (f"**Obstacle between configurations {count - 1} and {count}?** "
                    "Generate one or skip.")
        elif phase == PHASE_DONE:
            step = "**Done.**"
        else:
            step = ("Edit boxes and set configuration "
                    f"{count + 1} with the sliders, then confirm it."
                    + (" Or *Finish & export*." if count >= 2 else ""))
        self.step_md.content = step
        editing, deciding = phase == PHASE_EDIT, phase == PHASE_OBSTACLE
        for control in (self.add_box_button, self.box_dropdown, self.center_input,
                        self.size_input, self.paint_button, self.table_center,
                        self.table_size, self.table_height, self.table_button,
                        self.ply_path, self.load_ply_button,
                        self.mesh_dropdown, self.offset_input):
            control.disabled = not editing
        self.paint_button.disabled = not editing or not (session.boxes or session.meshes)
        self.delete_mesh_button.disabled = not editing or self.selected_mesh is None
        self.delete_box_button.disabled = not editing or self.selected is None
        for slider in self.sliders.values():
            slider.disabled = not editing
        self.confirm_button.disabled = not editing
        self.undo_button.disabled = not session.poses or phase == PHASE_DONE
        self.generate_button.disabled = not deciding
        self.accept_button.disabled = not (deciding and session.pending)
        self.skip_button.disabled = not deciding
        self.finish_button.disabled = not (editing and count >= 2)
        self.generate_button.label = "Regenerate obstacle" if session.pending else "Generate obstacle"
        self.obstacle_md.content = (
            "" if not deciding else
            "Pending obstacle shown semi-transparent." if session.pending else
            "Generate an obstacle on the straight path, or skip.")

    def run(self):
        print("[Interactive] editor ready at http://localhost:"
              f"{self.server.get_port()} (Ctrl+C to abort)")
        try:
            while not self._finished.wait(timeout=0.25):
                pass
        finally:
            self.server.stop()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arm-config", type=Path, default=DEFAULT_ARM_CONFIG,
                        help="Arm config YAML (default: cfg/arm/robot_arm_shelf.yaml).")
    parser.add_argument("--port", type=int, default=7007)
    parser.add_argument("--free-margin", type=float, default=0.05,
                        help="Clearance (m) auto obstacles keep from every confirmed configuration.")
    parser.add_argument("--num-blockers", type=int, default=1,
                        help="Boxes per auto-generated inter-config obstacle.")
    parser.add_argument("--box-size-min", type=float, default=0.1,
                        help="Auto obstacle edge length range (m).")
    parser.add_argument("--box-size-max", type=float, default=0.3)
    parser.add_argument("--solve-timeout", type=float, default=10.0,
                        help="GT-planner timeout (s) for the solvability check.")
    parser.add_argument("--solve-clearance", type=float, default=0.002,
                        help="Robot-scene margin (m) of the GT solvability check.")
    parser.add_argument("--link-surface-points", type=int, default=2000)
    parser.add_argument("--coarse-surface-points", type=int, default=200)
    parser.add_argument("--reachable-samples", type=int, default=3000)
    parser.add_argument("--reachable-resolution", type=float, default=0.05)
    parser.add_argument("--path-samples", type=int, default=64)
    parser.add_argument("--blocker-t-min", type=float, default=0.25)
    parser.add_argument("--blocker-t-max", type=float, default=0.75)
    parser.add_argument("--max-box-attempts", type=int, default=500)
    parser.add_argument("--allow-below-base", action="store_true",
                        help="Let the reachable-space map include poses below the base.")
    parser.add_argument("--below-base-tolerance", type=float, default=0.05)
    parser.add_argument("--ply", type=Path, nargs="*", default=[],
                        help="Obstacle mesh file(s) to load at start (file coordinates).")
    parser.add_argument("--texture-edge", type=float, default=0.01,
                        help="Exported textures: subdivide surfaces to this edge length (m) "
                             "so the random pattern is sharp enough for COLMAP features.")
    parser.add_argument("--camera-min-radius", type=float, default=2.0,
                        help="Minimum render-camera distance (m) from the scene center.")
    parser.add_argument("--color-mode", choices=("texture", "solid"), default="texture",
                        help="Exported box appearance: texture (as painted in the editor) or "
                             "the editor's solid colors.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("script/interactive_scene"))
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
    args = parser.parse_args(argv)
    if not 0.0 < args.box_size_min <= args.box_size_max:
        parser.error("need 0 < --box-size-min <= --box-size-max")
    # Settings the shared generator helpers expect.
    args.axis_aligned = True
    args.max_tilt_deg = 0.0
    args.region_min = args.region_max = None
    if args.seed is None:
        args.seed = int(np.random.SeedSequence().entropy % (2 ** 32))
    return args


def main(argv=None):
    args = parse_args(argv)
    if not args.skip_render:
        args.colmap_executable = gen.check_colmap(args.colmap_executable)
    print(f"[Interactive] seed={args.seed}; mapping the arm's reachable space…")
    session = SceneSession(args)
    try:
        for path in args.ply:
            session.load_mesh(path)
        editor = InteractiveSceneEditor(session, port=args.port)
        if session.meshes:
            editor._draw_meshes()
            editor._select_mesh(None)
        editor.run()
    finally:
        session.close()


if __name__ == "__main__":
    main()
