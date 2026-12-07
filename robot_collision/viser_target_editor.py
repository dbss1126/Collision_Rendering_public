"""Viser-based interactive joint-target collection for arm planning."""

from __future__ import annotations

import copy
import math
import threading
from pathlib import Path

import numpy as np
import trimesh
import viser


_AXIS_COLORS = np.array(
    ((230, 65, 65), (60, 190, 85), (65, 110, 235)), dtype=np.uint8
)


class InteractiveTargetSession:
    """Small testable state machine behind the Viser controls."""

    def __init__(self, arm, validity, scene_checker=None):
        self.arm = arm
        self.validity = validity
        self.scene_checker = scene_checker
        self.targets: list[np.ndarray] = []
        self.last_failure = None

    @property
    def can_plan(self) -> bool:
        return len(self.targets) >= 2

    def add(self, configuration) -> bool:
        q = np.asarray(configuration, dtype=np.float64).reshape(self.arm.dof)
        if not self.validity.is_valid(q):
            self.last_failure = copy.deepcopy(self.validity.last_failure)
            return False
        if self.scene_checker is not None:
            failure = self.scene_checker.failure(self.arm.active_to_named(q))
            if failure is not None:
                self.last_failure = copy.deepcopy(failure)
                return False
        self.targets.append(q.copy())
        self.last_failure = None
        return True

    def undo(self) -> np.ndarray | None:
        self.last_failure = None
        return None if not self.targets else self.targets.pop()

    def clear(self) -> None:
        self.targets.clear()
        self.last_failure = None

    def result(self) -> tuple[list[np.ndarray], list[dict]]:
        if not self.can_plan:
            raise ValueError("Interactive planning requires at least two targets.")
        targets = [target.copy() for target in self.targets]
        infos = [
            {
                "kind": "joint",
                "source": "interactive",
                "joint_angles": self.arm.active_to_named(target),
            }
            for target in targets
        ]
        return targets, infos


def _nice_tick_spacing(extent: float, target_ticks: int = 8) -> float:
    if not np.isfinite(extent) or extent <= 0.0:
        return 1.0
    raw = extent / max(1, int(target_ticks))
    magnitude = 10.0 ** math.floor(math.log10(raw))
    normalized = raw / magnitude
    step = next(
        value for value in (1.0, 2.0, 5.0, 10.0) if value >= normalized
    )
    return float(step * magnitude)


def _format_tick(value: float, spacing: float) -> str:
    if abs(value) < spacing * 1e-7:
        value = 0.0
    decimals = max(0, -math.floor(math.log10(spacing))) if spacing < 1.0 else 0
    return f"{value:.{min(decimals + 1, 6)}f}".rstrip("0").rstrip(".")


def _rotation_to_wxyz(rotation: np.ndarray) -> np.ndarray:
    matrix = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (matrix[2, 1] - matrix[1, 2]) / scale
        y = (matrix[0, 2] - matrix[2, 0]) / scale
        z = (matrix[1, 0] - matrix[0, 1]) / scale
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        w = (matrix[2, 1] - matrix[1, 2]) / scale
        x = 0.25 * scale
        y = (matrix[0, 1] + matrix[1, 0]) / scale
        z = (matrix[0, 2] + matrix[2, 0]) / scale
    elif matrix[1, 1] > matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        w = (matrix[0, 2] - matrix[2, 0]) / scale
        x = (matrix[0, 1] + matrix[1, 0]) / scale
        y = 0.25 * scale
        z = (matrix[1, 2] + matrix[2, 1]) / scale
    else:
        scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        w = (matrix[1, 0] - matrix[0, 1]) / scale
        x = (matrix[0, 2] + matrix[2, 0]) / scale
        y = (matrix[1, 2] + matrix[2, 1]) / scale
        z = 0.25 * scale
    quaternion = np.array([w, x, y, z], dtype=np.float64)
    return quaternion / np.linalg.norm(quaternion)


def _pose_matrix(position, quaternion_xyzw) -> np.ndarray:
    x, y, z, w = np.asarray(quaternion_xyzw, dtype=np.float64)
    norm = np.linalg.norm([x, y, z, w])
    if norm <= 1e-12:
        raise ValueError("world mesh quaternion must have nonzero norm")
    x, y, z, w = np.array([x, y, z, w]) / norm
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y],
    ])
    matrix[:3, 3] = np.asarray(position, dtype=np.float64)
    return matrix


def _load_world_mesh(path: str | Path) -> trimesh.Trimesh:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Interactive target world mesh not found: {path}")
    loaded = trimesh.load(path, force="scene", process=False)
    mesh = loaded.dump(concatenate=True) if isinstance(loaded, trimesh.Scene) else loaded
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0:
        raise ValueError(f"Interactive target world mesh is empty or unsupported: {path}")
    return mesh


class ViserTargetEditor:
    def __init__(
        self,
        arm,
        validity,
        *,
        scene_checker,
        world_mesh_path,
        world_mesh_pose,
        host="0.0.0.0",
        port=7007,
    ):
        if not world_mesh_path:
            raise FileNotFoundError(
                "Interactive target selection requires visualization.mesh_path, "
                "simulation.world_mesh_path, or <dataset>/scene_mesh.ply."
            )
        self.arm = arm
        self.session = InteractiveTargetSession(
            arm, validity, scene_checker=scene_checker)
        self.world_mesh = _load_world_mesh(world_mesh_path)
        self.world_pose = _pose_matrix(
            world_mesh_pose["position"], world_mesh_pose["quaternion_xyzw"]
        )
        self.server = viser.ViserServer(
            host=str(host), port=int(port), label="Arm target selection"
        )
        self.server.scene.set_up_direction("+z")
        self.robot_handles: list[tuple[str, object]] = []
        self.collision_sphere_handles: list[object] = []
        self.joint_sliders: dict[str, object] = {}
        self._lock = threading.RLock()
        self._finished = threading.Event()
        self._accepted = False
        self.rejection_marker = None

        self.bounds = self._compute_scene_bounds()
        self._add_world()
        self._add_robot()
        self._add_collision_spheres()
        self._add_grid_and_ticks()
        self._add_controls()
        self._configure_clients()

    def _base_matrix(self) -> np.ndarray:
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = self.arm.base_rotation
        matrix[:3, 3] = self.arm.base_translation
        return matrix

    def _compute_scene_bounds(self) -> np.ndarray:
        world = self.world_mesh.copy()
        world.apply_transform(self.world_pose)
        bounds = [np.asarray(world.bounds, dtype=np.float64)]
        reach = max(float(self.arm.estimate_reach()), 1e-3)
        base = np.asarray(self.arm.base_translation, dtype=np.float64)
        bounds.append(np.stack([base - reach, base + reach]))
        return np.stack([
            np.min([item[0] for item in bounds], axis=0),
            np.max([item[1] for item in bounds], axis=0),
        ])

    def _add_world(self) -> None:
        self.server.scene.add_mesh_trimesh(
            "/world/mesh",
            self.world_mesh,
            wxyz=_rotation_to_wxyz(self.world_pose[:3, :3]),
            position=self.world_pose[:3, 3],
        )

    def _yourdf_configuration(self, active) -> dict[str, float]:
        return {
            **{str(name): float(value)
               for name, value in self.arm.locked_joints.items()},
            **self.arm.active_to_named(active),
        }

    def _robot_world_transform(self, node_name: str) -> tuple[np.ndarray, str]:
        local, geometry_name = self.arm.urdf.scene.graph.get(node_name)
        return self._base_matrix() @ np.asarray(local), geometry_name

    def _add_robot(self) -> None:
        self.arm.urdf.update_cfg(self._yourdf_configuration(self.arm.nominal))
        for index, node_name in enumerate(self.arm.urdf.scene.graph.nodes_geometry):
            transform, geometry_name = self._robot_world_transform(node_name)
            mesh = self.arm.urdf.scene.geometry[geometry_name]
            handle = self.server.scene.add_mesh_trimesh(
                f"/robot/visual_{index}",
                mesh,
                wxyz=_rotation_to_wxyz(transform[:3, :3]),
                position=transform[:3, 3],
            )
            self.robot_handles.append((node_name, handle))

    def _add_collision_spheres(self) -> None:
        centers = self.arm.sphere_centers(self.arm.nominal)
        for index, (sphere, center) in enumerate(zip(self.arm.spheres, centers)):
            handle = self.server.scene.add_icosphere(
                f"/collision/spheres/{index:04d}",
                radius=float(sphere.radius),
                color=(35, 125, 245),
                subdivisions=1,
                opacity=0.18,
                side="double",
                cast_shadow=False,
                receive_shadow=False,
                position=np.asarray(center, dtype=np.float64),
            )
            self.collision_sphere_handles.append(handle)

    def _current_configuration(self) -> np.ndarray:
        return np.asarray(
            [self.joint_sliders[name].value for name in self.arm.joint_names],
            dtype=np.float64,
        )

    def _update_robot(self, configuration=None) -> None:
        with self._lock:
            self._remove_rejection_marker()
            q = self._current_configuration() if configuration is None else np.asarray(
                configuration, dtype=np.float64
            )
            self.arm.urdf.update_cfg(self._yourdf_configuration(q))
            for node_name, handle in self.robot_handles:
                transform, _ = self._robot_world_transform(node_name)
                handle.wxyz = _rotation_to_wxyz(transform[:3, :3])
                handle.position = transform[:3, 3]
            centers = self.arm.sphere_centers(q)
            for handle, center in zip(self.collision_sphere_handles, centers):
                handle.position = np.asarray(center, dtype=np.float64)

    def _remove_rejection_marker(self) -> None:
        if self.rejection_marker is not None:
            self.rejection_marker.remove()
            self.rejection_marker = None

    def _show_rejection_marker(self, failure) -> None:
        self._remove_rejection_marker()
        if not failure:
            return
        if failure.get("type") == "environment":
            center = failure.get("center")
            radius = failure.get("radius")
        elif failure.get("type") == "scene_mesh":
            center = failure.get("contact_position")
            radius = max(0.01, 0.008 * float(np.ptp(self.bounds, axis=0).max()))
        else:
            return
        if center is None or radius is None:
            return
        self.rejection_marker = self.server.scene.add_icosphere(
            "/collision/rejected_sphere",
            radius=float(radius),
            color=(245, 40, 40),
            opacity=0.45,
            wireframe=True,
            position=np.asarray(center, dtype=np.float64),
        )

    @staticmethod
    def _failure_message(failure) -> str:
        if not failure:
            return "configuration is invalid"
        if failure.get("type") == "environment":
            message = (
                f"environment collision on {failure.get('link', 'unknown link')} "
                f"sphere {failure.get('sphere_index', '?')}"
            )
            if "alpha_test" in failure and "alpha_threshold" in failure:
                message += (
                    f" (alpha {failure['alpha_test']:.4f} > "
                    f"threshold {failure['alpha_threshold']:.4f})"
                )
            return message + "; the rejected collision sphere is shown in red"
        if failure.get("type") == "self_collision":
            return (
                "self-collision "
                f"({failure.get('contact_count', '?')} contact(s))"
            )
        if failure.get("type") == "scene_mesh":
            links = ", ".join(failure.get("links", [])) or "unknown link"
            penetration = max(0.0, -float(failure.get("min_distance", 0.0)))
            return (
                f"original mesh contact on {links} "
                f"({1000.0 * penetration:.2f} mm penetration); "
                "the deepest contact is shown in red"
            )
        if failure.get("type") == "joint_limits":
            return "joint-limit violation"
        return str(failure)

    def _add_grid_and_ticks(self) -> None:
        extent = float(np.ptp(self.bounds, axis=0).max())
        spacing = _nice_tick_spacing(extent)
        low = np.floor(self.bounds[0] / spacing) * spacing
        high = np.ceil(self.bounds[1] / spacing) * spacing
        same = np.isclose(low, high)
        low[same] -= spacing
        high[same] += spacing
        center = 0.5 * (low + high)
        size = high - low
        grid_options = dict(
            cell_color=(205, 210, 218), cell_thickness=0.75,
            cell_size=spacing, section_color=(140, 148, 160),
            section_thickness=1.25, section_size=5.0 * spacing,
            plane_opacity=0.0,
        )
        self.server.scene.add_grid(
            "/grid/xy", width=size[0], height=size[1], plane="xy",
            position=(center[0], center[1], low[2]), **grid_options
        )
        self.server.scene.add_grid(
            "/grid/xz", width=size[0], height=size[2], plane="xz",
            position=(center[0], low[1], center[2]), **grid_options
        )
        self.server.scene.add_grid(
            "/grid/yz", width=size[1], height=size[2], plane="yz",
            position=(low[0], center[1], center[2]), **grid_options
        )

        tick_length = max(0.018 * extent, 0.08 * spacing)
        segments, colors = [], []
        for axis in range(3):
            count = int(round((high[axis] - low[axis]) / spacing))
            values = low[axis] + np.arange(count + 1) * spacing
            for index, value in enumerate(values):
                anchor = low.copy()
                anchor[axis] = value
                endpoint = anchor.copy()
                endpoint[(axis + 1) % 3] -= tick_length
                segments.append([anchor, endpoint])
                colors.append(_AXIS_COLORS[axis])
                label_position = endpoint.copy()
                label_position[(axis + 2) % 3] -= 0.35 * tick_length
                self.server.scene.add_label(
                    f"/ticks/{axis}/{index}", _format_tick(value, spacing),
                    position=label_position, font_size_mode="scene",
                    font_scene_height=0.11 * spacing, anchor="center-center",
                )
            axis_end = low.copy()
            axis_end[axis] = high[axis] + 0.45 * spacing
            self.server.scene.add_label(
                f"/ticks/axis_{axis}", "XYZ"[axis], position=axis_end,
                font_size_mode="scene", font_scene_height=0.22 * spacing,
                anchor="center-center",
            )
        self.server.scene.add_line_segments(
            "/ticks/marks", points=np.asarray(segments, dtype=np.float32),
            colors=np.repeat(
                np.asarray(colors, dtype=np.uint8)[:, None, :], 2, axis=1
            ),
            line_width=2.0,
        )
        self.server.scene.add_frame(
            "/origin", axes_length=0.55 * spacing,
            axes_radius=0.018 * spacing,
        )

    def _target_markdown(self) -> str:
        if not self.session.targets:
            return "**Saved targets:** none"
        rows = []
        for index, target in enumerate(self.session.targets):
            values = ", ".join(
                f"{name}={value:.3f}"
                for name, value in zip(self.arm.joint_names, target)
            )
            role = (
                "start" if index == 0
                else "goal" if index == len(self.session.targets) - 1
                else "waypoint"
            )
            rows.append(f"{index + 1}. **{role}** — {values}")
        return "**Saved targets**\n\n" + "\n\n".join(rows)

    def _set_status(self, message: str) -> None:
        self.status.content = f"**Status:** {message}"
        self.target_list.content = self._target_markdown()

    def _add_controls(self) -> None:
        self.server.gui.set_panel_label("Arm targets")
        self.server.gui.add_markdown(
            "Move the robot with the sliders, add a collision-free start and "
            "goal, then press **Plan**. Angles are radians."
        )
        self.status = self.server.gui.add_markdown("**Status:** Select the start pose.")
        self.target_list = self.server.gui.add_markdown(self._target_markdown())
        show_spheres = self.server.gui.add_checkbox(
            "Show collision spheres", initial_value=True
        )

        @show_spheres.on_update
        def _(_event) -> None:
            visible = bool(show_spheres.value)
            for handle in self.collision_sphere_handles:
                handle.visible = visible

        with self.server.gui.add_folder("Joint angles"):
            for index, spec in enumerate(self.arm.joints):
                step = max((spec.upper - spec.lower) / 500.0, 0.001)
                slider = self.server.gui.add_slider(
                    spec.name, min=float(spec.lower), max=float(spec.upper),
                    step=float(step), initial_value=float(self.arm.nominal[index]),
                )
                self.joint_sliders[spec.name] = slider

                @slider.on_update
                def _(_event) -> None:
                    self._update_robot()

        add_target = self.server.gui.add_button("Add target", color="green")
        undo = self.server.gui.add_button("Undo last")
        clear = self.server.gui.add_button("Clear targets")
        reset = self.server.gui.add_button("Reset joints")
        plan = self.server.gui.add_button("Plan", color="blue")

        @add_target.on_click
        def _(_event) -> None:
            with self._lock:
                q = self._current_configuration()
                self.status.content = "**Status:** Validating target…"
                if self.session.add(q):
                    self._remove_rejection_marker()
                    count = len(self.session.targets)
                    next_name = "goal" if count == 1 else "waypoint or Plan"
                    self._set_status(
                        f"Added target {count}. Select the {next_name}."
                    )
                else:
                    self._show_rejection_marker(self.session.last_failure)
                    self._set_status(
                        "Target rejected: "
                        f"{self._failure_message(self.session.last_failure)}"
                    )

        @undo.on_click
        def _(_event) -> None:
            with self._lock:
                removed = self.session.undo()
                if removed is None:
                    self._set_status("There is no target to undo.")
                else:
                    self._set_status("Removed the last target.")

        @clear.on_click
        def _(_event) -> None:
            with self._lock:
                self.session.clear()
                self._remove_rejection_marker()
                self._set_status("Cleared all targets. Select the start pose.")

        @reset.on_click
        def _(_event) -> None:
            with self._lock:
                for index, name in enumerate(self.arm.joint_names):
                    self.joint_sliders[name].value = float(self.arm.nominal[index])
                self._update_robot(self.arm.nominal)
                self._set_status("Reset sliders to the nominal configuration.")

        @plan.on_click
        def _(_event) -> None:
            with self._lock:
                if not self.session.can_plan:
                    self._set_status("Add at least a start and goal before planning.")
                    return
                self._accepted = True
                self._set_status(
                    f"Accepted {len(self.session.targets)} targets. Starting planner…"
                )
                self._finished.set()

    def _configure_clients(self) -> None:
        center = self.bounds.mean(axis=0)
        extent = max(float(np.ptp(self.bounds, axis=0).max()), 1e-3)

        @self.server.on_client_connect
        def _(client: viser.ClientHandle) -> None:
            with client.atomic():
                client.camera.up_direction = np.array([0.0, 0.0, 1.0])
                client.camera.look_at = center
                client.camera.position = center + extent * np.array(
                    [1.45, -1.45, 1.05]
                )

    def run(self) -> tuple[list[np.ndarray], list[dict]]:
        print("[Arm][Interactive] Viser target editor is ready.")
        print("[Arm][Interactive] Press Ctrl+C to abort.")
        try:
            while not self._finished.wait(timeout=0.25):
                pass
            if not self._accepted:
                raise RuntimeError("Interactive target selection was cancelled.")
            return self.session.result()
        finally:
            self.server.stop()


def select_interactive_targets(
    arm,
    validity,
    *,
    scene_checker,
    world_mesh_path,
    world_mesh_pose,
    port,
):
    editor = ViserTargetEditor(
        arm,
        validity,
        scene_checker=scene_checker,
        world_mesh_path=world_mesh_path,
        world_mesh_pose=world_mesh_pose,
        port=port,
    )
    return editor.run()
