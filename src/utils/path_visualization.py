"""Load planner trajectories and add world-coordinate overlays to Viser."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class RunTrajectory:
    filename: Path
    points: np.ndarray
    source: str
    model_path: Path | None

    @property
    def length(self):
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum())

    def is_straight(self, tol=1e-3):
        """True when every point lies within tol (m) of the start-goal line
        and the path is no longer than that line (no back-tracking)."""
        start, goal = self.points[0], self.points[-1]
        direct = float(np.linalg.norm(goal - start))
        if direct < 1e-9:
            return False
        offset = self.points - start
        along = offset @ (goal - start) / direct
        across = np.linalg.norm(offset - along[:, None] * (goal - start) / direct, axis=1)
        return bool(across.max() <= tol and self.length <= direct * (1 + tol))


def load_run_trajectory(filename):
    filename = Path(filename).expanduser().resolve()
    with filename.open(encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError("Run result must be a JSON object")
    if result.get("status") != "success":
        raise ValueError(f"Run has no successful path (status={result.get('status')!r}): "
                         f"{result.get('failure_reason', 'select a successful run-result JSON')}")
    try:
        points = np.asarray(result.get("final_trajectory"), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("final_trajectory must contain numeric [x, y, z] waypoints") from exc
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("final_trajectory must be a finite N×3 array with at least two waypoints")
    context = result.get("context") or {}
    if not isinstance(context, dict):
        raise ValueError("Run context must be a JSON object")
    model_path = context.get("model_path")
    if model_path is not None:
        if not isinstance(model_path, str) or not model_path.strip():
            raise ValueError("context.model_path must be a nonempty path string")
        model_path = Path(model_path).expanduser()
        if not model_path.is_absolute():
            model_path = filename.parent / model_path
        model_path = model_path.resolve()
    return RunTrajectory(filename, points, str(result.get("final_trajectory_source") or "planner"), model_path)


def _sample_poly4d(pieces, dt=0.02):
    """Positions of a Crazyflie poly4d piece list (ascending coefficients)."""
    points = []
    for i, piece in enumerate(pieces):
        duration = float(piece["duration"])
        ts = np.arange(0.0, duration, dt)
        if i == len(pieces) - 1:
            ts = np.r_[ts, duration]
        powers = ts[:, None] ** np.arange(8)
        points.append(np.stack([powers @ np.asarray(piece[a], dtype=np.float64)
                                for a in ("x", "y", "z")], axis=1))
    return np.concatenate(points)


def load_trajectories(filename):
    """All trajectories in one JSON: a planner run result (one path) or a
    crazyflie_poly4d_sequence export (one sampled curve per trajectory)."""
    filename = Path(filename).expanduser().resolve()
    with filename.open(encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError("Trajectory file must be a JSON object")
    if result.get("format") != "crazyflie_poly4d_sequence":
        return [load_run_trajectory(filename)]
    trajectories = []
    for traj in result.get("trajectories") or []:
        points = _sample_poly4d(traj["pieces"])
        if len(points) < 2 or not np.isfinite(points).all():
            raise ValueError(f"trajectory {traj.get('id')} has no finite samples")
        model_path = None
        source = traj.get("source")
        if source and Path(source).is_file():
            try:
                model_path = load_run_trajectory(source).model_path
            except (OSError, ValueError):
                pass
        label = f"crazyflie poly4d #{traj.get('id')}, {len(traj['pieces'])} pieces, " \
                f"{float(traj.get('duration', 0.0)):.2f} s"
        trajectories.append(RunTrajectory(filename, points, label, model_path))
    if not trajectories:
        raise ValueError("crazyflie_poly4d_sequence has no trajectories")
    return trajectories


def find_trajectory_files(folder, recursive=False):
    """Trajectory JSON files in a folder, skipping non-trajectory JSON."""
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError(f"Not a folder: {folder}")
    found, skipped = [], []
    for filename in sorted(folder.rglob("*.json") if recursive else folder.glob("*.json")):
        try:
            found.extend(load_trajectories(filename))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            skipped.append((filename, str(exc)))
    return found, skipped


PATH_COLORS = [(0, 220, 255), (255, 140, 0), (200, 80, 255), (255, 230, 0),
               (0, 200, 120), (255, 90, 170), (120, 160, 255), (180, 255, 90)]


def vertical_fov(horizontal_fov, aspect):
    """Perspective conversion; linear degree scaling misaligns world overlays."""
    if not np.isfinite(aspect) or aspect <= 0:
        raise ValueError("Camera aspect must be positive and finite")
    return float(2 * np.arctan(np.tan(horizontal_fov / 2) / aspect))


class TrajectoryOverlay:
    """Native Viser geometry; deliberately visible through the SVR background."""

    def __init__(self, server, trajectory, name="trajectory", color=(0, 220, 255),
                 label="Saved trajectory", expand=True, line_width=12.):
        self.server, self.trajectory = server, trajectory
        points = trajectory.points
        segments = np.stack([points[:-1], points[1:]], axis=1).astype(np.float32)
        extent = float(np.linalg.norm(np.ptp(points, axis=0)))
        radius = float(np.clip(extent * .01, .005, .05))
        self.line = server.scene.add_line_segments(
            f"/{name}/line", points=segments, colors=color, line_width=line_width)
        self.waypoints = server.scene.add_point_cloud(
            f"/{name}/waypoints", points=points.astype(np.float32),
            colors=color, point_size=radius, point_shape="circle",
            precision="float32", visible=False)
        self.start = server.scene.add_icosphere(
            f"/{name}/start", radius=radius, color=(40, 230, 80), position=points[0])
        self.goal = server.scene.add_icosphere(
            f"/{name}/goal", radius=radius, color=(135, 206, 235), position=points[-1])
        self.selected = server.scene.add_icosphere(
            f"/{name}/selected", radius=radius*1.3, color=(255, 210, 30),
            position=points[0], visible=False)
        with server.gui.add_folder(label, expand_by_default=expand):
            server.gui.add_text("Result file", initial_value=str(trajectory.filename), disabled=True)
            server.gui.add_text("Path source", initial_value=trajectory.source, disabled=True)
            server.gui.add_text("Path summary", initial_value=f"{len(points)} points | {trajectory.length:.4f} m", disabled=True)
            server.gui.add_markdown("Line: path (color below) · Green: start · Sky blue: goal.\n\n"
                                    "Path is shown through surfaces as an overlay; this is not a collision check.")
            self.show = server.gui.add_checkbox("Show path", initial_value=True)
            self.show_points = server.gui.add_checkbox("Show waypoints", initial_value=False)
            self.width = server.gui.add_slider("Path width (px)", min=1., max=12., step=.5, initial_value=line_width)
            self.color = server.gui.add_rgb("Path color", initial_value=tuple(color))
            self.inspect = server.gui.add_checkbox("Inspect waypoint", initial_value=False)
            self.index = server.gui.add_slider("Waypoint index", min=0, max=len(points)-1, step=1, initial_value=0)
            self.xyz = server.gui.add_text("Waypoint XYZ (m)", initial_value=self._xyz(0), disabled=True)
            self.focus = server.gui.add_button("Focus on path")
        for control in (self.show, self.show_points, self.inspect):
            control.on_update(lambda _: self.update_visibility())
        self.width.on_update(lambda _: setattr(self.line, "line_width", self.width.value))
        self.color.on_update(lambda _: self.update_color())
        self.index.on_update(lambda _: self.update_index())
        self.focus.on_click(self.focus_path)

    def _xyz(self, index):
        return ", ".join(f"{v:.5f}" for v in self.trajectory.points[index])

    def update_visibility(self):
        for node in (self.line, self.start, self.goal):
            node.visible = self.show.value
        self.waypoints.visible = self.show.value and self.show_points.value
        self.selected.visible = self.show.value and self.inspect.value

    def update_color(self):
        self.line.colors = np.broadcast_to(np.array(self.color.value, dtype=np.uint8), self.line.points.shape).copy()
        self.waypoints.colors = np.broadcast_to(np.array(self.color.value, dtype=np.uint8), self.trajectory.points.shape).copy()

    def update_index(self):
        index = int(self.index.value)
        self.selected.position = self.trajectory.points[index]
        self.xyz.value = self._xyz(index)

    def focus_path(self, event):
        if event.client is None:
            return
        points = self.trajectory.points
        center = (points.min(0) + points.max(0)) / 2
        camera = event.client.camera
        direction = np.asarray(camera.position)-center
        norm = np.linalg.norm(direction)
        direction = direction/norm if norm > 1e-8 else np.array([1., -1., 1.])/np.sqrt(3.)
        radius = max(float(np.linalg.norm(np.ptp(points, axis=0)))/2, .1)
        # Fit the enclosing sphere using the narrower screen dimension.
        fov = min(camera.fov, 2*np.arctan(np.tan(camera.fov/2)*camera.aspect))
        distance = 1.2*radius/max(np.sin(fov/2), .05)
        with event.client.atomic():
            camera.position = center + direction*distance
            camera.look_at = center


class WorldFrameOverlay:
    """Labeled right-handed axes at the unchanged model/world origin."""

    def __init__(self, server):
        length = .25
        self.frame = server.scene.add_frame(
            "/world_coordinates/axes", position=(0., 0., 0.),
            wxyz=(1., 0., 0., 0.), axes_length=length,
            axes_radius=length*.025, origin_radius=length*.04)
        self.origin = server.scene.add_label(
            "/world_coordinates/origin", "World (0, 0, 0)", position=(0., 0., 0.))
        self.labels = [server.scene.add_label(
            f"/world_coordinates/{axis}", f"+{axis}",
            position=np.eye(3)[i]*length*1.12)
            for i, axis in enumerate("XYZ")]
        self.grid = server.scene.add_grid(
            "/world_coordinates/grid", width=10., height=10., plane="xy",
            position=(0., 0., 0.), cell_size=.5, section_size=1.,
            cell_color=(150, 150, 150), section_color=(100, 100, 100),
            plane_opacity=0., shadow_opacity=0.)
        with server.gui.add_folder("World coordinates"):
            server.gui.add_markdown("X: red · Y: green · Z: blue. Origin and axes use the model's world frame.")
            self.show = server.gui.add_checkbox("Show world frame", initial_value=True)
            self.show_grid = server.gui.add_checkbox("Show z=0 grid (0.5 m)", initial_value=True)
            self.size = server.gui.add_slider("Axis length (m)", min=.01, max=5., step=.01, initial_value=length)
        self.show.on_update(lambda _: self.update_visibility())
        self.size.on_update(lambda _: self.update_size())
        self.show_grid.on_update(lambda _: setattr(self.grid, "visible", self.show_grid.value))

    def update_visibility(self):
        for handle in (self.frame, self.origin, *self.labels):
            handle.visible = self.show.value

    def update_size(self):
        length = self.size.value
        self.frame.axes_length = length
        self.frame.axes_radius = length*.025
        self.frame.origin_radius = length*.04
        for i, label in enumerate(self.labels):
            label.position = np.eye(3)[i]*length*1.12
