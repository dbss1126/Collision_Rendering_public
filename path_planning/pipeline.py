"""End-to-end planning in a scene: path, optimization, and outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import time

import numpy as np

from path_planning.collision_queries import (
    Phase,
    query_count,
    query_slice,
    recorded_queries,
    summarize_collision_timing,
    write_collision_timing_csv,
)
from path_planning.planners import (
    format_planning_timing,
    plan_path,
    validate_planner,
)
from path_planning.run_result import initial_run_result, write_run_result_json
from path_planning.scene import PlanningScene
from path_planning.settings import OptimizerSettings, PipelineSettings
from path_planning.trajectory_costs import trajectory_length
from path_planning.trajectory_optimizer import optimize_trajectory
from path_planning.visualization import export_path_mesh, visualize
from robot_collision.bspline import fit_path
from robot_collision.conservativeness import (
    evaluate_recorded_queries,
    load_ground_truth_mesh,
    validate_watertight_components,
)

_BOUNDS_MARGIN = 0.5  # metres around the voxels and waypoints
_PLANNER_TITLES = {"astar": "A*", "rrt": "RRT", "rrt_star": "RRT*"}


@dataclass
class PlannedPath:
    """Concatenated planner segments and how long they took."""
    runtime_s: float
    query_range: tuple[int, int]
    points: list[np.ndarray] = field(default_factory=list)
    waypoint_indices: list[int] = field(default_factory=lambda: [0])
    completed_segments: int = 0
    success: bool = False
    timing: dict = field(default_factory=dict)


@dataclass
class RefinedPath:
    """Planner path after optional optimization or B-spline fitting."""
    points: list[np.ndarray]
    source: str = "planner"  # planner | optimized | bspline_fit
    original_points: list[np.ndarray] | None = None  # if replaced
    attempted: bool = False
    optimizer_runtime_s: float | None = None
    bspline_fit_runtime_s: float | None = None
    statistics: dict | None = None
    collision_points: np.ndarray | None = None


def run_pipeline(scene: PlanningScene,
                 waypoints: list[np.ndarray],
                 settings: PipelineSettings) -> list[np.ndarray] | None:
    """Plan through all waypoints; returns the trajectory or None on failure.

    Consecutive waypoint pairs are planned independently and concatenated.
    """
    if len(waypoints) < 2:
        raise ValueError("Need at least start and goal in waypoints.")
    return _Pipeline(scene, waypoints, settings).run()


class _Pipeline:
    def __init__(self, scene: PlanningScene, waypoints,
                 settings: PipelineSettings):
        self.scene = scene
        self.checker = scene.checker
        self.robot_radius = scene.robot_radius
        self.resolution = scene.resolution
        self.waypoints = waypoints
        self.settings = settings
        self.planner = validate_planner(settings.planner.planner)
        self.result = {
            **initial_run_result(settings, self.robot_radius, self.resolution),
            **scene.result_fields,
        }
        print(f"[Planner] {len(waypoints)} waypoints: " + "  →  ".join(
            str(waypoint.tolist()) for waypoint in waypoints))
        self.gt_mesh = (
            self._load_gt_mesh() if settings.conservativeness.enabled else None)

    def run(self) -> list[np.ndarray] | None:
        planned = self._plan()
        conservativeness = None
        if self.gt_mesh is not None:
            conservativeness = self._evaluate_conservativeness(planned)
        if hasattr(self.checker, "print_stats"):
            self.checker.print_stats()
        if not planned.success:
            self._report_planning_failure(planned)
            return None

        planning_timing_snapshot = (
            self.checker.get_collision_timing_snapshot()
            if hasattr(self.checker, "get_collision_timing_snapshot") else None)
        refined = self._refine(planned)
        self._save_success(planned, refined)

        if hasattr(self.checker, "show_collision_timing_plot"):
            self.checker.show_collision_timing_plot(
                planning_timing_snapshot,
                title="Initial Path Planning Collision Check Time")
        self._visualize_success(refined, conservativeness)
        self._export_path_mesh(refined)
        return refined.points

    def _load_gt_mesh(self):
        path = self.settings.conservativeness.mesh_path
        if not os.path.isfile(path):
            raise FileNotFoundError(f"ground-truth mesh not found: {path}")
        print(f"[Conservativeness][GT] loading: {path}")
        mesh = load_ground_truth_mesh(path)
        topology = validate_watertight_components(mesh)
        print("[Conservativeness][GT] watertightness report: "
              f"mesh_watertight={topology['mesh_watertight']}, "
              "component_counts=skipped(memory_bounded), "
              f"faces={len(mesh.faces):,}, vertices={len(mesh.vertices):,}")
        return mesh

    # ── planning ──────────────────────────────────────────────────────

    def _planning_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        bounds_min = self.scene.voxel_centers.min(axis=0) - _BOUNDS_MARGIN
        bounds_max = self.scene.voxel_centers.max(axis=0) + _BOUNDS_MARGIN
        for waypoint in self.waypoints:
            bounds_min = np.minimum(bounds_min, waypoint - _BOUNDS_MARGIN)
            bounds_max = np.maximum(bounds_max, waypoint + _BOUNDS_MARGIN)
        return bounds_min, bounds_max

    def _plan(self) -> PlannedPath:
        options = self.settings.planner
        bounds_min, bounds_max = self._planning_bounds()
        segments = list(zip(self.waypoints[:-1], self.waypoints[1:]))
        query_start = query_count(self.checker)
        planned = PlannedPath(runtime_s=0.0, query_range=(query_start, query_start))

        print(f"[Planner] selected={self.planner}")
        started = time.perf_counter()
        for number, (start, goal) in enumerate(segments, start=1):
            print(f"[Planner] Segment {number}/{len(segments)}  "
                  f"{start.tolist()} → {goal.tolist()}")
            timing: dict = {}
            path = plan_path(
                self.checker, start, goal, bounds_min, bounds_max,
                planner=self.planner,
                timeout=options.timeout,
                step=options.step,
                goal_bias=options.goal_bias,
                robot_radius=self.robot_radius,
                collision_check_resolution=options.collision_check_resolution,
                timing_stats=timing,
                connectivity=options.astar_connectivity,
                diagonalize=options.astar_diagonalize,
                up_axis=options.astar_up_axis)
            for key, value in timing.items():
                planned.timing[key] = planned.timing.get(key, 0) + value
            print(f"[Planner][TIME] segment {number}: "
                  f"{format_planning_timing(timing)}")
            if path is None:
                print(f"[FAIL] No path found for segment {number}.")
                break
            # Skip the junction point shared with the previous segment.
            planned.points.extend(path[1:] if planned.points else path)
            planned.waypoint_indices.append(len(planned.points) - 1)
            planned.completed_segments = number
        planned.runtime_s = float(time.perf_counter() - started)
        planned.query_range = (query_start, query_count(self.checker))
        planned.success = planned.completed_segments == len(segments)

        print(f"[Planner] Total path: {len(planned.points)} waypoints across "
              f"{planned.completed_segments}/{len(segments)} segment(s).")
        print("[Planner][TIME] planning total: "
              f"{format_planning_timing(planned.timing, planned.runtime_s)}")
        return planned

    def _evaluate_conservativeness(self, planned: PlannedPath) -> dict:
        options = self.settings.conservativeness
        query_start, query_end = planned.query_range
        points, occupied = query_slice(self.checker, query_start, query_end)
        return evaluate_recorded_queries(
            self.gt_mesh,
            options.mesh_path,
            points,
            occupied,
            self.robot_radius,
            options.output_prefix,
            backend=options.gt_backend,
            chunk_size=options.mesh_chunk_size,
            metadata={
                "planning_success": planned.success,
                "completed_segments": planned.completed_segments,
                "requested_segments": len(self.waypoints) - 1,
                "planner": self.planner,
                "collision_mode": self.scene.collision_mode,
                "initial_query_start": query_start,
                "initial_query_end": query_end,
                "initial_planning_seconds": planned.runtime_s,
            })

    def _report_planning_failure(self, planned: PlannedPath) -> None:
        if self.settings.visualization.show_on_failure:
            print("[DEBUG] Planning failed; opening 3D failure visualization.")
            points, occupied = query_slice(self.checker, *planned.query_range)
            try:
                self._visualize(planned.points or None,
                                query_points=points, query_occupied=occupied)
            except Exception as error:
                # A debug view must not lose the run result saved below.
                print("[DEBUG][WARN] Failed to show planning-failure 3D "
                      f"visualization: {error}")
        self._save_result(
            planned,
            phases=[("planning", *planned.query_range)],
            status="planning_failed",
            failure_reason=(
                f"no path found for segment {planned.completed_segments + 1}"))

    # ── trajectory refinement ─────────────────────────────────────────

    def _refine(self, planned: PlannedPath) -> RefinedPath:
        if self.settings.optimize_trajectory:
            return self._optimize(planned)
        if self.settings.bspline_fit_without_optimization:
            return _fit_bspline(planned, self.settings.optimizer)
        return RefinedPath(planned.points)

    def _optimize(self, planned: PlannedPath) -> RefinedPath:
        started = time.perf_counter()
        trajectory, stats = optimize_trajectory(
            planned.points,
            self.checker,
            self.robot_radius,
            self.resolution,
            self.settings.optimizer,
            fixed_indices=planned.waypoint_indices,
            initial_collision_alpha_path=self._initial_collision_alpha_path())
        runtime_s = float(time.perf_counter() - started)

        changes = ", ".join(
            f"{name}={stats[f'initial_{name}']:.6f}->{stats[f'final_{name}']:.6f}"
            for name in ("smoothness_cost", "path_length_m", "path_length_cost",
                         "collision_cost", "total_cost"))
        counts = ", ".join(
            f"{name}={stats[name]}" for name in (
                "collision_sample_count", "accepted_steps",
                "rejected_collision_steps", "rejected_cost_steps"))
        print(f"[TrajectoryOpt] {changes}, {counts}, time={runtime_s:.3f}s")

        refined = RefinedPath(
            planned.points,
            attempted=True,
            optimizer_runtime_s=runtime_s,
            statistics=stats,
            collision_points=np.asarray(
                stats["collision_failure_points"], dtype=np.float64).reshape(-1, 3))
        if stats["success"]:
            refined.source = "optimized"
            print("[TrajectoryOpt] Optimization accepted.")
        elif stats.get("final_trajectory_source") == "bspline_fit":
            refined.source = "bspline_fit"
            print("[TrajectoryOpt] Optimization failed; using the "
                  "collision-free fitted B-spline.")
        else:
            print("[TrajectoryOpt] Optimization failed to improve a valid "
                  "path; using original planner path.")
            return refined
        refined.points = trajectory
        refined.original_points = planned.points
        return refined

    def _initial_collision_alpha_path(self) -> str | None:
        directory = self.settings.output.initial_collision_alpha_dir
        if directory is None:
            return None
        os.makedirs(directory, exist_ok=True)
        return os.path.join(directory, "000000.png")

    # ── outputs ───────────────────────────────────────────────────────

    def _save_success(self, planned: PlannedPath, refined: RefinedPath) -> None:
        trajectory = np.asarray(refined.points, dtype=np.float64).reshape(-1, 3)
        planning_end = planned.query_range[1]
        self._save_result(
            planned,
            phases=[
                ("planning", *planned.query_range),
                ("optimizer", planning_end, query_count(self.checker)),
            ],
            status="success",
            optimizer_runtime_s=refined.optimizer_runtime_s,
            bspline_fit_runtime_s=refined.bspline_fit_runtime_s,
            optimization_attempted=refined.attempted,
            optimization_accepted=refined.source == "optimized",
            optimizer_statistics=refined.statistics,
            final_trajectory_source=refined.source,
            final_trajectory=trajectory,
            final_trajectory_point_count=len(trajectory),
            final_path_length_m=trajectory_length(trajectory))

    def _save_result(self, planned: PlannedPath, phases: list[Phase],
                     **updates) -> None:
        output = self.settings.output
        collision_s = float(planned.timing.get("collision_s", 0.0))
        self.result.update(
            planning_runtime_s=planned.runtime_s,
            planning_collision_runtime_s=collision_s,
            planning_collision_fraction=(
                collision_s / planned.runtime_s if planned.runtime_s > 0.0
                else None),
            planning_collision_stats=planned.timing,
            collision_timing=summarize_collision_timing(self.checker, phases),
            collision_timing_csv=output.collision_timing_csv,
            **updates)
        if self.result["collision_timing"] is not None:
            print("[CollisionTiming] " + ", ".join(
                f"{name}: n={item['count']}, "
                f"mean={1e3 * (item['mean_s'] or 0.0):.3f}ms, "
                f"total={item['total_s']:.3f}s"
                for name, item in self.result["collision_timing"].items()))
        if output.collision_timing_csv is not None:
            rows = write_collision_timing_csv(
                output.collision_timing_csv, self.checker, phases)
            print(f"[CollisionTiming] wrote {rows} rows to "
                  f"{output.collision_timing_csv}")
        if output.run_result_json is not None:
            write_run_result_json(output.run_result_json, self.result)

    def _visualize_success(self, refined: RefinedPath, conservativeness) -> None:
        if not self.settings.visualization.show:
            print("[VIS] Skipping final visualization (--no-visualize).")
            return
        if conservativeness is None:
            points, occupied = recorded_queries(self.checker)
            queries = dict(query_points=points, query_occupied=occupied)
        else:
            queries = dict(
                query_points=conservativeness["points"],
                query_occupied=conservativeness["estimated_collision"],
                query_gt_collision=conservativeness["gt_collision"],
                gt_mesh_path=self.settings.conservativeness.mesh_path)
        self._visualize(
            refined.points,
            original_path=refined.original_points,
            optimization_collision_points=refined.collision_points,
            **queries)

    def _visualize(self, path, **overlays) -> None:
        visualize(
            self.settings.visualization, path, self.waypoints,
            tube_radius=self.robot_radius,
            voxel_centers=self.scene.voxel_centers,
            voxel_sizes=self.scene.voxel_sizes,
            title=f"{_PLANNER_TITLES[self.planner]} Path",
            **overlays)

    def _export_path_mesh(self, refined: RefinedPath) -> None:
        output_path = self.settings.output.path_mesh
        if output_path is not None:
            export_path_mesh(
                output_path, self.settings.visualization, refined.points,
                tube_radius=self.robot_radius,
                voxel_centers=self.scene.voxel_centers,
                voxel_sizes=self.scene.voxel_sizes)


def _fit_bspline(planned: PlannedPath, options: OptimizerSettings) -> RefinedPath:
    """B-spline fitted to the planner path, without collision validation."""
    fixed = np.zeros(len(planned.points), dtype=bool)
    fixed[planned.waypoint_indices] = True
    started = time.perf_counter()
    spline = fit_path(
        planned.points, fixed, options.bspline_control_point_spacing,
        options.bspline_degree, options.bspline_sample_spacing)
    points = list(spline.sample())
    runtime_s = float(time.perf_counter() - started)
    summary = spline.summary()
    print("[BSplineFit] Optimization disabled; using the fitted B-spline "
          "without collision validation "
          f"(control_points={summary['control_points_per_segment']}, "
          f"fit_rms={summary['fit_rms_m']:.4f}m, "
          f"fit_max={summary['fit_max_m']:.4f}m, time={runtime_s:.3f}s)")
    return RefinedPath(
        points,
        source="bspline_fit",
        original_points=planned.points,
        bspline_fit_runtime_s=runtime_s,
        statistics={
            "trajectory_representation": "bspline",
            "final_trajectory_source": "bspline_fit",
            "bspline": {
                "degree": options.bspline_degree,
                "control_point_spacing": options.bspline_control_point_spacing,
                "sample_spacing": options.bspline_sample_spacing,
                "collision_checked": False,
                **summary,
            },
        })
