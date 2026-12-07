"""Typed settings of the planning pipeline, grouped by stage."""

from __future__ import annotations

from dataclasses import dataclass, field, fields


def _from_config(cls, config, prefix=""):
    """Build a settings dataclass from a load_planning_config() namespace.

    Every field is read from the attribute ``prefix + name``.
    """
    return cls(**{item.name: getattr(config, prefix + item.name)
                  for item in fields(cls)})


@dataclass
class PlannerSettings:
    planner: str = "astar"  # astar | rrt | rrt_star
    timeout: float = 10.0
    step: float | None = None
    goal_bias: float | None = None
    collision_check_resolution: float | None = None
    astar_connectivity: int = 6
    astar_diagonalize: bool = False
    astar_up_axis: str = "y"

    @classmethod
    def from_config(cls, config):
        return _from_config(cls, config)


@dataclass
class OptimizerSettings:
    iters: int = 200
    step_size: float = 0.1
    # Step-size attempts per iteration; the step is halved after a rejection.
    max_step_attempts: int = 8
    # Cost samples per path segment (None: spaced by the planning resolution).
    collision_samples: int | None = None
    # Robot radius rendered by the collision cost (None: the robot radius).
    collision_opt_radius: float | None = None
    # Sample spacing of the hard collision checks (None: checker default).
    collision_check_resolution: float | None = None
    skip_initial_collision_check: bool = False
    smoothness_weight: float = 1.0
    path_length_weight: float = 0.0
    collision_weight: float = 1.0
    alpha_aggregation: str = "mean"  # mean | top_n
    alpha_top_n: int = 32
    # Synchronized per-stage checker timing; never changes the result.
    timing_debug: bool = False
    representation: str = "waypoints"  # waypoints | bspline
    bspline_degree: int = 3
    bspline_control_point_spacing: float = 0.25
    bspline_sample_spacing: float = 0.05
    bspline_max_refinements: int = 3

    def __post_init__(self):
        if self.max_step_attempts < 1:
            raise ValueError("max_step_attempts must be at least 1.")
        if self.representation not in ("waypoints", "bspline"):
            raise ValueError(
                "representation must be 'waypoints' or 'bspline', "
                f"got {self.representation!r}")
        if (self.collision_opt_radius is not None and
                self.collision_opt_radius <= 0.0):
            raise ValueError("collision_opt_radius must be null or positive.")

    @classmethod
    def from_config(cls, config):
        return _from_config(cls, config, prefix="traj_opt_")


@dataclass
class ConservativenessSettings:
    """Comparison of the planner's collision queries with a ground-truth mesh."""
    enabled: bool = False
    mesh_path: str | None = None
    output_prefix: str | None = None
    gt_backend: str = "auto"
    mesh_chunk_size: int = 100_000

    def __post_init__(self):
        if self.enabled and self.mesh_path is None:
            raise ValueError(
                "conservativeness mesh_path is required when the test is enabled")
        if self.enabled and self.output_prefix is None:
            raise ValueError(
                "conservativeness output_prefix is required when the test is enabled")


@dataclass
class VisualizationSettings:
    show: bool = True
    show_on_failure: bool = False
    show_grid: bool = False
    mode: str = "voxel"  # voxel | mesh | voxel+mesh
    scene_mesh_path: str | None = None
    max_voxels: int = 200_000  # 0: unlimited


@dataclass
class OutputSettings:
    path_mesh: str | None = None
    run_result_json: str | None = None
    run_result_context: dict = field(default_factory=dict)
    collision_timing_csv: str | None = None
    initial_collision_alpha_dir: str | None = None


@dataclass
class PipelineSettings:
    planner: PlannerSettings = field(default_factory=PlannerSettings)
    optimizer: OptimizerSettings = field(default_factory=OptimizerSettings)
    conservativeness: ConservativenessSettings = field(
        default_factory=ConservativenessSettings)
    visualization: VisualizationSettings = field(
        default_factory=VisualizationSettings)
    output: OutputSettings = field(default_factory=OutputSettings)
    optimize_trajectory: bool = False
    # With optimize_trajectory off: return the B-spline fitted to the planner
    # path, without collision validation.
    bspline_fit_without_optimization: bool = False
