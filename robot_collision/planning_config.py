import copy
import os
from types import SimpleNamespace

import yaml


DEFAULT_PLANNING_CONFIG = {
    "model": {
        "model_path": None,
        "iteration": -1,
        "port": 7007,
    },
    "planning": {
        "planner": "astar",
        "waypoints": [
            [-2.0, -2.0, -2.0],
            [2.0, 2.0, 2.0],
        ],
        "output": "demo_map.bt",
        "timeout": 10.0,
        "step": None,
        "goal_bias": None,
        "robot_radius": None,
        "collision_check_resolution": None,
        # A* lattice moves: 6 (axis-aligned), 10 (8 horizontal x-z moves +
        # up/down), 18 (+ edge diagonals), or 26 (+ corner diagonals);
        # diagonals are weighted by their length.
        "astar_connectivity": 6,
        # Merge runs of A* axis steps into collision-free lattice diagonals
        # (mainly for astar_connectivity: 6).
        "astar_diagonalize": False,
        # Scene vertical axis (x | y | z). astar_connectivity 10 moves in the
        # plane perpendicular to it (8 neighbors) plus up/down along it.
        "astar_up_axis": "y",
    },
    "collision": {
        "mode": "spherical_render",
        "octomap_backend": "pyoctomap",
    },
    "spherical_render": {
        "alpha_threshold": 0.1,
        "width": 128,
        "height": 64,
        "cache_resolution": None,
        "lipschitz_bound": False,
        "angular_bound": False,
        "angular_radial_bins": 32,
        "angular_dense_max_voxels": 0,
        "angular_debug_stats": False,
        "bound_debug_stats": False,
        "save_passed_alpha_dir": None,
        "save_query_alpha_dir": "collision_query_alpha",
        "safety_radius": None,
    },
    "voxel": {
        "alpha_min": 0.2,
        "alpha_aggregation": "mean",
        "crop_min": None,
        "crop_max": None,
        "preprocess": False,
        "preprocess_mode": "local",
        "preprocess_max_voxels": 0,
        "preprocess_keep_sh": False,
        "preprocess_fill_value": -20.0,
    },
    "visualization": {
        "show_grid": False,
        "mode": "voxel",
        "max_voxels": 2_000_000,
        "mesh_path": None,
        "path_mesh_output": None,
    },
    "conservativeness": {
        "enabled": False,
        "mesh_path": None,
        "output_prefix": None,
        "gt_backend": "auto",
        "mesh_chunk_size": 100_000,
    },
    "trajectory_optimization": {
        "enabled": False,
        "iters": 200,
        # Step-size attempts per iteration; the step is halved after each
        # rejected attempt (collision or no cost decrease).
        "max_step_attempts": 8,
        "step_size": 0.1,
        "collision_samples": None,
        "collision_opt_radius": None,
        # Sample spacing (m) of the optimizer's hard collision check on each
        # candidate path. null: checker resolution * 0.5 (finest voxel size).
        "collision_check_resolution": None,
        # Optimize even if the planner path fails the optimizer's hard
        # collision check. Every candidate step is still checked.
        "skip_initial_collision_check": False,
        "initial_collision_alpha_dir": None,
        "smoothness_weight": 1.0,
        "path_length_weight": 0.0,
        "collision_weight": 1.0,
        "alpha_aggregation": "mean",
        "alpha_top_n": 32,
        # Extra synchronized stage timing and per-iteration debug output.
        "timing_debug": False,
        # Decision variables: planner waypoints, or control points of a
        # B-spline least-squares fitted to the planner path.
        "representation": "waypoints",
        "bspline": {
            "degree": 3,
            # Metres between control points along each mission segment.
            "control_point_spacing": 0.25,
            # Metres between spline samples used for costs, hard collision
            # checks, and the returned trajectory.
            "sample_spacing": 0.05,
            # Halve control_point_spacing up to this many times while the
            # fitted spline collides; then keep the planner path.
            "max_refinements": 3,
        },
    },
}


def _merge_known(base, override, path=""):
    if override is None:
        return base
    if not isinstance(override, dict):
        raise ValueError(f"[PlanningConfig] expected mapping at {path or 'root'}, got {type(override).__name__}")
    for key, value in override.items():
        if key not in base:
            dotted = f"{path}.{key}" if path else key
            raise ValueError(f"[PlanningConfig] unknown config key: {dotted}")
        if isinstance(base[key], dict):
            _merge_known(base[key], value, f"{path}.{key}" if path else key)
        else:
            base[key] = value
    return base


def _as_optional_xyz(name, value):
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"[PlanningConfig] {name} must be null or a 3-value list.")
    try:
        return [float(v) for v in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"[PlanningConfig] {name} must contain numeric XYZ values.") from exc


def _validate_waypoints(value):
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        raise ValueError("[PlanningConfig] planning.waypoints must contain at least two XYZ waypoints.")
    waypoints = []
    for idx, point in enumerate(value):
        if not isinstance(point, (list, tuple)) or len(point) != 3:
            raise ValueError(
                "[PlanningConfig] planning.waypoints must be a list of XYZ triplets; "
                f"entry {idx} is invalid.")
        try:
            waypoints.append([float(point[0]), float(point[1]), float(point[2])])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"[PlanningConfig] waypoint {idx} must contain numeric XYZ values.") from exc
    return waypoints


def _optional_int(name, value):
    return None if value is None else int(value)


def _optional_float(name, value):
    return None if value is None else float(value)


def _resolve_model_path(config_path, model_path):
    if not model_path:
        raise ValueError("[PlanningConfig] model.model_path is required.")
    model_path = os.fspath(model_path)
    if os.path.isabs(model_path):
        return os.path.abspath(model_path)
    return os.path.abspath(os.path.join(os.path.dirname(config_path), model_path))


def _validate_enum(name, value, allowed):
    if value not in allowed:
        allowed_s = ", ".join(sorted(allowed))
        raise ValueError(f"[PlanningConfig] {name} must be one of {{{allowed_s}}}, got {value!r}.")
    return value


def _flatten_config(config_path, config, require_model=True):
    model = config["model"]
    planning = config["planning"]
    collision = config["collision"]
    spherical = config["spherical_render"]
    voxel = config["voxel"]
    visualization = config["visualization"]
    conservativeness = config["conservativeness"]
    traj = config["trajectory_optimization"]

    waypoints = _validate_waypoints(planning["waypoints"])
    planner = _validate_enum(
        "planning.planner",
        planning["planner"],
        {"astar", "rrt", "rrt_star"})
    collision_mode = _validate_enum("collision.mode", collision["mode"], {"octomap", "spherical_render"})
    octomap_backend = _validate_enum(
        "collision.octomap_backend",
        collision["octomap_backend"],
        {"pyoctomap"})
    preprocess_mode = _validate_enum("voxel.preprocess_mode", voxel["preprocess_mode"], {"local", "global"})
    voxel_alpha_aggregation = _validate_enum(
        "voxel.alpha_aggregation",
        voxel["alpha_aggregation"],
        {"mean", "max", "min"})
    visualization_mode = _validate_enum("visualization.mode", visualization["mode"], {"voxel", "mesh", "voxel+mesh"})
    conservativeness_gt_backend = _validate_enum(
        "conservativeness.gt_backend",
        conservativeness["gt_backend"],
        {"auto", "open3d", "trimesh"})
    conservativeness_mesh_chunk_size = int(
        conservativeness["mesh_chunk_size"])
    if conservativeness_mesh_chunk_size <= 0:
        raise ValueError(
            "[PlanningConfig] conservativeness.mesh_chunk_size must be positive.")
    alpha_aggregation = _validate_enum(
        "trajectory_optimization.alpha_aggregation",
        traj["alpha_aggregation"],
        {"mean", "top_n"})
    smoothness_weight = float(traj["smoothness_weight"])
    path_length_weight = float(traj["path_length_weight"])
    collision_weight = float(traj["collision_weight"])
    alpha_top_n = int(traj["alpha_top_n"])
    max_step_attempts = int(traj["max_step_attempts"])
    representation = _validate_enum(
        "trajectory_optimization.representation",
        traj["representation"], {"waypoints", "bspline"})
    bspline = traj["bspline"]
    bspline_degree = int(bspline["degree"])
    bspline_control_point_spacing = float(bspline["control_point_spacing"])
    bspline_sample_spacing = float(bspline["sample_spacing"])
    bspline_max_refinements = int(bspline["max_refinements"])
    if not 1 <= bspline_degree <= 5:
        raise ValueError(
            "[PlanningConfig] trajectory_optimization.bspline.degree must be 1..5.")
    if bspline_control_point_spacing <= 0.0 or bspline_sample_spacing <= 0.0:
        raise ValueError(
            "[PlanningConfig] trajectory_optimization.bspline spacings must be positive.")
    if bspline_max_refinements < 0:
        raise ValueError(
            "[PlanningConfig] trajectory_optimization.bspline.max_refinements "
            "must be nonnegative.")
    if max_step_attempts < 1:
        raise ValueError(
            "[PlanningConfig] trajectory_optimization.max_step_attempts "
            "must be at least 1.")
    collision_opt_radius = _optional_float(
        "trajectory_optimization.collision_opt_radius",
        traj["collision_opt_radius"])
    collision_check_resolution = _optional_float(
        "planning.collision_check_resolution",
        planning["collision_check_resolution"])
    traj_collision_check_resolution = _optional_float(
        "trajectory_optimization.collision_check_resolution",
        traj["collision_check_resolution"])
    goal_bias = _optional_float(
        "planning.goal_bias",
        planning["goal_bias"])
    astar_connectivity = planning["astar_connectivity"]
    if isinstance(astar_connectivity, bool) or astar_connectivity not in (6, 10, 18, 26):
        raise ValueError(
            "[PlanningConfig] planning.astar_connectivity must be one of "
            f"{{6, 10, 18, 26}}, got {astar_connectivity!r}.")
    astar_connectivity = int(astar_connectivity)
    astar_up_axis = _validate_enum(
        "planning.astar_up_axis",
        str(planning["astar_up_axis"]).lower(), {"x", "y", "z"})
    astar_diagonalize = planning["astar_diagonalize"]
    if not isinstance(astar_diagonalize, bool):
        raise ValueError(
            "[PlanningConfig] planning.astar_diagonalize must be true or false.")
    if (smoothness_weight < 0.0 or path_length_weight < 0.0 or
            collision_weight < 0.0):
        raise ValueError(
            "[PlanningConfig] trajectory optimization weights must be nonnegative.")
    if (smoothness_weight == 0.0 and path_length_weight == 0.0 and
            collision_weight == 0.0):
        raise ValueError(
            "[PlanningConfig] at least one trajectory optimization weight must be positive.")
    if collision_opt_radius is not None and collision_opt_radius <= 0.0:
        raise ValueError(
            "[PlanningConfig] trajectory_optimization.collision_opt_radius "
            "must be null or positive.")
    if collision_check_resolution is not None and collision_check_resolution <= 0.0:
        raise ValueError(
            "[PlanningConfig] planning.collision_check_resolution "
            "must be null or positive.")
    if (traj_collision_check_resolution is not None and
            traj_collision_check_resolution <= 0.0):
        raise ValueError(
            "[PlanningConfig] trajectory_optimization.collision_check_resolution "
            "must be null or positive.")
    if goal_bias is not None and not 0.0 <= goal_bias <= 1.0:
        raise ValueError(
            "[PlanningConfig] planning.goal_bias must be null or between 0 and 1.")
    if alpha_top_n <= 0:
        raise ValueError(
            "[PlanningConfig] trajectory_optimization.alpha_top_n must be positive.")
    model_path = (_resolve_model_path(config_path, model["model_path"])
                  if require_model or model["model_path"] else None)
    query_alpha_dir = spherical["save_query_alpha_dir"]
    if query_alpha_dir is not None:
        if not isinstance(query_alpha_dir, str) or not query_alpha_dir.strip():
            raise ValueError(
                "[PlanningConfig] spherical_render.save_query_alpha_dir "
                "must be null or a nonempty path string.")
        query_alpha_dir = os.path.expanduser(query_alpha_dir)
        if model_path is not None and not os.path.isabs(query_alpha_dir):
            query_alpha_dir = os.path.join(model_path, query_alpha_dir)
    return SimpleNamespace(
        config_path=config_path,
        model_path=model_path,
        iteration=int(model["iteration"]),
        port=int(model["port"]),
        waypoints=waypoints,
        planner=planner,
        output=os.fspath(planning["output"]),
        timeout=float(planning["timeout"]),
        step=_optional_float("planning.step", planning["step"]),
        goal_bias=goal_bias,
        robot_radius=_optional_float("planning.robot_radius", planning["robot_radius"]),
        collision_check_resolution=collision_check_resolution,
        astar_connectivity=astar_connectivity,
        astar_diagonalize=astar_diagonalize,
        astar_up_axis=astar_up_axis,
        collision_mode=collision_mode,
        octomap_collision_backend=octomap_backend,
        render_alpha_threshold=float(spherical["alpha_threshold"]),
        spherical_lipschitz_bound=bool(spherical["lipschitz_bound"]),
        spherical_angular_bound=bool(spherical["angular_bound"]),
        spherical_angular_radial_bins=int(spherical["angular_radial_bins"]),
        spherical_angular_dense_max_voxels=int(spherical["angular_dense_max_voxels"]),
        spherical_angular_debug_stats=bool(spherical["angular_debug_stats"]),
        spherical_bound_debug_stats=bool(spherical["bound_debug_stats"]),
        safety_radius=_optional_float("spherical_render.safety_radius", spherical["safety_radius"]),
        render_width=int(spherical["width"]),
        render_height=int(spherical["height"]),
        render_cache_resolution=_optional_float("spherical_render.cache_resolution", spherical["cache_resolution"]),
        save_passed_alpha_dir=spherical["save_passed_alpha_dir"],
        save_query_alpha_dir=query_alpha_dir,
        voxel_alpha_min=float(voxel["alpha_min"]),
        voxel_alpha_aggregation=voxel_alpha_aggregation,
        preprocess_voxel_map=bool(voxel["preprocess"]),
        voxel_preprocess_mode=preprocess_mode,
        voxel_preprocess_max_voxels=int(voxel["preprocess_max_voxels"]),
        voxel_preprocess_keep_sh=bool(voxel["preprocess_keep_sh"]),
        voxel_preprocess_fill_value=float(voxel["preprocess_fill_value"]),
        crop_min=_as_optional_xyz("voxel.crop_min", voxel["crop_min"]),
        crop_max=_as_optional_xyz("voxel.crop_max", voxel["crop_max"]),
        show_grid=bool(visualization["show_grid"]),
        visualization_mode=visualization_mode,
        max_visualization_voxels=int(visualization["max_voxels"]),
        visualization_mesh_path=visualization["mesh_path"],
        path_mesh_output=visualization["path_mesh_output"],
        conservativeness_enabled=bool(conservativeness["enabled"]),
        conservativeness_mesh_path=conservativeness["mesh_path"],
        conservativeness_output_prefix=conservativeness["output_prefix"],
        conservativeness_gt_backend=conservativeness_gt_backend,
        conservativeness_mesh_chunk_size=conservativeness_mesh_chunk_size,
        optimize_trajectory=bool(traj["enabled"]),
        traj_opt_iters=int(traj["iters"]),
        traj_opt_max_step_attempts=max_step_attempts,
        traj_opt_representation=representation,
        traj_opt_bspline_degree=bspline_degree,
        traj_opt_bspline_control_point_spacing=bspline_control_point_spacing,
        traj_opt_bspline_sample_spacing=bspline_sample_spacing,
        traj_opt_bspline_max_refinements=bspline_max_refinements,
        traj_opt_skip_initial_collision_check=bool(
            traj["skip_initial_collision_check"]),
        traj_opt_step_size=float(traj["step_size"]),
        traj_opt_collision_samples=_optional_int("trajectory_optimization.collision_samples", traj["collision_samples"]),
        traj_opt_collision_opt_radius=collision_opt_radius,
        traj_opt_collision_check_resolution=traj_collision_check_resolution,
        traj_opt_initial_collision_alpha_dir=traj["initial_collision_alpha_dir"],
        traj_opt_smoothness_weight=smoothness_weight,
        traj_opt_path_length_weight=path_length_weight,
        traj_opt_collision_weight=collision_weight,
        traj_opt_alpha_aggregation=alpha_aggregation,
        traj_opt_alpha_top_n=alpha_top_n,
        traj_opt_timing_debug=bool(traj["timing_debug"]),
    )


def load_planning_config(config_path, *, require_model=True):
    config_path = os.path.abspath(os.fspath(config_path))
    with open(config_path, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ValueError("[PlanningConfig] root YAML value must be a mapping.")

    merged = copy.deepcopy(DEFAULT_PLANNING_CONFIG)
    _merge_known(merged, loaded)
    return _flatten_config(config_path, merged, require_model=require_model)
