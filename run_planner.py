"""Plan a path through a trained sparse voxel scene with collision rendering.

    python run_planner.py cfg/planning/<scene_name>.yaml

See path_planning/ for the planners, trajectory optimizer, and pipeline.
"""

from __future__ import annotations

from path_planning.cli import (
    build_pipeline_settings,
    parse_cli_args,
    print_path,
    resolve_cli_waypoints,
)
from path_planning.pipeline import run_pipeline
from path_planning.scene import load_spherical_render_scene
from path_planning.trajectory_optimizer import warm_up_trajectory_optimizer
from robot_collision.planning_config import load_planning_config

DESCRIPTION = "Sparse voxel path planner using spherical collision rendering."


def main(argv=None) -> None:
    args = parse_cli_args(argv, DESCRIPTION)
    config = load_planning_config(args.config)
    if config.collision_mode != "spherical_render":
        raise SystemExit(
            f"run_planner.py requires collision.mode: spherical_render, got "
            f"{config.collision_mode!r} (OctoMap baseline: baseline_comparison/run_octomap_baseline.py)")
    waypoints = resolve_cli_waypoints(config.waypoints, args.waypoint_overrides)

    if config.optimize_trajectory:
        warm_up_trajectory_optimizer()
    scene = load_spherical_render_scene(config)

    # Filled from the trained model's config while loading the scene.
    from src.config import cfg
    settings = build_pipeline_settings(args, config, cfg.data.source_path)
    print_path(run_pipeline(scene, waypoints, settings))


if __name__ == "__main__":
    main()
