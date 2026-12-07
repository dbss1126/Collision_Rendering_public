"""OctoMap baseline of run_planner.py: same planning, octree collision checks.

    python baseline_comparison/run_octomap_baseline.py cfg/planning/<scene_name>.yaml

The planning voxels are inserted into an octree and the robot sphere is checked
against it with python-fcl; collision.mode of the YAML is ignored.
"""

from __future__ import annotations

from pathlib import Path
import sys

# Run as a script from this folder: make the project importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from path_planning.cli import (
    build_pipeline_settings,
    parse_cli_args,
    print_path,
    resolve_cli_waypoints,
)
from path_planning.pipeline import run_pipeline
from path_planning.scene import PlanningScene
from path_planning.trajectory_optimizer import warm_up_trajectory_optimizer
from robot_collision.planning_config import load_planning_config

DESCRIPTION = "OctoMap path planning baseline."


def load_octomap_scene(config) -> PlanningScene:
    # Looked up on use: run_antipodal_octomap.py times these setup functions.
    from robot_collision.setup import (
        build_collision_checker,
        extract_planning_voxels,
        load_voxel_model_from_args,
    )

    voxel_model, _, _ = load_voxel_model_from_args(config)
    centers, sizes = extract_planning_voxels(
        voxel_model,
        voxel_alpha_min=config.voxel_alpha_min,
        voxel_alpha_aggregation=config.voxel_alpha_aggregation,
        crop_min=config.crop_min,
        crop_max=config.crop_max)
    octomap, _, robot_radius, resolution = build_collision_checker(
        voxel_model, centers, sizes,
        collision_mode="octomap", robot_radius=config.robot_radius)
    return PlanningScene(
        "octomap", octomap, robot_radius, resolution, centers, sizes,
        result_fields={
            "octomap_backend": "pyoctomap",
            "collision_checker": "python-fcl",
            "motion_validation": "sampled",
            "fcl_conversion_runtime_s": octomap.fcl_conversion_runtime_s,
        })


def main(argv=None) -> None:
    args = parse_cli_args(argv, DESCRIPTION)
    config = load_planning_config(args.config)
    config.collision_mode = "octomap"
    waypoints = resolve_cli_waypoints(config.waypoints, args.waypoint_overrides)

    if config.optimize_trajectory:
        warm_up_trajectory_optimizer()
    scene = load_octomap_scene(config)

    # Filled from the trained model's config while loading the scene.
    from src.config import cfg
    settings = build_pipeline_settings(args, config, cfg.data.source_path)
    settings.output.initial_collision_alpha_dir = None  # nothing is rendered
    path = run_pipeline(scene, waypoints, settings)
    if path is not None:
        print(f"[OctoMap] Exporting → {config.output}")
        scene.checker.write_bt(config.output)
    print_path(path)


if __name__ == "__main__":
    main()
