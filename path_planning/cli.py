"""Command line and settings shared by run_planner.py and its baselines."""

from __future__ import annotations

import argparse
import os

import numpy as np

from path_planning.settings import (
    ConservativenessSettings,
    OptimizerSettings,
    OutputSettings,
    PipelineSettings,
    PlannerSettings,
    VisualizationSettings,
)
from path_planning.visualization import (
    resolve_dataset_mesh_path,
    resolve_scene_mesh_path,
)


def build_cli_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("config", help="path to a planning YAML")
    parser.add_argument(
        "--waypoint", "--waypoints",
        dest="waypoint_overrides", action="append", nargs=3, type=float,
        metavar=("X", "Y", "Z"),
        help="override planning.waypoints; repeat once per XYZ waypoint and "
             "provide at least two")
    parser.add_argument(
        "--no-visualize", action="store_true",
        help="skip the blocking final Open3D visualization window")
    parser.add_argument(
        "--visualize-on-failure", action="store_true",
        help="show a 3D scene with recorded collision queries only when path "
             "planning fails")
    parser.add_argument(
        "--no-path-mesh-export", action="store_true",
        help="do not write visualization.path_mesh_output")
    parser.add_argument(
        "--bspline-fit-without-optimization", action="store_true",
        help="when trajectory optimization is disabled, return the B-spline "
             "fitted to the planner path (no collision validation)")
    parser.add_argument(
        "--run-result-json",
        help="atomically write final trajectory, planner/optimizer timings, "
             "and run status as JSON")
    parser.add_argument(
        "--collision-timing-csv",
        help="write one row per collision check (phase, time, cache hit, "
             "result, point) to this CSV")
    return parser


def parse_cli_args(argv, description: str) -> argparse.Namespace:
    parser = build_cli_parser(description)
    args = parser.parse_args(argv)
    if args.waypoint_overrides is not None and len(args.waypoint_overrides) < 2:
        parser.error("--waypoint must be repeated at least twice")
    return args


def resolve_cli_waypoints(config_waypoints, waypoint_overrides) -> list[np.ndarray]:
    """Use repeated CLI waypoints when present, otherwise retain YAML values."""
    selected = (
        config_waypoints if waypoint_overrides is None else waypoint_overrides)
    return [np.array(waypoint, dtype=float) for waypoint in selected]


def build_pipeline_settings(args, config, dataset_path: str) -> PipelineSettings:
    """Combine CLI arguments and the planning config (paths made absolute)."""
    def in_model_dir(path):
        return None if path is None else os.path.join(config.model_path, path)

    conservativeness = ConservativenessSettings()
    if config.conservativeness_enabled:
        prefix = os.path.expanduser(
            config.conservativeness_output_prefix or "initial_rrt_conservativeness")
        conservativeness = ConservativenessSettings(
            enabled=True,
            mesh_path=os.path.abspath(resolve_dataset_mesh_path(
                dataset_path, config.conservativeness_mesh_path)),
            output_prefix=os.path.abspath(in_model_dir(prefix)),
            gt_backend=config.conservativeness_gt_backend,
            mesh_chunk_size=config.conservativeness_mesh_chunk_size)

    return PipelineSettings(
        planner=PlannerSettings.from_config(config),
        optimizer=OptimizerSettings.from_config(config),
        conservativeness=conservativeness,
        visualization=VisualizationSettings(
            show=not args.no_visualize,
            show_on_failure=args.visualize_on_failure,
            show_grid=config.show_grid,
            mode=config.visualization_mode,
            scene_mesh_path=resolve_scene_mesh_path(
                config.visualization_mode, dataset_path,
                config.visualization_mesh_path),
            max_voxels=config.max_visualization_voxels),
        output=OutputSettings(
            path_mesh=(None if args.no_path_mesh_export
                       else in_model_dir(config.path_mesh_output)),
            run_result_json=args.run_result_json,
            run_result_context={
                "planning_config": os.path.abspath(args.config),
                "model_path": os.path.abspath(config.model_path),
                "dataset_source_path": os.path.abspath(
                    os.path.expanduser(dataset_path)),
                "ground_truth_mesh_path": os.path.abspath(
                    resolve_dataset_mesh_path(dataset_path)),
                "gt_backend": config.conservativeness_gt_backend,
                "gt_mesh_chunk_size": config.conservativeness_mesh_chunk_size,
            },
            collision_timing_csv=args.collision_timing_csv,
            initial_collision_alpha_dir=in_model_dir(
                config.traj_opt_initial_collision_alpha_dir
                or "trajopt_initial_collision_alpha")),
        optimize_trajectory=config.optimize_trajectory,
        bspline_fit_without_optimization=args.bspline_fit_without_optimization)


def print_path(path) -> None:
    if path is None:
        print("\nNo path found.")
        return
    print(f"\nPath waypoints ({len(path)}):")
    for index, point in enumerate(path):
        print(f"  [{index:3d}]  {point}")
