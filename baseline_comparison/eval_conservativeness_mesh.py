#!/usr/bin/env python3
"""Brute-force mesh collision conservativeness against a ground-truth mesh.

Copied from eval_conservativeness.py, with the estimated checker replaced by
MeshCollisionChecker (CPU float64 sphere-to-triangle surface queries).

Example:
    conda run -n 3dgs_un python baseline_comparison/eval_conservativeness_mesh.py \
        cfg/planning/simbox.yaml --sphere-radius 0.1 --grid-resolution 0.2 \
        --output-prefix results/mesh_conservativeness --no-visualize

Collision mesh defaults to model.model_path/mesh/latest/mesh_lv10_adaptive.ply.
GT defaults to data.source_path/scene_mesh.ply from the model config.yaml.
--mesh overrides the collision mesh; --gt-mesh overrides the ground truth.
Neither mesh treats enclosed volume as occupied without surface contact.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

# Run as a script from this folder: make the project importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from baseline_comparison.run_mesh_baseline import (  # noqa: E402
    resolve_collision_mesh_path,
    resolve_ground_truth_mesh_path,
)
from robot_collision.conservativeness import load_ground_truth_mesh  # noqa: E402
from robot_collision.conservativeness_grid import (  # noqa: E402
    add_grid_arguments,
    add_report_arguments,
    evaluate_collision_checker,
    label_grid,
    load_gt_mesh,
    load_mesh_test_config,
    validate_grid_arguments,
    validate_report_arguments,
    visualize_classification_errors,
    wireframe_geometry,
    write_grid_report,
)
from robot_collision.mesh_checker import MeshCollisionChecker  # noqa: E402
from robot_collision.swept_mesh_collision import BACKEND  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare reconstructed-mesh sphere collision estimates "
            "against a ground-truth triangle mesh over a brute-force 3D grid."))
    parser.add_argument("config", help="Path to a planning YAML (model path and optional crop bounds)")
    parser.add_argument(
        "--mesh", "--collision-mesh", dest="collision_mesh",
        help="Collision mesh override; defaults to model_path/mesh/latest/mesh_lv10_adaptive.ply")
    parser.add_argument(
        "--gt-mesh",
        help="GT mesh override; defaults to conservativeness.mesh_path or dataset scene_mesh.ply")
    add_grid_arguments(parser)
    add_report_arguments(parser, "conservativeness_mesh")
    args = parser.parse_args(argv)
    validate_grid_arguments(parser, args)
    validate_report_arguments(parser, args)
    return args


def main(argv=None) -> dict:
    cli = parse_args(argv)
    config = load_mesh_test_config(cli.config)
    collision_mesh_path = str(resolve_collision_mesh_path(config, cli.collision_mesh))
    explicit_gt = cli.gt_mesh if cli.gt_mesh is not None else config.gt_mesh_path
    mesh_path = str(resolve_ground_truth_mesh_path(config.model_path, explicit_gt))

    print(f"[CONFIG] {config.config_path}")
    mesh, topology = load_gt_mesh(mesh_path)
    grid = label_grid(mesh, config, cli, dtype=np.float64)

    print(f"[Estimated] loading collision mesh: {collision_mesh_path}")
    collision_mesh = load_ground_truth_mesh(collision_mesh_path)
    started = time.perf_counter()
    checker = MeshCollisionChecker(collision_mesh, cli.grid_resolution, cli.mesh_chunk_size)
    build_seconds = time.perf_counter() - started
    print(f"[Estimated] checker=mesh, backend={BACKEND}, "
          f"faces={len(collision_mesh.faces):,}, index_time={build_seconds:.3f}s")
    started = time.perf_counter()
    estimated, _, _ = evaluate_collision_checker(
        checker, grid.points, cli.sphere_radius, checker_name="Mesh",
        progress_every=cli.progress_every)
    seconds = time.perf_counter() - started

    false_negative = ~estimated & grid.collision
    summary = write_grid_report(
        cli.output_prefix,
        {
            "config": config.config_path,
            "model_path": config.model_path,
            "mesh_path": mesh_path,
            "mesh_watertight": topology["mesh_watertight"],
            "mesh_component_count": topology["component_count"],
            "mesh_watertight_component_count": topology["watertight_component_count"],
            "gt_backend": grid.backend,
            "collision_checker": "mesh",
            "collision_backend": BACKEND,
            "collision_mesh_path": collision_mesh_path,
            "collision_semantics": "surfaces_only",
            "conservativeness_scope": "sampled_grid_points",
            "estimated_checker_resolution": float(checker.resolution),
            "sphere_radius": float(cli.sphere_radius),
            "grid_resolution": float(cli.grid_resolution),
        },
        grid, estimated,
        {
            "collision_mesh_index": build_seconds,
            "estimated_collision": seconds,
            "estimated_collision_per_point": seconds / len(grid.points) if len(grid.points) else 0.0,
        },
        summary_only=cli.summary_only,
        extra_arrays={
            "false_negative_indices": np.flatnonzero(false_negative),
            "false_negative_points": grid.points[false_negative],
        },
        show_plot=not cli.no_visualize,
        result_label="conservative_on_sampled_grid")
    if not cli.no_visualize:
        wireframe = wireframe_geometry(collision_mesh)
        visualize_classification_errors(
            mesh,
            [] if wireframe is None else [("Collision mesh", wireframe)],
            grid.points, estimated, grid.collision,
            title="Conservativeness Errors: GT + Collision Meshes",
            point_size=cli.error_point_size,
            max_false_positive_labels=cli.max_false_positive_labels,
            max_false_negative_labels=cli.max_false_negative_labels)
    return summary


if __name__ == "__main__":
    main()
