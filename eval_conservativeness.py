#!/usr/bin/env python3
"""Brute-force conservativeness of spherical collision rendering.

Compares rendered sphere collisions with a ground-truth triangle mesh over a 3D
grid. Example:

    conda run -n 3dgs_un python eval_conservativeness.py \
        cfg/planning/forest.yaml --sphere-radius 0.15 --grid-resolution 0.1 \
        --output-prefix results/conservativeness

For the baselines, see baseline_comparison/eval_conservativeness_{octomap,mesh}.py.
"""

from __future__ import annotations

import argparse
import math

from robot_collision.conservativeness_grid import (
    build_spherical_render_checker,
    load_voxel_test_config,
    parse_voxel_test_args,
    run_voxel_grid_test,
)


def collision_threshold(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError(
            "collision threshold must be finite and in [0, 1]")
    return parsed


def add_threshold_argument(parser) -> None:
    parser.add_argument(
        "--collision-threshold", type=collision_threshold,
        help=("Opacity/bound threshold in [0, 1]; defaults to "
              "spherical_render.alpha_threshold from the YAML"))


def main(argv=None) -> None:
    cli = parse_voxel_test_args(__doc__.splitlines()[0], argv, add_threshold_argument)
    config, mesh_path = load_voxel_test_config(cli.config, cli.mesh)
    if config.collision_mode != "spherical_render":
        raise SystemExit(
            f"collision.mode must be spherical_render, got {config.collision_mode!r} "
            "(OctoMap baseline: baseline_comparison/eval_conservativeness_octomap.py)")
    if cli.collision_threshold is not None:
        config.render_alpha_threshold = cli.collision_threshold
    threshold = config.render_alpha_threshold
    run_voxel_grid_test(
        cli, config, mesh_path, build_spherical_render_checker, "RF",
        f"[Estimated] checker=spherical_render, collision_threshold={threshold:.6f}",
        {
            "collision_checker": "spherical_render",
            "octomap_backend": None,
            "collision_threshold": float(threshold),
        })


if __name__ == "__main__":
    main()
