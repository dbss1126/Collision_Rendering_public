#!/usr/bin/env python3
"""Brute-force conservativeness of the OctoMap baseline.

Compares octree sphere collisions with a ground-truth triangle mesh over a 3D
grid. Planning voxels with alpha >= voxel.alpha_min enter the octree;
collision.mode of the YAML is ignored. Example:

    conda run -n 3dgs_un python baseline_comparison/eval_conservativeness_octomap.py \
        cfg/planning/forest.yaml --sphere-radius 0.15 --grid-resolution 0.1 \
        --output-prefix results/octomap_conservativeness
"""

from __future__ import annotations

from pathlib import Path
import sys

# Run as a script from this folder: make the project importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from robot_collision.conservativeness_grid import (  # noqa: E402
    build_octomap_checker,
    load_voxel_test_config,
    parse_voxel_test_args,
    run_voxel_grid_test,
)


def main(argv=None) -> None:
    cli = parse_voxel_test_args(__doc__.splitlines()[0], argv)
    config, mesh_path = load_voxel_test_config(cli.config, cli.mesh)
    config.collision_mode = "octomap"
    run_voxel_grid_test(
        cli, config, mesh_path, build_octomap_checker, "OctoMap",
        "[Estimated] checker=octomap, "
        f"backend={config.octomap_collision_backend}, "
        f"voxel_alpha_min={config.voxel_alpha_min:.6f}, "
        "collision_threshold=not_applicable",
        {
            "collision_checker": "octomap",
            "octomap_backend": config.octomap_collision_backend,
            "collision_threshold": None,
        })


if __name__ == "__main__":
    main()
