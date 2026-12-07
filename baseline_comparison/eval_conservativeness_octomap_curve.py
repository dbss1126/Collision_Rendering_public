#!/usr/bin/env python3
"""Sweep voxel.alpha_min of the OctoMap baseline on a fixed conservativeness grid.

conda run -n 3dgs_un python baseline_comparison/eval_conservativeness_octomap_curve.py \
    cfg/planning/simbox.yaml --sphere-radius 0.1 --grid-resolution 0.2 \
    --thresholds 0 0.001 0.01 0.1 1 --output-prefix results/simbox_octomap_curve

Planning voxels with alpha >= threshold enter the octree; collision.mode of the
YAML is ignored. All other settings, query points, and GT labels stay fixed.
The curve measures empirical error rates on this grid, not a safety guarantee.
"""
from pathlib import Path
import sys

# Run as a script from this folder: make the project importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from robot_collision.conservativeness_curve import SweptChecker, main
from robot_collision.conservativeness_grid import build_octomap_checker


def use_octomap(config):
    config.collision_mode = 'octomap'


OCTOMAP = SweptChecker(
    collision_mode='octomap',
    label='OctoMap',
    swept_parameter='voxel.alpha_min',
    config_attribute='voxel_alpha_min',
    decision_rule='voxel_alpha >= threshold, followed by sphere collision checks',
    build=build_octomap_checker,
    prepare_config=use_octomap)


if __name__ == '__main__':
    raise SystemExit(main(__doc__, OCTOMAP))
