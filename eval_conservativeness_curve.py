#!/usr/bin/env python3
"""Sweep spherical_render.alpha_threshold on a fixed conservativeness grid.

conda run -n 3dgs_un python eval_conservativeness_curve.py \
    cfg/planning/simbox.yaml --sphere-radius 0.1 --grid-resolution 0.2 \
    --thresholds 0 0.001 0.01 0.1 1 --output-prefix results/simbox_curve

All other settings, query points, and GT labels stay fixed. The curve measures
empirical error rates on this grid, not a safety guarantee. For the OctoMap
baseline, use baseline_comparison/eval_conservativeness_octomap_curve.py.
"""
from robot_collision.conservativeness_curve import SweptChecker, main
from robot_collision.conservativeness_grid import build_spherical_render_checker


def require_spherical_render(config):
    if config.collision_mode != 'spherical_render':
        raise ValueError(
            f'collision.mode must be spherical_render, got {config.collision_mode!r} '
            '(OctoMap baseline: baseline_comparison/eval_conservativeness_octomap_curve.py)')


SPHERICAL_RENDER = SweptChecker(
    collision_mode='spherical_render',
    label='SVRaster',
    swept_parameter='spherical_render.alpha_threshold',
    config_attribute='render_alpha_threshold',
    decision_rule='tested_alpha > threshold',
    build=build_spherical_render_checker,
    prepare_config=require_spherical_render)


if __name__ == '__main__':
    raise SystemExit(main(__doc__, SPHERICAL_RENDER))
