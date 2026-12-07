"""Planning scenes: a collision checker and the voxels it was built from."""

from __future__ import annotations

from dataclasses import dataclass, field
import os

import numpy as np


@dataclass
class PlanningScene:
    collision_mode: str
    checker: object
    robot_radius: float
    resolution: float
    voxel_centers: np.ndarray  # (N, 3)
    voxel_sizes: np.ndarray    # (N,)
    # Checker-specific entries of the run result.
    result_fields: dict = field(default_factory=dict)


def load_spherical_render_scene(config) -> PlanningScene:
    """Scene whose collisions are rendered from a trained sparse voxel model."""
    # Imported on use: these load the CUDA voxel rasterizer, which mesh-only
    # users of this package do not need.
    from robot_collision.setup import (
        build_collision_checker,
        extract_planning_voxels,
        load_voxel_model_from_args,
    )

    voxel_model, use_local_preprocess, use_global_preprocess = (
        load_voxel_model_from_args(config))
    centers, sizes = extract_planning_voxels(
        voxel_model,
        voxel_alpha_min=config.voxel_alpha_min,
        voxel_alpha_aggregation=config.voxel_alpha_aggregation,
        crop_min=config.crop_min,
        crop_max=config.crop_max)
    save_passed_alpha_dir = config.save_passed_alpha_dir
    if save_passed_alpha_dir is not None:
        save_passed_alpha_dir = os.path.join(
            config.model_path, save_passed_alpha_dir)
    checker, _, robot_radius, resolution = build_collision_checker(
        voxel_model, centers, sizes,
        collision_mode="spherical_render",
        robot_radius=config.robot_radius,
        render_alpha_threshold=config.render_alpha_threshold,
        safety_radius=config.safety_radius,
        render_width=config.render_width,
        render_height=config.render_height,
        render_cache_resolution=config.render_cache_resolution,
        save_passed_alpha_dir=save_passed_alpha_dir,
        save_query_alpha_dir=config.save_query_alpha_dir,
        spherical_lipschitz_bound=config.spherical_lipschitz_bound,
        spherical_angular_bound=config.spherical_angular_bound,
        spherical_angular_radial_bins=config.spherical_angular_radial_bins,
        spherical_angular_dense_max_voxels=config.spherical_angular_dense_max_voxels,
        spherical_angular_debug_stats=config.spherical_angular_debug_stats,
        spherical_bound_debug_stats=config.spherical_bound_debug_stats,
        spherical_local_preprocess=use_local_preprocess,
        voxel_preprocess_max_voxels=config.voxel_preprocess_max_voxels,
        voxel_preprocess_fill_value=config.voxel_preprocess_fill_value,
        voxel_preprocess_drop_sh=not config.voxel_preprocess_keep_sh,
        voxel_map_preprocessed=use_global_preprocess)

    # One-time map preprocessing, kept out of the planning time.
    prefilter_runtime_s = checker.prepare_empty_prefilter()
    if prefilter_runtime_s is not None:
        print("[Collision] empty-space prefilter grid built in "
              f"{prefilter_runtime_s:.3f}s")
    return PlanningScene(
        "spherical_render", checker, robot_radius, resolution, centers, sizes,
        result_fields={
            "query_alpha_output_dir": checker.query_alpha_output_dir,
            "empty_prefilter_build_runtime_s": prefilter_runtime_s,
        })
