import math
import os

import numpy as np
import torch

from src.config import cfg, update_config
from src.dataloader.data_pack import DataPack
from src.sparse_voxel_model import SparseVoxelModel
from src.utils.activation_utils import exp_linear_11
from src.utils.octree_utils import octpath_decoding

from robot_collision.checkers import (
    OctoMapWrapper,
    SphericalRenderCollisionChecker,
)
from robot_collision.preprocess import (
    estimate_preprocessed_voxel_count,
    is_cuda_oom_error,
    preprocess_voxel_map,
    select_voxel_preprocess_modes,
)


def resolve_spherical_angular_radial_bins(width, height, requested_bins):
    if requested_bins is not None and int(requested_bins) > 0:
        return int(requested_bins)

    width = max(1, int(width))
    height = max(1, int(height))
    angular_delta = math.sqrt(
        (math.pi / float(width)) ** 2 +
        (math.pi / (2.0 * float(height))) ** 2)
    return max(1, int(math.ceil(1.0 / angular_delta)))


def load_svr_model(model_path, iteration, config=cfg):
    DataPack(
        source_path=config.data.source_path,
        image_dir_name=config.data.image_dir_name,
        res_downscale=config.data.res_downscale,
        res_width=config.data.res_width,
        skip_blend_alpha=config.data.skip_blend_alpha,
        alpha_is_white=config.model.white_background,
        data_device=config.data.data_device,
        use_test=config.data.eval,
        test_every=config.data.test_every,
        camera_params_only=True,
    )
    voxel_model = SparseVoxelModel(
        n_samp_per_vox=config.model.n_samp_per_vox,
        sh_degree=config.model.sh_degree,
        ss=config.model.ss,
        white_background=config.model.white_background,
        black_background=config.model.black_background,
    )
    voxel_model.load_iteration(model_path, iteration)
    voxel_model.freeze_vox_geo()
    return voxel_model


def load_voxel_model_from_args(args, config=cfg):
    update_config(os.path.join(args.model_path, "config.yaml"))
    config.port = args.port
    voxel_model = load_svr_model(args.model_path, args.iteration, config)
    use_local, use_global = maybe_preprocess_voxel_model(
        voxel_model,
        preprocess_enabled=args.preprocess_voxel_map,
        collision_mode=args.collision_mode,
        preprocess_mode=args.voxel_preprocess_mode,
        crop_min=args.crop_min,
        crop_max=args.crop_max,
        max_voxels=args.voxel_preprocess_max_voxels,
        drop_sh=not args.voxel_preprocess_keep_sh,
        fill_value=args.voxel_preprocess_fill_value,
    )
    return voxel_model, use_local, use_global


@torch.no_grad()
def crop_voxel_model(
        voxel_model,
        crop_min=None,
        crop_max=None,
        verbose=True):
    """Prune an in-memory voxel model using inclusive voxel-center bounds."""
    if crop_min is None and crop_max is None:
        return voxel_model

    centers = voxel_model.vox_center.detach()
    keep = torch.ones(
        len(centers), dtype=torch.bool, device=centers.device)
    if crop_min is not None:
        crop_min_t = torch.as_tensor(
            crop_min, dtype=centers.dtype, device=centers.device).reshape(3)
        keep &= (centers >= crop_min_t).all(dim=1)
    if crop_max is not None:
        crop_max_t = torch.as_tensor(
            crop_max, dtype=centers.dtype, device=centers.device).reshape(3)
        keep &= (centers <= crop_max_t).all(dim=1)
    if crop_min is not None and crop_max is not None:
        if bool((crop_min_t > crop_max_t).any().item()):
            raise ValueError(
                "crop_min must be less than or equal to crop_max on every axis")

    initial_voxels = int(voxel_model.num_voxels)
    kept_voxels = int(keep.sum().item())
    if kept_voxels == 0:
        raise ValueError(
            "voxel crop removed every voxel "
            f"(crop_min={crop_min}, crop_max={crop_max})")

    if kept_voxels != initial_voxels:
        was_frozen = hasattr(voxel_model, "frozen_vox_geo")
        if was_frozen:
            voxel_model.unfreeze_vox_geo()
        voxel_model.pruning(~keep)
        if was_frozen:
            voxel_model.freeze_vox_geo()

    if verbose:
        print(
            "[VoxelCrop] "
            f"{kept_voxels} / {initial_voxels} voxels kept "
            f"(min={crop_min}, max={crop_max})")
    return voxel_model


def maybe_preprocess_voxel_model(
        voxel_model,
        preprocess_enabled: bool,
        collision_mode: str,
        preprocess_mode: str,
        crop_min=None,
        crop_max=None,
        max_voxels=5_000_000,
        drop_sh=True,
        fill_value=-20.0):
    if collision_mode == "spherical_render":
        crop_voxel_model(
            voxel_model,
            crop_min=crop_min,
            crop_max=crop_max)

    use_local, use_global = select_voxel_preprocess_modes(
        preprocess_enabled,
        collision_mode,
        preprocess_mode)

    if not use_global:
        return use_local, use_global

    initial_voxels = voxel_model.num_voxels
    estimate = estimate_preprocessed_voxel_count(
        voxel_model,
        crop_min=crop_min,
        crop_max=crop_max)
    print("[VoxelPreprocess][Estimate] "
          f"target_level={estimate['target_level']}, "
          f"initial={estimate['initial_voxels']}, "
          f"after_subdivide={estimate['after_subdivide_voxels']}, "
          f"fill_domain={estimate['fill_domain_voxels']}, "
          f"estimated_final={estimate['estimated_final_voxels']}, "
          f"crop_overlaps={estimate['crop_overlaps']}, "
          f"aabb_ijk_min={estimate['ijk_min']}, "
          f"aabb_ijk_max={estimate['ijk_max']}, "
          f"max_cap={max_voxels}, "
          f"fill_value={fill_value}")
    try:
        preprocess_voxel_map(
            voxel_model,
            crop_min=crop_min,
            crop_max=crop_max,
            max_voxels=max_voxels,
            drop_sh=drop_sh,
            fill_value=fill_value)
    except RuntimeError as exc:
        if is_cuda_oom_error(exc):
            print("[VoxelPreprocess][OOM] "
                  f"initial_voxels={initial_voxels}, "
                  f"current_voxels={voxel_model.num_voxels}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        raise

    return use_local, use_global


def aggregate_voxel_geo_values(
        voxel_geo_values: torch.Tensor,
        aggregation: str = "mean") -> torch.Tensor:
    """Reduce each voxel's eight raw corner geometry values to one value."""
    if aggregation == "mean":
        return torch.mean(voxel_geo_values, dim=1)
    if aggregation == "max":
        return torch.amax(voxel_geo_values, dim=1)
    if aggregation == "min":
        return torch.amin(voxel_geo_values, dim=1)
    raise ValueError(
        "voxel alpha aggregation must be one of {mean, max, min}, "
        f"got {aggregation!r}")


def extract_planning_voxels(
        voxel_model,
        voxel_alpha_min=0.2,
        voxel_alpha_aggregation="mean",
        crop_min=None,
        crop_max=None,
        verbose=True):
    vox_center, vox_size = octpath_decoding(
        voxel_model.octpath,
        voxel_model.octlevel,
        voxel_model.scene_center,
        voxel_model.scene_extent)

    vox_center_np = vox_center.detach().cpu().numpy()
    vox_size_np = vox_size.detach().cpu().numpy().reshape(-1)

    voxel_model.freeze_vox_geo()
    vox_geo_value = aggregate_voxel_geo_values(
        voxel_model.frozen_vox_geo,
        voxel_alpha_aggregation)
    vox_alpha = 1.0 - torch.exp(-1.0 * exp_linear_11(vox_geo_value))
    vox_alpha_np = vox_alpha.detach().cpu().numpy()

    mask = vox_alpha_np >= float(voxel_alpha_min)
    if verbose:
        print(
            f"[FILTER] corner_aggregation={voxel_alpha_aggregation}, "
            f"alpha >= {float(voxel_alpha_min):.4f}: "
            f"{int(mask.sum())} / {len(mask)} voxels kept")

    if crop_min is not None or crop_max is not None:
        crop_min_arr = (
            np.array(crop_min, dtype=np.float64)
            if crop_min is not None else vox_center_np.min(axis=0))
        crop_max_arr = (
            np.array(crop_max, dtype=np.float64)
            if crop_max is not None else vox_center_np.max(axis=0))
        crop_mask = np.all(
            (vox_center_np >= crop_min_arr) & (vox_center_np <= crop_max_arr),
            axis=1)
        mask &= crop_mask
        if verbose:
            print(f"[CROP] combined filter: {int(mask.sum())} / {len(mask)} voxels kept "
                  f"(min={crop_min_arr.tolist()}, max={crop_max_arr.tolist()})")

    return vox_center_np[mask], vox_size_np[mask]


def build_collision_checker(
        voxel_model,
        vox_center_np,
        vox_size_np,
        *,
        collision_mode="octomap",
        resolution=None,
        octomap_collision_backend="auto",
        gpu_collision_batch_size=65536,
        robot_radius=None,
        render_alpha_threshold=0.1,
        safety_radius=None,
        render_width=128,
        render_height=64,
        render_cache_resolution=None,
        save_passed_alpha_dir=None,
        save_query_alpha_dir=None,
        spherical_lipschitz_bound=False,
        spherical_angular_bound=False,
        spherical_angular_radial_bins=0,
        spherical_angular_dense_max_voxels=250000,
        spherical_angular_debug_stats=False,
        spherical_bound_debug_stats=False,
        spherical_local_preprocess=False,
        spherical_local_preprocess_radius_scale=1.1,
        voxel_preprocess_max_voxels=5_000_000,
        voxel_preprocess_fill_value=-20.0,
        voxel_preprocess_drop_sh=True,
        voxel_map_preprocessed=False):
    resolution = (
        float(vox_size_np.min()) if resolution is None and len(vox_size_np) else
        0.1 if resolution is None else
        float(resolution))
    effective_robot_radius = robot_radius if robot_radius is not None else resolution * 2.0

    if collision_mode == "octomap":
        octo = OctoMapWrapper(resolution=resolution)
        octo.insert_voxels(vox_center_np.tolist(), vox_size_np.tolist())
        print("[Collision] mode=octomap")
        print("[Collision] octomap backend=pyoctomap, collision_checker=python-fcl, "
              "motion_validation=sampled")
        return octo, octo, effective_robot_radius, resolution

    if collision_mode != "spherical_render":
        raise ValueError(f"Unknown collision_mode: {collision_mode}")

    if ((spherical_lipschitz_bound or spherical_angular_bound)
            and not voxel_map_preprocessed
            and not spherical_local_preprocess):
        print("[Collision][WARN] spherical Lipschitz bounds assume continuous shared-corner "
              "trilinear voxels with no hard empty-region jumps; consider --preprocess_voxel_map.")
    resolved_angular_radial_bins = resolve_spherical_angular_radial_bins(
        render_width,
        render_height,
        spherical_angular_radial_bins)
    if spherical_angular_bound:
        print("[Collision] spherical angular mode=Full ray + angular mode, "
              f"render={int(render_width)}x{int(render_height)}, "
              f"debug_stats={bool(spherical_angular_debug_stats)}")
    checker = SphericalRenderCollisionChecker(
        voxel_model=voxel_model,
        resolution=resolution,
        width=render_width,
        height=render_height,
        alpha_threshold=render_alpha_threshold,
        safety_radius=safety_radius,
        cache_resolution=render_cache_resolution,
        save_passed_alpha_dir=save_passed_alpha_dir,
        save_query_alpha_dir=save_query_alpha_dir,
        use_lipschitz_bound=spherical_lipschitz_bound or spherical_angular_bound,
        use_angular_bound=spherical_angular_bound,
        angular_radial_bins=resolved_angular_radial_bins,
        angular_dense_max_voxels=spherical_angular_dense_max_voxels,
        angular_debug_stats=spherical_angular_debug_stats,
        bound_debug_stats=spherical_bound_debug_stats,
        local_preprocess=spherical_local_preprocess,
        local_preprocess_radius_scale=spherical_local_preprocess_radius_scale,
        local_preprocess_max_voxels=voxel_preprocess_max_voxels,
        local_preprocess_fill_value=voxel_preprocess_fill_value,
        local_preprocess_drop_sh=voxel_preprocess_drop_sh)
    print("[Collision] mode=spherical_render, "
          f"resolution={render_width}x{render_height}, "
          f"alpha_threshold={render_alpha_threshold}, "
          f"robot_radius={effective_robot_radius}, "
          f"lipschitz_bound={spherical_lipschitz_bound or spherical_angular_bound}, "
          f"per_ray_lipschitz_sum={spherical_lipschitz_bound or spherical_angular_bound}, "
          f"angular_bound={spherical_angular_bound}, "
          f"angular_debug_stats={bool(spherical_angular_debug_stats)}, "
          f"bound_debug_stats={bool(spherical_bound_debug_stats)}, "
          f"angular_bound_prepared={checker.angular_bound_enabled}, "
          f"local_preprocess={spherical_local_preprocess}, "
          f"cache_resolution={checker.cache_resolution}")
    if save_passed_alpha_dir is not None:
        print(f"[Collision] saving collision-free alpha images to {save_passed_alpha_dir}")
    return checker, None, effective_robot_radius, resolution
