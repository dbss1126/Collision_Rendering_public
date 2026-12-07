import time

import torch
import svraster_cuda

from src.utils import octree_utils


def _clear_frozen_vox_geo(voxel_model):
    if hasattr(voxel_model, "frozen_vox_geo"):
        del voxel_model.frozen_vox_geo
    if voxel_model._geo_grid_pts is not None:
        voxel_model._geo_grid_pts.requires_grad_(True)


def _drop_voxel_sh_channels(voxel_model):
    num_voxels = voxel_model.num_voxels
    device = voxel_model.octpath.device
    voxel_model.active_sh_degree = 0
    voxel_model.max_sh_degree = 0
    voxel_model._sh0 = torch.zeros(
        (num_voxels, 3),
        dtype=torch.float32,
        device=device).requires_grad_()
    voxel_model._shs = torch.empty(
        (num_voxels, 0, 3),
        dtype=torch.float32,
        device=device).requires_grad_()


def _is_cuda_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def _encode_grid_keys(grid_key: torch.Tensor, target_level: int) -> torch.Tensor:
    """Encode finest-level integer XYZ grid keys into sortable int64 scalars."""
    stride = (1 << int(target_level)) + 1
    key = grid_key.long()
    return key[:, 0] * (stride * stride) + key[:, 1] * stride + key[:, 2]


@torch.no_grad()
def estimate_preprocessed_voxel_count(voxel_model, crop_min=None, crop_max=None):
    if voxel_model.num_voxels == 0:
        return {
            "target_level": None,
            "initial_voxels": 0,
            "after_subdivide_voxels": 0,
            "estimated_final_voxels": 0,
            "fill_domain_voxels": 0,
            "crop_overlaps": False,
            "ijk_min": None,
            "ijk_max": None,
        }

    target_level = int(voxel_model.octlevel.max().item())
    octlevel = voxel_model.octlevel.detach().view(-1, 1).contiguous()
    existing_ijk = svraster_cuda.utils.octpath_2_ijk(
        voxel_model.octpath.detach().contiguous(),
        octlevel)

    level_delta = target_level - octlevel.view(-1).long()
    scale = torch.bitwise_left_shift(torch.ones_like(level_delta), level_delta)
    subdiv_counts = torch.bitwise_left_shift(torch.ones_like(level_delta), 3 * level_delta)
    after_subdivide_voxels = int(subdiv_counts.sum().item())

    child_min = existing_ijk * scale.view(-1, 1)
    child_max = (existing_ijk + 1) * scale.view(-1, 1) - 1
    ijk_min = child_min.min(dim=0).values
    ijk_max = child_max.max(dim=0).values

    target_vox_size = torch.ldexp(
        voxel_model.scene_extent,
        torch.tensor(-target_level, dtype=torch.int32, device=voxel_model.octpath.device))
    scene_min = voxel_model.scene_center - 0.5 * voxel_model.scene_extent

    if crop_min is not None:
        crop_min_t = torch.as_tensor(crop_min, dtype=torch.float32, device=voxel_model.octpath.device)
        crop_ijk_min = torch.ceil((crop_min_t - scene_min) / target_vox_size - 0.5).long()
        ijk_min = torch.maximum(ijk_min, crop_ijk_min)
    if crop_max is not None:
        crop_max_t = torch.as_tensor(crop_max, dtype=torch.float32, device=voxel_model.octpath.device)
        crop_ijk_max = torch.floor((crop_max_t - scene_min) / target_vox_size - 0.5).long()
        ijk_max = torch.minimum(ijk_max, crop_ijk_max)

    grid_limit = (1 << target_level) - 1
    ijk_min = ijk_min.clamp(0, grid_limit)
    ijk_max = ijk_max.clamp(0, grid_limit)
    crop_overlaps = not bool((ijk_min > ijk_max).any().item())

    if crop_overlaps:
        domain_shape = (ijk_max - ijk_min + 1).long()
        fill_domain_voxels = int(domain_shape.prod().item())
        estimated_final_voxels = fill_domain_voxels
        ijk_min_list = ijk_min.detach().cpu().tolist()
        ijk_max_list = ijk_max.detach().cpu().tolist()
    else:
        fill_domain_voxels = 0
        estimated_final_voxels = after_subdivide_voxels
        ijk_min_list = None
        ijk_max_list = None

    return {
        "target_level": target_level,
        "initial_voxels": voxel_model.num_voxels,
        "after_subdivide_voxels": after_subdivide_voxels,
        "estimated_final_voxels": estimated_final_voxels,
        "fill_domain_voxels": fill_domain_voxels,
        "crop_overlaps": crop_overlaps,
        "ijk_min": ijk_min_list,
        "ijk_max": ijk_max_list,
    }


@torch.no_grad()
def preprocess_voxel_map(
        voxel_model,
        crop_min=None,
        crop_max=None,
        max_voxels=5_000_000,
        drop_sh=True,
        fill_value=-20.0,
        fill_domain="existing_aabb"):
    """Densify the in-memory sparse voxel map at the finest existing level."""
    if fill_domain not in {"existing_aabb", "crop"}:
        raise ValueError(
            "[VoxelPreprocess] fill_domain must be 'existing_aabb' or 'crop', "
            f"got {fill_domain!r}.")
    if fill_domain == "crop" and (crop_min is None or crop_max is None):
        raise ValueError("[VoxelPreprocess] fill_domain='crop' requires crop_min and crop_max.")

    if voxel_model.num_voxels == 0:
        print("[VoxelPreprocess] skipped: model has no voxels")
        return voxel_model

    if not torch.cuda.is_available():
        raise RuntimeError("Voxel preprocessing requires CUDA tensors from SparseVoxelModel.")

    start_time = time.time()
    initial_voxels = voxel_model.num_voxels
    target_level = int(voxel_model.octlevel.max().item())

    _clear_frozen_vox_geo(voxel_model)
    if drop_sh:
        _drop_voxel_sh_channels(voxel_model)

    subdiv_rounds = 0
    while True:
        subdivide_mask = (voxel_model.octlevel.view(-1) < target_level)
        if not bool(subdivide_mask.any().item()):
            break
        voxel_model.subdividing(subdivide_mask)
        subdiv_rounds += 1

    subdivided_voxels = voxel_model.num_voxels
    voxel_model.freeze_vox_geo()

    existing_octpath = voxel_model.octpath.detach().contiguous()
    existing_octlevel = voxel_model.octlevel.detach().contiguous()
    existing_sh0 = voxel_model._sh0.detach().contiguous()
    existing_shs = voxel_model._shs.detach().contiguous()
    existing_density8 = voxel_model.frozen_vox_geo.detach().contiguous()
    existing_grid_key = voxel_model.grid_pts_key.detach().contiguous()
    existing_grid_value = voxel_model._geo_grid_pts.detach().contiguous()

    existing_ijk = svraster_cuda.utils.octpath_2_ijk(existing_octpath, existing_octlevel)
    ijk_min = existing_ijk.min(dim=0).values
    ijk_max = existing_ijk.max(dim=0).values

    target_vox_size = torch.ldexp(
        voxel_model.scene_extent,
        torch.tensor(-target_level, dtype=torch.int32, device="cuda"))
    scene_min = voxel_model.scene_center - 0.5 * voxel_model.scene_extent

    grid_limit = (1 << target_level) - 1
    if fill_domain == "crop":
        crop_min_t = torch.as_tensor(crop_min, dtype=torch.float32, device="cuda")
        crop_max_t = torch.as_tensor(crop_max, dtype=torch.float32, device="cuda")
        # Include target-level cells whose voxel AABB overlaps the crop cube.
        crop_ijk_min = torch.floor((crop_min_t - scene_min) / target_vox_size).long()
        crop_ijk_max = torch.floor((crop_max_t - scene_min) / target_vox_size).long()
        if bool(((crop_ijk_min > grid_limit) | (crop_ijk_max < 0)).any().item()):
            print("[VoxelPreprocess] skipped fill: "
                  "fill_domain=crop, crop does not overlap scene bounds")
            return voxel_model
        ijk_min = crop_ijk_min
        ijk_max = crop_ijk_max
    else:
        if crop_min is not None:
            crop_min_t = torch.as_tensor(crop_min, dtype=torch.float32, device="cuda")
            crop_ijk_min = torch.ceil((crop_min_t - scene_min) / target_vox_size - 0.5).long()
            ijk_min = torch.maximum(ijk_min, crop_ijk_min)
        if crop_max is not None:
            crop_max_t = torch.as_tensor(crop_max, dtype=torch.float32, device="cuda")
            crop_ijk_max = torch.floor((crop_max_t - scene_min) / target_vox_size - 0.5).long()
            ijk_max = torch.minimum(ijk_max, crop_ijk_max)

    ijk_min = ijk_min.clamp(0, grid_limit)
    ijk_max = ijk_max.clamp(0, grid_limit)

    if bool((ijk_min > ijk_max).any().item()):
        print("[VoxelPreprocess] skipped fill: "
              f"fill_domain={fill_domain}, crop has no target-level cells inside scene bounds")
        return voxel_model

    crop_domain_mask = (
        (existing_ijk >= ijk_min.view(1, 3)) &
        (existing_ijk <= ijk_max.view(1, 3))
    ).all(dim=1)
    pruned_existing_count = int((~crop_domain_mask).sum().item())
    if pruned_existing_count:
        existing_octpath = existing_octpath[crop_domain_mask].contiguous()
        existing_octlevel = existing_octlevel[crop_domain_mask].contiguous()
        existing_sh0 = existing_sh0[crop_domain_mask].contiguous()
        existing_shs = existing_shs[crop_domain_mask].contiguous()
        existing_density8 = existing_density8[crop_domain_mask].contiguous()
        existing_ijk = existing_ijk[crop_domain_mask].contiguous()

    domain_shape = (ijk_max - ijk_min + 1).long()
    dense_count = int(domain_shape.prod().item())
    if max_voxels is not None and max_voxels > 0 and dense_count > max_voxels:
        raise ValueError(
            "[VoxelPreprocess] dense fill would create "
            f"{dense_count} target-level voxels, exceeding --voxel_preprocess_max_voxels "
            f"({max_voxels}). Tighten --crop_min/--crop_max or raise/disable the cap.")

    domain_shape_cpu = domain_shape.detach().cpu().tolist()
    nx, ny, nz = (int(domain_shape_cpu[0]), int(domain_shape_cpu[1]), int(domain_shape_cpu[2]))
    ijk_min_cpu = ijk_min.detach().cpu().tolist()

    existing_octpath_flat = existing_octpath.view(-1)
    sorted_existing_octpath = torch.sort(existing_octpath_flat).values
    existing_grid_code = _encode_grid_keys(existing_grid_key, target_level)
    sorted_grid_code, grid_order = torch.sort(existing_grid_code)
    sorted_grid_value = existing_grid_value[grid_order]
    fill_scalar = torch.as_tensor(
        fill_value,
        dtype=existing_grid_value.dtype,
        device=existing_grid_value.device)

    filled_octpath_chunks = []
    filled_density_chunks = []
    missing_candidate_count = 0
    preprocess_chunk_size = 262_144

    for flat_start in range(0, dense_count, preprocess_chunk_size):
        flat_end = min(flat_start + preprocess_chunk_size, dense_count)
        flat = torch.arange(flat_start, flat_end, dtype=torch.int64, device="cuda")
        local_z = flat % nz
        local_y = (flat // nz) % ny
        local_x = flat // (ny * nz)
        dense_ijk = torch.stack([
            local_x + int(ijk_min_cpu[0]),
            local_y + int(ijk_min_cpu[1]),
            local_z + int(ijk_min_cpu[2]),
        ], dim=1)
        dense_level = torch.full(
            (len(dense_ijk), 1),
            target_level,
            dtype=torch.int8,
            device="cuda")
        dense_octpath = svraster_cuda.utils.ijk_2_octpath(dense_ijk, dense_level)
        if len(sorted_existing_octpath) == 0:
            existing_match = torch.zeros(
                len(dense_octpath),
                dtype=torch.bool,
                device=dense_octpath.device)
        else:
            oct_pos = torch.searchsorted(sorted_existing_octpath, dense_octpath.view(-1))
            oct_safe_pos = oct_pos.clamp_max(len(sorted_existing_octpath) - 1)
            existing_match = (
                (oct_pos < len(sorted_existing_octpath)) &
                (sorted_existing_octpath[oct_safe_pos] == dense_octpath.view(-1)))
        missing_octpath_chunk = dense_octpath[~existing_match].contiguous()
        if len(missing_octpath_chunk) == 0:
            continue

        missing_candidate_count += int(len(missing_octpath_chunk))
        missing_level_chunk = torch.full(
            (len(missing_octpath_chunk), 1),
            target_level,
            dtype=torch.int8,
            device="cuda")
        missing_grid_key = octree_utils.gen_gridpoints_coordinate(
            missing_octpath_chunk,
            missing_level_chunk).reshape(-1, 3).contiguous()
        missing_grid_code = _encode_grid_keys(missing_grid_key, target_level)
        grid_pos = torch.searchsorted(sorted_grid_code, missing_grid_code)
        grid_safe_pos = grid_pos.clamp_max(max(len(sorted_grid_code) - 1, 0))
        corner_exists_flat = (
            (grid_pos < len(sorted_grid_code)) &
            (sorted_grid_code[grid_safe_pos] == missing_grid_code))

        missing_density_flat = torch.full(
            (len(missing_grid_code), existing_grid_value.shape[1]),
            fill_scalar.item(),
            dtype=existing_grid_value.dtype,
            device=existing_grid_value.device)
        if bool(corner_exists_flat.any().item()):
            missing_density_flat[corner_exists_flat] = sorted_grid_value[
                grid_safe_pos[corner_exists_flat]]

        if existing_grid_value.shape[1] != 1:
            raise ValueError("[VoxelPreprocess] expected one geometry value per grid point.")
        missing_density8 = missing_density_flat.reshape(len(missing_octpath_chunk), 8)
        filled_octpath_chunks.append(missing_octpath_chunk)
        filled_density_chunks.append(missing_density8.contiguous())

    if filled_octpath_chunks:
        missing_octpath = torch.cat(filled_octpath_chunks, dim=0).contiguous()
        missing_density8 = torch.cat(filled_density_chunks, dim=0).contiguous()
        missing_count = len(missing_octpath)
        missing_level = torch.full(
            (missing_count, 1),
            target_level,
            dtype=torch.int8,
            device="cuda")

        all_octpath = torch.cat([existing_octpath, missing_octpath], dim=0).contiguous()
        all_octlevel = torch.cat([existing_octlevel, missing_level], dim=0).contiguous()
        all_density8 = torch.cat([existing_density8, missing_density8], dim=0).contiguous()

        fill_sh0 = torch.zeros(
            (missing_count, existing_sh0.shape[1]),
            dtype=existing_sh0.dtype,
            device=existing_sh0.device)
        fill_shs = torch.zeros(
            (missing_count, *existing_shs.shape[1:]),
            dtype=existing_shs.dtype,
            device=existing_shs.device)
        all_sh0 = torch.cat([existing_sh0, fill_sh0], dim=0).contiguous()
        all_shs = torch.cat([existing_shs, fill_shs], dim=0).contiguous()
    else:
        missing_count = 0
        all_octpath = existing_octpath
        all_octlevel = existing_octlevel
        all_density8 = existing_density8
        all_sh0 = existing_sh0
        all_shs = existing_shs

    _clear_frozen_vox_geo(voxel_model)
    voxel_model.octpath = all_octpath
    voxel_model.octlevel = all_octlevel
    voxel_model._sh0 = all_sh0.requires_grad_()
    voxel_model._shs = all_shs.requires_grad_()
    voxel_model._subdiv_p = torch.ones(
        (voxel_model.num_voxels, 1),
        dtype=torch.float32,
        device="cuda").requires_grad_()

    geo_grid_pts = torch.zeros(
        (voxel_model.num_grid_pts, 1),
        dtype=all_density8.dtype,
        device=all_density8.device)
    geo_grid_pts.index_reduce_(
        dim=0,
        index=voxel_model.vox_key.flatten(),
        source=all_density8.reshape(-1, 1),
        reduce="mean",
        include_self=False)
    voxel_model._geo_grid_pts = geo_grid_pts.contiguous().requires_grad_()
    voxel_model.freeze_vox_geo()

    elapsed = time.time() - start_time
    # print("[VoxelPreprocess] "
    #       f"target_level={target_level}, "
    #       f"fill_domain={fill_domain}, "
    #       f"drop_sh={drop_sh}, "
    #       f"initial={initial_voxels}, "
    #       f"after_subdivide={subdivided_voxels}, "
    #       f"pruned_existing_outside_domain={pruned_existing_count}, "
    #       f"missing_candidates={missing_candidate_count}, "
    #       f"filled={missing_count}, "
    #       f"fill_value={float(fill_value):.6g}, "
    #       f"final={voxel_model.num_voxels}, "
    #       f"aabb_ijk_min={ijk_min.detach().cpu().tolist()}, "
    #       f"aabb_ijk_max={ijk_max.detach().cpu().tolist()}, "
    #       f"rounds={subdiv_rounds}, "
    #       f"time={elapsed:.3f}s")
    return voxel_model


def is_cuda_oom_error(exc: BaseException) -> bool:
    return _is_cuda_oom_error(exc)


def select_voxel_preprocess_modes(enabled: bool, collision_mode: str, preprocess_mode: str):
    use_local = bool(enabled and collision_mode == "spherical_render" and preprocess_mode == "local")
    use_global = bool(enabled and collision_mode == "spherical_render" and preprocess_mode == "global")
    if enabled and collision_mode != "spherical_render":
        print("[VoxelPreprocess][WARN] --preprocess_voxel_map is only supported for "
              "--collision_mode spherical_render; ignoring voxel preprocessing.")
    if use_local:
        print("[VoxelPreprocess] using local per-query preprocessing for spherical_render; "
              "the initially cropped voxel_model will not be globally densified.")
    if use_global:
        print("[VoxelPreprocess] using global preprocessing for spherical_render.")
    return use_local, use_global
