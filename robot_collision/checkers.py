import math
import os
import zlib
import time

import cv2
import imageio
import numpy as np
import torch
import svraster_cuda

from src.cameras import MiniCam
from src.sparse_voxel_model import SparseVoxelModel
from src.utils.image_utils import im_tensor2np
from robot_collision.preprocess import preprocess_voxel_map
from robot_collision.alpha_diagnostics import AlphaQueryWriter

try:
    import pyoctomap
    HAS_OCTOMAP = True
except ImportError:
    HAS_OCTOMAP = False
    print("[WARN] pyoctomap not installed - OctoMap collision mode is unavailable.")


def _show_plot_with_auto_close(plt, fig, seconds: float = 5.0) -> None:
    """Show an interactive Matplotlib figure and close it after a timeout."""
    timeout_s = max(0.0, float(seconds))
    if timeout_s == 0.0:
        plt.close(fig)
        return

    timer = fig.canvas.new_timer(
        interval=max(1, int(round(timeout_s * 1000.0))))
    timer.single_shot = True
    timer.add_callback(plt.close, fig)
    timer.start()
    try:
        plt.show(block=True)
    finally:
        timer.stop()
        plt.close(fig)


def _voxel_lipschitz_array_from_dense_corners(
        corner_values: np.ndarray,
        voxel_size: float) -> np.ndarray:
    values = np.asarray(corner_values, dtype=np.float64)
    nx, ny, nz = (int(values.shape[0] - 1), int(values.shape[1] - 1), int(values.shape[2] - 1))
    inv_size = 1.0 / float(voxel_size)
    max_sq = np.zeros((nx, ny, nz), dtype=np.float64)
    for a in (0, 1):
        xs = slice(a, a + nx)
        for b in (0, 1):
            ys = slice(b, b + ny)
            for c in (0, 1):
                zs = slice(c, c + nz)
                dx = (values[1:nx + 1, ys, zs] - values[0:nx, ys, zs]) * inv_size
                dy = (values[xs, 1:ny + 1, zs] - values[xs, 0:ny, zs]) * inv_size
                dz = (values[xs, ys, 1:nz + 1] - values[xs, ys, 0:nz]) * inv_size
                max_sq = np.maximum(max_sq, dx * dx + dy * dy + dz * dz)
    return np.sqrt(max_sq).reshape(-1)


def _voxel_lipschitz_from_dense_corners_torch(
        corner_values: torch.Tensor,
        voxel_size: float) -> torch.Tensor:
    """Torch port of _voxel_lipschitz_array_from_dense_corners (same op order)."""
    values = corner_values.to(torch.float64)
    nx, ny, nz = (int(values.shape[0] - 1), int(values.shape[1] - 1), int(values.shape[2] - 1))
    inv_size = 1.0 / float(voxel_size)
    max_sq = torch.zeros((nx, ny, nz), dtype=torch.float64, device=values.device)
    for a in (0, 1):
        xs = slice(a, a + nx)
        for b in (0, 1):
            ys = slice(b, b + ny)
            for c in (0, 1):
                zs = slice(c, c + nz)
                dx = (values[1:nx + 1, ys, zs] - values[0:nx, ys, zs]) * inv_size
                dy = (values[xs, 1:ny + 1, zs] - values[xs, 0:ny, zs]) * inv_size
                dz = (values[xs, ys, 1:nz + 1] - values[xs, ys, 0:nz]) * inv_size
                max_sq = torch.maximum(max_sq, dx * dx + dy * dy + dz * dz)
    return torch.sqrt(max_sq).reshape(-1)


class OctoMapWrapper:
    """
    pyoctomap map with FCL sphere collision checks and sampled motion validation.
    """

    def __init__(self, resolution: float = 0.1):
        self.resolution = resolution
        self.occupied_voxels: list[tuple[np.ndarray, float]] = []  # (center, size)
        self.collision_query_points: list[np.ndarray] = []
        self.collision_query_occupied: list[bool] = []

        if not HAS_OCTOMAP:
            raise ImportError(
                "OctoMap collision mode requires pyoctomap in the active environment.")
        from robot_collision.octomap_fcl import FclOctreeSnapshot
        self._fcl_snapshot = FclOctreeSnapshot(resolution)
        self._tree = pyoctomap.OcTree(resolution)

    # ------------------------------------------------------------------
    def insert_voxels(self, xyz_list: list, size_list: list) -> None:
        """
        Insert pre-computed voxels.

        Parameters
        ----------
        xyz_list  : list of (x, y, z) – voxel centres
        size_list : list of float      – corresponding voxel edge lengths
        """
        assert len(xyz_list) == len(size_list), \
            "xyz_list and size_list must have the same length."

        self._fcl_snapshot.valid = False
        for (x, y, z), sz in zip(xyz_list, size_list):
            self.occupied_voxels.append((np.array([x, y, z], dtype=float), float(sz)))

            if HAS_OCTOMAP and self._tree is not None:
                self._tree.updateNode([x, y, z], True)

        if HAS_OCTOMAP and self._tree is not None:
            self._tree.updateInnerOccupancy()
        self._fcl_snapshot.rebuild(self._tree)

    # ------------------------------------------------------------------
    @property
    def fcl_conversion_runtime_s(self) -> float:
        return self._fcl_snapshot.conversion_runtime_s

    def is_occupied(self, point: np.ndarray, margin: float = 0.0) -> bool:
        """Test a full sphere against occupied cells; unknown cells are free.

        Nonpositive margins retain the native point lookup. Positive margins
        use geometric sphere–box intersections on the cached FCL octree.
        """
        query_point = np.asarray(point, dtype=np.float32).copy()
        if margin <= 0.0:
            node = self._tree.search(point.tolist())
            occupied = node is not None and self._tree.isNodeOccupied(node)
        else:
            occupied = self._fcl_snapshot.collides(point, margin)
        self.collision_query_points.append(query_point)
        self.collision_query_occupied.append(bool(occupied))
        return bool(occupied)

    # ------------------------------------------------------------------
    def get_collision_query_points(self) -> np.ndarray:
        if not self.collision_query_points:
            return np.empty((0, 3), dtype=np.float32)
        return np.asarray(self.collision_query_points, dtype=np.float32).reshape(-1, 3)

    # ------------------------------------------------------------------
    def get_collision_query_occupied(self) -> np.ndarray:
        return np.asarray(self.collision_query_occupied, dtype=bool)

    # ------------------------------------------------------------------
    def segment_free(self, a: np.ndarray, b: np.ndarray,
                     margin: float = 0.0,
                     collision_check_resolution: float | None = None) -> bool:
        """
        Return True if the segment a→b is collision-free.
        Default spacing is half the voxel resolution. Motion between samples
        is not checked continuously.
        """
        length = float(np.linalg.norm(b - a))
        if length < 1e-9:
            return not self.is_occupied(a, margin)
        step = max(
            self.resolution * 0.5
            if collision_check_resolution is None
            else float(collision_check_resolution),
            1e-4)
        n_steps = max(2, int(np.ceil(length / step)) + 1)
        for t in np.linspace(0.0, 1.0, n_steps):
            if self.is_occupied(a + t * (b - a), margin):
                return False
        return True

    # ------------------------------------------------------------------
    def write_bt(self, path: str) -> None:
        """
        Write the OctoMap to a ROS-compatible binary .bt file.

        If octomap-python is available the native writeBinary() is used;
        otherwise a minimal hand-written .bt is produced that octomap_server
        can load.
        """
        if HAS_OCTOMAP and self._tree is not None:
            self._tree.writeBinary(path)
            print(f"[pyoctomap] Saved → {path}")
            return

        # ── fallback: hand-written .bt ────────────────────────────────
        # Format reference:
        #   https://github.com/OctoMap/octomap/blob/master/octomap/src/OcTree.cpp
        #
        # Header  (ASCII lines, newline-terminated)
        #   # Octomap OcTree binary file
        #   id OcTree
        #   size <N>
        #   res <resolution>
        #   data
        # Body    (zlib-compressed stream of node bytes)
        #
        # Each node byte encodes child occupancy (8 bits).
        # We write the simplest valid tree: a flat list of leaf nodes at
        # depth 1, each child bit set to occupied.

        header_lines = [
            b"# Octomap OcTree binary file\n",
            b"id OcTree\n",
            f"size {len(self.occupied_voxels)}\n".encode(),
            f"res {self.resolution}\n".encode(),
            b"data\n",
        ]

        # Build a minimal node stream: one root node whose children are
        # individual occupied leaves.  We represent each voxel as a single
        # occupied leaf byte (0xFF = all 8 children occupied, but for a
        # leaf 0x00 child-exists mask with occupied flag suffices).
        #
        # Minimal correct encoding for a leaf occupied node = 0b10000000
        # child_exists_mask=0x00, occupied=True → write two bytes per leaf:
        #   byte 0: child_exists = 0x00  (no children → leaf)
        #   byte 1: occupied flags = 0x00 (leaf is occupied by convention)
        # octomap writeBinary actually writes the tree recursively; the
        # simplest valid body is just the root node byte.
        #
        # For a proper multi-voxel tree we iterate and flag occupied slots.

        node_bytes = bytearray()
        for _ in self.occupied_voxels:
            # child_exists=0 (leaf), child_occupied=0 (leaf is occupied)
            node_bytes += b"\x00\x00"

        compressed = zlib.compress(bytes(node_bytes))

        with open(path, "wb") as f:
            for line in header_lines:
                f.write(line)
            f.write(compressed)

        print(f"[octomap] Saved (fallback) → {path}")


class GpuVoxelCollisionChecker:
    """
    GPU AABB collision checker with the same planner-facing API as OctoMapWrapper.
    It is conservative with respect to the filtered voxel boxes used to build the
    OctoMap, and falls back to the CPU checker if CUDA cannot be used.
    """

    def __init__(
            self,
            xyz_list: list,
            size_list: list,
            resolution: float,
            cpu_fallback: OctoMapWrapper,
            batch_size: int = 65536):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")
        if len(xyz_list) == 0:
            raise RuntimeError("No occupied voxels available for GPU collision checking.")

        self.resolution = float(resolution)
        self.cpu_fallback = cpu_fallback
        self.batch_size = max(1, int(batch_size))
        self.device = torch.device("cuda")
        self.backend = "gpu"
        self.disabled_reason: str | None = None
        self.num_point_batches = 0
        self.num_queries = 0
        self.num_cpu_fallback_queries = 0
        self.num_path_batches = 0
        self.num_path_sample_points = 0
        self.collision_query_points: list[np.ndarray] = []
        self.collision_query_occupied: list[np.ndarray] = []

        centers_np = np.asarray(xyz_list, dtype=np.float32)
        sizes_np = np.asarray(size_list, dtype=np.float32).reshape(-1, 1)
        self.centers = torch.as_tensor(centers_np, dtype=torch.float32, device=self.device)
        self.half_sizes = torch.as_tensor(sizes_np * 0.5, dtype=torch.float32, device=self.device)

    # ------------------------------------------------------------------
    def _disable_and_fallback(self, reason: str) -> None:
        if self.disabled_reason is None:
            self.disabled_reason = reason
            self.backend = "cpu"
            self.centers = torch.empty((0, 3), dtype=torch.float32)
            self.half_sizes = torch.empty((0, 1), dtype=torch.float32)
            print(f"[GpuVoxelCollision] Falling back to CPU: {reason}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    def points_occupied(self, points: np.ndarray, margin: float = 0.0) -> np.ndarray:
        points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        if len(points) == 0:
            return np.zeros((0,), dtype=bool)
        if self.disabled_reason is not None:
            self.num_cpu_fallback_queries += len(points)
            occupied = np.array([
                self.cpu_fallback.is_occupied(point, margin=margin)
                for point in points
            ], dtype=bool)
            self.collision_query_points.append(points.copy())
            self.collision_query_occupied.append(occupied.copy())
            return occupied

        out = np.zeros((len(points),), dtype=bool)
        try:
            with torch.no_grad():
                pair_budget = max(1, self.batch_size)
                point_chunk_size = max(1, min(len(points), int(np.sqrt(pair_budget))))
                for p0 in range(0, len(points), point_chunk_size):
                    point_chunk_np = points[p0:p0 + point_chunk_size]
                    point_chunk = torch.as_tensor(point_chunk_np, dtype=torch.float32, device=self.device)
                    occupied = torch.zeros((len(point_chunk),), dtype=torch.bool, device=self.device)
                    voxel_chunk = max(1, pair_budget // max(1, len(point_chunk)))
                    inflated_half_sizes = self.half_sizes + float(margin)

                    for v0 in range(0, len(self.centers), voxel_chunk):
                        centers = self.centers[v0:v0 + voxel_chunk]
                        half_sizes = inflated_half_sizes[v0:v0 + voxel_chunk]
                        inside_xyz = torch.abs(point_chunk[:, None, :] - centers[None, :, :]) <= half_sizes[None, :, :]
                        occupied |= inside_xyz.all(dim=2).any(dim=1)
                        if occupied.all():
                            break

                    out[p0:p0 + len(point_chunk)] = occupied.cpu().numpy()
                    self.num_point_batches += 1
            self.collision_query_points.append(points.copy())
            self.collision_query_occupied.append(out.copy())
            self.num_queries += len(points)
            return out
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            self._disable_and_fallback("CUDA out of memory during collision query")
            return self.points_occupied(points, margin=margin)

    # ------------------------------------------------------------------
    def is_occupied(self, point: np.ndarray, margin: float = 0.0) -> bool:
        return bool(self.points_occupied(np.asarray(point, dtype=np.float32)[None], margin=margin)[0])

    # ------------------------------------------------------------------
    def get_collision_query_points(self) -> np.ndarray:
        if not self.collision_query_points:
            return np.empty((0, 3), dtype=np.float32)
        return np.concatenate(self.collision_query_points, axis=0).astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    def get_collision_query_occupied(self) -> np.ndarray:
        if not self.collision_query_occupied:
            return np.empty((0,), dtype=bool)
        return np.concatenate(self.collision_query_occupied, axis=0).astype(bool, copy=False)

    # ------------------------------------------------------------------
    def segment_free(self, a: np.ndarray, b: np.ndarray, margin: float = 0.0,
                     collision_check_resolution: float | None = None) -> bool:
        samples = sample_segment_points(
            a, b, self.resolution,
            collision_check_resolution=collision_check_resolution)
        return not self.points_occupied(samples, margin=margin).any()

    # ------------------------------------------------------------------
    def path_free(self, path_arr: np.ndarray, margin: float = 0.0,
                  resolution: float | None = None,
                  collision_samples: int | None = None,
                  collision_check_resolution: float | None = None) -> bool:
        samples = sample_path_points(
            path_arr,
            self.resolution if resolution is None else resolution,
            collision_samples,
            collision_check_resolution=collision_check_resolution)
        if len(samples) == 0:
            return True

        occupied = self.points_occupied(samples, margin=margin)
        self.num_path_batches += 1
        self.num_path_sample_points += len(samples)
        return not occupied.any()

    # ------------------------------------------------------------------
    def print_stats(self) -> None:
        print("[GpuVoxelCollision] "
              f"backend={self.backend}, queries={self.num_queries}, "
              f"point_batches={self.num_point_batches}, "
              f"path_batches={self.num_path_batches}, "
              f"path_sample_points={self.num_path_sample_points}, "
              f"cpu_fallback_queries={self.num_cpu_fallback_queries}")


class SphericalRenderCollisionChecker:
    """
    Collision checker with the same planner-facing interface as OctoMapWrapper.
    A query point is occupied if the robot-radius spherical opacity test exceeds
    the configured alpha threshold.
    """

    def __init__(
            self,
            voxel_model,
            resolution: float,
            width: int = 128,
            height: int = 64,
            alpha_threshold: float = 0.1,
            safety_radius: float | None = None,
            cache_resolution: float | None = None,
            save_passed_alpha_dir: str | None = None,
            use_lipschitz_bound: bool = False,
            use_angular_bound: bool = False,
            angular_radial_bins: int = 16,
            angular_dense_max_voxels: int = 250000,
            angular_debug_stats: bool = False,
            bound_debug_stats: bool = False,
            local_preprocess: bool = False,
            local_preprocess_radius_scale: float = 1.1,
            local_preprocess_max_voxels: int = 5_000_000,
            local_preprocess_fill_value: float = -20.0,
            local_preprocess_drop_sh: bool = True,
            save_query_alpha_dir: str | None = None):
        self.voxel_model = voxel_model
        self.resolution = float(resolution)
        self.width = int(width)
        self.height = int(height)
        self.alpha_threshold = float(alpha_threshold)
        self.safety_radius = None if safety_radius is None else float(safety_radius)
        self.cache_resolution = self.resolution if cache_resolution is None else float(cache_resolution)
        self.save_passed_alpha_dir = save_passed_alpha_dir
        self.use_lipschitz_bound = bool(use_lipschitz_bound)
        self.use_angular_bound = bool(use_angular_bound)
        if self.use_angular_bound and not self.use_lipschitz_bound:
            print("[Collision][WARN] --spherical_angular_bound requires the spherical Lipschitz "
                  "path; enabling it for this checker.")
            self.use_lipschitz_bound = True
        self.angular_radial_bins = max(1, int(angular_radial_bins))
        self.angular_dense_max_voxels = int(angular_dense_max_voxels)
        self.angular_debug_stats = bool(angular_debug_stats)
        self.bound_debug_stats = bool(bound_debug_stats)
        self.local_preprocess = bool(local_preprocess)
        self.local_preprocess_radius_scale = float(local_preprocess_radius_scale)
        self.local_preprocess_max_voxels = int(local_preprocess_max_voxels)
        self.local_preprocess_fill_value = float(local_preprocess_fill_value)
        self.local_preprocess_drop_sh = bool(local_preprocess_drop_sh)
        self.cache: dict[tuple[int, int, int, int],
                         tuple[bool, float, float, float, float, int | None]] = {}
        self.num_renders = 0
        self.num_cache_hits = 0
        self.num_passed_alpha_saved = 0
        self.collision_check_times: list[float] = []
        self.collision_check_cache_hits: list[bool] = []
        self.collision_query_points: list[np.ndarray] = []
        self.collision_query_occupied: list[bool] = []
        self.num_local_preprocess = 0
        self.num_local_preprocess_empty = 0
        self.num_local_preprocess_voxels = 0
        self.num_bound_evals = 0
        self.num_angular_bound_evals = 0
        self.last_tau_error = 0.0
        self.max_tau_error = 0.0
        self.last_lraw = 0.0
        self.max_lraw = 0.0
        self.last_alpha_raw = 0.0
        self.last_alpha_test = 0.0
        self.num_collision_checks = 0
        self.last_lipschitz_sum = 0.0
        self.max_lipschitz_sum = 0.0
        self.last_lipschitz_sum_mean = 0.0
        self.max_lipschitz_sum_mean = 0.0
        self.last_tau_error_mean = 0.0
        self.max_tau_error_mean = 0.0
        self.last_lraw_mean = 0.0
        self.max_lraw_mean = 0.0
        self.last_hit_count_max = 0
        self.max_hit_count = 0
        self.last_angular_tau_error = 0.0
        self.max_angular_tau_error = 0.0
        self.last_angular_tau_error_mean = 0.0
        self.max_angular_tau_error_mean = 0.0
        self.last_angular_eval_time = 0.0
        self.step_sz_scale = float(svraster_cuda.meta.STEP_SZ_SCALE)
        self.angular_grid = None
        self.angular_voxel_lipschitz = None
        self.angular_voxel_centers_world = None
        self.angular_voxel_lipschitz_array = None
        self.angular_voxel_centers_world_cuda = None
        self.angular_voxel_lipschitz_cuda = None
        self.angular_voxel_half_diag = 0.0
        self.angular_bound_enabled = False
        self.angular_cuda_fallback_warned = False
        self.bound_alpha_cuda_fallback_warned = False
        self.collision_stage_times: dict[str, list[float]] = {
            "local_preprocess": [],
            "alpha_render": [],
            "bound_prepare": [],
            # Trajectory-objective renders (only timed when profiling).
            "opt_camera": [],
            "opt_alpha_jacobian": [],
            "opt_alpha_render": [],
            "opt_aggregate": [],
            "ray_lipschitz": [],
            "angular_bound": [],
            "alpha_upper_reduce": [],
        }
        self.last_angular_candidate_count = 0
        self.max_angular_candidate_count = 0
        # Synchronized per-stage timing outside bound debugging (e.g. the
        # trajectory optimizer's timing_debug mode).
        self.profile_stages = False
        self.num_opt_jacobian_renders = 0
        self.num_opt_loss_renders = 0
        if self.safety_radius is not None:
            print("[Collision] --safety_radius is ignored for --collision_mode spherical_render; "
                  "robot radius and --render_alpha_threshold are used.")
        if self.local_preprocess:
            if not hasattr(self.voxel_model, "frozen_vox_geo"):
                self.voxel_model.freeze_vox_geo()
            print("[Collision] spherical local preprocessing enabled, "
                  f"cube_edge_scale={2.0 * self.local_preprocess_radius_scale:.3f}*robot_radius, "
                  f"max_voxels={self.local_preprocess_max_voxels}, "
                  f"fill_value={self.local_preprocess_fill_value:.6g}")
        else:
            self._prepare_lipschitz_bound()
        if self.save_passed_alpha_dir is not None:
            os.makedirs(self.save_passed_alpha_dir, exist_ok=True)
        self._query_alpha_writer = (
            None if save_query_alpha_dir is None else
            AlphaQueryWriter(save_query_alpha_dir, self.width, self.height))
        self.query_alpha_output_dir = (
            None if self._query_alpha_writer is None else
            str(self._query_alpha_writer.directory))

    # ------------------------------------------------------------------
    def _cache_key(self, point: np.ndarray, robot_radius: float):
        if self.cache_resolution <= 0:
            return None
        q = np.round(point / self.cache_resolution).astype(np.int64)
        q_robot_radius = int(round(robot_radius / self.cache_resolution))
        return (int(q[0]), int(q[1]), int(q[2]), q_robot_radius)

    # ------------------------------------------------------------------
    def _prepare_lipschitz_bound(self, voxel_model=None) -> None:
        voxel_model = self.voxel_model if voxel_model is None else voxel_model
        self.voxel_centers = None
        self.voxel_half_sizes = None
        self.voxel_sizes = None
        self.voxel_geos = None
        self.angular_grid = None
        self.angular_voxel_lipschitz = None
        self.angular_voxel_centers_world = None
        self.angular_voxel_lipschitz_array = None
        self.angular_voxel_centers_world_cuda = None
        self.angular_voxel_lipschitz_cuda = None
        self.angular_voxel_half_diag = 0.0
        self.angular_bound_enabled = False
        if not self.use_lipschitz_bound:
            return

        if not hasattr(voxel_model, "frozen_vox_geo"):
            voxel_model.freeze_vox_geo()
        geos = voxel_model.frozen_vox_geo.detach()
        self.voxel_geos = geos

        self.voxel_centers = voxel_model.vox_center.detach()
        self.voxel_sizes = voxel_model.vox_size.detach().reshape(-1, 1)
        self.voxel_half_sizes = 0.5 * self.voxel_sizes
        if self.use_angular_bound:
            self._prepare_angular_bound(voxel_model)

    # ------------------------------------------------------------------
    def _prepare_angular_bound(self, voxel_model) -> None:
        """Build the dense proof grid for the angular bound on the model's device.

        Equivalent to the former NumPy implementation (same validity checks,
        same first-occurrence corner assignment, float64 Lipschitz values) but
        without host round-trips, since it runs once per bounded query.
        """
        with torch.no_grad():
            centers = self.voxel_centers.detach()
            device = centers.device
            sizes = self.voxel_sizes.detach().reshape(-1).to(torch.float64)
            geos = self.voxel_geos.detach().reshape(-1, 8).to(torch.float64)
            if len(centers) == 0:
                print("[Collision][WARN] angular bound disabled: voxel model has no voxels.")
                return

            min_size = float(sizes.min().item())
            max_size = float(sizes.max().item())
            tol = max(1e-6 * max(min_size, 1.0), 1e-8)
            if abs(max_size - min_size) > tol:
                print("[Collision][WARN] angular bound disabled: dense proof grid requires a "
                      f"uniform finest voxel size, but sizes range [{min_size:.6g}, {max_size:.6g}]. "
                      "Run --preprocess_voxel_map first.")
                return

            voxel_size = min_size
            levels = voxel_model.octlevel.detach().reshape(-1)
            min_level = int(levels.min().item())
            max_level = int(levels.max().item())
            if min_level != max_level:
                print("[Collision][WARN] angular bound disabled: dense proof grid requires a "
                      f"uniform finest octree level, but levels range [{min_level}, {max_level}]. "
                      "Run --preprocess_voxel_map first.")
                return

            # Octree coordinates are the exact grid topology. Reconstructing these
            # indices from float32 world-space centers is unreliable at fine levels
            # because division by a very small voxel size amplifies rounding error.
            global_ijk = svraster_cuda.utils.octpath_2_ijk(
                voxel_model.octpath.detach().contiguous(),
                voxel_model.octlevel.detach().reshape(-1, 1).contiguous())
            global_ijk = global_ijk.detach().to(device=device, dtype=torch.int64)
            ijk = global_ijk - global_ijk.min(dim=0, keepdim=True).values

            shape = ijk.max(dim=0).values + 1
            shape_list = [int(v) for v in shape.tolist()]
            dense_voxels = shape_list[0] * shape_list[1] * shape_list[2]
            if self.angular_dense_max_voxels > 0 and dense_voxels > self.angular_dense_max_voxels:
                print("[Collision][WARN] angular bound disabled: dense proof grid would contain "
                      f"{dense_voxels} voxels, above --spherical_angular_dense_max_voxels "
                      f"{self.angular_dense_max_voxels}.")
                return

            flat_key = (ijk[:, 0] * shape_list[1] + ijk[:, 1]) * shape_list[2] + ijk[:, 2]
            sorted_cell_keys, cell_order = torch.sort(flat_key, stable=True)
            unique_cell_count = int(1 + (sorted_cell_keys[1:] != sorted_cell_keys[:-1]).sum().item())
            if unique_cell_count != len(ijk):
                print("[Collision][WARN] angular bound disabled: proof grid contains "
                      f"{len(ijk) - unique_cell_count} duplicate cells.")
                return
            if unique_cell_count != dense_voxels:
                missing = dense_voxels - unique_cell_count
                print("[Collision][WARN] angular bound disabled: proof grid has "
                      f"{missing} missing cells inside its AABB. Run --preprocess_voxel_map so "
                      "empty cells are explicit zero-valued voxels.")
                return

            cx, cy, cz = (v + 1 for v in shape_list)
            offsets = torch.tensor([
                [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
                [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1],
            ], dtype=torch.int64, device=device)
            corner_ijk = (ijk[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
            corner_values_in = geos.reshape(-1)
            corner_flat_key = (corner_ijk[:, 0] * cy + corner_ijk[:, 1]) * cz + corner_ijk[:, 2]
            # Keep the first occurrence of every corner key, like np.unique's
            # return_index, so shared corners get identical values.
            sorted_keys, order = torch.sort(corner_flat_key, stable=True)
            first = torch.ones_like(sorted_keys, dtype=torch.bool)
            first[1:] = sorted_keys[1:] != sorted_keys[:-1]
            unique_corner_keys = sorted_keys[first]
            if len(unique_corner_keys) != cx * cy * cz:
                print("[Collision][WARN] angular bound disabled: dense proof grid has unassigned "
                      "corner values.")
                return
            corner_values = torch.empty(cx * cy * cz, dtype=torch.float64, device=device)
            corner_values[unique_corner_keys] = corner_values_in[order[first]]

            self.angular_grid = None
            self.angular_voxel_lipschitz = None
            # The Lipschitz array is flattened in C-order. Sort the original
            # world-space centers by the matching integer cell key so both arrays
            # retain an exact one-to-one correspondence without regenerating center
            # coordinates through floating-point arithmetic.
            self.angular_voxel_lipschitz_array = None
            self.angular_voxel_centers_world = None
            self._angular_lipschitz_tensor = _voxel_lipschitz_from_dense_corners_torch(
                corner_values.reshape(cx, cy, cz), voxel_size)
            self._angular_centers_tensor = centers.index_select(0, cell_order)
            if centers.is_cuda:
                self.angular_voxel_centers_world_cuda = (
                    self._angular_centers_tensor.to(torch.float32).contiguous())
                self.angular_voxel_lipschitz_cuda = (
                    self._angular_lipschitz_tensor.to(torch.float32).contiguous())
        self.angular_voxel_half_diag = 0.5 * math.sqrt(3.0) * float(voxel_size)
        self.angular_bound_enabled = True

    # ------------------------------------------------------------------
    # Host copies of the angular proof grid, materialized only on demand
    # (CPU fallback, diagnostics, tests).
    @property
    def angular_voxel_centers_world(self):
        value = self.__dict__.get("_angular_centers_np")
        tensor = self.__dict__.get("_angular_centers_tensor")
        if value is None and tensor is not None:
            value = tensor.detach().cpu().numpy().astype(np.float64)
            self._angular_centers_np = value
        return value

    @angular_voxel_centers_world.setter
    def angular_voxel_centers_world(self, value):
        self._angular_centers_np = value
        self._angular_centers_tensor = None

    @property
    def angular_voxel_lipschitz_array(self):
        value = self.__dict__.get("_angular_lipschitz_np")
        tensor = self.__dict__.get("_angular_lipschitz_tensor")
        if value is None and tensor is not None:
            value = tensor.detach().cpu().numpy()
            self._angular_lipschitz_np = value
        return value

    @angular_voxel_lipschitz_array.setter
    def angular_voxel_lipschitz_array(self, value):
        self._angular_lipschitz_np = value
        self._angular_lipschitz_tensor = None

    # ------------------------------------------------------------------
    def _make_camera(self, point: np.ndarray) -> MiniCam:
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, 3] = point.astype(np.float32)
        return MiniCam(
            c2w=c2w,
            fovx=np.deg2rad(90.0),
            fovy=np.deg2rad(90.0),
            width=self.width,
            height=self.height,
            near=1e-4,
            camera_model="spherical",
            image_name="spherical_collision_query")

    # ------------------------------------------------------------------
    def _make_camera_tensor(self, point: torch.Tensor) -> MiniCam:
        """Build a spherical camera without copying its center through CPU."""
        device = self.voxel_model.vox_center.device
        point = torch.as_tensor(
            point, dtype=torch.float32, device=device).detach().reshape(3)
        c2w = torch.eye(4, dtype=torch.float32, device=device)
        w2c = torch.eye(4, dtype=torch.float32, device=device)
        c2w[:3, 3] = point
        w2c[:3, 3] = -point

        # MiniCam's regular constructor always creates a new CUDA tensor and
        # performs a matrix inverse. Populate the same fields directly so
        # trajectory optimization can keep camera centers on the render GPU.
        cam = MiniCam.__new__(MiniCam)
        cam.image_name = "spherical_collision_query"
        cam.c2w = c2w.contiguous()
        cam.w2c = w2c.contiguous()
        cam.fovx = np.deg2rad(90.0)
        cam.fovy = np.deg2rad(90.0)
        cam.camera_model = "spherical"
        cam.image_width = self.width
        cam.image_height = self.height
        cam.cx_p = 0.5
        cam.cy_p = 0.5
        cam.near = 1e-4
        cam.depth = None
        cam.mask = None
        return cam

    # ------------------------------------------------------------------
    def _make_local_preprocessed_model(self, point: np.ndarray, robot_radius: float):
        if not self.local_preprocess:
            return self.voxel_model

        half_extent = self.local_preprocess_radius_scale * float(robot_radius)
        crop_min = np.asarray(point, dtype=np.float32) - half_extent
        crop_max = np.asarray(point, dtype=np.float32) + half_extent

        source = self.voxel_model
        if not hasattr(source, "frozen_vox_geo"):
            source.freeze_vox_geo()
        centers = source.vox_center.detach()
        sizes = source.vox_size.detach().reshape(-1)
        half_sizes = 0.5 * sizes
        crop_min_t = torch.as_tensor(crop_min, dtype=centers.dtype, device=centers.device)
        crop_max_t = torch.as_tensor(crop_max, dtype=centers.dtype, device=centers.device)
        overlap = (
            (centers + half_sizes[:, None] >= crop_min_t) &
            (centers - half_sizes[:, None] <= crop_max_t)
        ).all(dim=1)
        keep_idx = overlap.nonzero(as_tuple=False).view(-1)
        if len(keep_idx) == 0:
            self.num_local_preprocess_empty += 1
            return None

        local_density8 = source.frozen_vox_geo.detach()[keep_idx].contiguous()
        empty_threshold = float(self.local_preprocess_fill_value) + 1e-6
        if bool((local_density8 <= empty_threshold).all().item()):
            self.num_local_preprocess_empty += 1
            return None

        local_model = SparseVoxelModel(
            n_samp_per_vox=source.n_samp_per_vox,
            sh_degree=0,
            ss=source.ss,
            white_background=source.white_background,
            black_background=source.black_background)
        local_model.octpath_init(
            scene_center=source.scene_center.detach(),
            scene_extent=source.scene_extent.detach(),
            octpath=source.octpath.detach()[keep_idx].contiguous(),
            octlevel=source.octlevel.detach()[keep_idx].contiguous(),
            rgb=0.0,
            shs=0.0,
            density=0.0)
        local_geo_grid_pts = torch.zeros(
            (local_model.num_grid_pts, 1),
            dtype=local_density8.dtype,
            device=local_density8.device)
        local_geo_grid_pts.index_reduce_(
            dim=0,
            index=local_model.vox_key.flatten(),
            source=local_density8.reshape(-1, 1),
            reduce="mean",
            include_self=False)
        local_model._geo_grid_pts = local_geo_grid_pts.contiguous().requires_grad_()
        preprocess_voxel_map(
            local_model,
            crop_min=crop_min,
            crop_max=crop_max,
            max_voxels=self.local_preprocess_max_voxels,
            drop_sh=self.local_preprocess_drop_sh,
            fill_value=self.local_preprocess_fill_value,
            fill_domain="crop")
        self.num_local_preprocess += 1
        self.num_local_preprocess_voxels += int(local_model.num_voxels)
        return local_model

    # ------------------------------------------------------------------
    def _profile_stage(self, name: str, operation):
        """Time a collision stage when bound debugging is enabled.

        CUDA work is asynchronous, so accurate attribution requires stream
        synchronization at both stage boundaries. Keep this strictly behind
        the existing debug flag to avoid perturbing normal planning latency.
        """
        if not (getattr(self, "bound_debug_stats", False) or
                getattr(self, "profile_stages", False)):
            return operation()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = operation()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.collision_stage_times[name].append(time.perf_counter() - start)
        return result

    # ------------------------------------------------------------------
    def _draw_alpha_stats(
            self,
            frame: np.ndarray,
            alpha: torch.Tensor,
            alpha_max: float,
            bounded_alpha_max: float | None = None,
            tau_error: float | None = None) -> np.ndarray:
        alpha_mean = alpha.mean().item()
        text_lines = [
            f"max alpha: {alpha_max:.4f}",
            f"mean alpha: {alpha_mean:.4f}",
        ]
        if bounded_alpha_max is not None:
            text_lines.append(f"bound alpha: {bounded_alpha_max:.4f}")
        if tau_error is not None:
            text_lines.append(f"tau error: {tau_error:.4f}")

        out = frame.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.35, min(out.shape[:2]) / 900.0)
        thickness = max(1, int(round(font_scale * 2)))
        margin = max(6, int(round(font_scale * 14)))
        line_gap = max(3, int(round(font_scale * 8)))

        text_sizes = [
            cv2.getTextSize(line, font, font_scale, thickness)[0]
            for line in text_lines
        ]
        block_width = max(size[0] for size in text_sizes)
        line_height = max(size[1] for size in text_sizes)
        x = max(margin, out.shape[1] - block_width - margin)
        y = margin + line_height

        for line in text_lines:
            cv2.putText(out, line, (x, y), font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
            cv2.putText(out, line, (x, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
            y += line_height + line_gap

        return out

    # ------------------------------------------------------------------
    def _save_alpha_image(
            self,
            alpha: torch.Tensor,
            alpha_max: float,
            out_path: str,
            bounded_alpha_max: float | None = None,
            tau_error: float | None = None) -> None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        frame = im_tensor2np(alpha.repeat(3, 1, 1))
        frame = self._draw_alpha_stats(
            frame,
            alpha,
            alpha_max,
            bounded_alpha_max=bounded_alpha_max,
            tau_error=tau_error)
        imageio.imwrite(out_path, frame)

    # ------------------------------------------------------------------
    def _save_passed_alpha(
            self,
            alpha: torch.Tensor,
            alpha_max: float,
            bounded_alpha_max: float | None = None,
            tau_error: float | None = None) -> None:
        if self.save_passed_alpha_dir is None:
            return

        filename = f"{self.num_passed_alpha_saved:06d}.png"
        self._save_alpha_image(
            alpha,
            alpha_max,
            os.path.join(self.save_passed_alpha_dir, filename),
            bounded_alpha_max=bounded_alpha_max,
            tau_error=tau_error)
        self.num_passed_alpha_saved += 1

    # ------------------------------------------------------------------
    def _render_alpha(self, cam: MiniCam, radius: float, voxel_model=None):
        alpha = self._render_alpha_tensor(cam, radius, voxel_model=voxel_model)
        return alpha, alpha.max().item()

    # ------------------------------------------------------------------
    def _render_alpha_tensor(
            self, cam: MiniCam, radius: float, voxel_model=None):
        voxel_model = self.voxel_model if voxel_model is None else voxel_model
        render_pkg = voxel_model.render(
            cam,
            color_mode="dontcare",
            output_T=True,
            ss=1.0,
            inside_only_radius=radius)
        return 1.0 - render_pkg["T"]


    # ------------------------------------------------------------------
    def _alpha_and_center_jacobian(
            self,
            point: np.ndarray,
            robot_radius: float):
        point = torch.as_tensor(
            point,
            dtype=torch.float32,
            device=self.voxel_model.vox_center.device)
        return self._alpha_and_center_jacobian_tensor(point, robot_radius)

    # ------------------------------------------------------------------
    def _alpha_and_center_jacobian_tensor(
            self,
            point: torch.Tensor,
            robot_radius: float):
        query_voxel_model = self.voxel_model

        if not hasattr(query_voxel_model, "frozen_vox_geo"):
            query_voxel_model.freeze_vox_geo()
        cam = self._profile_stage(
            "opt_camera", lambda: self._make_camera_tensor(point))
        raster_settings = svraster_cuda.renderer.RasterSettings(
            color_mode="dontcare",
            n_samp_per_vox=max(int(query_voxel_model.n_samp_per_vox), 1),
            image_width=self.width,
            image_height=self.height,
            tanfovx=cam.tanfovx,
            tanfovy=cam.tanfovy,
            cx=cam.cx,
            cy=cam.cy,
            w2c_matrix=cam.w2c,
            c2w_matrix=cam.c2w,
            near=cam.near,
            inside_only_radius=float(robot_radius))
        alpha, jacobian = self._profile_stage(
            "opt_alpha_jacobian",
            lambda: svraster_cuda.renderer.spherical_alpha_camera_center_grad(
                raster_settings,
                query_voxel_model.octpath,
                query_voxel_model.vox_center,
                query_voxel_model.vox_size,
                query_voxel_model.frozen_vox_geo))
        self.num_renders += 1
        self.num_opt_jacobian_renders = (
            getattr(self, "num_opt_jacobian_renders", 0) + 1)
        return alpha, jacobian

    # ------------------------------------------------------------------
    @staticmethod
    def _aggregate_alpha_and_gradient_tensor(
            alpha: torch.Tensor,
            jacobian: torch.Tensor,
            aggregation: str,
            top_n: int) -> tuple[torch.Tensor, torch.Tensor]:
        flat_alpha = alpha.reshape(-1)
        flat_jacobian = jacobian.reshape(-1, 3)
        if aggregation == "mean":
            loss = flat_alpha.mean()
            gradient = flat_jacobian.mean(dim=0)
        elif aggregation == "top_n":
            k = min(max(int(top_n), 1), int(flat_alpha.numel()))
            _, indices = torch.topk(flat_alpha, k=k, sorted=False)
            loss = flat_alpha[indices].mean()
            gradient = flat_jacobian[indices].mean(dim=0)
        else:
            raise ValueError(
                f"alpha aggregation must be 'mean' or 'top_n', got {aggregation!r}")
        return loss.detach(), gradient.detach()

    # ------------------------------------------------------------------
    @staticmethod
    def _aggregate_alpha_and_gradient(
            alpha: torch.Tensor,
            jacobian: torch.Tensor,
            aggregation: str,
            top_n: int) -> tuple[float, np.ndarray]:
        loss, gradient = (
            SphericalRenderCollisionChecker.
            _aggregate_alpha_and_gradient_tensor(
                alpha, jacobian, aggregation, top_n))
        return (
            float(loss.cpu().item()),
            gradient.cpu().numpy().astype(np.float64, copy=False))

    # ------------------------------------------------------------------
    def alpha_loss_and_center_gradient_tensor(
            self,
            point: torch.Tensor,
            margin: float,
            aggregation: str = "mean",
            top_n: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
        """Return collision loss and analytical center gradient on CUDA."""
        robot_radius = max(float(margin), 1e-6)
        with torch.no_grad():
            alpha, jacobian = self._alpha_and_center_jacobian_tensor(
                point, robot_radius)
            return self._profile_stage(
                "opt_aggregate",
                lambda: self._aggregate_alpha_and_gradient_tensor(
                    alpha, jacobian, aggregation, top_n))

    # ------------------------------------------------------------------
    def alpha_loss_and_center_gradient(
            self,
            point: np.ndarray,
            margin: float,
            aggregation: str = "mean",
            top_n: int = 32) -> tuple[float, np.ndarray]:
        loss, gradient = self.alpha_loss_and_center_gradient_tensor(
            torch.as_tensor(
                point,
                dtype=torch.float32,
                device=self.voxel_model.vox_center.device),
            margin,
            aggregation=aggregation,
            top_n=top_n)
        return (
            float(loss.cpu().item()),
            gradient.cpu().numpy().astype(np.float64, copy=False))

    # ------------------------------------------------------------------
    def alpha_loss_tensor(
            self,
            point: torch.Tensor,
            margin: float,
            aggregation: str = "mean",
            top_n: int = 32) -> torch.Tensor:
        """Return rendered collision loss without synchronizing to CPU."""
        robot_radius = max(float(margin), 1e-6)
        if aggregation not in ("mean", "top_n"):
            raise ValueError(
                f"alpha aggregation must be 'mean' or 'top_n', "
                f"got {aggregation!r}")
        with torch.no_grad():
            cam = self._profile_stage(
                "opt_camera", lambda: self._make_camera_tensor(point))
            alpha = self._profile_stage(
                "opt_alpha_render",
                lambda: self._render_alpha_tensor(
                    cam, robot_radius, voxel_model=self.voxel_model))
            self.num_renders += 1
            self.num_opt_loss_renders = (
                getattr(self, "num_opt_loss_renders", 0) + 1)

            def aggregate():
                flat_alpha = alpha.reshape(-1)
                if aggregation == "mean":
                    return flat_alpha.mean().detach()
                k = min(max(int(top_n), 1), int(flat_alpha.numel()))
                return torch.topk(
                    flat_alpha, k=k, sorted=False).values.mean().detach()
            return self._profile_stage("opt_aggregate", aggregate)

    # ------------------------------------------------------------------
    def alpha_loss(
            self,
            point: np.ndarray,
            margin: float,
            aggregation: str = "mean",
            top_n: int = 32) -> float:
        loss = self.alpha_loss_tensor(
            torch.as_tensor(
                point,
                dtype=torch.float32,
                device=self.voxel_model.vox_center.device),
            margin,
            aggregation=aggregation,
            top_n=top_n)
        return float(loss.cpu().item())

    # ------------------------------------------------------------------
    def _ray_lipschitz_maps(self, cam: MiniCam, radius: float, voxel_model=None):
        voxel_model = self.voxel_model if voxel_model is None else voxel_model
        raster_settings = svraster_cuda.renderer.RasterSettings(
            color_mode="dontcare",
            n_samp_per_vox=max(int(voxel_model.n_samp_per_vox), 1),
            image_width=self.width,
            image_height=self.height,
            tanfovx=cam.tanfovx,
            tanfovy=cam.tanfovy,
            cx=cam.cx,
            cy=cam.cy,
            w2c_matrix=cam.w2c,
            c2w_matrix=cam.c2w,
            near=cam.near,
            inside_only_radius=radius)
        return svraster_cuda.renderer.ray_lipschitz_maps(
            raster_settings,
            voxel_model.octpath,
            voxel_model.vox_center,
            voxel_model.vox_size,
            self.voxel_geos)

    # ------------------------------------------------------------------
    def _spherical_pixel_dirs_np(self, cam: MiniCam) -> np.ndarray:
        c2w = cam.c2w.detach().cpu().numpy()
        rot = c2w[:3, :3].astype(np.float64)
        x = np.arange(self.width, dtype=np.float64)
        y = np.arange(self.height, dtype=np.float64)
        xx, yy = np.meshgrid(x, y)
        theta = ((xx + 0.5 - float(cam.cx)) / float(self.width)) * (2.0 * np.pi)
        phi = ((yy + 0.5 - float(cam.cy)) / float(self.height)) * np.pi
        cos_phi = np.cos(phi)
        dirs_cam = np.stack([
            np.sin(theta) * cos_phi,
            np.sin(phi),
            np.cos(theta) * cos_phi,
        ], axis=-1)
        dirs_world = dirs_cam @ rot.T
        norms = np.linalg.norm(dirs_world, axis=-1, keepdims=True)
        return dirs_world / np.maximum(norms, 1e-12)

    # ------------------------------------------------------------------
    def _local_angular_error_bound_np(
            self,
            center_dir: np.ndarray,
            radial_edges: np.ndarray,
            shifted_centers: np.ndarray,
            center_norms: np.ndarray,
            angular_delta: float) -> float:
        eps = 0.0
        half_diag = self.angular_voxel_half_diag
        lvals = self.angular_voxel_lipschitz_array
        center_dir = np.asarray(center_dir, dtype=np.float64).reshape(3)
        for r0, r1 in zip(radial_edges[:-1], radial_edges[1:]):
            radial_mask = (
                (center_norms + half_diag >= float(r0)) &
                (np.maximum(center_norms - half_diag, 0.0) <= float(r1)))
            if not np.any(radial_mask):
                continue

            local_centers = shifted_centers[radial_mask]
            local_norms = center_norms[radial_mask]
            near_origin = local_norms <= half_diag
            angular_hits = near_origin.copy()
            far_mask = ~near_origin
            if np.any(far_mask):
                far_norms = local_norms[far_mask]
                cos_angle = np.clip(
                    (local_centers[far_mask] @ center_dir) / far_norms,
                    -1.0,
                    1.0)
                center_angle = np.arccos(cos_angle)
                angular_inflation = np.arcsin(np.minimum(1.0, half_diag / far_norms))
                angular_hits[far_mask] = center_angle <= angular_delta + angular_inflation

            if np.any(angular_hits):
                G = float(np.max(lvals[radial_mask][angular_hits]))
                eps += G * (float(r1) * float(r1) - float(r0) * float(r0)) * 0.5
        return float(2.0 * math.sin(0.5 * angular_delta) * eps)

    # ------------------------------------------------------------------
    def _angular_tau_error_map(self, cam: MiniCam, radius: float,
                               device: torch.device,
                               dtype: torch.dtype) -> torch.Tensor | None:
        self.last_angular_candidate_count = 0
        if not self.angular_bound_enabled:
            return None

        start_time = time.time()
        # Half-pixel angular covering radius for the spherical image grid.
        angular_delta = math.sqrt(
            (math.pi / float(self.width)) ** 2 +
            (math.pi / (2.0 * float(self.height))) ** 2)

        if (self.angular_voxel_centers_world_cuda is not None and
                self.angular_voxel_lipschitz_cuda is not None and
                hasattr(svraster_cuda.renderer, "angular_tau_error_map")):
            try:
                angular_centers = self.angular_voxel_centers_world_cuda
                angular_lipschitz = self.angular_voxel_lipschitz_cuda
                origin = cam.c2w[:3, 3].to(
                    device=angular_centers.device,
                    dtype=torch.float32)
                shifted = angular_centers - origin.reshape(1, 3)
                dist = torch.linalg.norm(shifted, dim=1)
                half_diag = float(self.angular_voxel_half_diag)
                radial_mask = (dist + half_diag >= 0.0) & (dist - half_diag <= float(radius))
                candidate_idx = radial_mask.nonzero(as_tuple=False).reshape(-1)
                candidate_count = int(candidate_idx.numel())
                self.last_angular_candidate_count = candidate_count
                self.max_angular_candidate_count = max(
                    self.max_angular_candidate_count, candidate_count)
                if candidate_count == 0:
                    tau_error_map = torch.zeros(
                        (self.height, self.width),
                        dtype=dtype,
                        device=device)
                    self.num_angular_bound_evals += 1
                    self.last_angular_eval_time = time.time() - start_time
                    print("[SphericalAngularBound] "
                          f"eval={self.num_angular_bound_evals}, "
                          "mode=radial_shell_gpu, "
                          "candidates=0")
                    return tau_error_map

                candidate_centers = angular_centers.index_select(0, candidate_idx)
                candidate_lipschitz = angular_lipschitz.index_select(0, candidate_idx)
                raster_settings = svraster_cuda.renderer.RasterSettings(
                    color_mode="dontcare",
                    n_samp_per_vox=1,
                    image_width=self.width,
                    image_height=self.height,
                    tanfovx=cam.tanfovx,
                    tanfovy=cam.tanfovy,
                    cx=cam.cx,
                    cy=cam.cy,
                    w2c_matrix=cam.w2c,
                    c2w_matrix=cam.c2w,
                    near=cam.near,
                    inside_only_radius=radius)
                tau_error_map, hit_count_map = svraster_cuda.renderer.angular_tau_error_map(
                    raster_settings,
                    candidate_centers,
                    candidate_lipschitz,
                    half_diag,
                    self.angular_radial_bins,
                    angular_delta)
                tau_error_map = tau_error_map.to(device=device, dtype=dtype)

                self.num_angular_bound_evals += 1
                self.last_angular_eval_time = time.time() - start_time
                if self.angular_debug_stats:
                    torch.cuda.synchronize(device=tau_error_map.device)
                    elapsed = time.time() - start_time
                    tau_max = float(tau_error_map.max().item()) if tau_error_map.numel() else 0.0
                    tau_mean = float(tau_error_map.mean().item()) if tau_error_map.numel() else 0.0
                    hit_count_max = int(hit_count_map.max().item()) if hit_count_map.numel() else 0
                    hit_count_mean = float(hit_count_map.float().mean().item()) if hit_count_map.numel() else 0.0
                    self.last_angular_tau_error = tau_max
                    self.max_angular_tau_error = max(self.max_angular_tau_error, tau_max)
                    self.last_angular_tau_error_mean = tau_mean
                    self.max_angular_tau_error_mean = max(self.max_angular_tau_error_mean, tau_mean)
                    self.last_angular_eval_time = elapsed
                    print("[SphericalAngularBound] "
                          f"eval={self.num_angular_bound_evals}, "
                          f"tau_error_max={tau_max:.6g}, "
                          f"tau_error_mean={tau_mean:.6g}, "
                          f"delta={angular_delta:.6g}, "
                          "mode=radial_shell_gpu, "
                          f"radial_bins={self.angular_radial_bins}, "
                          f"candidates={candidate_count}, "
                          f"hit_count_max={hit_count_max}, "
                          f"hit_count_mean={hit_count_mean:.1f}, "
                          f"time={elapsed:.3f}s, "
                          "debug_stats_sync=true")
                else:
                    pass
                    # print("[SphericalAngularBound] "
                    #       f"eval={self.num_angular_bound_evals}, "
                    #       "mode=radial_shell_gpu, "
                    #       f"candidates={candidate_count}")
                return tau_error_map
            except Exception as exc:
                if not self.angular_cuda_fallback_warned:
                    print("[Collision][WARN] angular CUDA bound unavailable; "
                          f"falling back to CPU angular bound ({exc}).")
                    self.angular_cuda_fallback_warned = True

        c2w = cam.c2w.detach().cpu().numpy()
        origin_world = c2w[:3, 3].astype(np.float64)
        shifted_centers = self.angular_voxel_centers_world - origin_world
        candidate_count = len(shifted_centers)
        self.last_angular_candidate_count = candidate_count
        self.max_angular_candidate_count = max(
            self.max_angular_candidate_count, candidate_count)
        center_norms = np.linalg.norm(shifted_centers, axis=1)
        radial_edges = np.linspace(
            0.0,
            float(radius),
            self.angular_radial_bins + 1,
            dtype=np.float64)
        dirs = self._spherical_pixel_dirs_np(cam)
        tau_error = np.zeros((self.height, self.width), dtype=np.float64)
        for y in range(self.height):
            for x in range(self.width):
                tau_error[y, x] = self._local_angular_error_bound_np(
                    dirs[y, x],
                    radial_edges,
                    shifted_centers,
                    center_norms,
                    angular_delta)

        elapsed = time.time() - start_time
        tau_max = float(tau_error.max()) if tau_error.size else 0.0
        tau_mean = float(tau_error.mean()) if tau_error.size else 0.0
        self.num_angular_bound_evals += 1
        self.last_angular_tau_error = tau_max
        self.max_angular_tau_error = max(self.max_angular_tau_error, tau_max)
        self.last_angular_tau_error_mean = tau_mean
        self.max_angular_tau_error_mean = max(self.max_angular_tau_error_mean, tau_mean)
        self.last_angular_eval_time = elapsed
        print("[SphericalAngularBound] "
              f"eval={self.num_angular_bound_evals}, "
              f"tau_error_max={tau_max:.6g}, "
              f"tau_error_mean={tau_mean:.6g}, "
              f"delta={angular_delta:.6g}, "
              "mode=radial_shell_cpu, "
              f"radial_bins={self.angular_radial_bins}, "
              f"time={elapsed:.3f}s")
        return torch.as_tensor(tau_error, dtype=dtype, device=device)

    # ------------------------------------------------------------------
    def _bounded_alpha(
            self,
            cam: MiniCam,
            radius: float,
            rendered_alpha: torch.Tensor,
            rendered_alpha_max: float,
            voxel_model=None,
            diagnostics: dict | None = None):
        if not self.use_lipschitz_bound:
            if diagnostics is not None and rendered_alpha_max > self.alpha_threshold:
                diagnostics.update(error_alpha=torch.zeros_like(rendered_alpha),
                                   error_status="bounds_disabled")
            return rendered_alpha_max, 0.0, 0.0

        raw_collision = rendered_alpha_max > self.alpha_threshold
        # A raw-alpha collision still needs its bound map when saving images.
        # Without diagnostics, retain the original fast rejection.
        if raw_collision and diagnostics is None:
            return rendered_alpha_max, 0.0, 0.0

        # Per-query local models get their bound data only when a bound is
        # actually evaluated; raw collisions above never need it.
        if self.local_preprocess and voxel_model is not None:
            self._profile_stage(
                "bound_prepare",
                lambda: self._prepare_lipschitz_bound(voxel_model))

        ray_lipschitz_sum, ray_lmax, ray_hit_count = self._profile_stage(
            "ray_lipschitz",
            lambda: self._ray_lipschitz_maps(
                cam,
                radius,
                voxel_model=voxel_model))

        tau_error_map = 0.5 * ray_lipschitz_sum

        angular_tau_error_map = self._profile_stage(
            "angular_bound",
            lambda: self._angular_tau_error_map(
                cam,
                radius,
                tau_error_map.device,
                tau_error_map.dtype))

        if angular_tau_error_map is not None:
            tau_error_map = tau_error_map + angular_tau_error_map

        def compute_alpha_upper_max():
            alpha_upper_max_tensor = None
            if (rendered_alpha.is_cuda and tau_error_map.is_cuda and
                    rendered_alpha.dtype == torch.float32 and
                    tau_error_map.dtype == torch.float32 and
                    hasattr(svraster_cuda.renderer, "bound_alpha_upper_max")):
                try:
                    alpha_upper_max_tensor = svraster_cuda.renderer.bound_alpha_upper_max(
                        rendered_alpha,
                        tau_error_map)
                except Exception as exc:
                    if not self.bound_alpha_cuda_fallback_warned:
                        print("[Collision][WARN] fused bound-alpha CUDA helper unavailable; "
                              f"falling back to torch reduction ({exc}).")
                        self.bound_alpha_cuda_fallback_warned = True

            if alpha_upper_max_tensor is None:
                alpha_map = rendered_alpha.squeeze(0)
                exp_neg_tau_hat = (1.0 - alpha_map).clamp_min(0.0)
                alpha_upper = 1.0 - exp_neg_tau_hat * torch.exp(-tau_error_map)
                alpha_upper = alpha_upper.clamp(0.0, 1.0)
                alpha_upper_max_tensor = alpha_upper.max()
            return alpha_upper_max_tensor

        alpha_upper_max_tensor = self._profile_stage(
            "alpha_upper_reduce", compute_alpha_upper_max)
        alpha_upper_max = float(alpha_upper_max_tensor.item())

        if diagnostics is not None and (raw_collision or alpha_upper_max > self.alpha_threshold):
            # Keep the existing scalar reduction (including its CUDA fast path)
            # as the decision source. Materialize a map only for diagnostics.
            alpha_map = rendered_alpha.squeeze(0)
            alpha_upper = (1.0 - (1.0 - alpha_map).clamp_min(0.0) *
                           torch.exp(-tau_error_map)).clamp(0.0, 1.0)
            diagnostics.update(error_alpha=(alpha_upper - alpha_map).clamp_min(0.0),
                               error_status="computed")

        tau_error = 0.0
        tau_error_mean = 0.0
        local_lraw = 0.0
        lraw_mean = 0.0
        lipschitz_sum = 0.0
        lipschitz_sum_mean = 0.0
        hit_count_max = 0
        if self.bound_debug_stats:
            tau_error = float(tau_error_map.max().item())
            tau_error_mean = float(tau_error_map.mean().item())
            local_lraw = float(ray_lmax.max().item())
            lraw_mean = float(ray_lmax.mean().item())
            lipschitz_sum = float(ray_lipschitz_sum.max().item())
            lipschitz_sum_mean = float(ray_lipschitz_sum.mean().item())
            hit_count_max = int(ray_hit_count.max().item())

        self.num_bound_evals += 1
        if self.bound_debug_stats:
            self.last_tau_error = float(tau_error)
            self.max_tau_error = max(self.max_tau_error, self.last_tau_error)
            self.last_lraw = float(local_lraw)
            self.max_lraw = max(self.max_lraw, self.last_lraw)
            self.last_tau_error_mean = tau_error_mean
            self.max_tau_error_mean = max(self.max_tau_error_mean, tau_error_mean)
            self.last_lraw_mean = lraw_mean
            self.max_lraw_mean = max(self.max_lraw_mean, lraw_mean)
            self.last_lipschitz_sum = lipschitz_sum
            self.max_lipschitz_sum = max(self.max_lipschitz_sum, lipschitz_sum)
            self.last_lipschitz_sum_mean = lipschitz_sum_mean
            self.max_lipschitz_sum_mean = max(self.max_lipschitz_sum_mean, lipschitz_sum_mean)
            self.last_hit_count_max = hit_count_max
            self.max_hit_count = max(self.max_hit_count, hit_count_max)
            print("[SphericalBound] "
                  f"eval={self.num_bound_evals}, "
                  f"tau_error={tau_error:.6g}, "
                  f"tau_error_mean={tau_error_mean:.6g}, "
                  f"Lraw={local_lraw:.6g}, "
                  f"Lraw_mean={lraw_mean:.6g}, "
                  f"ray_sum={lipschitz_sum:.6g}, "
                  f"ray_sum_mean={lipschitz_sum_mean:.6g}, "
                  f"hit_count_max={hit_count_max}, "
                  f"raw_alpha={rendered_alpha_max:.6g}, "
                  f"bound_alpha={alpha_upper_max:.6g}, "
                  f"threshold={self.alpha_threshold:.6g}")
        if raw_collision:
            # The extra bound evaluation is diagnostic only; preserve the
            # scalar collision result and cache values of the early exit.
            return rendered_alpha_max, 0.0, 0.0
        return alpha_upper_max, float(tau_error), float(local_lraw)

    # ------------------------------------------------------------------
    def _print_collision_check(
            self,
            point: np.ndarray,
            radius: float,
            raw_alpha: float,
            lipschitz_alpha: float,
            tau_error: float,
            lraw: float,
            occupied: bool,
            cache_hit: bool = False) -> None:
        self.num_collision_checks += 1
        # if raw_alpha:
        #     print("[SphericalCheck] "
        #         f"idx={self.num_collision_checks}, "
        #         f"cache_hit={cache_hit}, "
        #         f"point={np.asarray(point, dtype=float).tolist()}, "
        #         f"radius={radius:.6g}, "
        #         f"alpha={raw_alpha:.6g}, "
        #         f"lipschitz_alpha={lipschitz_alpha:.6g}, "
        #         f"threshold={self.alpha_threshold:.6g}, "
        #         f"occupied={occupied}, "
        #         f"lipschitz_bound={self.use_lipschitz_bound}, "
        #         f"angular_bound={self.angular_bound_enabled}, "
        #         f"tau_error={tau_error:.6g}, "
        #         f"angular_tau_error={self.last_angular_tau_error:.6g}, "
        #         f"Lraw={lraw:.6g}")

    # ------------------------------------------------------------------
    def _record_collision_check_time(self, elapsed_s: float, cache_hit: bool) -> None:
        self.collision_check_times.append(float(elapsed_s))
        self.collision_check_cache_hits.append(bool(cache_hit))

    # ------------------------------------------------------------------
    def get_collision_query_points(self) -> np.ndarray:
        if not self.collision_query_points:
            return np.empty((0, 3), dtype=np.float32)
        return np.asarray(self.collision_query_points, dtype=np.float32).reshape(-1, 3)

    # ------------------------------------------------------------------
    def get_collision_query_occupied(self) -> np.ndarray:
        return np.asarray(self.collision_query_occupied, dtype=bool)

    # ------------------------------------------------------------------
    def average_collision_check_time(self) -> float:
        if not self.collision_check_times:
            return 0.0
        return float(np.mean(np.asarray(self.collision_check_times, dtype=np.float64)))

    # ------------------------------------------------------------------
    def get_collision_timing_snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray(self.collision_check_times, dtype=np.float64).copy(),
            np.asarray(self.collision_check_cache_hits, dtype=bool).copy())

    # ------------------------------------------------------------------
    def show_collision_timing_plot(
            self,
            timing_snapshot: tuple[np.ndarray, np.ndarray] | None = None,
            title: str = "Collision Check Time",
            auto_close_seconds: float = 5.0) -> None:
        if timing_snapshot is None:
            times = np.asarray(self.collision_check_times, dtype=np.float64)
            cache_hits = np.asarray(self.collision_check_cache_hits, dtype=bool)
        else:
            times = np.asarray(timing_snapshot[0], dtype=np.float64).reshape(-1)
            cache_hits = np.asarray(timing_snapshot[1], dtype=bool).reshape(-1)

        if len(times) == 0:
            print("[SphericalRenderCollision] no collision timing samples to plot.")
            return
        if len(cache_hits) != len(times):
            cache_hits = np.zeros((len(times),), dtype=bool)

        mpl_config_dir = os.path.join("/tmp", "matplotlib")
        os.makedirs(mpl_config_dir, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", mpl_config_dir)
        avg_s = float(times.mean())

        try:
            import matplotlib
            import matplotlib.pyplot as plt

            idx = np.arange(1, len(times) + 1)
            times_ms = times * 1000.0
            avg_ms = avg_s * 1000.0
            full_mask = ~cache_hits
            plot_times_ms = np.maximum(times_ms, 1e-6)

            fig, ax = plt.subplots(figsize=(10, 4.5))
            ax.plot(idx, plot_times_ms, color="#3b82f6", linewidth=1.0, alpha=0.45)
            if np.any(full_mask):
                ax.scatter(idx[full_mask], plot_times_ms[full_mask], s=10,
                           color="#2563eb", label="full check")
            if np.any(cache_hits):
                ax.scatter(idx[cache_hits], plot_times_ms[cache_hits], s=10,
                           color="#f97316", label="cache hit")
            ax.axhline(max(avg_ms, 1e-6), color="#111827", linestyle="--", linewidth=1.2,
                       label=f"avg {avg_ms:.3f} ms")
            ax.text(
                0.02,
                0.96,
                f"Average: {avg_ms:.3f} ms/check\nSamples: {len(times)}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                bbox={
                    "boxstyle": "round,pad=0.35",
                    "facecolor": "white",
                    "edgecolor": "#9ca3af",
                    "alpha": 0.85,
                })
            ax.set_title(title)
            ax.set_xlabel("Collision check index")
            ax.set_ylabel("Time (ms)")
            ax.set_yscale("log")
            ax.grid(True, alpha=0.25)
            ax.legend(loc="best")
            fig.tight_layout()
            print(
                "[SphericalRenderCollision] collision timing plot will "
                f"close automatically after {auto_close_seconds:g}s.")
            _show_plot_with_auto_close(
                plt, fig, seconds=auto_close_seconds)
        except Exception as exc:
            print(f"[SphericalRenderCollision][WARN] failed to show timing plot: {exc}")

    # ------------------------------------------------------------------
    def _can_prefilter_empty(self) -> bool:
        # An empty local model yields alpha 0, which is free iff 0 <= threshold.
        return self.local_preprocess and self.alpha_threshold >= 0.0

    # ------------------------------------------------------------------
    def prepare_empty_prefilter(self) -> float | None:
        """Build the empty-space prefilter now; returns build seconds or None."""
        if not self._can_prefilter_empty():
            return None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.perf_counter()
        self._nonempty_occupancy_grid()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter() - started

    # ------------------------------------------------------------------
    def _nonempty_occupancy_grid(self, max_cells: int = 1 << 25):
        """Lazily build a GPU summed-volume table of non-empty voxel coverage.

        A cell counts as occupied when any voxel that local preprocessing
        would keep non-empty overlaps it (closed intervals), so "no occupied
        cell near a point" proves the local model would be empty.
        """
        if getattr(self, "_occupancy_grid", None) is not None:
            return self._occupancy_grid
        source = self.voxel_model
        if not hasattr(source, "frozen_vox_geo"):
            source.freeze_vox_geo()
        empty_threshold = float(self.local_preprocess_fill_value) + 1e-6
        with torch.no_grad():
            geo = source.frozen_vox_geo.detach()
            nonempty = (geo.reshape(len(geo), -1) > empty_threshold).any(dim=1)
            centers = source.vox_center.detach()[nonempty].float()
            half_sizes = 0.5 * source.vox_size.detach().reshape(-1)[nonempty].float()
            if len(centers) == 0:
                self._occupancy_grid = False
                return self._occupancy_grid
            voxel_min = centers - half_sizes[:, None]
            voxel_max = centers + half_sizes[:, None]
            # Finest cell size that fits the memory budget, never finer
            # than the smallest voxel.
            bounds_min = voxel_min.min(dim=0).values
            extent = voxel_max.max(dim=0).values - bounds_min
            cell = max(
                float(2.0 * half_sizes.min().item()),
                float((torch.prod(extent).item() / max_cells) ** (1.0 / 3.0)))
            origin = bounds_min - cell
            while True:
                shape = torch.ceil((extent + 2.0 * cell) / cell).long() + 1
                if int(torch.prod(shape).item()) <= max_cells:
                    break
                cell *= 1.1
            lo = self._grid_index(voxel_min, origin, cell, shape, -1)
            hi = self._grid_index(voxel_max, origin, cell, shape, 1)
            occupied = torch.zeros(tuple(shape.tolist()), dtype=torch.int32,
                                   device=centers.device)
            spans = (hi - lo).max(dim=1).values
            for span in torch.unique(spans).tolist():
                group = spans == span
                group_lo, group_hi = lo[group], hi[group]
                for dx in range(span + 1):
                    for dy in range(span + 1):
                        for dz in range(span + 1):
                            offset = torch.tensor([dx, dy, dz], device=lo.device)
                            index = group_lo + offset
                            index = index[(index <= group_hi).all(dim=1)]
                            occupied[index[:, 0], index[:, 1], index[:, 2]] = 1
            # Summed-volume table with a zero border for O(1) box counts.
            table = torch.zeros(tuple((shape + 1).tolist()), dtype=torch.int32,
                                device=centers.device)
            table[1:, 1:, 1:] = occupied.cumsum(0).cumsum(1).cumsum(2)
        self._occupancy_grid = (table, origin, cell, shape)
        return self._occupancy_grid

    # ------------------------------------------------------------------
    @staticmethod
    def _grid_index(coords, origin, cell, shape, rounding_side: int,
                    eps: float = 1e-3):
        # Nudge outward by a small fraction of a cell so float rounding can
        # only enlarge (never shrink) the covered cell range.
        index = torch.floor((coords - origin) / cell + rounding_side * eps).long()
        return torch.minimum(torch.maximum(index, torch.zeros_like(index)), shape - 1)

    # ------------------------------------------------------------------
    def _points_need_render(self, points: np.ndarray,
                            robot_radius) -> np.ndarray:
        """Batched GPU prefilter for the empty test in _make_local_preprocessed_model.

        Returns False only where that method is guaranteed to return None (no
        non-empty voxel overlaps the crop cube), so the query is free without
        building a local model or rendering. True means "run the exact path".
        `robot_radius` is one radius for all points or one per point.
        """
        points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        if len(points) == 0:
            return np.zeros((0,), dtype=bool)
        grid = self._nonempty_occupancy_grid()
        if grid is False:
            return np.zeros((len(points),), dtype=bool)
        table, origin, cell, shape = grid
        radii = np.asarray(robot_radius, dtype=np.float64).reshape(-1)
        if len(radii) not in (1, len(points)):
            raise ValueError("robot_radius must be a scalar or one per point")
        # Scaled in float64 and then rounded to float32, exactly as the
        # scalar-radius version did, so single-radius callers are unchanged.
        half_extent_np = (
            self.local_preprocess_radius_scale * radii).astype(np.float32)
        with torch.no_grad():
            points_t = torch.as_tensor(points, device=origin.device)
            # Shape (1, 1) or (N, 1); broadcasts against the (N, 3) points.
            half_extent = torch.as_tensor(
                half_extent_np, device=origin.device)[:, None]
            # Every voxel lies at least one cell inside the grid, so a crop
            # cube that leaves the grid on any side just gets clamped.
            lo = self._grid_index(points_t - half_extent, origin, cell, shape, -1)
            hi = self._grid_index(points_t + half_extent, origin, cell, shape, 1) + 1
            x0, y0, z0 = lo.unbind(1)
            x1, y1, z1 = hi.unbind(1)
            count = (
                table[x1, y1, z1] - table[x0, y1, z1] - table[x1, y0, z1]
                - table[x1, y1, z0] + table[x0, y0, z1] + table[x0, y1, z0]
                + table[x1, y0, z0] - table[x0, y0, z0])
            # Clamping maps a cube wholly outside the grid onto a border cell,
            # which the outward-nudged voxel bounds may mark occupied. Voxels
            # sit at least a cell inside the grid on every side, so such a
            # cube (tested with half a cell to spare) overlaps none of them.
            grid_max = origin + shape.to(origin.dtype) * cell
            outside = (
                (points_t + half_extent < origin + 0.5 * cell) |
                (points_t - half_extent > grid_max - 0.5 * cell)).any(dim=1)
            need = (count > 0) & ~outside
        return need.cpu().numpy()

    # ------------------------------------------------------------------
    # Mirrors MIN_ALPHA / STEP_SZ_SCALE in cuda/src/config.h.
    _RENDER_MIN_ALPHA = 1e-5
    _RENDER_STEP_SZ_SCALE = 100.0

    def points_alpha_provably_zero(self, points: np.ndarray,
                                   robot_radius) -> np.ndarray | None:
        """Mask of alpha-loss queries whose render is exactly zero, or None.

        True only where no voxel denser than the empty fill value overlaps the
        query's crop cube. Every voxel the render can reach then has density
        at most exp_linear_11(fill), and over at most one radius of ray that
        stays below the renderer's MIN_ALPHA cutoff, so the voxel is dropped
        and both alpha_loss and its center gradient are exactly zero. Returns
        None when that bound does not hold for these radii.
        `robot_radius` is one radius for all points or one per point.
        """
        points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        # The loss renders clamp the margin the same way.
        radii = np.maximum(
            np.asarray(robot_radius, dtype=np.float64).reshape(-1), 1e-6)
        if len(points) == 0:
            return np.zeros((0,), dtype=bool)
        if self.local_preprocess_radius_scale < 1.0:
            return None  # the crop cube would not cover the render sphere
        empty_geo = float(self.local_preprocess_fill_value) + 1e-6
        max_sigma = (empty_geo if empty_geo > 1.1 else
                     math.exp(0.909090909091 * empty_geo - 0.904689820196))
        max_volume = self._RENDER_STEP_SZ_SCALE * float(radii.max()) * max_sigma
        # Half the cutoff leaves room for float32 rounding in the kernels.
        if -math.expm1(-max_volume) >= 0.5 * self._RENDER_MIN_ALPHA:
            return None
        return ~self._points_need_render(points, radii)

    # ------------------------------------------------------------------
    def _record_known_empty_query(self, point, query_point, robot_radius,
                                  key, timing_start) -> bool:
        """Bookkeeping identical to the empty-local-model branch of is_occupied."""
        self.num_local_preprocess_empty += 1
        self.num_renders += 1
        self.last_alpha_raw = 0.0
        self.last_alpha_test = 0.0
        self._print_collision_check(
            point, robot_radius, 0.0, 0.0, 0.0, 0.0, False, cache_hit=False)
        if key is not None:
            self.cache[key] = (False, 0.0, 0.0, 0.0, 0.0, None)
        self.collision_query_points.append(query_point)
        self.collision_query_occupied.append(False)
        self._record_collision_check_time(
            time.perf_counter() - timing_start, cache_hit=False)
        return False

    # ------------------------------------------------------------------
    def is_occupied(self, point: np.ndarray, margin: float = 0.0,
                    save_occupied_alpha_path: str | None = None,
                    _needs_render: bool | None = None) -> bool:
        timing_start = time.perf_counter()
        query_point = np.asarray(point, dtype=np.float32).copy()
        robot_radius = max(float(margin), 1e-6)
        key = self._cache_key(point, robot_radius)
        if key is not None and key in self.cache:
            self.num_cache_hits += 1
            occupied, raw_alpha, alpha_test, tau_error, lraw, image_reference = self.cache[key]
            if occupied and self._query_alpha_writer is not None:
                self._query_alpha_writer.reuse(image_reference, point=point, radius=robot_radius)
            self.collision_query_points.append(query_point)
            self.collision_query_occupied.append(bool(occupied))
            self._print_collision_check(
                point,
                robot_radius,
                raw_alpha,
                alpha_test,
                tau_error,
                lraw,
                occupied,
                cache_hit=True)
            self._record_collision_check_time(
                time.perf_counter() - timing_start,
                cache_hit=True)
            return occupied

        if _needs_render is False:
            return self._record_known_empty_query(
                point, query_point, robot_radius, key, timing_start)

        diagnostics = {} if self._query_alpha_writer is not None else None
        cam = self._make_camera(point)
        with torch.no_grad():
            query_voxel_model = self._profile_stage(
                "local_preprocess",
                lambda: self._make_local_preprocessed_model(point, robot_radius))
            if query_voxel_model is None:
                robot_alpha = torch.zeros(
                    (1, self.height, self.width),
                    dtype=torch.float32,
                    device="cuda")
                robot_alpha_max = 0.0
                alpha_test, tau_error, lraw = 0.0, 0.0, 0.0
                if diagnostics is not None and alpha_test > self.alpha_threshold:
                    diagnostics.update(error_alpha=torch.zeros_like(robot_alpha),
                                       error_status="empty_local_model")
            else:
                robot_alpha, robot_alpha_max = self._profile_stage(
                    "alpha_render",
                    lambda: self._render_alpha(
                        cam,
                        robot_radius,
                        voxel_model=query_voxel_model))
                alpha_test, tau_error, lraw = self._bounded_alpha(
                    cam,
                    robot_radius,
                    robot_alpha,
                    robot_alpha_max,
                    voxel_model=query_voxel_model,
                    diagnostics=diagnostics)
            occupied = alpha_test > self.alpha_threshold

        image_reference = None
        if occupied and self._query_alpha_writer is not None:
            image_reference = self._query_alpha_writer.save(
                point=point, radius=robot_radius, occupied=occupied,
                alpha_threshold=self.alpha_threshold, alpha=robot_alpha,
                raw_alpha_max=robot_alpha_max, collision_alpha=alpha_test,
                **diagnostics)
        # Do not retain diagnostic tensors on the checker or in its cache.
        del diagnostics

        # if not occupied:
        #     self._save_passed_alpha(
        #         robot_alpha,
        #         robot_alpha_max,
        #         bounded_alpha_max=alpha_test if self.use_lipschitz_bound else None,
        #         tau_error=tau_error if self.use_lipschitz_bound else None)
        # elif save_occupied_alpha_path is not None:
        #     self._save_alpha_image(
        #         robot_alpha,
        #         robot_alpha_max,
        #         save_occupied_alpha_path,
        #         bounded_alpha_max=alpha_test if self.use_lipschitz_bound else None,
        #         tau_error=tau_error if self.use_lipschitz_bound else None)

        self.num_renders += 1
        self.last_alpha_raw = float(robot_alpha_max)
        self.last_alpha_test = float(alpha_test)

        self._print_collision_check(
            point,
            robot_radius,
            float(robot_alpha_max),
            float(alpha_test),
            float(tau_error),
            float(lraw),
            occupied,
            cache_hit=False)

        if key is not None:
            self.cache[key] = (
                occupied,
                float(robot_alpha_max),
                float(alpha_test),
                float(tau_error),
                float(lraw),
                image_reference)

        self.collision_query_points.append(query_point)
        self.collision_query_occupied.append(bool(occupied))
        self._record_collision_check_time(
            time.perf_counter() - timing_start,
            cache_hit=False)
        return occupied

    # ------------------------------------------------------------------
    def _segment_samples(self, a: np.ndarray, b: np.ndarray,
                         collision_check_resolution: float | None = None
                         ) -> np.ndarray:
        a = np.asarray(a)
        b = np.asarray(b)
        length = float(np.linalg.norm(b - a))
        if length < 1e-9:
            return a.reshape(1, 3)
        step = max(
            self.resolution * 0.5
            if collision_check_resolution is None
            else float(collision_check_resolution),
            1e-4)
        n_steps = max(2, int(np.ceil(length / step)) + 1)
        t = np.linspace(0.0, 1.0, n_steps)
        return a[None, :] + t[:, None] * (b - a)[None, :]

    # ------------------------------------------------------------------
    def segment_free(self, a: np.ndarray, b: np.ndarray,
                     margin: float = 0.0,
                     save_first_collision_alpha_path: str | None = None,
                     collision_check_resolution: float | None = None) -> bool:
        return bool(self.segments_free(
            [(a, b)],
            margin=margin,
            collision_check_resolution=collision_check_resolution,
            save_first_collision_alpha_path=save_first_collision_alpha_path)[0])

    # ------------------------------------------------------------------
    def segments_free(self, segments, margin: float = 0.0,
                      collision_check_resolution: float | None = None,
                      stop_at_first_blocked: bool = True,
                      save_first_collision_alpha_path: str | None = None
                      ) -> list[bool | None]:
        """Check segments in order, prefiltering all their samples on the GPU.

        Each segment is sampled exactly like segment_free and its samples are
        queried in order until the first collision. Samples whose robot-sized
        neighborhood contains no non-empty voxel are resolved by one batched
        GPU test instead of one local-model build each. After the first
        blocked segment (when stop_at_first_blocked), segments that would need
        a render are left unresolved (None); cheap ones are still resolved.

        With caching enabled, a sample whose cache cell was already found free
        earlier in this call is skipped: querying it again could only return
        that cached result. Decisions are unchanged; only the repeated
        cache-hit queries (and their query records) are dropped.
        """
        robot_radius = max(float(margin), 1e-6)
        samples = [
            self._segment_samples(a, b, collision_check_resolution)
            for a, b in segments]
        keys = [self._cache_keys(points, robot_radius) for points in samples]
        needs = [None] * len(samples)
        if samples and self._can_prefilter_empty():
            needs = [np.zeros((len(points),), dtype=bool) for points in samples]
            # Prefilter only the first occurrence of each uncached cell (or
            # every sample when caching is disabled); later occurrences are
            # either skipped or answered by the cache.
            pending, pending_index = [], []
            first_seen = set()
            for index, points in enumerate(samples):
                segment_keys = keys[index]
                for sample_index in range(len(points)):
                    key = None if segment_keys is None else segment_keys[sample_index]
                    if key is not None and (key in first_seen or key in self.cache):
                        continue
                    if key is not None:
                        first_seen.add(key)
                    pending.append(points[sample_index])
                    pending_index.append((index, sample_index))
            if pending:
                pending_need = self._points_need_render(
                    np.asarray(pending), robot_radius)
                for (index, sample_index), need in zip(pending_index, pending_need):
                    needs[index][sample_index] = need

        results: list[bool | None] = [None] * len(samples)
        blocked_seen = False
        known_free: set = set()
        for index, points in enumerate(samples):
            need = needs[index]
            segment_keys = keys[index]
            if (blocked_seen and stop_at_first_blocked and
                    (need is None or need.any())):
                continue
            free = True
            for sample_index, point in enumerate(points):
                key = None if segment_keys is None else segment_keys[sample_index]
                if key is not None and key in known_free:
                    continue
                hint = None if need is None else bool(need[sample_index])
                if self.is_occupied(
                        point,
                        margin,
                        save_occupied_alpha_path=save_first_collision_alpha_path,
                        _needs_render=hint):
                    free = False
                    break
                if key is not None:
                    known_free.add(key)
            results[index] = free
            blocked_seen = blocked_seen or not free
        return results

    # ------------------------------------------------------------------
    def _cache_keys(self, points: np.ndarray, robot_radius):
        """Vectorized _cache_key for one segment's samples (same arithmetic).

        `robot_radius` is one radius for all points or one per point.
        """
        if self.cache_resolution <= 0:
            return None
        q = np.round(points / self.cache_resolution).astype(np.int64)
        if np.ndim(robot_radius) == 0:
            q_robot_radius = int(round(robot_radius / self.cache_resolution))
            return [(int(x), int(y), int(z), q_robot_radius) for x, y, z in q]
        # np.round matches Python's round: both round half to even.
        q_robot_radii = np.round(
            np.asarray(robot_radius, dtype=np.float64).reshape(-1) /
            self.cache_resolution).astype(np.int64)
        if len(q_robot_radii) != len(q):
            raise ValueError("robot_radius must be a scalar or one per point")
        return [(int(x), int(y), int(z), int(r))
                for (x, y, z), r in zip(q, q_robot_radii)]

    # ------------------------------------------------------------------
    def print_stats(self) -> None:
        avg_collision_time_s = self.average_collision_check_time()
        stage_summary = ", ".join(
            f"{name}_avg={np.mean(values):.6f}s(n={len(values)})"
            for name, values in self.collision_stage_times.items()
            if values)
        print("[SphericalRenderCollision] "
              f"renders={self.num_renders}, cache_hits={self.num_cache_hits}, "
              f"checks={self.num_collision_checks}, "
              f"cache_entries={len(self.cache)}, "
              f"passed_alpha_saved={self.num_passed_alpha_saved}, "
              f"local_preprocess={self.local_preprocess}, "
              f"local_preprocess_runs={self.num_local_preprocess}, "
              f"local_preprocess_empty={self.num_local_preprocess_empty}, "
              f"local_preprocess_avg_voxels="
              f"{(self.num_local_preprocess_voxels / max(self.num_local_preprocess, 1)):.1f}, "
              f"lipschitz_bound={self.use_lipschitz_bound}, "
              f"angular_bound={self.use_angular_bound}, "
              f"angular_last_prepared={self.angular_bound_enabled}, "
              f"angular_gpu_ready={self.angular_voxel_centers_world_cuda is not None}, "
              f"angular_debug_stats={self.angular_debug_stats}, "
              f"bound_debug_stats={self.bound_debug_stats}, "
              f"bound_evals={self.num_bound_evals}, "
              f"angular_bound_evals={self.num_angular_bound_evals}, "
              f"last_angular_candidates={self.last_angular_candidate_count}, "
              f"max_angular_candidates={self.max_angular_candidate_count}, "
              f"last_tau_error={self.last_tau_error:.6g}, "
              f"max_tau_error={self.max_tau_error:.6g}, "
              f"last_tau_error_mean={self.last_tau_error_mean:.6g}, "
              f"max_tau_error_mean={self.max_tau_error_mean:.6g}, "
              f"last_angular_tau_error={self.last_angular_tau_error:.6g}, "
              f"max_angular_tau_error={self.max_angular_tau_error:.6g}, "
              f"last_angular_tau_error_mean={self.last_angular_tau_error_mean:.6g}, "
              f"max_angular_tau_error_mean={self.max_angular_tau_error_mean:.6g}, "
              f"last_angular_eval_time={self.last_angular_eval_time:.3f}s, "
              f"last_lraw={self.last_lraw:.6g}, "
              f"max_lraw={self.max_lraw:.6g}, "
              f"last_lraw_mean={self.last_lraw_mean:.6g}, "
              f"max_lraw_mean={self.max_lraw_mean:.6g}, "
              f"last_ray_sum={self.last_lipschitz_sum:.6g}, "
              f"max_ray_sum={self.max_lipschitz_sum:.6g}, "
              f"last_ray_sum_mean={self.last_lipschitz_sum_mean:.6g}, "
              f"max_ray_sum_mean={self.max_lipschitz_sum_mean:.6g}, "
              f"last_hit_count_max={self.last_hit_count_max}, "
              f"max_hit_count={self.max_hit_count}, "
              f"last_raw_alpha={self.last_alpha_raw:.6g}, "
              f"last_alpha_test={self.last_alpha_test:.6g}, "
              f"avg_collision_check_time={avg_collision_time_s:.6f}s"
              + (f", stage_profile=[{stage_summary}]" if stage_summary else ""))


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Path planner
# ─────────────────────────────────────────────────────────────────────────────

from robot_collision.segment_sampling import sample_segment_points


def sample_path_points(path_arr: np.ndarray,
                       resolution: float,
                       collision_samples: int | None = None,
                       collision_check_resolution: float | None = None) -> np.ndarray:
    path_arr = np.asarray(path_arr, dtype=np.float32)
    if len(path_arr) < 2:
        return np.empty((0, 3), dtype=np.float32)

    samples = [
        sample_segment_points(
            a, b, resolution, collision_samples,
            collision_check_resolution=collision_check_resolution)
        for a, b in zip(path_arr[:-1], path_arr[1:])
    ]
    return np.concatenate(samples, axis=0) if samples else np.empty((0, 3), dtype=np.float32)
