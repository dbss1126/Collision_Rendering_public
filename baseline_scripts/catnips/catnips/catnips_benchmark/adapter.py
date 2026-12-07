"""Isolated-worker adapter for the existing NeRF → PURR → corridor → spline pipeline.

Heavy imports remain inside initialize so help, reports, and dry runs work on CPU.
"""
from contextlib import contextmanager, ExitStack
import os
from pathlib import Path
import time

import numpy as np

from .coordinate_utils import transform_points
from .query_timing import CollisionQueryLogger


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class CatnipsAdapter:
    def __init__(self, settings):
        self.settings = settings
        self.phase = "initialization"
        self.optimization_attempted = False
        self.timings = {key: None for key in (
            "initialization_runtime_s", "purr_runtime_s", "purr_export_runtime_s", "times_astar",
            "times_corridor", "times_opt", "generate_path_runtime_s")}
        self.purr_mesh_path = None
        self.raw = {}
        self.synchronize = lambda: None
        self.query_logger = (CollisionQueryLogger(lambda: self.synchronize())
                             if settings["log_collision_queries"] else None)

    @contextmanager
    def measured(self, key):
        self.synchronize()
        started = time.perf_counter()
        try:
            yield
        finally:
            try:
                self.synchronize()
            finally:
                self.timings[key] = time.perf_counter() - started

    def initialize(self, purr_output_dir=None):
        with self.measured("initialization_runtime_s"):
            import torch
            from nerf.nerf import NeRFWrapper
            from purr.purr import Catnips
            from corridor.init_path import PathInit
            from corridor.bounds import BoxCorridor
            from planner.spline_planner import SplinePlanner

            if not torch.cuda.is_available():
                raise RuntimeError("CatNIPS corridor construction requires CUDA; use --dry-run without a GPU")
            self.synchronize = torch.cuda.synchronize
            settings = self.settings
            torch.manual_seed(settings["seed"])
            np.random.seed(settings["seed"] % (2**32))
            # The shipped training configs contain paths relative to CatNIPS.
            previous_directory = Path.cwd()
            try:
                os.chdir(PROJECT_ROOT)
                self.nerf = NeRFWrapper(str(Path(settings["nerf_config"]).parent))
            finally:
                os.chdir(previous_directory)
            get_density = self.nerf.get_density
            if self.query_logger is not None:
                get_density = self.query_logger.wrap(
                    get_density, "density_batch", lambda args, kwargs: args[0].numel() // 3, "points")
            configs = {key: settings[key] for key in
                       ("sigma", "Aaux", "dt", "Vmax", "gamma", "density_factor")}
            configs.update(grid=np.column_stack([settings["model_lower_bound"], settings["model_upper_bound"]]),
                           agent_body=np.asarray(settings["model_agent_body"]),
                           discretization=settings["voxel_resolution"], get_density=get_density)
            self.catnips = Catnips(configs)
            self.phase = "purr"
            with self.measured("purr_runtime_s"):
                self.catnips.load_purr()
                self.catnips.create_purr()
            if purr_output_dir is not None:
                self.phase = "purr_export"
                with self.measured("purr_export_runtime_s"):
                    directory = Path(purr_output_dir).resolve()
                    # Match run.py: export the mesh in model coordinates.
                    self.catnips.save_purr(str(directory) + os.sep)
                    mesh_path = directory / "purr.ply"
                    if not mesh_path.is_file() or mesh_path.stat().st_size == 0:
                        raise OSError(f"PURR mesh export did not produce {mesh_path}")
                    self.purr_mesh_path = str(mesh_path)
            self.phase = "purr"
            grid, centers = self.catnips.purr, self.catnips.conv_centers
            if grid.ndim != 3 or min(grid.shape) < 2 or centers.shape != (*grid.shape, 3):
                raise ValueError("PURR must contain at least two centers per axis; increase resolution or crop bounds")
            self.raw.update(coordinate_frame="model", purr_shape=list(grid.shape),
                            purr_free_voxels=int(np.count_nonzero(grid)),
                            purr_center_min=centers[0, 0, 0].tolist(),
                            purr_center_max=centers[-1, -1, -1].tolist(),
                            model_grid_spacing=(centers[1, 1, 1] - centers[0, 0, 0]).tolist())
            self.phase = "initialization"
            self.astar = PathInit(grid, centers)
            self.corridor = BoxCorridor(grid, centers, r=settings["corridor_radius"])
            self.spline = SplinePlanner(spline_deg=settings["spline_degree"],
                                        N_sec=settings["spline_samples_per_section"])

    @contextmanager
    def instrument_planning(self):
        if self.query_logger is None:
            yield
            return
        import corridor.init_path as init_path

        with ExitStack() as stack:
            original_astar = init_path.astar3D
            stack.callback(setattr, init_path, "astar3D", original_astar)
            init_path.astar3D = self.query_logger.wrap(
                original_astar, "astar_search", lambda args, kwargs: args[0].size, "grid_voxels")
            tree = self.corridor.grid_pts_kd
            original_query = tree.query_ball_point
            had_override = "query_ball_point" in vars(tree)
            if had_override:
                stack.callback(setattr, tree, "query_ball_point", original_query)
            else:
                stack.callback(delattr, tree, "query_ball_point")
            tree.query_ball_point = self.query_logger.wrap(
                original_query, "corridor_neighbors", lambda args, kwargs: len(tree.data), "indexed_voxels")
            yield

    def generate_path(self, start, end):
        settings = self.settings
        points = transform_points([start, end], settings["transform"]["model_transform"])
        with self.measured("generate_path_runtime_s"), self.instrument_planning():
            self.phase = "astar"
            with self.measured("times_astar"):
                path, straight_path = self.astar.create_path(points[0], points[1], num_sec=settings["num_sections"])
            self.raw.update(path=np.asarray(straight_path).tolist(), initial_path=np.asarray(path).tolist())
            self.phase = "corridor"
            with self.measured("times_corridor"):
                As, Bs, bounds = self.corridor.create_corridor(straight_path)
            self.raw.update(polytopes=[np.column_stack([a, b]).tolist() for a, b in zip(As, Bs)],
                            bounds=[np.asarray(bound).tolist() for bound in bounds])
            self.phase = "optimization"
            self.optimization_attempted = True
            with self.measured("times_opt"):
                trajectory = self.spline.optimize_b_spline(As, Bs, straight_path[0], straight_path[-1], derivatives=None)
            trajectory = np.asarray(trajectory, dtype=np.float64)
            if (trajectory.ndim != 2 or trajectory.shape[1] != 12 or len(trajectory) < 2
                    or not np.all(np.isfinite(trajectory))):
                raise ValueError("CatNIPS spline returned an invalid trajectory")
            self.raw.update(traj=trajectory.tolist(), feasible=True)
        self.raw.update({key: self.timings[key] for key in ("times_astar", "times_corridor", "times_opt")})
        return self.raw
