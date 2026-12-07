"""Learned-map state checker for the standard OMPL planner.

Wraps the SVRaster collision pipeline -- trained voxel field, its spherical
render collision checker, the arm's planning spheres and PyBullet mesh
self-collision (ArmStateValidity) -- behind the interface that
robot_collision/gt_mesh_planner.plan expects from MeshCollisionChecker, so the
same OMPL setup can plan against the learned map instead of the GT meshes.
"""

from __future__ import annotations

import time

import numpy as np

from robot_collision.arm_collision import ArmStateValidity, PyBulletArmCollision
from robot_collision.arm_model import ArmModel
from robot_collision.setup import (
    build_collision_checker,
    extract_planning_voxels,
    load_voxel_model_from_args,
)


class FieldStateChecker:
    """State validity = joint limits + planning spheres rendered against the
    trained field + PyBullet mesh self-collision, built from an arm config
    (load_arm_config). The config's collision.mode is ignored."""

    def __init__(self, arm_args):
        if arm_args.urdf_path is None:
            raise ValueError("generated arms (arm.dof) are not supported; set arm.urdf_path")
        from src.config import cfg

        # Local per-query preprocessing and cropping follow the render mode.
        arm_args.collision_mode = "spherical_render"

        voxel_model, use_local, use_global = load_voxel_model_from_args(arm_args, cfg)
        centers, sizes = extract_planning_voxels(
            voxel_model, voxel_alpha_min=arm_args.voxel_alpha_min,
            voxel_alpha_aggregation=arm_args.voxel_alpha_aggregation,
            crop_min=arm_args.crop_min, crop_max=arm_args.crop_max)
        resolution = float(sizes.min()) if len(sizes) else 0.1
        self.environment, _, _, resolution = build_collision_checker(
            voxel_model, centers, sizes,
            collision_mode="spherical_render",
            resolution=resolution,
            octomap_collision_backend=arm_args.octomap_collision_backend,
            robot_radius=resolution,
            render_alpha_threshold=arm_args.render_alpha_threshold,
            safety_radius=arm_args.safety_radius,
            render_width=arm_args.render_width,
            render_height=arm_args.render_height,
            render_cache_resolution=arm_args.render_cache_resolution,
            save_passed_alpha_dir=arm_args.save_passed_alpha_dir,
            spherical_lipschitz_bound=arm_args.spherical_lipschitz_bound,
            spherical_angular_bound=arm_args.spherical_angular_bound,
            spherical_angular_radial_bins=arm_args.spherical_angular_radial_bins,
            spherical_angular_dense_max_voxels=arm_args.spherical_angular_dense_max_voxels,
            spherical_angular_debug_stats=arm_args.spherical_angular_debug_stats,
            spherical_bound_debug_stats=arm_args.spherical_bound_debug_stats,
            spherical_local_preprocess=use_local,
            voxel_preprocess_max_voxels=arm_args.voxel_preprocess_max_voxels,
            voxel_preprocess_fill_value=arm_args.voxel_preprocess_fill_value,
            voxel_preprocess_drop_sh=not arm_args.voxel_preprocess_keep_sh,
            voxel_map_preprocessed=use_global)
        self.resolution = resolution
        self.num_voxels = len(centers)

        self.arm = ArmModel(
            arm_args.urdf_path, arm_args.end_effector_link,
            base_pose=arm_args.base_pose, package_dirs=arm_args.package_dirs,
            nominal_joints=arm_args.nominal_joints, locked_joints=arm_args.locked_joints,
            joint_limit_overrides=arm_args.joint_limit_overrides,
            velocity_limit_overrides=arm_args.velocity_limit_overrides)
        self.arm.generate_spheres(
            pitch=arm_args.sphere_pitch or resolution,
            max_spheres_per_link=arm_args.max_spheres_per_link,
            source=arm_args.sphere_source, overrides=arm_args.sphere_overrides,
            coverage_tolerance=arm_args.sphere_coverage_tolerance)
        self.self_checker = PyBulletArmCollision(
            self.arm.bullet_urdf_path, arm_args.base_pose,
            clearance=arm_args.self_collision_clearance,
            disabled_pairs=arm_args.self_collision_disabled_pairs)
        self.validity = ArmStateValidity(
            self.arm, self.environment, self.self_checker, padding=arm_args.sphere_padding)

        # The interface gt_mesh_planner.plan uses.
        self.joint_names = list(self.arm.joint_names)
        self.lower = np.asarray(self.arm.lower_limits, dtype=np.float64)
        self.upper = np.asarray(self.arm.upper_limits, dtype=np.float64)
        self.dof = len(self.joint_names)
        self.num_checks = 0
        self.check_seconds = 0.0

    def is_valid(self, q):
        started = time.perf_counter()
        valid = bool(self.validity.is_valid(np.asarray(q, dtype=np.float64)))
        self.num_checks += 1
        self.check_seconds += time.perf_counter() - started
        return valid

    def colliding_pairs(self, q):
        """Why q failed, as a one-item list (diagnostics)."""
        if self.validity.is_valid(np.asarray(q, dtype=np.float64)):
            return []
        failure = dict(self.validity.last_failure or {})
        failure.pop("center", None)
        return [failure]

    def named_to_q(self, joint_angles):
        missing = sorted(set(self.joint_names) - set(joint_angles))
        if missing:
            raise ValueError(f"joint target is missing {missing}")
        return np.asarray([float(joint_angles[name]) for name in self.joint_names])

    def stats(self):
        env = self.environment
        return {
            "collision_mode": "spherical_render",
            "spheres": len(self.arm.spheres),
            "voxel_resolution": self.resolution,
            "planning_voxels": self.num_voxels,
            "renders": int(getattr(env, "num_renders", 0)),
            "cache_hits": int(getattr(env, "num_cache_hits", 0)),
        }

    def close(self):
        self.self_checker.close()
        self.arm.close()
