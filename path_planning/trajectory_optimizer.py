"""Gradient-based optimization of a planner path with hard collision checks."""

from __future__ import annotations

from dataclasses import dataclass, fields
import os
import time

import numpy as np
import torch

from path_planning.collision_queries import occupied_points_since, query_count
from path_planning.optimizer_profile import OptimizerProfile
from path_planning.path_validation import path_is_collision_free
from path_planning.settings import OptimizerSettings
from path_planning.trajectory_costs import (
    collision_cost_and_gradient,
    has_alpha_loss,
    has_tensor_alpha_loss,
    minimum_jerk_cost,
    trajectory_length,
    trajectory_length_cost,
)
from robot_collision.bspline import BSplinePath, fit_path

_LABEL = "[TrajectoryOpt]"
_MIN_GRADIENT_NORM = 1e-12
_MIN_LENGTH_SCALE = 1e-12


def optimize_trajectory(
        path: list[np.ndarray],
        collision_checker,
        robot_radius: float,
        resolution: float,
        settings: OptimizerSettings,
        fixed_indices: list[int] | None = None,
        initial_collision_alpha_path: str | None = None
        ) -> tuple[list[np.ndarray], dict]:
    """Minimize smoothness, length, and rendered-alpha costs of a path.

    Normalized gradient steps are accepted only if the candidate path passes a
    hard collision check and lowers the total cost; ``fixed_indices`` (default:
    both endpoints) never move. Returns (trajectory, statistics); the
    trajectory is usable if ``statistics["success"]`` or if
    ``statistics["final_trajectory_source"] == "bspline_fit"``.
    """
    # Profiling adds synchronized checker stage times but never changes results.
    profiles_stages = hasattr(collision_checker, "profile_stages")
    previous = getattr(collision_checker, "profile_stages", False)
    if settings.timing_debug and profiles_stages:
        collision_checker.profile_stages = True
    try:
        return _TrajectoryOptimizer(
            path, collision_checker, robot_radius, resolution, settings,
            fixed_indices, initial_collision_alpha_path).run()
    finally:
        if profiles_stages:
            collision_checker.profile_stages = previous


def warm_up_trajectory_optimizer() -> float:
    """Pay one-time CUDA kernel and cuBLAS setup before any timed stage.

    Returns the warm-up time in seconds.
    """
    started = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    points = torch.zeros((2, 3), device=device)
    torch.add(points, torch.zeros_like(points), alpha=-1.0)
    # B-spline sampling multiplies a basis matrix by the control points.
    torch.ones((2, 2), device=device) @ torch.ones((2, 3), device=device)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    print(f"{_LABEL} optimizer warm-up took {elapsed:.3f}s")
    return elapsed


def optimizer_device(collision_checker, use_collision_cost: bool) -> torch.device:
    """Use the render device only when the checker supports tensor losses."""
    if not use_collision_cost or not has_tensor_alpha_loss(collision_checker):
        return torch.device("cpu")
    voxel_model = getattr(collision_checker, "voxel_model", None)
    centers = getattr(voxel_model, "vox_center", None)
    if isinstance(centers, torch.Tensor):
        return centers.device
    device = getattr(collision_checker, "device", None)
    return torch.device("cpu" if device is None else device)


class _Variables:
    """Decision variables and their mapping to the evaluated polyline.

    The variables are the waypoints themselves or, given a spline, its control
    points, which map linearly to the sampled path (path = basis @ controls).
    """

    def __init__(self, values: np.ndarray, fixed: np.ndarray,
                 device: torch.device, dtype: torch.dtype,
                 spline: BSplinePath | None = None):
        self.values = values
        self.fixed = fixed
        self.spline = spline
        self.initial = torch.as_tensor(values, dtype=dtype, device=device).clone()
        self.movable_mask = ~torch.as_tensor(
            fixed, dtype=torch.bool, device=device)
        self.basis = None if spline is None else torch.as_tensor(
            spline.basis, dtype=dtype, device=device)
        # Length costs are relative to this length.
        self.length_scale = trajectory_length(self._sample(values))
        self.has_length_scale = self.length_scale > _MIN_LENGTH_SCALE

    @classmethod
    def from_spline(cls, spline, device, dtype):
        return cls(spline.controls, spline.fixed_mask, device, dtype, spline)

    def _sample(self, values: np.ndarray) -> np.ndarray:
        return values if self.spline is None else self.spline.sample(values)

    def path(self, variables: torch.Tensor) -> torch.Tensor:
        return variables if self.basis is None else self.basis @ variables

    def pull_back(self, path_gradient: torch.Tensor) -> torch.Tensor:
        """Gradient w.r.t. the variables, given the one w.r.t. the path."""
        return (path_gradient if self.basis is None
                else self.basis.T @ path_gradient)

    def smoothness(self, variables: torch.Tensor) -> torch.Tensor:
        if self.spline is None:
            return minimum_jerk_cost(variables)
        # Control-polygon jerk per mission segment.
        return sum(minimum_jerk_cost(variables[part])
                   for part in self.spline.control_slices)

    def relative_length(self, length: torch.Tensor) -> torch.Tensor:
        return length / self.length_scale if self.has_length_scale else length * 0.0

    def with_movable(self, movable: torch.Tensor) -> torch.Tensor:
        variables = self.initial.clone()
        variables[self.movable_mask] = movable
        return variables

    def values_array(self, variables: torch.Tensor) -> np.ndarray:
        values = variables.detach().cpu().numpy().astype(np.float64, copy=True)
        # CUDA optimization uses float32, but mission waypoints (or the spline
        # end controls placed on them) must retain their exact input values at
        # every hard collision check and on return.
        values[self.fixed] = self.values[self.fixed]
        return values

    def path_array(self, variables: torch.Tensor) -> np.ndarray:
        return self._sample(self.values_array(variables))


@dataclass
class _Costs:
    smoothness_cost: float
    path_length_m: float
    path_length_cost: float
    collision_cost: float
    total_cost: float

    def named(self, prefix: str) -> dict[str, float]:
        return {f"{prefix}_{item.name}": getattr(self, item.name)
                for item in fields(self)}


@dataclass
class _Evaluation:
    cost_tensors: tuple[torch.Tensor, ...]  # in _Costs field order
    gradient: torch.Tensor
    collision_sample_count: int

    @property
    def total_cost(self) -> float:
        return float(self.cost_tensors[-1].cpu().item())

    def costs(self) -> _Costs:
        return _Costs(*torch.stack(self.cost_tensors).cpu().tolist())


class _TrajectoryOptimizer:
    def __init__(self, path, collision_checker, robot_radius, resolution,
                 settings: OptimizerSettings, fixed_indices,
                 initial_collision_alpha_path):
        self.planner_path = path
        self.checker = collision_checker
        self.robot_radius = robot_radius
        self.resolution = resolution
        self.settings = settings
        self.initial_collision_alpha_path = initial_collision_alpha_path
        self.alpha_render_radius = float(
            robot_radius if settings.collision_opt_radius is None
            else settings.collision_opt_radius)
        if self.alpha_render_radius <= 0.0:
            raise ValueError("collision_opt_radius must be null or positive.")

        self.use_collision_cost = (
            settings.collision_weight > 0.0 and has_alpha_loss(collision_checker))
        if settings.collision_weight > 0.0 and not self.use_collision_cost:
            print(f"{_LABEL} Rendered-alpha cost unavailable; "
                  "using non-collision trajectory costs only.")
        self.device = optimizer_device(collision_checker, self.use_collision_cost)
        self.dtype = (
            torch.float32 if self.device.type == "cuda" else torch.float64)
        print(f"{_LABEL} device={self.device}, dtype={self.dtype}")

        self.profile = OptimizerProfile(
            collision_checker, self.device, settings.timing_debug)
        self.collision_failure_points: list[np.ndarray] = []
        with self.profile.stage("setup"):
            waypoints = np.asarray(path, dtype=np.float64)
            self.variables = _Variables(
                waypoints, _fixed_mask(len(waypoints), fixed_indices),
                self.device, self.dtype)

    # ── optimization ──────────────────────────────────────────────────

    def run(self) -> tuple[list[np.ndarray], dict]:
        settings = self.settings
        bspline_stats = None
        if settings.representation == "bspline":
            spline, bspline_stats = self._fit_bspline()
            if spline is not None:
                self.variables = _Variables.from_spline(
                    spline, self.device, self.dtype)

        evaluation = self._evaluate(self.variables.initial, with_gradient=True)
        with self.profile.stage("reporting"):
            initial_costs = evaluation.costs()
        # From here on the length cost is relative to the length as evaluated
        # on the optimizer's device.
        self.variables.length_scale = initial_costs.path_length_m
        stats = self._initial_stats(initial_costs, evaluation, bspline_stats)

        skip_reason = self._reason_to_keep_planner_path(bspline_stats)
        if skip_reason is not None:
            print(f"{_LABEL} Skipping: {skip_reason}")
            stats["timing"] = self.profile.finish()
            return self.planner_path, stats

        current, evaluation = self._descend(evaluation, initial_costs, stats)
        trajectory = self._finalize(current, evaluation, initial_costs, stats)
        stats["timing"] = self.profile.finish()
        return [point.copy() for point in trajectory], stats

    def _descend(self, evaluation, initial_costs, stats):
        """Take accepted steps until the iteration limit or the first failure."""
        current = self.variables.initial.clone()
        current_cost = initial_costs.total_cost
        for index in range(self.settings.iters):
            self.profile.begin_iteration()
            outcome, accepted = self._step(
                current, evaluation.gradient, current_cost, stats)
            if accepted is not None:
                current, current_cost = accepted
                evaluation = self._evaluate(current, with_gradient=True)
            self.profile.end_iteration(index, outcome)
            print(f"{_LABEL} iteration {index}: {outcome}")
            if accepted is None:
                break
        return current, evaluation

    def _step(self, current, gradient, current_cost, stats):
        """One normalized gradient step with step-size halving.

        Returns (outcome, (variables, total cost) if accepted else None).
        """
        with self.profile.stage("gradient_update"):
            movable = current[self.variables.movable_mask]
            direction = gradient[self.variables.movable_mask]
            norm = float(torch.linalg.vector_norm(direction).item())
            if not np.isfinite(norm):
                return "non_finite_gradient", None
            if norm < _MIN_GRADIENT_NORM:
                return "flat_gradient", None
            direction = direction / norm

        step_size = float(self.settings.step_size)
        for _ in range(self.settings.max_step_attempts):
            self.profile.attempts["attempts"] += 1
            with self.profile.stage("sgd_step"):
                candidate = self.variables.with_movable(
                    torch.add(movable, direction, alpha=-step_size))
            step_size *= 0.5
            with self.profile.stage("candidate_transfer"):
                candidate_path = self.variables.path_array(candidate)

            is_free, collision_point = self._check_path(candidate_path)
            if not is_free:
                self._record_collision(collision_point)
                stats["rejected_collision_steps"] += 1
                self.profile.attempts["rejected_collision"] += 1
                continue

            candidate_evaluation = self._evaluate(candidate, with_gradient=False)
            with self.profile.stage("reporting"):
                candidate_cost = candidate_evaluation.total_cost
            if not np.isfinite(candidate_cost) or candidate_cost >= current_cost:
                stats["rejected_cost_steps"] += 1
                self.profile.attempts["rejected_cost"] += 1
                continue

            stats["accepted_steps"] += 1
            return "accepted", (candidate, candidate_cost)
        return "no_acceptable_step", None

    def _finalize(self, current, evaluation, initial_costs, stats) -> np.ndarray:
        """Choose the returned trajectory and complete its statistics."""
        with self.profile.stage("candidate_transfer"):
            trajectory = self.variables.path_array(current)
        with self.profile.stage("reporting"):
            final_costs = evaluation.costs()
        stats.update(final_costs.named("final"))
        stats["collision_sample_count"] = evaluation.collision_sample_count

        improved = (stats["accepted_steps"] > 0 and
                    final_costs.total_cost < initial_costs.total_cost)
        stats["success"] = improved and self._check_path(trajectory)[0]
        stats["final_trajectory_source"] = (
            "optimized" if stats["success"] else "planner")

        spline = self.variables.spline
        if spline is None:
            return trajectory
        stats["bspline"]["final_control_points"] = (
            self.variables.values_array(current))
        if stats["success"]:
            return trajectory
        # Prefer the fitted spline over the planner path when it is collision
        # free. It was hard-checked while fitting unless that was skipped.
        fitted = spline.sample()
        fitted_is_free = (not self.settings.skip_initial_collision_check or
                          self._check_path(fitted)[0])
        stats["bspline"]["fitted_spline_collision_free"] = fitted_is_free
        if not fitted_is_free:
            return trajectory
        stats["final_trajectory_source"] = "bspline_fit"
        stats.update(initial_costs.named("final"))
        stats["bspline"]["final_control_points"] = spline.controls.copy()
        return fitted

    # ── initial trajectory ────────────────────────────────────────────

    def _fit_bspline(self) -> tuple[BSplinePath | None, dict]:
        """Fit a spline, halving the control spacing while the fit collides."""
        settings = self.settings
        spacing = settings.bspline_control_point_spacing
        attempts = []
        fitted = None
        for refinement in range(settings.bspline_max_refinements + 1):
            with self.profile.stage("bspline_fit"):
                spline = fit_path(
                    self.variables.values, self.variables.fixed, spacing,
                    settings.bspline_degree, settings.bspline_sample_spacing)
            if settings.skip_initial_collision_check:
                is_free, collision_free = True, None  # None: not checked
            else:
                is_free, collision_point = self._check_path(
                    spline.sample(),
                    self.initial_collision_alpha_path if refinement == 0 else None)
                collision_free = is_free
            summary = spline.summary()
            attempts.append({
                "control_point_spacing": spacing,
                "collision_free": collision_free,
                **summary,
            })
            print(f"{_LABEL}[BSpline] fit spacing={spacing:.4g}m, "
                  f"control_points={summary['control_points_per_segment']}, "
                  f"fit_rms={summary['fit_rms_m']:.4f}m, collision_free="
                  f"{'skipped' if collision_free is None else collision_free}")
            if is_free:
                fitted = spline
                break
            self._record_collision(collision_point)
            spacing *= 0.5

        stats = {
            "degree": settings.bspline_degree,
            "sample_spacing": settings.bspline_sample_spacing,
            "fit_attempts": attempts,
            "refinements": len(attempts) - 1,
            "status": "colliding" if fitted is None else "fitted",
        }
        if fitted is not None:
            stats.update(
                fitted.summary(),
                control_point_spacing=spacing,
                initial_control_points=fitted.controls.copy())
        return fitted, stats

    def _reason_to_keep_planner_path(self, bspline_stats) -> str | None:
        """Why the planner path cannot be optimized, or None if it can."""
        if bspline_stats is not None and bspline_stats["status"] == "colliding":
            return ("no fitted spline is collision-free after "
                    f"{bspline_stats['refinements']} refinement(s).")
        if np.all(self.variables.fixed):
            return "trajectory has no movable visiting points."
        if self.variables.spline is not None:
            return None  # already hard-checked while fitting
        if self.settings.skip_initial_collision_check:
            print(f"{_LABEL} Initial planner-path collision check skipped.")
            return None  # candidate steps and the final path are still checked
        alpha_path = self.initial_collision_alpha_path
        is_free, collision_point = self._check_path(
            self.variables.values, alpha_path)
        if is_free:
            return None
        self._record_collision(collision_point)
        if alpha_path is not None and os.path.exists(alpha_path):
            print(f"{_LABEL} Saved initial collision alpha image to {alpha_path}")
        return "planner path is not collision-free under optimizer checks."

    def _initial_stats(self, costs: _Costs, evaluation, bspline_stats) -> dict:
        settings = self.settings
        return {
            "optimizer_device": str(self.device),
            "path_length_weight": settings.path_length_weight,
            **costs.named("initial"),
            **costs.named("final"),
            "collision_sample_count": evaluation.collision_sample_count,
            "collision_opt_radius": self.alpha_render_radius,
            "max_step_attempts": settings.max_step_attempts,
            "initial_collision_check_skipped": settings.skip_initial_collision_check,
            "collision_check_resolution": settings.collision_check_resolution,
            "collision_failure_points": self.collision_failure_points,
            "trajectory_representation": settings.representation,
            "bspline": bspline_stats,
            "accepted_steps": 0,
            "rejected_collision_steps": 0,
            "rejected_cost_steps": 0,
            "success": False,
        }

    # ── costs and collision checks ────────────────────────────────────

    def _evaluate(self, variables: torch.Tensor, with_gradient: bool) -> _Evaluation:
        settings = self.settings
        kind = "gradient" if with_gradient else "loss"
        variables = variables.detach().requires_grad_(with_gradient)

        def gradient_of(cost, enabled=True):
            if with_gradient and enabled:
                return torch.autograd.grad(cost, variables)[0].detach()
            return torch.zeros_like(variables)

        with self.profile.stage(f"smoothness_{kind}"):
            smoothness = self.variables.smoothness(variables)
            smoothness_gradient = gradient_of(smoothness)
        with self.profile.stage(f"path_length_{kind}"):
            length = trajectory_length_cost(self.variables.path(variables))
            relative_length = self.variables.relative_length(length)
            length_gradient = gradient_of(
                relative_length, settings.path_length_weight > 0.0)
        if self.use_collision_cost:
            with self.profile.stage(f"collision_{kind}"):
                collision, path_gradient, sample_count = collision_cost_and_gradient(
                    self.variables.path(variables.detach()),
                    self.checker,
                    self.alpha_render_radius,
                    self.resolution,
                    settings.collision_samples,
                    settings.alpha_aggregation,
                    settings.alpha_top_n,
                    with_gradient=with_gradient,
                    stage_timer=lambda stage: self.profile.collision_stage(
                        kind, stage))
                self.profile.add_collision_samples(kind, sample_count)
                collision_gradient = self.variables.pull_back(path_gradient)
        else:
            collision = variables.sum().detach() * 0.0
            collision_gradient = torch.zeros_like(variables)
            sample_count = 0

        total = (
            settings.smoothness_weight * smoothness +
            settings.path_length_weight * relative_length +
            settings.collision_weight * collision)
        gradient = (
            settings.smoothness_weight * smoothness_gradient +
            settings.path_length_weight * length_gradient +
            settings.collision_weight * collision_gradient)
        return _Evaluation(
            tuple(cost.detach() for cost in (
                smoothness, length, relative_length, collision, total)),
            gradient.detach(), sample_count)

    def _check_path(self, path: np.ndarray, alpha_path: str | None = None
                    ) -> tuple[bool, np.ndarray | None]:
        """Hard-check a path; returns (is free, first colliding query point)."""
        with self.profile.hard_collision_check() as record:
            query_start = query_count(self.checker)
            is_free = bool(path_is_collision_free(
                path,
                self.checker,
                self.robot_radius,
                self.resolution,
                self.settings.collision_samples,
                collision_check_resolution=(
                    self.settings.collision_check_resolution),
                first_collision_alpha_path=alpha_path))
            occupied = occupied_points_since(self.checker, query_start)
            record(is_free)
        return is_free, occupied[0] if len(occupied) else None

    def _record_collision(self, point: np.ndarray | None) -> None:
        if point is not None:
            self.collision_failure_points.append(point.copy())


def _fixed_mask(count: int, fixed_indices) -> np.ndarray:
    fixed = np.zeros(count, dtype=bool)
    if fixed_indices is None:
        fixed[:1] = fixed[-1:] = True
    else:
        for index in fixed_indices:
            if 0 <= index < count:
                fixed[index] = True
    return fixed
