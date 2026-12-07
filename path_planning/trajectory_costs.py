"""Smoothness, length, and rendered-alpha collision costs of a trajectory."""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch


def minimum_jerk_cost(path: torch.Tensor) -> torch.Tensor:
    """Differentiable sum of squared third differences."""
    if len(path) < 4:
        return path.sum() * 0.0
    jerk = path[3:] - 3.0 * path[2:-1] + 3.0 * path[1:-2] - path[:-3]
    return torch.sum(jerk.square())


def trajectory_length_cost(path: torch.Tensor) -> torch.Tensor:
    """Differentiable polyline arc length."""
    if len(path) < 2:
        return path.sum() * 0.0
    return torch.linalg.vector_norm(path[1:] - path[:-1], dim=1).sum()


def trajectory_length(path: np.ndarray) -> float:
    """Polyline arc length in the path's coordinate units."""
    path = np.asarray(path, dtype=np.float64)
    if len(path) < 2:
        return 0.0
    return float(np.linalg.norm(path[1:] - path[:-1], axis=1).sum())


def has_tensor_alpha_loss(collision_checker) -> bool:
    return (hasattr(collision_checker, "alpha_loss_and_center_gradient_tensor") and
            hasattr(collision_checker, "alpha_loss_tensor"))


def has_alpha_loss(collision_checker) -> bool:
    return has_tensor_alpha_loss(collision_checker) or (
        hasattr(collision_checker, "alpha_loss_and_center_gradient") and
        hasattr(collision_checker, "alpha_loss"))


def sample_trajectory(
        path: torch.Tensor,
        resolution: float,
        collision_samples: int | None
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample points, their owning segments, and interpolation weights.

    Junctions between segments are sampled once. Without collision_samples,
    segments are sampled at half the resolution.
    """
    device, dtype = path.device, path.dtype
    if collision_samples is None:
        # One synchronization per evaluation, rather than one per segment, is
        # enough to choose the resolution-based counts.
        lengths = torch.linalg.vector_norm(
            path[1:] - path[:-1], dim=1).detach().cpu().tolist()
        step = max(float(resolution) * 0.5, 1e-4)
        counts = [1 if length < 1e-9 else max(2, int(np.ceil(length / step)) + 1)
                  for length in lengths]
    else:
        counts = [max(2, int(collision_samples))] * max(0, len(path) - 1)

    points, segment_indices, weights = [], [], []
    for index, (a, b, count) in enumerate(zip(path[:-1], path[1:], counts)):
        t = torch.linspace(0.0, 1.0, count, dtype=dtype, device=device)
        if index > 0:
            t = t[1:]
        if not len(t):
            continue
        points.append(a[None, :] + t[:, None] * (b - a)[None, :])
        segment_indices.append(torch.full(
            (len(t),), index, dtype=torch.long, device=device))
        weights.append(t)
    if not points:
        return (
            torch.empty((0, 3), dtype=dtype, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
            torch.empty((0,), dtype=dtype, device=device))
    return torch.cat(points), torch.cat(segment_indices), torch.cat(weights)


def collision_cost_and_gradient(
        path: torch.Tensor,
        collision_checker,
        collision_opt_radius: float,
        resolution: float,
        collision_samples: int | None,
        alpha_aggregation: str,
        alpha_top_n: int,
        with_gradient: bool = True,
        stage_timer=lambda stage: nullcontext(),
        ) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Mean rendered-alpha loss over the path samples.

    Returns (loss, gradient w.r.t. the path points, sample count). The gradient
    is zero unless ``with_gradient``. ``stage_timer(stage)`` is a context
    manager entered around each computation stage.
    """
    with stage_timer("trajectory_sampling"):
        gradient = torch.zeros_like(path)
        points, segment_indices, weights = sample_trajectory(
            path, resolution, collision_samples)
    if not len(points):
        return path.sum() * 0.0, gradient, 0

    def to_path_tensor(value):
        return torch.as_tensor(value, dtype=path.dtype, device=path.device)

    with stage_timer("sample_evaluation"):
        losses, center_gradients = [], []
        for point in points:
            loss, center_gradient = _sample_loss(
                collision_checker, point, collision_opt_radius, with_gradient,
                aggregation=alpha_aggregation, top_n=alpha_top_n)
            losses.append(to_path_tensor(loss))
            if with_gradient:
                center_gradients.append(to_path_tensor(center_gradient))

    sample_count = len(losses)
    with stage_timer("loss_reduction"):
        mean_loss = torch.stack(losses).mean()
    if with_gradient:
        with stage_timer("waypoint_gradient_accumulation"):
            sample_gradients = torch.stack(center_gradients)
            scale = 1.0 / sample_count
            gradient.index_add_(
                0, segment_indices,
                (1.0 - weights)[:, None] * sample_gradients * scale)
            gradient.index_add_(
                0, segment_indices + 1,
                weights[:, None] * sample_gradients * scale)
    return mean_loss, gradient, sample_count


def _sample_loss(collision_checker, point, radius, with_gradient, **options):
    """(loss, center gradient or None) through the tensor API when available."""
    suffix = ""
    if has_tensor_alpha_loss(collision_checker):
        suffix = "_tensor"
    else:
        point = point.detach().cpu().numpy()
    if with_gradient:
        evaluate = getattr(
            collision_checker, f"alpha_loss_and_center_gradient{suffix}")
        return evaluate(point, radius, **options)
    evaluate = getattr(collision_checker, f"alpha_loss{suffix}")
    return evaluate(point, radius, **options), None
