"""Clamped B-spline fitting of planner paths for trajectory optimization.

A planner polyline is split at its mission waypoints; each piece gets one
clamped (open-uniform) B-spline fitted by least squares with
scipy.interpolate.make_lsq_spline. Sampling is linear in the control points
(points = B @ controls), so the optimizer evaluates the curve with one matmul
and chains sample gradients to control points through B^T.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from scipy.interpolate import BSpline, make_lsq_spline

# Endpoint weight of the least-squares fit; the end control points are then
# snapped exactly onto the segment endpoints.
_ENDPOINT_WEIGHT = 1.0e6


def clamped_uniform_knots(n_ctrl: int, degree: int) -> np.ndarray:
    """Open-uniform knots on [0, 1]: the curve starts/ends on its end controls."""
    if n_ctrl < degree + 1:
        raise ValueError("a B-spline needs at least degree + 1 control points")
    interior = np.linspace(0.0, 1.0, n_ctrl - degree + 1)[1:-1]
    return np.concatenate([
        np.zeros(degree + 1), interior, np.ones(degree + 1)])


def design_matrix(u: np.ndarray, knots: np.ndarray, degree: int) -> np.ndarray:
    """Dense (len(u), n_ctrl) basis matrix: curve(u) = matrix @ controls."""
    return BSpline.design_matrix(
        np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0),
        knots, degree).toarray()


def _arc_length_parameter(points: np.ndarray) -> tuple[np.ndarray, float]:
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    total = float(cumulative[-1])
    return (cumulative / total if total > 0.0 else cumulative), total


def _resample_polyline(points: np.ndarray, spacing: float) -> np.ndarray:
    """Points along the polyline at <= spacing, always keeping its vertices."""
    resampled = [points[:1]]
    for start, end in zip(points[:-1], points[1:]):
        count = max(1, int(math.ceil(np.linalg.norm(end - start) / spacing)))
        t = np.linspace(0.0, 1.0, count + 1)[1:, None]
        resampled.append(start + t * (end - start))
    return np.concatenate(resampled, axis=0)


@dataclass
class SegmentFit:
    """One clamped B-spline fitted to one mission segment of the planner path."""
    controls: np.ndarray        # (n_ctrl, 3)
    knots: np.ndarray
    degree: int
    basis: np.ndarray           # (n_samples, n_ctrl) at the sampling parameters
    length_m: float             # planner polyline length of this segment
    fit_rms_m: float
    fit_max_m: float

    @property
    def n_ctrl(self) -> int:
        return len(self.controls)


def fit_segment(points,
                control_point_spacing: float,
                degree: int = 3,
                sample_spacing: float = 0.05) -> SegmentFit:
    """Least-squares clamped B-spline through a polyline's two endpoints."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-12])
    points = points[keep]
    if len(points) < 2:
        raise ValueError("a mission segment needs two distinct points")
    if control_point_spacing <= 0.0 or sample_spacing <= 0.0:
        raise ValueError("B-spline spacings must be positive")
    _u_vertices, length = _arc_length_parameter(points)
    # Fit the polyline geometry, not only its vertices, and keep enough data
    # points per knot span for the least-squares system.
    dense = _resample_polyline(
        points, min(sample_spacing, control_point_spacing) * 0.25)
    u, _ = _arc_length_parameter(dense)
    weights = np.ones(len(u))
    weights[[0, -1]] = _ENDPOINT_WEIGHT

    # Tolerance so an exact multiple of the spacing doesn't gain a control
    # point from floating-point summation of the segment lengths.
    n_ctrl = max(degree + 1,
                 int(math.ceil(length / control_point_spacing - 1e-9)) + 1)
    last_error = None
    while n_ctrl >= degree + 1:
        knots = clamped_uniform_knots(n_ctrl, degree)
        try:
            spline = make_lsq_spline(u, dense, knots, k=degree, w=weights)
            break
        except (ValueError, np.linalg.LinAlgError) as error:
            # Schoenberg-Whitney can fail with too many knots; use fewer.
            last_error = error
            n_ctrl -= 1
    else:
        raise ValueError(f"B-spline fit failed: {last_error}")

    controls = np.asarray(spline.c, dtype=np.float64).reshape(n_ctrl, 3).copy()
    controls[0] = points[0]
    controls[-1] = points[-1]
    fitted = design_matrix(u, knots, degree) @ controls
    error = np.linalg.norm(fitted - dense, axis=1)
    n_samples = max(2, int(math.ceil(length / sample_spacing - 1e-9)) + 1)
    basis = design_matrix(np.linspace(0.0, 1.0, n_samples), knots, degree)
    return SegmentFit(
        controls=controls, knots=knots, degree=int(degree), basis=basis,
        length_m=length, fit_rms_m=float(np.sqrt(np.mean(error ** 2))),
        fit_max_m=float(error.max()))


@dataclass
class BSplinePath:
    """Piecewise B-spline path: one clamped spline per mission segment.

    controls stacks every segment's control points; basis maps them to the
    sampled path (block diagonal, with each junction sample kept once). The
    path is C0 at mission waypoints and C^(degree-1) inside each segment.
    """
    segments: list[SegmentFit]
    controls: np.ndarray = field(init=False)
    basis: np.ndarray = field(init=False)
    fixed_mask: np.ndarray = field(init=False)
    control_slices: list[slice] = field(init=False)

    def __post_init__(self):
        self.controls = np.concatenate([s.controls for s in self.segments], axis=0)
        rows = [s.basis if i == 0 else s.basis[1:]
                for i, s in enumerate(self.segments)]
        n_total = len(self.controls)
        self.basis = np.zeros((sum(len(r) for r in rows), n_total))
        self.fixed_mask = np.zeros(n_total, dtype=bool)
        self.control_slices = []
        row = col = 0
        for block, segment in zip(rows, self.segments):
            self.basis[row:row + len(block), col:col + segment.n_ctrl] = block
            self.fixed_mask[[col, col + segment.n_ctrl - 1]] = True
            self.control_slices.append(slice(col, col + segment.n_ctrl))
            row += len(block)
            col += segment.n_ctrl

    def sample(self, controls=None) -> np.ndarray:
        controls = self.controls if controls is None else np.asarray(controls, dtype=np.float64)
        return self.basis @ controls

    def summary(self) -> dict:
        return {
            "segments": len(self.segments),
            "control_points_per_segment": [s.n_ctrl for s in self.segments],
            "samples": int(len(self.basis)),
            "fit_rms_m": float(max(s.fit_rms_m for s in self.segments)),
            "fit_max_m": float(max(s.fit_max_m for s in self.segments)),
        }


def fit_path(path,
             fixed_mask,
             control_point_spacing: float,
             degree: int = 3,
             sample_spacing: float = 0.05) -> BSplinePath:
    """Fit one spline per stretch between consecutive fixed (mission) points."""
    path = np.asarray(path, dtype=np.float64).reshape(-1, 3)
    anchors = np.flatnonzero(np.asarray(fixed_mask, dtype=bool))
    anchors = np.unique(np.concatenate([[0, len(path) - 1], anchors]))
    return BSplinePath([
        fit_segment(path[start:end + 1], control_point_spacing, degree, sample_spacing)
        for start, end in zip(anchors[:-1], anchors[1:])
    ])
