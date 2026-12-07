"""Planner selection and timing for a point (spherical) robot."""

from __future__ import annotations

import functools
import time

import numpy as np

from path_planning import ompl_planner
from path_planning.astar import plan_astar

PLANNERS = ("astar", "rrt", "rrt_star")


def validate_planner(planner) -> str:
    planner = str(planner).lower()
    if planner not in PLANNERS:
        raise ValueError(
            f"planner must be one of {{{', '.join(PLANNERS)}}}, got {planner!r}")
    if planner != "astar" and not ompl_planner.HAS_OMPL:
        raise RuntimeError(
            f"planner={planner!r} requires the OMPL Python package; "
            "install OMPL or select planning.planner: astar")
    return planner


def plan_path(collision_checker,
              start: np.ndarray,
              goal: np.ndarray,
              bounds_min: np.ndarray,
              bounds_max: np.ndarray,
              planner: str = "astar",
              timeout: float = 5.0,
              step: float | None = None,
              robot_radius: float | None = None,
              collision_check_resolution: float | None = None,
              goal_bias: float | None = None,
              timing_stats: dict | None = None,
              connectivity: int = 6,
              diagonalize: bool = False,
              up_axis="y") -> list[np.ndarray] | None:
    """Plan a collision-free path with the selected planner.

    ``connectivity`` (6, 10, 18 or 26) selects the A* lattice moves, ``up_axis``
    the vertical axis of connectivity 10, and ``diagonalize`` merges A* axis
    steps into collision-free lattice diagonals; OMPL planners ignore them, and
    A* ignores ``goal_bias``. When ``timing_stats`` is given, planner wall time
    (``planning_s``) and time spent inside collision queries (``collision_s``
    plus per-method counts/times) are accumulated into it.
    """
    planner = validate_planner(planner)
    started = time.perf_counter()
    if timing_stats is not None:
        collision_checker = TimedCollisionChecker(collision_checker, timing_stats)
    common = {
        "timeout": timeout,
        "step": step,
        "robot_radius": robot_radius,
        "collision_check_resolution": collision_check_resolution,
    }
    try:
        if planner == "astar":
            return plan_astar(
                collision_checker, start, goal, bounds_min, bounds_max,
                connectivity=connectivity, diagonalize=diagonalize,
                up_axis=up_axis, **common)
        return ompl_planner.plan_ompl(
            collision_checker, start, goal, bounds_min, bounds_max,
            planner=planner, goal_bias=goal_bias, **common)
    finally:
        if timing_stats is not None:
            timing_stats["planning_s"] = (
                timing_stats.get("planning_s", 0.0) +
                time.perf_counter() - started)


class TimedCollisionChecker:
    """Delegate to a collision checker while timing its planner-facing queries."""

    TIMED_METHODS = ("is_occupied", "segment_free", "segments_free", "path_free")

    def __init__(self, checker, stats: dict):
        self._checker = checker
        self._stats = stats

    def __getattr__(self, name):
        attribute = getattr(self._checker, name)
        if name not in self.TIMED_METHODS:
            return attribute

        @functools.wraps(attribute)
        def timed(*args, **kwargs):
            started = time.perf_counter()
            try:
                return attribute(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - started
                for key, value in (("collision_s", elapsed),
                                   (f"{name}_s", elapsed),
                                   (f"{name}_calls", 1)):
                    self._stats[key] = self._stats.get(key, 0) + value
        return timed


def format_planning_timing(stats: dict, total_s: float | None = None) -> str:
    """Summarize planner wall time versus time spent in collision queries."""
    total = float(stats.get("planning_s", 0.0) if total_s is None else total_s)
    collision = float(stats.get("collision_s", 0.0))
    percent = 100.0 * collision / total if total > 0.0 else 0.0
    methods = "; ".join(
        f"{name}: n={stats.get(f'{name}_calls', 0):,}, "
        f"{stats.get(f'{name}_s', 0.0):.6f}s"
        for name in TimedCollisionChecker.TIMED_METHODS)
    return (
        f"total={total:.6f}s, collision={collision:.6f}s ({percent:.1f}%), "
        f"non_collision={total - collision:.6f}s, {methods}")
