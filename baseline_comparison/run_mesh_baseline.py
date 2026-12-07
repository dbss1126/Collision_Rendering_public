#!/usr/bin/env python3
"""Mesh-surface planning and clearance optimization for a spherical robot.

python baseline_comparison/run_mesh_baseline.py CONFIG [--mesh /path/to/collision_mesh.ply]
Default mesh: model.model_path/mesh/latest/mesh_lv10_adaptive.ply
All geometry and waypoints must share the same coordinate frame and units.
Run in the 3dgs_un Conda environment. No radiance-field model is loaded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import dijkstra3d
import numpy as np
import yaml

# Run as a script from this folder: make the project importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from robot_collision.conservativeness import load_ground_truth_mesh
from robot_collision.mesh_checker import MeshCollisionChecker
from robot_collision.swept_mesh_collision import BACKEND, validate_path

try:
    from ompl import base as ob
    from ompl import geometric as og
    HAS_OMPL = True
except ImportError:
    HAS_OMPL = False

try:
    import open3d as o3d
    HAS_O3D = True
except ImportError:
    HAS_O3D = False

def _initialize_astar_topology(bmin, bmax, grid_step):
    """Create 6-connected topology without performing collision checks."""
    origin = np.asarray(bmin, dtype=np.float64)
    shape = tuple(int(value) for value in (
        np.floor((bmax - bmin) / grid_step + 1e-12).astype(np.int64) + 1))
    voxel_graph = np.zeros(shape, dtype=np.uint32, order="F")
    direction_bits = ((1, 2), (4, 8), (16, 32))
    for axis, (positive_bit, negative_bit) in enumerate(direction_bits):
        if shape[axis] <= 1:
            continue
        low_slice = [slice(None)] * 3
        high_slice = [slice(None)] * 3
        low_slice[axis] = slice(0, -1)
        high_slice[axis] = slice(1, None)
        voxel_graph[tuple(low_slice)] |= np.uint32(positive_bit)
        voxel_graph[tuple(high_slice)] |= np.uint32(negative_bit)

    total_edges = sum(
        max(shape[axis] - 1, 0) *
        int(np.prod([shape[other] for other in range(3) if other != axis]))
        for axis in range(3))
    print(
        f"[A*/dijkstra3d][GRAPH] initialized shape={shape}, "
        f"nodes={int(np.prod(shape)):,}, topological_edges={total_edges:,}, "
        "collision_checks=lazy")
    return {
        "origin": origin,
        "shape": shape,
        "voxel_graph": voxel_graph,
        "field": np.ones(shape, dtype=np.float32, order="F"),
    }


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
              goal_bias: float | None = None) -> list[np.ndarray] | None:
    """Dispatch to the selected planner with spherical-robot mesh checks."""
    start, goal = np.asarray(start, dtype=np.float64), np.asarray(goal, dtype=np.float64)
    bounds = np.asarray([bounds_min, bounds_max], dtype=np.float64)
    if not np.isfinite([start, goal]).all() or np.any([start, goal] < bounds[0]) or np.any([start, goal] > bounds[1]):
        raise ValueError("waypoint outside finite planning bounds")
    if np.array_equal(start, goal):
        radius = robot_radius if robot_radius is not None else collision_checker.resolution * 2
        return [start.copy(), goal.copy()] if collision_checker.segment_free(start, goal, margin=radius) else None
    planner = str(planner).lower()
    common_kwargs = {
        "timeout": timeout,
        "step": step,
        "robot_radius": robot_radius,
        "collision_check_resolution": collision_check_resolution,
        "goal_bias": goal_bias,
    }
    if planner == "astar":
        return _plan_astar_grid(
            collision_checker,
            start,
            goal,
            bounds_min,
            bounds_max,
            **common_kwargs)
    if planner not in {"rrt", "rrt_star"}:
        raise ValueError(
            "planner must be one of {astar, rrt, rrt_star}, "
            f"got {planner!r}")
    if not HAS_OMPL:
        raise RuntimeError(
            f"planner={planner!r} requires the OMPL Python package; "
            "install OMPL or select planning.planner: astar")
    return _plan_ompl(
        collision_checker,
        start,
        goal,
        bounds_min,
        bounds_max,
        planner=planner,
        **common_kwargs)


def _plan_astar_grid(collision_checker,
                     start: np.ndarray,
                     goal: np.ndarray,
                     bmin: np.ndarray,
                     bmax: np.ndarray,
                     timeout: float = 5.0,
                     step: float | None = None,
                     robot_radius: float | None = None,
                     collision_check_resolution: float | None = None,
                     goal_bias: float | None = None
                     ) -> list[np.ndarray] | None:
    """Search a 6-connected graph with lazy edge collision checking."""
    timing_started = time.perf_counter()
    timing = {
        "graph_init": 0.0,
        "search": 0.0,
        "endpoint_checks": 0.0,
        "lazy_edge_checks": 0.0,
    }
    lazy_edges_checked = 0
    lazy_edges_blocked = 0
    connector_checks = 0

    def report_timing():
        total = time.perf_counter() - timing_started
        print(
            "[A*/dijkstra3d][TIME] "
            f"graph_init={timing['graph_init']:.6f}s, "
            f"endpoint_checks={timing['endpoint_checks']:.6f}s, "
            f"lazy_edge_checks={timing['lazy_edge_checks']:.6f}s, "
            f"astar_search={timing['search']:.6f}s, "
            f"connectors_checked={connector_checks:,}, "
            f"edges_checked={lazy_edges_checked:,}, "
            f"edges_blocked={lazy_edges_blocked:,}, "
            f"total={total:.6f}s")

    start = np.asarray(start, dtype=np.float64).reshape(3)
    goal = np.asarray(goal, dtype=np.float64).reshape(3)
    bmin = np.asarray(bmin, dtype=np.float64).reshape(3)
    bmax = np.asarray(bmax, dtype=np.float64).reshape(3)
    if np.any(bmin > bmax):
        raise ValueError("A* bounds_min must not exceed bounds_max")
    if np.any(start < bmin) or np.any(start > bmax):
        raise ValueError("A* start is outside the planning bounds")
    if np.any(goal < bmin) or np.any(goal > bmax):
        raise ValueError("A* goal is outside the planning bounds")

    robot_radius = (
        float(robot_radius)
        if robot_radius is not None
        else float(collision_checker.resolution) * 2.0)
    grid_step = (
        float(step)
        if step is not None
        else max(float(collision_checker.resolution) * 10.0, 0.05))
    if not np.isfinite(grid_step) or grid_step <= 0.0:
        raise ValueError("A* step must be finite and positive")
    check_step = (
        float(collision_checker.resolution) * 0.5
        if collision_check_resolution is None
        else float(collision_check_resolution))
    if not np.isfinite(check_step) or check_step <= 0.0:
        raise ValueError(
            "A* collision_check_resolution must be finite and positive")

    print(f"[A*/dijkstra3d] robot_radius = {robot_radius:.4f} m")
    print(f"[A*/dijkstra3d] grid step = {grid_step:.4f} m "
          "(6-connected)")
    print("[A*/dijkstra3d] continuous sphere-sweep collision checks")
    if goal_bias is not None:
        print("[A*/dijkstra3d] goal_bias is ignored by deterministic A*.")

    def segment_is_free(a, b, timing_key="endpoint_checks"):
        kwargs = {"margin": robot_radius}
        if collision_check_resolution is not None:
            kwargs["collision_check_resolution"] = (
                collision_check_resolution)
        sample_started = time.perf_counter()
        try:
            return collision_checker.segment_free(a, b, **kwargs)
        finally:
            timing[timing_key] += (
                time.perf_counter() - sample_started)

    def point_is_occupied(point):
        sample_started = time.perf_counter()
        try:
            return collision_checker.is_occupied(
                point, margin=robot_radius)
        finally:
            timing["endpoint_checks"] += (
                time.perf_counter() - sample_started)

    if point_is_occupied(start):
        print("[A*/dijkstra3d] Start state is occupied.")
        report_timing()
        return None
    if point_is_occupied(goal):
        print("[A*/dijkstra3d] Goal state is occupied.")
        report_timing()
        return None
    if segment_is_free(start, goal):
        path = [start.copy(), goal.copy()]
        print(
            f"[A*/dijkstra3d] Direct path found with 2 waypoints, "
            f"cost={np.linalg.norm(goal - start):.4f}")
        report_timing()
        return path

    timeout = max(float(timeout), 0.0)
    search_start_time = None

    def timed_out():
        return (
            timeout > 0.0 and search_start_time is not None and
            time.monotonic() - search_start_time >= timeout)

    graph_started = time.perf_counter()
    graph = _initialize_astar_topology(bmin, bmax, grid_step)
    timing["graph_init"] = time.perf_counter() - graph_started

    origin = graph["origin"]
    shape = graph["shape"]
    field = graph["field"]
    voxel_graph = graph["voxel_graph"]

    def index_to_point(index):
        return origin + grid_step * np.asarray(index, dtype=np.float64)

    direction_bits = ((1, 2), (4, 8), (16, 32))
    edge_collision_cache = {}

    def canonical_edge(index_a, index_b):
        index_a = tuple(int(value) for value in index_a)
        index_b = tuple(int(value) for value in index_b)
        return ((index_a, index_b) if index_a <= index_b
                else (index_b, index_a))

    def remove_graph_edge(index_a, index_b):
        low_index, high_index = canonical_edge(index_a, index_b)
        delta = np.asarray(high_index) - np.asarray(low_index)
        changed_axes = np.flatnonzero(delta)
        if len(changed_axes) != 1 or delta[changed_axes[0]] != 1:
            raise ValueError(
                "A* attempted to remove a non-6-connected graph edge")
        axis = int(changed_axes[0])
        positive_bit, negative_bit = direction_bits[axis]
        voxel_graph[low_index] &= np.uint32(0xFFFFFFFF ^ positive_bit)
        voxel_graph[high_index] &= np.uint32(0xFFFFFFFF ^ negative_bit)

    def lattice_edge_is_free(index_a, index_b):
        nonlocal lazy_edges_checked, lazy_edges_blocked
        edge = canonical_edge(index_a, index_b)
        free = edge_collision_cache.get(edge)
        if free is None:
            free = bool(segment_is_free(
                index_to_point(edge[0]),
                index_to_point(edge[1]),
                timing_key="lazy_edge_checks"))
            edge_collision_cache[edge] = free
            lazy_edges_checked += 1
            if not free:
                lazy_edges_blocked += 1
                remove_graph_edge(*edge)
        return free

    def endpoint_candidates(point):
        grid_point = (point - origin) / grid_step
        candidate_ranges = []
        for axis in range(3):
            coordinate = float(grid_point[axis])
            nearest = int(np.rint(coordinate))
            if abs(coordinate - nearest) <= 1e-9:
                values = [nearest]
            else:
                values = [int(np.floor(coordinate)), int(np.ceil(coordinate))]
            candidate_ranges.append(sorted({
                min(max(value, 0), shape[axis] - 1)
                for value in values
            }))
        candidates = []
        for local_index in np.ndindex(
                *(len(values) for values in candidate_ranges)):
            index = tuple(
                candidate_ranges[axis][local_index[axis]]
                for axis in range(3))
            lattice_point = index_to_point(index)
            distance = float(np.linalg.norm(lattice_point - point))
            candidates.append((distance, index))
        candidates.sort(key=lambda item: item[0])
        return candidates

    def connector_is_free(point, distance, index, cache):
        nonlocal connector_checks
        if index not in cache:
            if distance <= 1e-12:
                cache[index] = True
            else:
                connector_checks += 1
                cache[index] = bool(segment_is_free(
                    point, index_to_point(index)))
        return cache[index]

    source_candidates = endpoint_candidates(start)
    target_candidates = endpoint_candidates(goal)
    source_connector_cache = {}
    target_connector_cache = {}
    source_connector_found = False
    target_connector_found = False

    candidate_pairs = [
        (source_distance + target_distance,
         source_distance, source_index,
         target_distance, target_index)
        for source_distance, source_index in source_candidates
        for target_distance, target_index in target_candidates
    ]
    candidate_pairs.sort(key=lambda item: item[0])

    search_start_time = time.monotonic()
    for _, source_distance, source_index, target_distance, target_index in (
            candidate_pairs):
        if not connector_is_free(
                start, source_distance, source_index,
                source_connector_cache):
            continue
        source_connector_found = True
        if not connector_is_free(
                goal, target_distance, target_index,
                target_connector_cache):
            continue
        target_connector_found = True
        while not timed_out():
            search_started = time.perf_counter()
            try:
                lattice_path = np.asarray(dijkstra3d.dijkstra(
                    field,
                    source_index,
                    target_index,
                    connectivity=6,
                    compass=True,
                    voxel_graph=voxel_graph), dtype=np.int64).reshape(-1, 3)
            finally:
                timing["search"] += time.perf_counter() - search_started
            if len(lattice_path) == 0:
                break

            blocked = False
            for index_a, index_b in zip(
                    lattice_path[:-1], lattice_path[1:]):
                if timed_out():
                    blocked = True
                    break
                if not lattice_edge_is_free(index_a, index_b):
                    blocked = True
                    break
            if timed_out():
                break
            if blocked:
                continue

            path = [index_to_point(index) for index in lattice_path]
            if np.linalg.norm(path[0] - start) > 1e-12:
                path.insert(0, start.copy())
            if np.linalg.norm(path[-1] - goal) > 1e-12:
                path.append(goal.copy())
            cost = sum(float(np.linalg.norm(b - a))
                       for a, b in zip(path[:-1], path[1:]))
            print(
                f"[A*/dijkstra3d] Path found with {len(path)} waypoints, "
                f"cost={cost:.4f}, start_connector={source_distance:.4f}, "
                f"goal_connector={target_distance:.4f}")
            report_timing()
            return path

    if timed_out():
        print(f"[A*/dijkstra3d] Timed out after {timeout:.3f}s.")
    elif not source_connector_found:
        print("[A*/dijkstra3d] No free lattice node can connect to the start.")
    elif not target_connector_found:
        print("[A*/dijkstra3d] No free lattice node can connect to the goal.")
    else:
        print("[A*/dijkstra3d] No solution found.")
    report_timing()
    return None


def _plan_ompl(collision_checker, start, goal, bmin, bmax, planner,
               timeout, step=None, robot_radius=None,
               collision_check_resolution=None, goal_bias=None):
    planner_label = "RRT" if planner == "rrt" else "RRT*"
    space = ob.RealVectorStateSpace(3)

    bounds = ob.RealVectorBounds(3)
    for i in range(3):
        bounds.setLow(i, float(bmin[i]))
        bounds.setHigh(i, float(bmax[i]))
    space.setBounds(bounds)

    si = ob.SpaceInformation(space)

    # OMPL Python bindings require subclassing StateValidityChecker
    # (StateValidityCheckerFn wrapper is not exposed in all builds)
    robot_radius = robot_radius if robot_radius is not None else collision_checker.resolution * 2.0
    print(f"[OMPL/{planner_label}] robot_radius = {robot_radius:.4f} m")

    class CollisionChecker(ob.StateValidityChecker):
        def __init__(self, si, checker_ref, radius):
            super().__init__(si)
            self._checker = checker_ref
            self._radius = radius

        def isValid(self, state):
            pt = np.array([state[0], state[1], state[2]])
            return not self._checker.is_occupied(pt, margin=self._radius)

    checker = CollisionChecker(si, collision_checker, robot_radius)
    si.setStateValidityChecker(checker)

    # Check the entire swept sphere, independently of sampling resolution.
    class ContinuousMotionValidator(ob.MotionValidator):
        def __init__(self, information):
            super().__init__(information)

        def checkMotion(self, first, second):
            a = np.array([first[i] for i in range(3)], dtype=np.float64)
            b = np.array([second[i] for i in range(3)], dtype=np.float64)
            return collision_checker.segment_free(a, b, margin=robot_radius)

    motion_validator = ContinuousMotionValidator(si)
    si.setMotionValidator(motion_validator)

    print(f"[OMPL/{planner_label}] continuous sphere-sweep collision checks")

    si.setup()

    pdef = ob.ProblemDefinition(si)

    # ob.State() constructor is not exposed in Python bindings.
    # Allocate via SpaceInformation; freeState also lives on si, not space.
    def make_state(xyz):
        st = si.allocState()
        st[0], st[1], st[2] = float(xyz[0]), float(xyz[1]), float(xyz[2])
        return st

    s = make_state(start)
    g = make_state(goal)
    pdef.addStartState(s)
    pdef.setGoalState(g)
    # Do NOT freeState here – OMPL takes ownership after addStartState/setGoalState

    if planner == "rrt_star":
        try:
            pdef.setOptimizationObjective(
                ob.PathLengthOptimizationObjective(si))
        except Exception as exc:
            print(f"[OMPL/RRT*][WARN] Could not set path-length objective "
                  f"explicitly: {exc}")

    planner_impl = og.RRT(si) if planner == "rrt" else og.RRTstar(si)
    if goal_bias is not None:
        planner_impl.setGoalBias(float(goal_bias))
        print(f"[OMPL/{planner_label}] goal bias = {goal_bias:.4f}")
    if step is not None:
        planner_impl.setRange(float(step))
        print(f"[OMPL/{planner_label}] range (step) = {step:.4f}")
    else:
        default_step = collision_checker.resolution * 10.0
        planner_impl.setRange(default_step)
        print(f"[OMPL/{planner_label}] range (step) = "
              f"{default_step:.4f} (10x nominal resolution)")
    planner_impl.setProblemDefinition(pdef)
    planner_impl.setup()

    solved = planner_impl.solve(timeout)
    if hasattr(solved, "asString"):
        print(f"[OMPL/{planner_label}] solve status: {solved.asString()}")
    if not solved:
        print(f"[OMPL/{planner_label}] found no solution.")
        return None

    if not pdef.hasExactSolution():
        print(f"[OMPL/{planner_label}] Rejecting approximate solution.")
        return None
    sol = pdef.getSolutionPath()
    sol.interpolate(50)

    # Extract coordinates from each state in the path
    path = []
    for st in sol.getStates():
        path.append(np.array([st[0], st[1], st[2]]))

    if not np.allclose(path[0], start, rtol=0, atol=1e-8) or not np.allclose(path[-1], goal, rtol=0, atol=1e-8):
        return None
    path[0], path[-1] = np.array(start, dtype=np.float64), np.array(goal, dtype=np.float64)
    if not path_is_collision_free(
            path, collision_checker, robot_radius,
            collision_checker.resolution,
            collision_check_resolution=collision_check_resolution):
        print(f"[OMPL/{planner_label}] solution rejected by explicit segment "
              "collision validation.")
        return None

    print(f"[OMPL/{planner_label}] path found with {len(path)} waypoints.")
    return path


def minimum_jerk_cost(path_arr: np.ndarray) -> float:
    if len(path_arr) < 4:
        return 0.0
    jerk = path_arr[3:] - 3.0 * path_arr[2:-1] + 3.0 * path_arr[1:-2] - path_arr[:-3]
    return float(np.sum(jerk * jerk))


def minimum_jerk_gradient(path_arr: np.ndarray) -> np.ndarray:
    grad = np.zeros_like(path_arr)
    if len(path_arr) < 4:
        return grad

    coeffs = np.array([-1.0, 3.0, -3.0, 1.0])
    jerk = path_arr[3:] - 3.0 * path_arr[2:-1] + 3.0 * path_arr[1:-2] - path_arr[:-3]
    for offset, coeff in enumerate(coeffs):
        grad[offset:offset + len(jerk)] += 2.0 * coeff * jerk
    return grad


def trajectory_length_cost(path_arr: np.ndarray) -> float:
    """Cartesian polyline arc length in the path's coordinate units."""
    path_arr = np.asarray(path_arr, dtype=np.float64)
    if len(path_arr) < 2:
        return 0.0
    return float(np.linalg.norm(path_arr[1:] - path_arr[:-1], axis=1).sum())


def build_path_tube_mesh(path: list[np.ndarray] | None,
                         tube_radius: float,
                         tube_color: list[float]):
    if not path or len(path) < 2:
        return None

    combined = None
    for a, b in zip(path[:-1], path[1:]):
        seg = b - a
        length = float(np.linalg.norm(seg))
        if length < 1e-6:
            continue
        cyl = o3d.geometry.TriangleMesh.create_cylinder(
            radius=tube_radius, height=length, resolution=8, split=1)
        cyl.paint_uniform_color(tube_color)
        # Default cylinder is along Z; rotate to align with segment.
        z_axis = np.array([0.0, 0.0, 1.0])
        direction = seg / length
        cross = np.cross(z_axis, direction)
        cross_norm = float(np.linalg.norm(cross))
        dot = float(np.dot(z_axis, direction))
        if cross_norm < 1e-6:
            R = np.eye(3) if dot > 0 else -np.eye(3)
            R[2, 2] = 1.0
        else:
            axis = cross / cross_norm
            angle = float(np.arctan2(cross_norm, dot))
            K = np.array([[    0, -axis[2],  axis[1]],
                          [ axis[2],     0, -axis[0]],
                          [-axis[1],  axis[0],     0]])
            R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
        T = np.eye(4)
        T[:3, :3] = R
        T[:3,  3] = (a + b) / 2.0
        cyl.transform(T)
        cyl.compute_vertex_normals()
        if combined is None:
            combined = cyl
        else:
            combined += cyl

    if combined is not None:
        combined.compute_vertex_normals()
    return combined

class RecordedMeshCollisionChecker(MeshCollisionChecker):
    """Mesh adapter with continuous-query witnesses and per-query timings."""

    def __init__(self, mesh, resolution, chunk_size=100_000):
        super().__init__(mesh, resolution, chunk_size)
        self.queries = []
        self.clearance_query_count = 0
        self.clearance_runtime_s = 0.0

    def _query(self, a, b, margin, kind):
        from robot_collision.swept_mesh_collision import validate_radius
        radius = validate_radius(margin)
        started = time.perf_counter()
        distance, center, surface = self.geometry.segment_distance(a, b)
        occupied = bool(distance <= radius + max(1e-9, 1e-7 * radius))
        self.queries.append(dict(query_type=kind, start=np.asarray(a).tolist(),
                                 end=np.asarray(b).tolist(), radius=radius,
                                 occupied=occupied, distance=float(distance),
                                 point=center.tolist(), mesh_point=surface.tolist(),
                                 runtime_s=time.perf_counter() - started))
        return occupied

    def is_occupied(self, point, margin=0.):
        return self._query(point, point, margin, 'point')

    def segment_free(self, a, b, margin=0., **_compatibility):
        return not self._query(a, b, margin, 'segment')

    def get_collision_query_points(self):
        return np.asarray([q['point'] for q in self.queries], dtype=np.float64).reshape(-1, 3)

    def get_collision_query_occupied(self):
        return np.asarray([q['occupied'] for q in self.queries], dtype=bool)

    def clearance_loss_gradient(self, point, clearance_radius):
        started = time.perf_counter()
        distance, _, surface = self.geometry.segment_distance(point, point)
        deficit = max(0., clearance_radius - distance)
        gradient = np.zeros(3, dtype=np.float64)
        if deficit > 0 and distance > 0:
            gradient = -2 * deficit * (np.asarray(point) - surface) / distance
        self.clearance_query_count += 1
        self.clearance_runtime_s += time.perf_counter() - started
        # Distance has no unique gradient exactly on a surface. Hard checks
        # reject those trajectories before the optimizer evaluates this cost.
        return deficit * deficit, gradient

    def timing_snapshot(self):
        return dict(backend=BACKEND, query_count=len(self.queries),
                    hard_collision_runtime_s=sum(q['runtime_s'] for q in self.queries),
                    clearance_query_count=self.clearance_query_count,
                    clearance_runtime_s=self.clearance_runtime_s,
                    queries=self.queries.copy(),
                    witness_semantics='nearest center on segment, not earliest contact')


def _positive(name, value, allow_zero=False):
    if isinstance(value, bool) or value is None:
        raise ValueError(f'{name} must be explicitly finite and positive')
    value = float(value)
    if not np.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f'{name} must be finite and {"nonnegative" if allow_zero else "positive"}')
    return value


def _integer(name, value, minimum):
    number = _positive(name, value, allow_zero=minimum == 0)
    if int(number) != number or number < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(number)


def load_mesh_config(path):
    """Read planning settings; legacy representation settings have no effect."""
    path = Path(path).expanduser().resolve()
    with path.open() as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError('configuration must be a YAML mapping')

    def section(name):
        value = raw.get(name) or {}
        if not isinstance(value, dict):
            raise ValueError(f'{name} must be a mapping')
        return value

    planning, voxel = section('planning'), section('voxel')
    traj, vis, gt = section('trajectory_optimization'), section('visualization'), section('conservativeness')
    model = section('model')
    ignored = [name for name in ('collision', 'spherical_render') if name in raw]
    ignored += ['model.' + key for key in model if key != 'model_path']
    ignored += ['voxel.' + key for key in voxel if key not in {'crop_min', 'crop_max'}]
    ignored += ['trajectory_optimization.' + key for key in traj
                if key in {'alpha_aggregation', 'alpha_top_n', 'initial_collision_alpha_dir'}]
    ignored += ['visualization.' + key for key in vis if key in {'mode', 'max_voxels', 'mesh_path'}]
    if 'output' in planning:
        ignored.append('planning.output')
    if ignored:
        print('[CONFIG] Ignoring legacy settings: ' + ', '.join(ignored))
    radius = _positive('planning.robot_radius', planning.get('robot_radius'))
    step = _positive('planning.step', planning.get('step'))
    timeout = _positive('planning.timeout', planning.get('timeout'))
    bounds = np.asarray([voxel.get('crop_min'), voxel.get('crop_max')], dtype=np.float64)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
        raise ValueError('voxel.crop_min/crop_max must be finite, ordered XYZ bounds')
    points = validate_path(planning.get('waypoints'))
    planner = planning.get('planner', 'astar')
    if planner not in {'astar', 'rrt', 'rrt_star'}:
        raise ValueError('planning.planner must be astar, rrt, or rrt_star')
    weights = {name: _positive('trajectory_optimization.' + name, traj.get(name, default), True)
               for name, default in [('smoothness_weight', 1.), ('path_length_weight', 0.), ('collision_weight', 1.)]}
    if sum(weights.values()) == 0:
        raise ValueError('at least one optimization weight must be positive')
    clearance = traj.get('collision_opt_radius')
    clearance = radius + step if clearance is None else _positive('collision_opt_radius', clearance)
    if weights['collision_weight'] > 0 and clearance <= radius:
        raise ValueError('collision_opt_radius must exceed robot_radius when collision_weight is positive')
    spacing = planning.get('collision_check_resolution')
    if spacing is not None:
        spacing = _positive('planning.collision_check_resolution', spacing)
    bias = planning.get('goal_bias')
    if bias is not None:
        bias = _positive('planning.goal_bias', bias, True)
        if bias > 1:
            raise ValueError('planning.goal_bias must be between 0 and 1')
    samples = traj.get('collision_samples')
    if samples is not None:
        samples = _integer('collision_samples', samples, 2)

    def local_path(value):
        if value is None:
            return None
        candidate = Path(value).expanduser()
        return str((path.parent / candidate).resolve())

    model_path = local_path(model.get('model_path'))
    gt_path = local_path(gt.get('mesh_path'))
    if gt.get('enabled', False):
        gt_path = str(resolve_ground_truth_mesh_path(model_path, gt_path))
    return SimpleNamespace(
        config_path=str(path), model_path=model_path,
        planner=planner, waypoints=points.tolist(),
        crop_min=bounds[0].tolist(), crop_max=bounds[1].tolist(),
        robot_radius=radius, step=step, timeout=timeout, goal_bias=bias,
        collision_check_resolution=spacing, optimize_trajectory=bool(traj.get('enabled', False)),
        traj_opt_iters=_integer('trajectory_optimization.iters', traj.get('iters', 200), 0),
        traj_opt_step_size=_positive('trajectory_optimization.step_size', traj.get('step_size', .1)),
        traj_opt_collision_samples=samples, traj_opt_collision_opt_radius=clearance,
        traj_opt_smoothness_weight=weights['smoothness_weight'],
        traj_opt_path_length_weight=weights['path_length_weight'],
        traj_opt_collision_weight=weights['collision_weight'],
        show_grid=bool(vis.get('show_grid', False)),
        path_mesh_output=local_path(vis.get('path_mesh_output') or 'final_path_mesh.ply'),
        conservativeness_enabled=bool(gt.get('enabled', False)), conservativeness_mesh_path=gt_path,
        conservativeness_output_prefix=local_path(gt.get('output_prefix')),
        conservativeness_mesh_chunk_size=_integer('conservativeness.mesh_chunk_size', gt.get('mesh_chunk_size', 100_000), 1))




def resolve_ground_truth_mesh_path(model_path, explicit_path=None):
    """Use an explicit GT mesh or the dataset scene mesh recorded in model YAML."""
    if explicit_path is not None:
        mesh_path = Path(explicit_path).expanduser().resolve()
    else:
        if not model_path:
            raise ValueError('ground-truth evaluation requires conservativeness.mesh_path or model.model_path')
        model_config = Path(model_path) / 'config.yaml'
        if not model_config.is_file():
            raise ValueError(f'cannot infer ground-truth mesh: missing {model_config}; set conservativeness.mesh_path explicitly')
        with model_config.open() as stream:
            metadata = yaml.safe_load(stream)
        data = metadata.get('data') if isinstance(metadata, dict) else None
        source = data.get('source_path') if isinstance(data, dict) else None
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f'cannot infer ground-truth mesh: missing data.source_path in {model_config}; set conservativeness.mesh_path explicitly')
        dataset = Path(source).expanduser()
        # Training data paths are relative to the project root, as in the
        # existing mesh benchmark. Model paths are relative to planning YAML.
        if not dataset.is_absolute():
            dataset = PROJECT_ROOT / dataset
        mesh_path = (dataset / 'scene_mesh.ply').resolve()
    if not mesh_path.is_file():
        raise FileNotFoundError(f'ground-truth mesh not found: {mesh_path}; set conservativeness.mesh_path explicitly')
    return mesh_path


def resolve_collision_mesh_path(config, mesh_path=None):
    """Resolve a CLI override or the fixed latest mesh export; never load weights."""
    if mesh_path is None:
        if not config.model_path:
            raise ValueError('model.model_path is required when --mesh is omitted')
        mesh_path = Path(config.model_path) / 'mesh/latest/mesh_lv10_adaptive.ply'
    mesh_path = Path(mesh_path).expanduser().resolve()
    if not mesh_path.is_file():
        raise FileNotFoundError(f'collision mesh not found: {mesh_path}')
    return mesh_path


def path_is_collision_free(path_arr, collision_checker, robot_radius, resolution=None,
                           collision_samples=None, collision_check_resolution=None):
    """Always check whole segments; spacing never weakens hard collision checks."""
    return collision_checker.path_free(validate_path(path_arr), margin=robot_radius)


def mesh_clearance_cost_gradient(path, checker, clearance_radius, resolution, collision_samples=None):
    """Mean sampled clearance loss and its piecewise analytic waypoint gradient.

    Sample counts are held fixed within each evaluation. The objective is
    piecewise smooth when counts or nearest surface features change.
    """
    path = validate_path(path)
    gradient = np.zeros_like(path)
    loss, count = 0., 0
    for i, (a, b) in enumerate(zip(path[:-1], path[1:])):
        n = collision_samples if collision_samples is not None else max(2, int(np.ceil(np.linalg.norm(b-a)/resolution)) + 1)
        for t in np.linspace(0., 1., n):
            value, point_gradient = checker.clearance_loss_gradient((1-t)*a + t*b, clearance_radius)
            loss += value
            gradient[i] += (1-t) * point_gradient
            gradient[i+1] += t * point_gradient
            count += 1
    return loss / count, gradient / count, count


def optimize_trajectory_minimum_jerk(path, collision_checker, robot_radius, resolution,
                                     iters=200, step_size=.1, collision_samples=None,
                                     collision_opt_radius=None, fixed_indices=None,
                                     smoothness_weight=1., path_length_weight=0., collision_weight=1.,
                                     bounds_min=None, bounds_max=None):
    """Float64 CPU gradient descent with backtracking and continuous hard checks."""
    started = time.perf_counter()
    base = validate_path(path).copy()
    radius = _positive('robot_radius', robot_radius)
    resolution = _positive('resolution', resolution)
    clearance = radius + resolution if collision_opt_radius is None else _positive('collision_opt_radius', collision_opt_radius)
    for name, weight in [('smoothness_weight', smoothness_weight), ('path_length_weight', path_length_weight), ('collision_weight', collision_weight)]:
        _positive(name, weight, True)
    if collision_weight > 0 and clearance <= radius:
        raise ValueError('collision_opt_radius must exceed robot_radius when collision_weight is positive')
    step_size = _positive('step_size', step_size)
    iters = _integer('iters', iters, 0)
    if collision_samples is not None:
        collision_samples = _integer('collision_samples', collision_samples, 2)
    fixed = np.zeros(len(base), dtype=bool)
    fixed[[0, -1]] = True
    for index in fixed_indices or []:
        if int(index) != index or not 0 <= index < len(base):
            raise ValueError('invalid fixed waypoint index')
        fixed[int(index)] = True
    lower = np.full(3, -np.inf) if bounds_min is None else np.asarray(bounds_min, dtype=float)
    upper = np.full(3, np.inf) if bounds_max is None else np.asarray(bounds_max, dtype=float)
    stats = dict(success=False, optimizer_device='cpu', optimizer_dtype='float64',
                 collision_objective='mean_squared_mesh_clearance', collision_opt_radius=clearance,
                 accepted_steps=0, rejected_collision_steps=0, rejected_cost_steps=0,
                 rejected_bounds_steps=0, collision_failure_points=[], collision_sample_count=0,
                 iteration_timings=[], objective_runtime_s=0., hard_collision_runtime_s=0.)

    def valid(candidate):
        if not np.isfinite(candidate).all() or np.any(candidate < lower) or np.any(candidate > upper):
            stats['rejected_bounds_steps'] += 1
            return False
        start = time.perf_counter()
        free = path_is_collision_free(candidate, collision_checker, radius)
        stats['hard_collision_runtime_s'] += time.perf_counter() - start
        if not free:
            stats['rejected_collision_steps'] += 1
            if hasattr(collision_checker, 'queries') and collision_checker.queries:
                stats['collision_failure_points'].append(collision_checker.queries[-1]['point'])
        return free

    def evaluate(candidate):
        start = time.perf_counter()
        smoothness = minimum_jerk_cost(candidate)
        length = trajectory_length_cost(candidate)
        gradient = smoothness_weight * minimum_jerk_gradient(candidate)
        delta = np.diff(candidate, axis=0)
        norms = np.linalg.norm(delta, axis=1)
        directions = np.divide(delta, norms[:, None], out=np.zeros_like(delta), where=norms[:, None] > 0)
        gradient[:-1] -= path_length_weight * directions
        gradient[1:] += path_length_weight * directions
        cost, count = 0., 0
        if collision_weight > 0:
            cost, clearance_gradient, count = mesh_clearance_cost_gradient(
                candidate, collision_checker, clearance, resolution, collision_samples)
            gradient += collision_weight * clearance_gradient
        total = smoothness_weight * smoothness + path_length_weight * length + collision_weight * cost
        stats['objective_runtime_s'] += time.perf_counter() - start
        return dict(smoothness_cost=smoothness, path_length_m=length, path_length_cost=length,
                    collision_cost=cost, total_cost=total), gradient, count

    def finish(candidate):
        stats['total_runtime_s'] = time.perf_counter() - started
        print(f"[TrajectoryOpt] accepted={stats['accepted_steps']}, elapsed={stats['total_runtime_s']:.4f}s")
        return [point.copy() for point in candidate], stats

    # This must precede every objective/gradient evaluation of the initial path.
    if not valid(base):
        stats['failure_reason'] = 'initial trajectory violates mesh or bounds constraints'
        return finish(base)
    current = base.copy()
    values, gradient, count = evaluate(current)
    stats.update({'initial_' + key: value for key, value in values.items()})
    stats.update({'final_' + key: value for key, value in values.items()})
    stats['collision_sample_count'] = count
    for iteration in range(iters):
        tick = time.perf_counter()
        gradient[fixed] = 0.
        norm = np.linalg.norm(gradient)
        if not np.isfinite(norm) or norm < 1e-12:
            break
        accepted = False
        for attempt in range(8):
            candidate = current - (step_size * .5 ** attempt) * gradient / norm
            candidate[fixed] = base[fixed]
            if not valid(candidate):
                continue
            candidate_values, candidate_gradient, count = evaluate(candidate)
            if not np.isfinite(candidate_values['total_cost']) or candidate_values['total_cost'] >= values['total_cost']:
                stats['rejected_cost_steps'] += 1
                continue
            current, values, gradient = candidate, candidate_values, candidate_gradient
            stats['accepted_steps'] += 1
            stats['collision_sample_count'] = count
            accepted = True
            break
        stats['iteration_timings'].append(dict(iteration=iteration, accepted=accepted, runtime_s=time.perf_counter()-tick))
        if not accepted:
            break
    stats['success'] = stats['accepted_steps'] > 0 and valid(current)
    if not stats['success']:
        current = base
        stats.update({'final_' + key: stats['initial_' + key] for key in values})
    else:
        stats.update({'final_' + key: value for key, value in values.items()})
    return finish(current)


def _json_compatible(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    return value


def write_run_result_json(output_path, result):
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(_json_compatible(result), stream, indent=2, allow_nan=False)
        stream.write('\n')
    temporary.replace(destination)


def evaluate_ground_truth(checker, path, config):
    """Compare identical continuous queries against an explicit GT surface mesh."""
    from robot_collision.swept_mesh_collision import SweptMeshCollisionChecker
    started = time.perf_counter()
    print(f'[Conservativeness] Evaluating {len(checker.queries):,} recorded queries against '
          f'{config.conservativeness_mesh_path} (surface-only, continuous checks)', flush=True)
    gt = SweptMeshCollisionChecker(load_ground_truth_mesh(config.conservativeness_mesh_path),
                                   config.conservativeness_mesh_chunk_size)
    expected = []
    for query in checker.queries:
        distance, _, _ = gt.segment_distance(query['start'], query['end'])
        radius = query['radius']
        expected.append(bool(distance <= radius + max(1e-9, 1e-7 * radius)))
    expected = np.asarray(expected, dtype=bool)
    observed = checker.get_collision_query_occupied()
    comparison = dict(mesh_path=config.conservativeness_mesh_path, semantics='surfaces_only',
                      query_count=len(expected), false_positive_count=int(np.sum(observed & ~expected)),
                      false_negative_count=int(np.sum(~observed & expected)),
                      gt_collision=expected.tolist(),
                      final_path_audit=None if path is None else gt.audit_path(path, config.robot_radius),
                      runtime_s=time.perf_counter()-started)
    tp = int(np.sum(observed & expected))
    tn = int(np.sum(~observed & ~expected))
    fp, fn = comparison['false_positive_count'], comparison['false_negative_count']
    comparison.update(true_positive_count=tp, true_negative_count=tn,
                      false_positive_rate=fp / (fp + tn) if fp + tn else None,
                      false_negative_rate=fn / (fn + tp) if fn + tp else None,
                      conservative_on_recorded_queries=(fn == 0) if len(expected) else None)
    report_conservativeness(comparison)
    if config.conservativeness_output_prefix:
        output_path = config.conservativeness_output_prefix + '.json'
        write_run_result_json(output_path, comparison)
        print(f'[Conservativeness] Saved report: {output_path}')
    return comparison


def report_conservativeness(comparison):
    """Report empirical query agreement and the independent final-path audit."""
    def rate(value):
        return 'N/A (no GT queries in class)' if value is None else f'{value:.6f}'

    print(f"[Conservativeness] queries={comparison['query_count']:,}, "
          f"TP={comparison['true_positive_count']:,}, TN={comparison['true_negative_count']:,}, "
          f"FP={comparison['false_positive_count']:,}, FN={comparison['false_negative_count']:,}")
    print(f"[Conservativeness] FPR=FP/(FP+TN)={rate(comparison['false_positive_rate'])}, "
          f"FNR=FN/(FN+TP)={rate(comparison['false_negative_rate'])}")
    conservative = comparison['conservative_on_recorded_queries']
    verdict = 'N/A (no queries)' if conservative is None else str(conservative)
    print(f'[Conservativeness] conservative_on_recorded_queries={verdict} '
          '(FP: mesh blocks GT-free motion; FN: mesh permits GT collision)')
    audit = comparison['final_path_audit']
    if audit is None:
        print('[Conservativeness] Final path GT audit: N/A (no final trajectory)')
    else:
        status = 'COLLISION' if audit['collided'] else 'collision-free'
        print(f"[Conservativeness] Final path GT audit: {status}, "
              f"colliding_segments={audit['collision_segment_count']}/{audit['segment_count']}, "
              f"minimum_center_to_surface_distance={audit['minimum_center_to_surface_distance_m']:.6f} m, "
              f"robot_radius={audit['effective_robot_radius_m']:.6f} m")
        if audit['collided']:
            print(f"[Conservativeness] First colliding segment (zero-based): {audit['first_collision_segment_index']}")
    print(f"[Conservativeness] Evaluation time: {comparison['runtime_s']:.4f}s")


def run_pipeline(config, mesh_path=None, waypoints=None, *, result=None):
    """Plan using a collision mesh; return JSON-compatible results and diagnostics."""
    if result is None:
        result = {}
    points = validate_path(config.waypoints if waypoints is None else waypoints)
    mesh_path = str(resolve_collision_mesh_path(config, mesh_path))
    result.update(schema_version=1, method='mesh', status='planning_failed',
                  coordinate_frame='input_mesh', planner=config.planner,
                  requested_waypoints=points.tolist(), effective_robot_radius=config.robot_radius,
                  planning_mesh=mesh_path, planning_resolution=config.step, resolution_source='planning.step',
                  collision_mode='mesh', collision_backend=BACKEND, collision_semantics='surfaces_only',
                  collision_check_resolution=config.collision_check_resolution,
                  collision_objective='mean_squared_mesh_clearance', effective_config=vars(config),
                  planning_runtime_s=None, optimizer_runtime_s=None, mesh_loading_runtime_s=None,
                  mesh_index_runtime_s=None, optimization_requested=config.optimize_trajectory,
                  optimization_attempted=False, optimization_accepted=False, optimizer_statistics=None,
                  initial_trajectory=None, final_trajectory=None, final_trajectory_source=None,
                  final_trajectory_point_count=0, final_path_length_m=None)
    lower, upper = np.asarray(config.crop_min), np.asarray(config.crop_max)
    if np.any(points < lower) or np.any(points > upper):
        result['failure_reason'] = 'requested waypoint lies outside planning bounds'
        return result
    started = time.perf_counter()
    try:
        mesh = load_ground_truth_mesh(mesh_path)
    finally:
        result['mesh_loading_runtime_s'] = time.perf_counter()-started
    started = time.perf_counter()
    try:
        checker = RecordedMeshCollisionChecker(mesh, config.step, config.conservativeness_mesh_chunk_size)
    finally:
        result['mesh_index_runtime_s'] = time.perf_counter()-started

    def finish():
        if config.conservativeness_enabled:
            result['conservativeness'] = evaluate_ground_truth(checker, result['final_trajectory'], config)
        result['collision_query_timing'] = checker.timing_snapshot()
        print(f"[Mesh] status={result['status']}, queries={len(checker.queries)}, "
              f"hard checks={result['collision_query_timing']['hard_collision_runtime_s']:.4f}s")
        return _json_compatible(result)

    path, fixed = [], [0]
    started = time.perf_counter()
    failure = None
    try:
        for index, (a, b) in enumerate(zip(points[:-1], points[1:])):
            segment = plan_path(checker, a, b, lower, upper, planner=config.planner,
                                timeout=config.timeout, step=config.step, robot_radius=config.robot_radius,
                                collision_check_resolution=config.collision_check_resolution, goal_bias=config.goal_bias)
            if segment is None:
                failure = f'no exact path found for segment {index + 1}'
                break
            segment = validate_path(segment).copy()
            if not np.allclose(segment[0], a, rtol=0, atol=1e-8) or not np.allclose(segment[-1], b, rtol=0, atol=1e-8):
                failure = f'planner did not reach requested endpoints for segment {index + 1}'
                break
            segment[0], segment[-1] = a, b
            path.extend(segment[1:] if path else segment)
            fixed.append(len(path)-1)
        if failure is None:
            initial = validate_path(path)
            if np.any(initial < lower) or np.any(initial > upper) or not checker.path_free(initial, margin=config.robot_radius):
                failure = 'planner trajectory failed continuous mesh or bounds validation'
    finally:
        result['planning_runtime_s'] = time.perf_counter()-started
    if failure is not None:
        result['failure_reason'] = failure
        return finish()
    result['initial_trajectory'] = initial.tolist()
    path = initial.copy()
    if config.optimize_trajectory:
        result['optimization_attempted'] = True
        started = time.perf_counter()
        try:
            candidate, stats = optimize_trajectory_minimum_jerk(
                path, checker, config.robot_radius, config.step,
                iters=config.traj_opt_iters, step_size=config.traj_opt_step_size,
                collision_samples=config.traj_opt_collision_samples,
                collision_opt_radius=config.traj_opt_collision_opt_radius, fixed_indices=fixed,
                smoothness_weight=config.traj_opt_smoothness_weight,
                path_length_weight=config.traj_opt_path_length_weight,
                collision_weight=config.traj_opt_collision_weight, bounds_min=lower, bounds_max=upper)
            result['optimizer_statistics'] = stats
            candidate = validate_path(candidate)
            if (stats['success'] and candidate.shape == initial.shape
                    and np.array_equal(candidate[fixed], initial[fixed])
                    and np.all(candidate >= lower) and np.all(candidate <= upper)
                    and checker.path_free(candidate, margin=config.robot_radius)):
                path = candidate
                result['optimization_accepted'] = True
        finally:
            result['optimizer_runtime_s'] = time.perf_counter()-started
    if not checker.path_free(path, margin=config.robot_radius):
        result['failure_reason'] = 'final trajectory failed continuous mesh validation'
        return finish()
    result.update(status='success', final_trajectory=path.tolist(), final_trajectory_point_count=len(path),
                  final_trajectory_source='optimized' if result['optimization_accepted'] else 'planner',
                  final_path_length_m=trajectory_length_cost(path))
    return finish()


def visualize_result(result, mesh_path, config, *, show=True, export=True):
    if not HAS_O3D:
        raise RuntimeError('Open3D is required for visualization or mesh export; disable both for headless runs')
    mesh = load_ground_truth_mesh(str(mesh_path))
    scene = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(mesh.vertices)),
                                    o3d.utility.Vector3iVector(np.asarray(mesh.faces)))
    scene.compute_vertex_normals()
    scene.paint_uniform_color([.65, .65, .7])
    geometries, pieces = [scene], [scene]
    for key, color in [('initial_trajectory', [.8, .5, .1]), ('final_trajectory', [.1, .8, .2])]:
        points = result.get(key)
        if points is None:
            continue
        points = np.asarray(points, dtype=float)
        tube = build_path_tube_mesh(list(points), config.robot_radius, color)
        if tube is not None:
            geometries.append(tube)
            if key == 'final_trajectory':
                pieces.append(tube)
        if key == 'final_trajectory':
            for point in points:
                sphere = o3d.geometry.TriangleMesh.create_sphere(radius=config.robot_radius, resolution=8)
                sphere.translate(point)
                sphere.paint_uniform_color(color)
                geometries.append(sphere)
                pieces.append(sphere)
    queries = result.get('collision_query_timing', {}).get('queries', [])
    if queries:
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector([q['point'] for q in queries]))
        cloud.colors = o3d.utility.Vector3dVector([[1., .1, .1] if q['occupied'] else [.2, .5, 1.] for q in queries])
        geometries.append(cloud)
    if config.show_grid:
        geometries.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=config.step * 5))
    if export and result.get('final_trajectory') is not None:
        combined = o3d.geometry.TriangleMesh()
        for piece in pieces:
            combined += piece
        output = Path(config.path_mesh_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if not o3d.io.write_triangle_mesh(str(output), combined):
            raise OSError(f'failed to export {output}')
        result['path_mesh_output'] = str(output)
    if show:
        o3d.visualization.draw_geometries(geometries, window_name='Mesh collision planning')


def build_cli_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--mesh', type=Path, help='override model.model_path/mesh/latest/mesh_lv10_adaptive.ply')
    parser.add_argument('--waypoint', '--waypoints', dest='waypoint_overrides', action='append', nargs=3, type=float)
    parser.add_argument('--no-visualize', action='store_true')
    parser.add_argument('--visualize-on-failure', action='store_true')
    parser.add_argument('--no-path-mesh-export', action='store_true')
    parser.add_argument('--run-result-json', type=Path)
    return parser


def main(argv=None):
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    result = dict(schema_version=1, method='mesh', status='process_error', final_trajectory=None)
    try:
        config = load_mesh_config(args.config)
        waypoints = validate_path(config.waypoints if args.waypoint_overrides is None else args.waypoint_overrides)
        mesh_path = resolve_collision_mesh_path(config, args.mesh)
        result = run_pipeline(config, mesh_path, waypoints, result=result)
        show = ((not args.no_visualize and result['status'] == 'success') or
                (args.visualize_on_failure and result['status'] != 'success'))
        export = not args.no_path_mesh_export and result['status'] == 'success'
        if show or export:
            visualize_result(result, mesh_path, config, show=show, export=export)
    except Exception as error:
        result.update(status='process_error', error=f'{type(error).__name__}: {error}')
        print('[ERROR] ' + result['error'])
    if args.run_result_json:
        write_run_result_json(args.run_result_json, result)
    return int(result['status'] != 'success')


if __name__ == '__main__':
    raise SystemExit(main())
