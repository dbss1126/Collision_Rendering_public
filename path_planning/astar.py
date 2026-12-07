"""Grid A* with lazy collision checking on a dijkstra3d lattice."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import time

import dijkstra3d
import numpy as np

from path_planning.lattice import (
    Lattice,
    canonical_edge,
    diagonalize_lattice_path,
    lattice_directions,
    remove_lattice_edge,
)

_LABEL = "[A*/dijkstra3d]"


def plan_astar(collision_checker,
               start: np.ndarray,
               goal: np.ndarray,
               bounds_min: np.ndarray,
               bounds_max: np.ndarray,
               timeout: float = 5.0,
               step: float | None = None,
               robot_radius: float | None = None,
               collision_check_resolution: float | None = None,
               connectivity: int = 6,
               diagonalize: bool = False,
               up_axis="y") -> list[np.ndarray] | None:
    """Search a 6/10/18/26-connected lattice with lazy edge collision checking.

    Diagonal moves (connectivity 10/18/26) are weighted by their Euclidean
    length, so paths are shortest on the lattice.
    """
    return _LazyAStar(
        collision_checker, bounds_min, bounds_max, timeout, step, robot_radius,
        collision_check_resolution, connectivity, diagonalize, up_axis,
    ).plan(start, goal)


class _LazyAStar:
    """Repeatedly searches the lattice, then checks only the candidate path.

    Blocked edges and nodes found on a candidate are removed from the lattice
    before the next search, so collision checks concentrate on likely paths.
    """

    def __init__(self, collision_checker, bounds_min, bounds_max, timeout, step,
                 robot_radius, collision_check_resolution, connectivity,
                 diagonalize, up_axis):
        lattice_directions(connectivity, up_axis)  # validate early
        resolution = float(collision_checker.resolution)
        self.checker = collision_checker
        self.bounds_min = np.asarray(bounds_min, dtype=np.float64).reshape(3)
        self.bounds_max = np.asarray(bounds_max, dtype=np.float64).reshape(3)
        if np.any(self.bounds_min > self.bounds_max):
            raise ValueError("A* bounds_min must not exceed bounds_max")
        self.timeout = max(float(timeout), 0.0)
        self.robot_radius = (
            resolution * 2.0 if robot_radius is None else float(robot_radius))
        self.grid_step = max(resolution * 10.0, 0.05) if step is None else float(step)
        if not np.isfinite(self.grid_step) or self.grid_step <= 0.0:
            raise ValueError("A* step must be finite and positive")
        check_step = (
            resolution * 0.5 if collision_check_resolution is None
            else float(collision_check_resolution))
        if not np.isfinite(check_step) or check_step <= 0.0:
            raise ValueError(
                "A* collision_check_resolution must be finite and positive")
        self.segment_kwargs = {"margin": self.robot_radius}
        if collision_check_resolution is not None:
            self.segment_kwargs["collision_check_resolution"] = (
                collision_check_resolution)
        self.connectivity = connectivity
        self.diagonalize = diagonalize
        self.up_axis = up_axis
        self.batch_segments_free = getattr(collision_checker, "segments_free", None)

        self.lattice: Lattice | None = None
        self.edge_is_free: dict = {}
        self.node_is_free: dict = {}
        self.search_started: float | None = None
        self.started = time.perf_counter()
        self.times = {name: 0.0 for name in (
            "graph_init", "endpoint_checks", "node_checks", "lazy_edge_checks",
            "diagonalize_checks", "astar_search")}
        self.counts = Counter()

        print(f"{_LABEL} robot_radius = {self.robot_radius:.4f} m")
        print(f"{_LABEL} grid step = {self.grid_step:.4f} m "
              f"({connectivity}-connected"
              + (f", up axis {up_axis}" if connectivity == 10 else "") + ")")
        print(f"{_LABEL} collision check resolution = {check_step:.6f} m")

    # ── planning ──────────────────────────────────────────────────────

    def plan(self, start, goal) -> list[np.ndarray] | None:
        start = self._validated_endpoint("start", start)
        goal = self._validated_endpoint("goal", goal)
        try:
            return self._plan(start, goal)
        finally:
            self._report_timing()

    def _validated_endpoint(self, name, point):
        point = np.asarray(point, dtype=np.float64).reshape(3)
        if np.any(point < self.bounds_min) or np.any(point > self.bounds_max):
            raise ValueError(f"A* {name} is outside the planning bounds")
        return point

    def _plan(self, start, goal) -> list[np.ndarray] | None:
        for name, point in (("Start", start), ("Goal", goal)):
            with self._timed("endpoint_checks"):
                occupied = self.checker.is_occupied(point, margin=self.robot_radius)
            if occupied:
                print(f"{_LABEL} {name} state is occupied.")
                return None
        if self._segment_is_free(start, goal, "endpoint_checks"):
            print(f"{_LABEL} Direct path found with 2 waypoints, "
                  f"cost={np.linalg.norm(goal - start):.4f}")
            return [start.copy(), goal.copy()]

        with self._timed("graph_init"):
            self.lattice = Lattice.create(
                self.bounds_min, self.bounds_max, self.grid_step,
                self.connectivity, self.up_axis)
        return self._search_connected_nodes(start, goal)

    def _search_connected_nodes(self, start, goal) -> list[np.ndarray] | None:
        """Try lattice nodes around the endpoints, shortest connectors first."""
        pairs = [
            (start_distance + goal_distance,
             start_distance, start_index, goal_distance, goal_index)
            for start_distance, start_index in self.lattice.enclosing_nodes(start)
            for goal_distance, goal_index in self.lattice.enclosing_nodes(goal)]
        pairs.sort(key=lambda item: item[0])

        start_connectors, goal_connectors = {}, {}
        self.search_started = time.monotonic()
        for _, start_distance, start_index, goal_distance, goal_index in pairs:
            if not self._connector_is_free(
                    start, start_distance, start_index, start_connectors):
                continue
            if not self._connector_is_free(
                    goal, goal_distance, goal_index, goal_connectors):
                continue
            lattice_path = self._search_lattice(start_index, goal_index)
            if lattice_path is None:
                continue
            path = self._assemble_path(start, goal, lattice_path)
            cost = sum(float(np.linalg.norm(b - a))
                       for a, b in zip(path[:-1], path[1:]))
            print(f"{_LABEL} Path found with {len(path)} waypoints, "
                  f"cost={cost:.4f}, start_connector={start_distance:.4f}, "
                  f"goal_connector={goal_distance:.4f}")
            return path

        if self._timed_out():
            print(f"{_LABEL} Timed out after {self.timeout:.3f}s.")
        elif not any(start_connectors.values()):
            print(f"{_LABEL} No free lattice node can connect to the start.")
        elif not any(goal_connectors.values()):
            print(f"{_LABEL} No free lattice node can connect to the goal.")
        else:
            print(f"{_LABEL} No solution found.")
        return None

    def _search_lattice(self, start_index, goal_index) -> np.ndarray | None:
        # The voxel_graph limits moves; diagonal moves must cost their Euclidean
        # length (otherwise every move costs 1 and paths are not shortest).
        kwargs = ({} if self.connectivity == 6
                  else {"anisotropy": (1.0, 1.0, 1.0)})
        while not self._timed_out():
            self.counts["searches"] += 1
            with self._timed("astar_search"):
                lattice_path = np.asarray(dijkstra3d.dijkstra(
                    self.lattice.field, start_index, goal_index,
                    connectivity=26, compass=True,
                    voxel_graph=self.lattice.voxel_graph,
                    **kwargs), dtype=np.int64).reshape(-1, 3)
            if len(lattice_path) == 0:
                return None
            blocked = self._path_is_blocked(lattice_path)
            if self._timed_out():
                return None
            if not blocked:
                return lattice_path
        return None

    def _assemble_path(self, start, goal, lattice_path) -> list[np.ndarray]:
        if self.diagonalize:
            lattice_steps = len(lattice_path) - 1
            lattice_path, merges = diagonalize_lattice_path(
                lattice_path,
                lambda a, b: self._segment_is_free(
                    self.lattice.point(a), self.lattice.point(b),
                    "diagonalize_checks"))
            print(f"{_LABEL} Diagonalized {merges} step run(s): "
                  f"{lattice_steps} -> {len(lattice_path) - 1} lattice moves")
        path = [self.lattice.point(index) for index in lattice_path]
        if np.linalg.norm(path[0] - start) > 1e-12:
            path.insert(0, start.copy())
        if np.linalg.norm(path[-1] - goal) > 1e-12:
            path.append(goal.copy())
        return path

    # ── lazy collision checking ───────────────────────────────────────

    def _path_is_blocked(self, lattice_path) -> bool:
        """Check a candidate path's nodes, then edges; True if any is blocked."""
        if self._nodes_are_blocked(lattice_path) or self._timed_out():
            return True
        edges = [canonical_edge(a, b)
                 for a, b in zip(lattice_path[:-1], lattice_path[1:])]
        if self.batch_segments_free is None:
            return any(self._timed_out() or not self._edge_is_free(edge)
                       for edge in edges)

        # Validate every unchecked edge with one batched call.
        if any(self.edge_is_free.get(edge) is False for edge in edges):
            return True
        unchecked = [edge for edge in edges if edge not in self.edge_is_free]
        if not unchecked:
            return False
        if self._timed_out():
            return True
        with self._timed("lazy_edge_checks"):
            results = self.batch_segments_free(
                [(self.lattice.point(a), self.lattice.point(b))
                 for a, b in unchecked],
                **self.segment_kwargs)
        blocked = False
        for edge, free in zip(unchecked, results):
            if free is not None:  # None: unresolved, checked on a later search
                self._record_edge(edge, bool(free))
                blocked |= not free
        return blocked or self._timed_out()

    def _edge_is_free(self, edge) -> bool:
        if edge not in self.edge_is_free:
            self._record_edge(edge, self._segment_is_free(
                self.lattice.point(edge[0]), self.lattice.point(edge[1]),
                "lazy_edge_checks"))
        return self.edge_is_free[edge]

    def _record_edge(self, edge, free: bool) -> None:
        self.edge_is_free[edge] = free
        self.counts["edges_checked"] += 1
        if not free:
            self.counts["edges_blocked"] += 1
            remove_lattice_edge(self.lattice.voxel_graph, *edge)

    def _nodes_are_blocked(self, lattice_path) -> bool:
        """Check the path's unchecked nodes first; isolate occupied ones.

        A blocked edge almost always has an occupied end node; detecting the
        node removes all its edges at once instead of one search per edge.
        Expensive (render) checks stop at the first occupied node, since the
        next search reroutes anyway; cheap empty-space nodes after it are
        still resolved.
        """
        nodes = [tuple(int(value) for value in index) for index in lattice_path]
        if any(self.node_is_free.get(node) is False for node in nodes):
            return True
        unchecked = list(dict.fromkeys(
            node for node in nodes if node not in self.node_is_free))
        if not unchecked:
            return False
        with self._timed("node_checks"):
            results = self._check_nodes(unchecked)
        blocked = False
        for node, free in zip(unchecked, results):
            if free is None:  # unresolved; checked again on a later search
                continue
            self.node_is_free[node] = bool(free)
            self.counts["nodes_checked"] += 1
            if not free:
                self.counts["nodes_blocked"] += 1
                self._isolate_node(node)
                blocked = True
        return blocked

    def _check_nodes(self, nodes) -> list[bool | None]:
        points = [self.lattice.point(node) for node in nodes]
        if self.batch_segments_free is not None:
            return self.batch_segments_free(
                [(point, point) for point in points], margin=self.robot_radius)
        results = []
        for point in points:
            results.append(
                not self.checker.is_occupied(point, margin=self.robot_radius))
            if not results[-1]:
                break
        return results

    def _isolate_node(self, index) -> None:
        """Remove every edge of an occupied node, so no search revisits it."""
        for neighbor in self.lattice.neighbors(index):
            edge = canonical_edge(index, neighbor)
            if self.edge_is_free.get(edge) is not False:
                self.edge_is_free[edge] = False
                remove_lattice_edge(self.lattice.voxel_graph, *edge)

    def _connector_is_free(self, point, distance, index, cache) -> bool:
        if index not in cache:
            if distance <= 1e-12:
                cache[index] = True
            else:
                self.counts["connectors_checked"] += 1
                cache[index] = self._segment_is_free(
                    point, self.lattice.point(index), "endpoint_checks")
        return cache[index]

    def _segment_is_free(self, a, b, stage: str) -> bool:
        with self._timed(stage):
            return bool(self.checker.segment_free(a, b, **self.segment_kwargs))

    # ── timing ────────────────────────────────────────────────────────

    def _timed_out(self) -> bool:
        return (
            self.timeout > 0.0 and self.search_started is not None and
            time.monotonic() - self.search_started >= self.timeout)

    @contextmanager
    def _timed(self, stage: str):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.times[stage] += time.perf_counter() - started

    def _report_timing(self) -> None:
        parts = [f"{name}={seconds:.6f}s" for name, seconds in self.times.items()]
        parts += [f"{name}={self.counts[name]:,}" for name in (
            "connectors_checked", "edges_checked", "edges_blocked",
            "nodes_checked", "nodes_blocked", "searches")]
        parts.append(f"total={time.perf_counter() - self.started:.6f}s")
        print(f"{_LABEL}[TIME] " + ", ".join(parts))
