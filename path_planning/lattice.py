"""Voxel lattice moves and dijkstra3d connectivity graphs for grid A*."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# dijkstra3d voxel_graph bit for each lattice move (dx, dy, dz) out of a voxel
# (verified against dijkstra3d 1.15.2): faces 0-5, edges 6-17, corners 18-25.
# A move is allowed only if the *source* voxel has its bit set.
LATTICE_DIRECTION_BITS = {
    (1, 0, 0): 0, (-1, 0, 0): 1, (0, 1, 0): 2, (0, -1, 0): 3,
    (0, 0, 1): 4, (0, 0, -1): 5,
    (1, 1, 0): 6, (-1, 1, 0): 7, (1, -1, 0): 8, (-1, -1, 0): 9,
    (1, 0, 1): 10, (-1, 0, 1): 11, (0, 1, 1): 12, (0, -1, 1): 13,
    (1, 0, -1): 14, (-1, 0, -1): 15, (0, 1, -1): 16, (0, -1, -1): 17,
    (1, 1, 1): 18, (-1, 1, 1): 19, (1, -1, 1): 20, (-1, -1, 1): 21,
    (1, 1, -1): 22, (-1, 1, -1): 23, (1, -1, -1): 24, (-1, -1, -1): 25,
}
CONNECTIVITIES = (6, 10, 18, 26)
UP_AXES = {"x": 0, "y": 1, "z": 2}


def _up_axis_index(up_axis) -> int:
    if isinstance(up_axis, str) and up_axis.lower() in UP_AXES:
        return UP_AXES[up_axis.lower()]
    if up_axis in (0, 1, 2) and not isinstance(up_axis, bool):
        return int(up_axis)
    raise ValueError(f"A* up axis must be one of x, y, z, got {up_axis!r}")


def lattice_directions(connectivity: int, up_axis="y") -> list[tuple[int, int, int]]:
    """Lattice moves: 6 (faces), 10 (8 horizontal + up/down, horizontal =
    perpendicular to up_axis), 18 (faces + edge diagonals) or 26 (+ corner
    diagonals). up_axis only affects connectivity 10."""
    if connectivity not in CONNECTIVITIES:
        raise ValueError(
            f"A* connectivity must be one of {CONNECTIVITIES}, got {connectivity!r}")
    up = _up_axis_index(up_axis)
    if connectivity == 10:
        return [direction for direction in LATTICE_DIRECTION_BITS
                if np.count_nonzero(direction) == 1 or (
                    direction[up] == 0 and np.count_nonzero(direction) == 2)]
    max_nonzero = {6: 1, 18: 2, 26: 3}[connectivity]
    return [direction for direction in LATTICE_DIRECTION_BITS
            if np.count_nonzero(direction) <= max_nonzero]


@dataclass
class Lattice:
    """Regular grid over the planning bounds and its removable moves."""
    origin: np.ndarray
    step: float
    shape: tuple[int, int, int]
    directions: list[tuple[int, int, int]]
    voxel_graph: np.ndarray  # allowed moves out of each node (direction bits)
    field: np.ndarray        # uniform node costs expected by dijkstra3d

    @classmethod
    def create(cls, bounds_min, bounds_max, step: float,
               connectivity: int = 6, up_axis="y") -> Lattice:
        """Fully connected lattice; no collision checks are performed."""
        bounds_min = np.asarray(bounds_min, dtype=np.float64)
        shape = tuple(int(value) for value in (
            np.floor((bounds_max - bounds_min) / step + 1e-12).astype(np.int64) + 1))
        directions = lattice_directions(connectivity, up_axis)
        voxel_graph = np.zeros(shape, dtype=np.uint32, order="F")
        directed_edges = 0
        for direction in directions:
            if any(size <= 1 and move != 0 for move, size in zip(direction, shape)):
                continue
            # Set the bit on every node whose neighbor in this direction exists.
            source = tuple(
                slice(0, size - 1) if move > 0 else
                slice(1, size) if move < 0 else slice(None)
                for move, size in zip(direction, shape))
            voxel_graph[source] |= np.uint32(1 << LATTICE_DIRECTION_BITS[direction])
            directed_edges += int(np.prod([
                size - abs(move) for move, size in zip(direction, shape)]))
        print(
            f"[A*/dijkstra3d][GRAPH] initialized shape={shape}, "
            f"connectivity={connectivity}, "
            f"nodes={int(np.prod(shape)):,}, "
            f"topological_edges={directed_edges // 2:,}, collision_checks=lazy")
        return cls(
            origin=bounds_min, step=step, shape=shape, directions=directions,
            voxel_graph=voxel_graph,
            field=np.ones(shape, dtype=np.float32, order="F"))

    def point(self, index) -> np.ndarray:
        return self.origin + self.step * np.asarray(index, dtype=np.float64)

    def contains(self, index) -> bool:
        return all(0 <= value < size for value, size in zip(index, self.shape))

    def neighbors(self, index):
        for direction in self.directions:
            neighbor = tuple(i + d for i, d in zip(index, direction))
            if self.contains(neighbor):
                yield neighbor

    def enclosing_nodes(self, point) -> list[tuple[float, tuple[int, int, int]]]:
        """(distance, index) of the cell corners around a point, nearest first."""
        axis_values = []
        for coordinate, size in zip((point - self.origin) / self.step, self.shape):
            coordinate = float(coordinate)
            nearest = int(np.rint(coordinate))
            if abs(coordinate - nearest) <= 1e-9:
                values = [nearest]
            else:
                values = [int(np.floor(coordinate)), int(np.ceil(coordinate))]
            axis_values.append(sorted({min(max(v, 0), size - 1) for v in values}))
        nodes = []
        for local in np.ndindex(*(len(values) for values in axis_values)):
            index = tuple(axis_values[axis][local[axis]] for axis in range(3))
            nodes.append((float(np.linalg.norm(self.point(index) - point)), index))
        nodes.sort(key=lambda item: item[0])
        return nodes


def remove_lattice_edge(voxel_graph: np.ndarray, index_a, index_b) -> None:
    """Forbid travel between two adjacent lattice nodes in both directions."""
    index_a = tuple(int(value) for value in index_a)
    index_b = tuple(int(value) for value in index_b)
    delta = tuple(b - a for a, b in zip(index_a, index_b))
    if max(abs(value) for value in delta) != 1:
        raise ValueError("A* attempted to remove a non-adjacent graph edge")
    reverse = tuple(-value for value in delta)
    voxel_graph[index_a] &= np.uint32(
        0xFFFFFFFF ^ (1 << LATTICE_DIRECTION_BITS[delta]))
    voxel_graph[index_b] &= np.uint32(
        0xFFFFFFFF ^ (1 << LATTICE_DIRECTION_BITS[reverse]))


def canonical_edge(index_a, index_b):
    """Direction-independent key of a lattice edge."""
    index_a = tuple(int(value) for value in index_a)
    index_b = tuple(int(value) for value in index_b)
    return (index_a, index_b) if index_a <= index_b else (index_b, index_a)


def diagonalize_lattice_path(lattice_path, is_free) -> tuple[np.ndarray, int]:
    """Merge runs of axis steps on distinct axes into lattice diagonals.

    Greedy single pass: from each node, three consecutive unit steps along
    three different axes become one corner diagonal, else two become one
    edge diagonal, whenever ``is_free(index_a, index_b)`` accepts the
    straight diagonal segment; otherwise the original step is kept. The
    result stays on the lattice. Returns (path, number of merges).
    """
    lattice_path = np.asarray(lattice_path, dtype=np.int64).reshape(-1, 3)
    result = [lattice_path[0]]
    merges = 0
    index = 0
    last = len(lattice_path) - 1
    while index < last:
        for span in (3, 2):
            if index + span > last:
                continue
            delta = lattice_path[index + span] - lattice_path[index]
            # span unit axis steps land on a diagonal only if all their
            # axes differ, i.e. the net move has span nonzero +-1 entries.
            if (np.count_nonzero(delta) == span and
                    np.abs(delta).max() == 1 and
                    is_free(lattice_path[index], lattice_path[index + span])):
                result.append(lattice_path[index + span])
                index += span
                merges += 1
                break
        else:
            result.append(lattice_path[index + 1])
            index += 1
    return np.asarray(result, dtype=np.int64), merges
