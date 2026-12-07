"""Continuous spherical-robot sweeps against triangle surfaces (no containment)."""

from itertools import islice

import numpy as np
from scipy.spatial import cKDTree
from rtree import index as rtree_index


AUDIT_METHOD = "continuous_capsule_triangle"
BACKEND = "numpy_float64_rtree"


def validate_radius(value):
    if value is None:
        raise ValueError("missing effective robot radius in result and previous GT audit")
    if isinstance(value, bool):
        raise ValueError("robot radius must be finite and nonnegative")
    try:
        radius = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("robot radius must be finite and nonnegative") from error
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("robot radius must be finite and nonnegative")
    return radius


def validate_path(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("trajectory must be a finite Nx3 array with at least two points")
    return points


def segment_triangle_distances(start, end, triangles):
    """Return distances and closest witnesses for a segment vs each triangle.

    Enumerate face-interior and edge minima. Parallel/coplanar cases have a
    minimum on an endpoint or an edge; degenerate triangles reduce to edges.
    No tessellation or path sampling is involved.
    """
    start, end = np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
    count = len(triangles)
    best2 = np.full(count, np.inf)
    centers, surfaces = np.empty((count, 3)), np.empty((count, 3))
    direction = end - start
    length2 = direction @ direction

    def consider(center, surface, valid=True):
        center = np.broadcast_to(center, (count, 3))
        surface = np.broadcast_to(surface, (count, 3))
        delta = center - surface
        distance2 = np.einsum("ij,ij->i", delta, delta)
        take = valid & (distance2 < best2)
        best2[take] = distance2[take]
        centers[take], surfaces[take] = center[take], surface[take]

    for edge_index in range(3):
        edge_start = triangles[:, edge_index]
        edge_end = triangles[:, (edge_index + 1) % 3]
        edge = edge_end - edge_start
        edge_length2 = np.einsum("ij,ij->i", edge, edge)
        # Four boundary minima of the two-segment parameter square.
        for point in (start, end):
            numerator = np.einsum("ij,ij->i", point - edge_start, edge)
            t = np.divide(numerator, edge_length2, out=np.zeros(count), where=edge_length2 > 0)
            consider(point, edge_start + np.clip(t, 0, 1)[:, None] * edge)
        for point in (edge_start, edge_end):
            t = ((point - start) @ direction / length2) if length2 > 0 else np.zeros(count)
            consider(start + np.clip(t, 0, 1)[:, None] * direction, point)
        # Interior stationary point, including skew segments. The cross-product
        # denominator avoids subtracting nearly equal squared dot products.
        cross = np.cross(direction, edge)
        denominator = np.einsum("ij,ij->i", cross, cross)
        displacement = edge_start - start
        s_num = np.einsum("ij,ij->i", np.cross(displacement, edge), cross)
        t_num = np.einsum("ij,ij->i", np.cross(displacement, direction), cross)
        s = np.divide(s_num, denominator, out=np.zeros(count), where=denominator > 0)
        t = np.divide(t_num, denominator, out=np.zeros(count), where=denominator > 0)
        valid = (denominator > 0) & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
        consider(start + s[:, None] * direction, edge_start + t[:, None] * edge, valid)

    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal2 = np.einsum("ij,ij->i", normal, normal)

    def inside(point):
        valid = normal2 > 0
        for i in range(3):
            edge = triangles[:, (i + 1) % 3] - triangles[:, i]
            side = np.einsum("ij,ij->i", np.cross(edge, point - triangles[:, i]), normal)
            valid &= side >= -64 * np.finfo(np.float64).eps * normal2
        return valid

    for point in (start, end):
        signed_numerator = np.einsum("ij,ij->i", point - triangles[:, 0], normal)
        offset = np.divide(signed_numerator, normal2, out=np.zeros(count), where=normal2 > 0)
        projection = point - offset[:, None] * normal
        consider(point, projection, inside(projection))
    denominator = normal @ direction
    numerator = np.einsum("ij,ij->i", triangles[:, 0] - start, normal)
    t = np.divide(numerator, denominator, out=np.zeros(count), where=denominator != 0)
    intersection = start + t[:, None] * direction
    consider(intersection, intersection, (denominator != 0) & (t >= 0) & (t <= 1) & inside(intersection))
    return np.sqrt(best2), centers, surfaces


class SweptMeshCollisionChecker:
    """Reuse spatial indices for all paths against one fixed GT mesh."""

    def __init__(self, mesh, chunk_size=100_000):
        if chunk_size <= 0:
            raise ValueError("GT mesh chunk size must be positive")
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        if faces.ndim != 2 or faces.shape[1:] != (3,) or not len(faces):
            raise ValueError("GT mesh must contain triangles")
        if not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError("GT mesh contains invalid geometry")
        self.triangles = vertices[faces]
        referenced = vertices[np.unique(faces)]
        self.vertices = referenced
        self.vertex_tree = cKDTree(referenced)
        self.lower = self.triangles.min(axis=1)
        self.upper = self.triangles.max(axis=1)
        properties = rtree_index.Property()
        properties.dimension = 3
        self.tree = rtree_index.Index(
            ((i, tuple(np.r_[lo, hi]), None) for i, (lo, hi) in enumerate(zip(self.lower, self.upper))),
            properties=properties)
        self.chunk_size = int(chunk_size)

    def segment_distance(self, start, end):
        start, end = np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)
        if start.shape != (3,) or end.shape != (3,) or not np.isfinite([start, end]).all():
            raise ValueError("segment endpoints must contain three finite coordinates")
        # Any referenced vertex gives a valid upper bound on distance to the
        # triangle surface. The expanded segment box must contain a closest
        # triangle. Pad for floating-point rounding at box boundaries.
        distances, vertex_ids = self.vertex_tree.query([start, end])
        endpoint_index = int(np.argmin(distances))
        best = float(distances[endpoint_index])
        center = (start if endpoint_index == 0 else end).copy()
        surface = self.vertices[vertex_ids[endpoint_index]].copy()
        scale = max(1., best, float(np.abs([start, end]).max()))
        padding = 64 * np.finfo(np.float64).eps * scale
        lo, hi = np.minimum(start, end), np.maximum(start, end)
        candidates = iter(self.tree.intersection(tuple(np.r_[lo - best - padding, hi + best + padding])))
        while True:
            ids = np.asarray(list(islice(candidates, self.chunk_size)), dtype=np.int64)
            if not len(ids):
                break
            # Lower-bound distance between segment and triangle bounding boxes.
            gap = np.maximum(np.maximum(self.lower[ids] - hi, lo - self.upper[ids]), 0)
            ids = ids[np.linalg.norm(gap, axis=1) <= best + padding]
            if not len(ids):
                continue
            d, centers, surfaces = segment_triangle_distances(start, end, self.triangles[ids])
            closest = int(np.argmin(d))
            if d[closest] < best:
                best = float(d[closest])
                center, surface = centers[closest].copy(), surfaces[closest].copy()
            if best == 0:
                break
        return best, center, surface

    def audit_path(self, points, radius):
        points = validate_path(points)
        radius = validate_radius(radius)
        tolerance = max(1e-9, 1e-7 * radius)
        minimum = np.inf
        colliding = 0
        first_segment = None
        first_center = first_surface = None
        for index, (start, end) in enumerate(zip(points[:-1], points[1:])):
            distance, center, surface = self.segment_distance(start, end)
            minimum = min(minimum, distance)
            if distance <= radius + tolerance:
                colliding += 1
                if first_segment is None:
                    first_segment = index
                    first_center, first_surface = center.tolist(), surface.tolist()
        return {
            "method": AUDIT_METHOD,
            "backend": BACKEND,
            "collided": bool(colliding),
            "segment_count": len(points) - 1,
            "collision_segment_count": colliding,
            "sample_count": None,
            "collision_sample_count": None,
            "first_collision_sample_index": None,
            "first_collision_segment_index": first_segment,
            "first_collision_point": first_center,
            "first_collision_mesh_point": first_surface,
            "collision_witness_semantics": "closest point on first colliding segment; not earliest contact",
            "minimum_center_to_surface_distance_m": float(minimum),
            "effective_robot_radius_m": radius,
        }
