"""CPU planner adapter for continuous spherical-robot contact with mesh surfaces."""
import numpy as np

from robot_collision.swept_mesh_collision import SweptMeshCollisionChecker, validate_radius, validate_path


class MeshCollisionChecker:
    continuous_motion = True

    def __init__(self, mesh, resolution, chunk_size=100_000):
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError('mesh nominal resolution must be finite and positive')
        self.resolution = float(resolution)
        self.geometry = SweptMeshCollisionChecker(mesh, chunk_size=chunk_size)

    def is_occupied(self, point, margin=0.):
        radius = validate_radius(margin)
        distance, _, _ = self.geometry.segment_distance(point, point)
        return bool(distance <= radius + max(1e-9, 1e-7 * radius))

    def segment_free(self, a, b, margin=0., **_compatibility):
        radius = validate_radius(margin)
        distance, _, _ = self.geometry.segment_distance(a, b)
        return bool(distance > radius + max(1e-9, 1e-7 * radius))

    def path_free(self, path, margin=0., **_compatibility):
        points = validate_path(path)
        return all(self.segment_free(a, b, margin=margin) for a, b in zip(points[:-1], points[1:]))
