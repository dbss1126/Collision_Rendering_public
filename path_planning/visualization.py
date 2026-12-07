"""Open3D display and mesh export of a scene with its planned path."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from path_planning.settings import VisualizationSettings
from robot_collision.conservativeness import classification_error_masks

try:
    import open3d as o3d
    HAS_O3D = True
except ImportError:
    HAS_O3D = False

PATH_COLOR = [0.0, 0.9, 0.2]
ORIGINAL_PATH_COLOR = [0.95, 0.55, 0.15]
MESH_MODES = ("mesh", "voxel+mesh")
VOXEL_MODES = ("voxel", "voxel+mesh")

_CUBE_CORNERS = np.array([
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
], dtype=np.float64)
_CUBE_TRIANGLES = np.array([
    [0, 2, 1], [0, 3, 2],
    [4, 5, 6], [4, 6, 7],
    [0, 1, 5], [0, 5, 4],
    [1, 2, 6], [1, 6, 5],
    [2, 3, 7], [2, 7, 6],
    [3, 0, 4], [3, 4, 7],
], dtype=np.int32)


# ── scene mesh paths ──────────────────────────────────────────────────

def resolve_dataset_mesh_path(dataset_source_path: str,
                              mesh_path: str | None = None) -> str:
    """Mesh path relative to the dataset (default: its scene_mesh.ply)."""
    mesh_path = os.path.expanduser(os.fspath(mesh_path or "scene_mesh.ply"))
    return os.path.normpath(
        os.path.join(os.fspath(dataset_source_path), mesh_path))


def resolve_scene_mesh_path(visualization_mode: str,
                            dataset_source_path: str,
                            mesh_path: str | None = None) -> str | None:
    """Scene mesh to display, or None if the mode shows no mesh."""
    if visualization_mode not in MESH_MODES:
        return None
    return resolve_dataset_mesh_path(dataset_source_path, mesh_path)


# ── geometry ──────────────────────────────────────────────────────────

def build_path_tube_mesh(path, radius: float, color):
    """Cylinders along a polyline, or None for an empty path."""
    if path is None or len(path) < 2:
        return None
    combined = None
    for a, b in zip(path[:-1], path[1:]):
        length = float(np.linalg.norm(b - a))
        if length < 1e-6:
            continue
        cylinder = o3d.geometry.TriangleMesh.create_cylinder(
            radius=radius, height=length, resolution=8, split=1)
        cylinder.paint_uniform_color(color)
        transform = np.eye(4)
        transform[:3, :3] = _rotation_from_z((b - a) / length)
        transform[:3, 3] = (a + b) / 2.0
        cylinder.transform(transform)
        cylinder.compute_vertex_normals()
        combined = cylinder if combined is None else combined + cylinder
    if combined is not None:
        combined.compute_vertex_normals()
    return combined


def _rotation_from_z(direction: np.ndarray) -> np.ndarray:
    """Rotation taking the z axis onto a unit direction (Rodrigues)."""
    z_axis = np.array([0.0, 0.0, 1.0])
    cross = np.cross(z_axis, direction)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.dot(z_axis, direction))
    if sine < 1e-6:
        # Antiparallel z is irrelevant for a symmetric cylinder.
        return np.eye(3) if cosine > 0 else np.diag([-1.0, -1.0, 1.0])
    x, y, z = cross / sine
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    angle = float(np.arctan2(sine, cosine))
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def build_voxel_mesh(voxel_centers, voxel_sizes, max_voxels: int = 200_000):
    """Randomly colored cubes of the voxels, or None if there are none.

    At most max_voxels are drawn (0: no limit).
    """
    centers = np.asarray(voxel_centers, dtype=np.float64).reshape(-1, 3)
    sizes = np.asarray(voxel_sizes, dtype=np.float64).reshape(-1)
    if len(centers) != len(sizes):
        raise ValueError(
            "voxel_centers and voxel_sizes must contain the same number of voxels.")
    total = len(centers)
    if total == 0:
        return None
    if max_voxels and total > max_voxels:
        stride = int(np.ceil(total / max_voxels))
        centers, sizes = centers[::stride], sizes[::stride]
        print(f"[VIS][WARN] voxel mesh has {total} voxels; "
              f"visualizing/exporting sampled {len(centers)} voxels "
              f"(stride={stride}). Increase visualization.max_voxels to draw "
              "more, or use visualization.mode=mesh.")

    count = len(centers)
    sizes = sizes[:, None, None]
    vertices = (centers[:, None, :] - sizes * 0.5) + _CUBE_CORNERS[None] * sizes
    triangles = (
        _CUBE_TRIANGLES[None] +
        8 * np.arange(count, dtype=np.int32)[:, None, None])
    colors = np.random.default_rng(0).uniform(0.2, 1.0, (count, 3))

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices.reshape(-1, 3))
    mesh.triangles = o3d.utility.Vector3iVector(triangles.reshape(-1, 3))
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.repeat(colors, 8, axis=0))
    mesh.compute_vertex_normals()
    return mesh


def load_scene_mesh(mesh_path: str | None):
    if mesh_path is None:
        raise ValueError(
            "a scene mesh path is required for mesh visualization/export mode.")
    if not Path(mesh_path).exists():
        raise FileNotFoundError(f"Scene mesh not found: {mesh_path}")
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if mesh.is_empty():
        raise ValueError(f"Loaded scene mesh is empty: {mesh_path}")
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    if not mesh.has_vertex_colors():
        mesh.paint_uniform_color([0.72, 0.72, 0.72])
    return mesh


def _scene_geometries(settings: VisualizationSettings,
                      voxel_centers, voxel_sizes) -> list:
    if settings.mode not in VOXEL_MODES + MESH_MODES:
        raise ValueError(f"Unknown visualization mode: {settings.mode}")
    geometries = []
    if settings.mode in VOXEL_MODES:
        voxel_mesh = build_voxel_mesh(
            voxel_centers, voxel_sizes, settings.max_voxels)
        if voxel_mesh is None:
            print("[VIS] no planning voxels available; skipping the voxel mesh.")
        else:
            geometries.append(voxel_mesh)
    if settings.mode in MESH_MODES:
        geometries.append(load_scene_mesh(settings.scene_mesh_path))
    return geometries


def _sphere(center, radius: float, color):
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    sphere.translate(center)
    sphere.paint_uniform_color(color)
    sphere.compute_vertex_normals()
    return sphere


def _point_cloud(points: np.ndarray, color):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.paint_uniform_color(color)
    return cloud


def _query_geometries(points, occupied, gt_collision) -> list:
    """Collision queries; only misclassified ones if ground truth is given."""
    if points is None or len(points) == 0:
        return []
    if gt_collision is not None:
        false_positive, false_negative = classification_error_masks(
            occupied, gt_collision)
        print(
            "[VIS] initial-planning conservativeness errors: "
            f"false_positive=orange({int(false_positive.sum())}), "
            f"false_negative=magenta({int(false_negative.sum())}); "
            "correct queries are hidden.")
        return [_point_cloud(points[mask], color) for mask, color in (
            (false_positive, [1.0, 0.55, 0.0]),
            (false_negative, [1.0, 0.0, 0.85])) if np.any(mask)]
    cloud = _point_cloud(points, [0.0, 0.85, 0.15])
    colors = np.where(occupied[:, None], [1.0, 0.05, 0.05], [0.0, 0.85, 0.15])
    cloud.colors = o3d.utility.Vector3dVector(colors)
    n_collide = int(np.count_nonzero(occupied))
    print(f"[VIS] collision query points: {len(points)} "
          f"(collide={n_collide}, safe={len(points) - n_collide})")
    return [cloud]


def _failure_markers(points, tube_radius: float) -> list:
    """Where optimizer candidates collided."""
    if points is None or len(points) == 0:
        return []
    points = np.unique(np.round(points, decimals=6), axis=0)
    radius = min(max(float(tube_radius) * 0.3, 0.03), 0.12)
    print(f"[VIS] optimization collision failures: {len(points)}")
    return [_sphere(point, radius, [1.0, 0.0, 0.0]) for point in points]


def _unit_grid(extent: int = 3):
    """Unit grid lines in a cube around the origin."""
    points = []
    for axis in range(3):
        first, second = (other for other in range(3) if other != axis)
        for u in range(-extent, extent + 1):
            for v in range(-extent, extent + 1):
                for end in (-extent, extent):
                    point = np.empty(3)
                    point[[axis, first, second]] = end, u, v
                    points.append(point)
    grid = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(np.array(points)),
        lines=o3d.utility.Vector2iVector(
            np.arange(len(points)).reshape(-1, 2)))
    grid.paint_uniform_color([0.75, 0.75, 0.75])
    return grid


# ── display and export ────────────────────────────────────────────────

def visualize(settings: VisualizationSettings,
              path,
              waypoints,
              tube_radius: float,
              voxel_centers: np.ndarray,
              voxel_sizes: np.ndarray,
              original_path=None,
              query_points: np.ndarray | None = None,
              query_occupied: np.ndarray | None = None,
              query_gt_collision: np.ndarray | None = None,
              gt_mesh_path: str | None = None,
              optimization_collision_points: np.ndarray | None = None,
              title: str = "Planned path") -> None:
    """Show the scene, path, and recorded collision queries (blocking)."""
    if not HAS_O3D:
        print("[VIS] open3d not available – skipping visualisation.")
        return
    geometries = _scene_geometries(settings, voxel_centers, voxel_sizes)
    if gt_mesh_path is not None:
        shown = settings.scene_mesh_path if settings.mode in MESH_MODES else None
        if shown is None or (
                os.path.abspath(gt_mesh_path) != os.path.abspath(shown)):
            geometries.append(load_scene_mesh(gt_mesh_path))

    for tube in (
            build_path_tube_mesh(original_path, tube_radius, ORIGINAL_PATH_COLOR),
            build_path_tube_mesh(path, tube_radius, PATH_COLOR)):
        if tube is not None:
            geometries.append(tube)

    geometries += _query_geometries(
        query_points, query_occupied, query_gt_collision)
    geometries += _failure_markers(optimization_collision_points, tube_radius)
    geometries.append(_sphere(waypoints[0], 0.08, [0.0, 0.4, 1.0]))
    geometries.append(_sphere(waypoints[-1], 0.08, [1.0, 0.2, 0.2]))
    geometries += [_sphere(np.array(waypoint), 0.06, [1.0, 0.8, 0.0])
                   for waypoint in waypoints[1:-1]]
    geometries.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3))
    if settings.show_grid:
        geometries.append(_unit_grid())
    o3d.visualization.draw_geometries(
        geometries, window_name=title, width=1200, height=800)


def export_path_mesh(output_path: str,
                     settings: VisualizationSettings,
                     path,
                     tube_radius: float,
                     voxel_centers: np.ndarray,
                     voxel_sizes: np.ndarray) -> None:
    """Write the scene and path as one triangle mesh."""
    if not HAS_O3D:
        print("[PathMesh] open3d not available - skipping path mesh export.")
        return
    pieces = _scene_geometries(settings, voxel_centers, voxel_sizes)
    tube = build_path_tube_mesh(path, tube_radius, PATH_COLOR)
    if tube is not None:
        pieces.append(tube)
    if not pieces:
        print("[PathMesh] No valid mesh content to export.")
        return
    mesh = pieces[0]
    for piece in pieces[1:]:
        mesh += piece
    mesh.compute_vertex_normals()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    if not o3d.io.write_triangle_mesh(output_path, mesh):
        raise RuntimeError(f"Failed to export path mesh: {output_path}")
    print(f"[PathMesh] Exported scene/path mesh -> {output_path}")
