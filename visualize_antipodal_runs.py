#!/usr/bin/env python3
"""Inspect all saved final trajectories in one antipodal batch on its GT mesh.

Example:
    python visualize_antipodal_runs.py antipodal_runs/pavilion_20260908_120000
    python visualize_antipodal_runs.py /path/to/batch --mesh-path /path/to/scene_mesh.ply

Swept path meshes are merged into one object and exported to antipodal_paths.obj
in the batch directory. The GT mesh, centerlines, and markers are excluded.
Use --export-only to export without a graphical display or GT mesh.
Saved planner results are not modified. Swept volumes use each result's
effective_robot_radius (or --robot-radius to override it). Press M to toggle
the GT mesh and V to toggle swept volumes and inspect path centerlines.
"""

from __future__ import annotations

import argparse
import colorsys
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np


@dataclass
class SavedPath:
    index: int
    points: np.ndarray
    collision_status: str
    first_collision_point: np.ndarray | None = None
    robot_radius: float | None = None


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _path_candidates(value, batch_dir: Path) -> list[Path]:
    if not isinstance(value, str) or not value.strip():
        return []
    path = Path(value).expanduser()
    if path.is_absolute():
        return [path]
    return list(dict.fromkeys([
        batch_dir / path, Path.cwd() / path, Path(__file__).resolve().parent / path]))


def load_run_result(record: dict, batch_dir: Path, index: int) -> dict:
    """Shared embedded/local/recorded result precedence for viewing and auditing."""
    result = record.get("result")
    if result is None:
        candidates = [batch_dir / f"run_{index:04d}_result.json"]
        candidates.extend(_path_candidates(record.get("run_result_json"), batch_dir))
        source = next((path for path in candidates if path.is_file()), None)
        if source is None:
            raise ValueError("no saved result")
        result = _read_json(source)
    if not isinstance(result, dict):
        raise ValueError("saved result must be an object")
    return result


def load_batch(batch_dir: Path, robot_radius: float | None = None) -> tuple[dict, list[SavedPath]]:
    """Read embedded results first, then local and recorded result files."""
    batch_dir = Path(batch_dir).expanduser().resolve()
    if robot_radius is not None:
        robot_radius = _validate_radius(robot_radius)
    manifest = _read_json(batch_dir / "manifest.json")
    records = manifest.get("runs")
    if not isinstance(records, list):
        raise ValueError("manifest.json must contain a runs list")
    paths = []
    for position, record in enumerate(records):
        label = f"entry {position}"
        try:
            if not isinstance(record, dict):
                raise ValueError("run record is not an object")
            index = record.get("index", position)
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise ValueError("invalid run index")
            label = f"run {index:04d}"
            result = load_run_result(record, batch_dir, index)
            if not isinstance(result, dict) or result.get("status") != "success":
                raise ValueError("no successful final trajectory")
            points = np.asarray(result.get("final_trajectory"), dtype=np.float64)
            if points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 2 or not np.isfinite(points).all():
                raise ValueError("final trajectory must be a finite Nx3 array with at least two points")
            audit = record.get("gt_collision")
            status = "unknown"
            first_collision = None
            if isinstance(audit, dict):
                if audit.get("collided") is True:
                    status = "colliding"
                elif audit.get("collided") is False:
                    status = "collision-free"
                if status == "colliding" and audit.get("first_collision_point") is not None:
                    try:
                        point = np.asarray(audit["first_collision_point"], dtype=np.float64)
                        if point.shape != (3,) or not np.isfinite(point).all():
                            raise ValueError("expected three finite coordinates")
                        first_collision = point
                    except (ValueError, TypeError):
                        print(f"[Viewer] {label}: ignoring malformed first-collision marker")
            radius = robot_radius
            if radius is None:
                recorded_radius = result.get("effective_robot_radius")
                if recorded_radius is None and isinstance(audit, dict):
                    recorded_radius = audit.get("effective_robot_radius_m")
                try:
                    radius = _validate_radius(recorded_radius)
                except (ValueError, TypeError):
                    print(f"[Viewer] {label}: missing/invalid robot radius; showing centerline only. "
                          "Use --robot-radius to supply it.")
            paths.append(SavedPath(index, points, status, first_collision, radius))
        except (OSError, ValueError, TypeError) as error:
            print(f"[Viewer] Skipping {label}: {error}")
    if not paths:
        raise ValueError("No valid final trajectories found in this batch")
    print(f"[Viewer] Loaded {len(paths)} paths; skipped {len(records) - len(paths)} runs")
    return manifest, paths


def resolve_mesh_path(manifest: dict, batch_dir: Path, override: Path | None = None) -> Path:
    if override is not None:
        path = Path(override).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"GT mesh does not exist: {path}; check --mesh-path")
        return path
    audit = manifest.get("gt_audit")
    if isinstance(audit, dict):
        for path in _path_candidates(audit.get("mesh_path"), batch_dir):
            if path.is_file():
                return path.resolve()
    errors = []
    for config in _path_candidates(manifest.get("config"), batch_dir):
        if not config.is_file():
            continue
        try:
            # Reuse the runner's resolution rules without invoking planning.
            from run_antipodal_svr import resolve_ground_truth_mesh_path

            mesh = resolve_ground_truth_mesh_path(config)
            if mesh.is_file():
                return mesh.resolve()
            errors.append(f"mesh not found: {mesh}")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            errors.append(str(error))
    detail = "; ".join(errors)
    raise FileNotFoundError("Cannot resolve the GT mesh. Supply --mesh-path /path/to/scene_mesh.ply"
                            + (f" ({detail})" if detail else ""))


def path_color(index: int) -> tuple[float, float, float]:
    return colorsys.hsv_to_rgb((0.58 + index * 0.61803398875) % 1.0, 0.75, 0.95)


def _validate_radius(value) -> float:
    if isinstance(value, bool):
        raise ValueError("robot radius must be finite and nonnegative")
    radius = float(value)
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("robot radius must be finite and nonnegative")
    return radius


def build_swept_volume(points: np.ndarray, radius: float):
    """Tessellate a spherical robot's sweep along a piecewise-linear path.

    Cylinders cover segments and spheres cover endpoints and bends. Their
    overlapping solids represent the capsule union; internal faces are kept
    for display, so this is not a Boolean-unioned mesh for volume measurement.
    """
    import open3d as o3d

    radius = _validate_radius(radius)
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1:] != (3,) or not len(points) or not np.isfinite(points).all():
        raise ValueError("swept-volume points must be a nonempty finite Nx3 array")
    if radius == 0:
        return None
    # Consecutive duplicate waypoints must not create zero-height cylinders.
    keep = np.r_[True, np.any(points[1:] != points[:-1], axis=1)]
    points = points[keep]
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=8)
    cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=1., resolution=16, split=1)
    sphere_vertices = np.asarray(sphere.vertices)
    cylinder_vertices = np.asarray(cylinder.vertices)
    vertices, triangles = [], []
    offset = 0

    def append(part_vertices, part_triangles):
        nonlocal offset
        vertices.append(part_vertices)
        triangles.append(part_triangles + offset)
        offset += len(part_vertices)

    for point in points:
        append(sphere_vertices + point, np.asarray(sphere.triangles))
    for start, end in zip(points[:-1], points[1:]):
        delta = end - start
        length = np.linalg.norm(delta)
        if length == 0:
            continue
        direction = delta / length
        reference = np.eye(3)[np.argmin(np.abs(direction))]
        axis_x = np.cross(reference, direction)
        axis_x /= np.linalg.norm(axis_x)
        axis_y = np.cross(direction, axis_x)
        rotation = np.column_stack([axis_x, axis_y, direction])
        scaled = cylinder_vertices * [1., 1., length]
        append(scaled @ rotation.T + (start + end) / 2, np.asarray(cylinder.triangles))
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.concatenate(vertices)),
        o3d.utility.Vector3iVector(np.concatenate(triangles)))
    mesh.compute_vertex_normals()
    return mesh


def build_geometries(mesh_path: Path, paths: list[SavedPath]):
    """Build display geometry without transforming source coordinates."""
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if mesh.is_empty() or not len(mesh.triangles):
        raise ValueError(f"GT mesh is empty or has no triangles: {mesh_path}")
    if not np.isfinite(np.asarray(mesh.vertices)).all():
        raise ValueError(f"GT mesh contains non-finite vertices: {mesh_path}")
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    if not mesh.has_vertex_colors() and not mesh.has_textures():
        mesh.paint_uniform_color([0.72, 0.72, 0.72])
    radius = max(float(np.linalg.norm(mesh.get_max_bound() - mesh.get_min_bound())) * 0.003, 1e-4)
    overlays = []
    for path in paths:
        color = path_color(path.index)
        segments = np.column_stack([np.arange(len(path.points) - 1), np.arange(1, len(path.points))])
        line = o3d.geometry.LineSet(
            o3d.utility.Vector3dVector(path.points), o3d.utility.Vector2iVector(segments))
        line.paint_uniform_color(color)
        start = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=8)
        start.translate(path.points[0])
        goal = o3d.geometry.TriangleMesh.create_box(width=2*radius, height=2*radius, depth=2*radius)
        goal.translate(path.points[-1] - radius)
        for marker in (start, goal):
            marker.paint_uniform_color(color)
            marker.compute_vertex_normals()
        overlays.extend([line, start, goal])
        if path.first_collision_point is not None:
            collision = o3d.geometry.TriangleMesh.create_sphere(radius=1.5*radius, resolution=8)
            collision.translate(path.first_collision_point)
            collision.paint_uniform_color([1.0, 0.0, 0.0])
            collision.compute_vertex_normals()
            overlays.append(collision)
    return mesh, overlays


def export_scene_obj(output_path: Path, geometries):
    """Export displayed triangles and centerlines, with materials and textures.

    OBJ line elements preserve exact centerlines; vertex RGB uses the common
    OBJ color extension. Uniform path colors also have standard MTL materials.
    """
    import open3d as o3d

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = output_path.with_suffix(".mtl")
    vertex_offset = uv_offset = normal_offset = 0
    with output_path.open("w", encoding="utf-8") as obj, mtl_path.open("w", encoding="utf-8") as mtl:
        obj.write(f"# Antipodal geometry export\nmtllib {mtl_path.name}\n")
        for name, geometry in geometries:
            is_mesh = isinstance(geometry, o3d.geometry.TriangleMesh)
            vertices = np.asarray(geometry.vertices if is_mesh else geometry.points)
            colors = np.asarray(geometry.vertex_colors if is_mesh else geometry.colors)
            uniform = bool(len(colors) and np.all(colors == colors[0]))
            uniform_color = colors[0] if uniform else np.ones(3)
            material = f"{name}_material"
            mtl.write(f"newmtl {material}\nKd {' '.join(format(x, '.9g') for x in uniform_color)}\n"
                      "Ka 0 0 0\nKs 0 0 0\nd 1\nillum 1\n\n")
            obj.write(f"\no {name}\nusemtl {material}\n")
            for i, vertex in enumerate(vertices):
                # Avoid multiplying the same color twice in importers that
                # combine vertex RGB with the MTL diffuse color.
                values = (*vertex, *colors[i]) if is_mesh and not uniform and len(colors) == len(vertices) else vertex
                obj.write("v " + " ".join(format(x, ".17g") for x in values) + "\n")
            if is_mesh:
                triangles = np.asarray(geometry.triangles)
                normals = np.asarray(geometry.vertex_normals)
                uvs = np.asarray(geometry.triangle_uvs)
                has_normals = len(normals) == len(vertices)
                has_uvs = len(uvs) == 3 * len(triangles) and len(uvs) > 0
                if has_normals:
                    for normal in normals:
                        obj.write("vn " + " ".join(format(x, ".17g") for x in normal) + "\n")
                if has_uvs:
                    for uv in uvs:
                        obj.write("vt " + " ".join(format(x, ".17g") for x in uv) + "\n")
                texture_materials = {}
                if has_uvs:
                    for texture_id, texture in enumerate(geometry.textures):
                        if texture.is_empty():
                            continue
                        texture_name = f"{output_path.stem}_{name}_{texture_id}.png"
                        # Open3D stores texture rows bottom-up for its renderer.
                        pixels = np.ascontiguousarray(np.asarray(texture)[::-1])
                        if not o3d.io.write_image(str(output_path.parent / texture_name), o3d.geometry.Image(pixels)):
                            raise OSError(f"Failed to export texture: {texture_name}")
                        texture_material = f"{material}_texture_{texture_id}"
                        texture_materials[texture_id] = texture_material
                        mtl.write(f"newmtl {texture_material}\nKd 1 1 1\nKs 0 0 0\nd 1\nillum 1\n"
                                  f"map_Kd {texture_name}\n\n")
                material_ids = np.asarray(geometry.triangle_material_ids)
                current_material = material
                for face_index, face in enumerate(triangles):
                    texture_id = int(material_ids[face_index]) if len(material_ids) == len(triangles) else 0
                    face_material = texture_materials.get(texture_id, material)
                    if face_material != current_material:
                        obj.write(f"usemtl {face_material}\n")
                        current_material = face_material
                    references = []
                    for corner, vertex_id in enumerate(face):
                        vertex_ref = str(vertex_offset + int(vertex_id) + 1)
                        uv_ref = str(uv_offset + 3 * face_index + corner + 1) if has_uvs else ""
                        normal_ref = str(normal_offset + int(vertex_id) + 1) if has_normals else ""
                        references.append(vertex_ref + (f"/{uv_ref}/{normal_ref}" if has_normals else f"/{uv_ref}" if has_uvs else ""))
                    obj.write("f " + " ".join(references) + "\n")
                uv_offset += len(uvs) if has_uvs else 0
                normal_offset += len(normals) if has_normals else 0
            else:
                for first, second in np.asarray(geometry.lines):
                    obj.write(f"l {vertex_offset + int(first) + 1} {vertex_offset + int(second) + 1}\n")
            vertex_offset += len(vertices)
    print(f"[Viewer] Exported geometry: {output_path} (materials: {mtl_path.name})")


def show_paths(mesh_path: Path | None, paths: list[SavedPath], title: str,
               export_path: Path | None = None, export_only: bool = False):
    import open3d as o3d

    sweeps = []
    for path in paths:
        if path.robot_radius is not None:
            sweep = build_swept_volume(path.points, path.robot_radius)
            if sweep is not None:
                sweep.paint_uniform_color(path_color(path.index))
                sweeps.append(sweep)
    if export_path is not None:
        if not sweeps:
            raise ValueError("No swept path meshes to export; supply a positive --robot-radius")
        merged = o3d.geometry.TriangleMesh()
        for sweep in sweeps:
            merged += sweep
        export_scene_obj(export_path, [("merged_paths", merged)])
    if export_only:
        return
    mesh, overlays = build_geometries(mesh_path, paths)
    viewer = o3d.visualization.VisualizerWithKeyCallback()
    try:
        if not viewer.create_window(window_name=title, width=1280, height=900):
            raise RuntimeError("Open3D could not create a viewer window; run with a working graphical display")
        viewer.add_geometry(mesh)
        for geometry in overlays:
            viewer.add_geometry(geometry)
        for sweep in sweeps:
            viewer.add_geometry(sweep)
        options = viewer.get_render_option()
        options.mesh_show_back_face = True
        options.line_width = 3.0
        mesh_visible = True

        def toggle_mesh(vis):
            nonlocal mesh_visible
            if mesh_visible:
                vis.remove_geometry(mesh, reset_bounding_box=False)
            else:
                vis.add_geometry(mesh, reset_bounding_box=False)
            mesh_visible = not mesh_visible
            return True

        viewer.register_key_callback(ord("M"), toggle_mesh)
        sweeps_visible = True

        def toggle_sweeps(vis):
            nonlocal sweeps_visible
            for sweep in sweeps:
                if sweeps_visible:
                    vis.remove_geometry(sweep, reset_bounding_box=False)
                else:
                    vis.add_geometry(sweep, reset_bounding_box=False)
            sweeps_visible = not sweeps_visible
            return True

        viewer.register_key_callback(ord("V"), toggle_sweeps)
        print(f"[Viewer] GT mesh: {mesh_path}")
        print("[Viewer] M: toggle GT mesh; V: toggle swept volumes; mouse: orbit/pan/zoom; Q: exit")
        print("[Viewer] Starts: spheres; goals: cubes; GT collision witnesses: red spheres")
        for path in paths:
            rgb = tuple(round(c * 255) for c in path_color(path.index))
            radius_label = "unavailable" if path.robot_radius is None else f"{path.robot_radius:g} m"
            print(f"  Run {path.index:04d}: RGB {rgb}, {len(path.points)} points, "
                  f"robot radius {radius_label}, GT {path.collision_status}")
        viewer.run()
    finally:
        viewer.destroy_window()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("batch_dir", type=Path, help="one saved batch directory containing manifest.json")
    parser.add_argument("--mesh-path", type=Path, help="override the recorded GT mesh location")
    parser.add_argument("--robot-radius", type=float,
                        help="override the spherical robot radius in scene units (meters), for all paths")
    parser.add_argument("--export-only", action="store_true", help="export merged swept paths without a viewer or GT mesh")
    args = parser.parse_args(argv)
    try:
        batch = args.batch_dir.expanduser().resolve()
        manifest, paths = load_batch(batch, robot_radius=args.robot_radius)
        mesh = None if args.export_only else resolve_mesh_path(manifest, batch, args.mesh_path)
        show_paths(mesh, paths, f"Antipodal paths — {batch.name}",
                   export_path=batch / "antipodal_paths.obj", export_only=args.export_only)
    except (OSError, ValueError, TypeError, RuntimeError, ImportError) as error:
        print(f"[Viewer][ERROR] {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
