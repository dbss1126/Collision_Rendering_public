import argparse
import copy
import math
import shlex
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

try:
    import open3d as o3d
except ImportError as exc:
    raise ImportError(
        "open3d is required for this script. Install it with `pip install open3d`."
    ) from exc
try:
    import trimesh
except ImportError as exc:
    raise ImportError(
        "trimesh is required for importing .glb meshes. Install it with `pip install trimesh`."
    ) from exc


if __package__:
    from .colmap_reconstruction import (
        MIN_FEATURES, MIN_MATCHES, STAGES, check_colmap, reconstruct_colmap,
        reconstruction_options,
    )
    from .texture_paths import resolve_texture_path
else:
    from colmap_reconstruction import (
        MIN_FEATURES, MIN_MATCHES, STAGES, check_colmap, reconstruct_colmap,
        reconstruction_options,
    )
    from texture_paths import resolve_texture_path


WORLD_UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)
DEPTH_PNG_SCALE = 1000.0
TEXTURE_MAX_SIZE = 8192
TEXTURE_CROP_PADDING = 2
TEXTURE_RESAMPLING = "LANCZOS"
MESH_SCALE_ORIGIN = (0.0, 0.0, 0.0)
FALLBACK_MESH_COLOR = (0.72, 0.72, 0.72)
NORMAL_BACKGROUND = (0.0, 0.0, 0.0)
WRITE_DEPTH = True
IMAGE_NAME_FORMAT = "camera_{index:03d}.png"


@dataclass
class SceneObject:
    mesh: "o3d.geometry.TriangleMesh"
    shape: str
    color: Optional[np.ndarray]
    center: np.ndarray
    size: np.ndarray


@dataclass
class CameraPose:
    position: np.ndarray
    target: np.ndarray
    right: np.ndarray
    up: np.ndarray
    forward: np.ndarray
    c2w: np.ndarray
    w2c: np.ndarray


def random_color(rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(0.15, 0.95, size=3)


def axis_angle_rotation(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    one_c = 1.0 - c
    return np.array(
        [
            [c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s],
            [y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s],
            [z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c],
        ],
        dtype=np.float64,
    )


def create_random_box(rng: np.random.Generator) -> tuple["o3d.geometry.TriangleMesh", np.ndarray]:
    extents = rng.uniform(0.3, 1.4, size=3)
    mesh = o3d.geometry.TriangleMesh.create_box(*extents.tolist())
    mesh.translate(-0.5 * extents)
    return mesh, extents


def create_random_sphere(rng: np.random.Generator) -> tuple["o3d.geometry.TriangleMesh", np.ndarray]:
    radius = float(rng.uniform(0.2, 0.9))
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=24)
    return mesh, np.full(3, 2.0 * radius, dtype=np.float64)


def create_random_cone(rng: np.random.Generator) -> tuple["o3d.geometry.TriangleMesh", np.ndarray]:
    radius = float(rng.uniform(0.2, 0.8))
    height = float(rng.uniform(0.4, 1.6))
    mesh = o3d.geometry.TriangleMesh.create_cone(radius=radius, height=height, resolution=32)
    mesh.translate([0.0, 0.0, -0.5 * height])
    return mesh, np.array([2.0 * radius, 2.0 * radius, height], dtype=np.float64)


def apply_random_vertex_texture(
    mesh: "o3d.geometry.TriangleMesh",
    rng: np.random.Generator,
    min_triangles: int = 512,
) -> "o3d.geometry.TriangleMesh":
    """Apply a view-independent procedural color texture to a primitive."""
    while len(mesh.triangles) < int(min_triangles):
        mesh = mesh.subdivide_midpoint(number_of_iterations=1)

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    bounds_min = vertices.min(axis=0)
    extents = np.maximum(vertices.max(axis=0) - bounds_min, 1e-8)
    normalized = (vertices - bounds_min) / extents

    # A 3-D checker pattern avoids requiring a separate UV unwrap while still
    # giving every face stable, learnable high-frequency color variation.
    frequencies = rng.integers(3, 9, size=3)
    phase = rng.uniform(0.0, 1.0, size=3)
    cells = np.floor(
        normalized * frequencies.reshape(1, 3) +
        phase.reshape(1, 3)).astype(np.int64)
    palette_indices = (
        cells[:, 0] * 73_856_093 ^
        cells[:, 1] * 19_349_663 ^
        cells[:, 2] * 83_492_791
    ) % 6
    palette = rng.uniform(0.12, 0.95, size=(6, 3))
    colors = palette[palette_indices]

    # Mild continuous modulation prevents large coplanar regions from sharing
    # exactly the same appearance while retaining the random palette.
    wave_direction = rng.uniform(1.0, 4.0, size=3)
    wave_phase = float(rng.uniform(0.0, 2.0 * math.pi))
    modulation = 0.82 + 0.18 * np.sin(
        2.0 * math.pi * (normalized @ wave_direction) + wave_phase)
    colors = np.clip(colors * modulation[:, None], 0.05, 1.0)
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    return mesh


def create_random_object(rng: np.random.Generator, world_extent: float) -> SceneObject:
    # shape = rng.choice(["box", "cone", "sphere"])
    shape = rng.choice(["sphere"])
    if shape == "box":
        mesh, size = create_random_box(rng)
    elif shape == "cone":
        mesh, size = create_random_cone(rng)
    else:
        mesh, size = create_random_sphere(rng)

    mesh = apply_random_vertex_texture(mesh, rng)

    if shape != "sphere":
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        mesh.rotate(axis_angle_rotation(axis, angle), center=(0.0, 0.0, 0.0))

    center = rng.uniform(-0.35 * world_extent, 0.35 * world_extent, size=3)
    mesh.translate(center)
    mesh.compute_vertex_normals()
    return SceneObject(
        mesh=mesh,
        shape=shape,
        color=None,
        center=center,
        size=size)


def trimesh_to_o3d(
    tri_mesh: "trimesh.Trimesh",
    texture_source: Optional["trimesh.Trimesh"] = None,
) -> "o3d.geometry.TriangleMesh":
    # Bake texture/material visuals to vertex colors when possible.
    tri_mesh = tri_mesh.copy()
    try:
        tri_mesh.visual = tri_mesh.visual.to_color()
    except Exception:
        pass

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(tri_mesh.vertices, dtype=np.float64)),
        o3d.utility.Vector3iVector(np.asarray(tri_mesh.faces, dtype=np.int32)),
    )

    visual = getattr(tri_mesh, "visual", None)
    if visual is not None:
        vertex_colors = np.asarray(getattr(visual, "vertex_colors", np.array([])))
        if vertex_colors.size > 0 and vertex_colors.shape[0] == len(tri_mesh.vertices):
            if vertex_colors.shape[1] >= 3:
                rgb = vertex_colors[:, :3].astype(np.float64)
                if rgb.max() > 1.0:
                    rgb = rgb / 255.0
                mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(rgb, 0.0, 1.0))

    # Transfer imported texture coordinates to the per-triangle UV
    # representation expected by Open3D's legacy renderer.
    if texture_source is not None:
        source_visual = getattr(texture_source, "visual", None)
        source_uv = np.asarray(
            getattr(source_visual, "uv", np.array([])), dtype=np.float64)
        material = getattr(source_visual, "material", None)
        texture = getattr(material, "baseColorTexture", None)
        if texture is None:
            texture = getattr(material, "image", None)
        if (source_uv.shape == (len(texture_source.vertices), 2) and
                texture is not None):
            source_vertices = np.asarray(
                texture_source.vertices, dtype=np.float64)
            target_vertices = np.asarray(tri_mesh.vertices, dtype=np.float64)
            source_faces = np.asarray(texture_source.faces, dtype=np.int64)
            target_faces = np.asarray(tri_mesh.faces, dtype=np.int64)

            # Copy UVs per triangle corner whenever topology is unchanged: one
            # geometric vertex may intentionally have several UVs across
            # texture seams.
            corners_match = len(source_faces) == len(target_faces)
            if corners_match:
                compare_chunk = 250_000
                for start in range(0, len(target_faces), compare_chunk):
                    end = min(start + compare_chunk, len(target_faces))
                    if not np.allclose(
                            source_vertices[source_faces[start:end]],
                            target_vertices[target_faces[start:end]],
                            rtol=0.0,
                            atol=1e-7):
                        corners_match = False
                        break
            if corners_match:
                triangle_uv = source_uv[source_faces].reshape(-1, 2)
                uv_transfer = "exact triangle-corner"
            else:
                from scipy.spatial import cKDTree

                nearest = cKDTree(source_vertices).query(
                    target_vertices, k=1)[1]
                target_uv = source_uv[np.asarray(nearest, dtype=np.int64)]
                triangle_uv = target_uv[target_faces].reshape(-1, 2)
                uv_transfer = "nearest-vertex fallback"
            texture_pixels = np.ascontiguousarray(np.asarray(texture))
            texture_height, texture_width = texture_pixels.shape[:2]

            # Trimesh's GLB atlas can contain large transparent padding. Crop
            # to the UV-referenced pixels so it stays below common 8192-pixel
            # OpenGL texture limits, then remap UVs into the cropped image.
            pixel_x = triangle_uv[:, 0] * (texture_width - 1)
            pixel_y = (1.0 - triangle_uv[:, 1]) * (texture_height - 1)
            padding = TEXTURE_CROP_PADDING
            x0 = max(0, int(math.floor(float(pixel_x.min()))) - padding)
            x1 = min(
                texture_width - 1,
                int(math.ceil(float(pixel_x.max()))) + padding)
            y0 = max(0, int(math.floor(float(pixel_y.min()))) - padding)
            y1 = min(
                texture_height - 1,
                int(math.ceil(float(pixel_y.max()))) + padding)
            if (x0 > 0 or x1 < texture_width - 1 or
                    y0 > 0 or y1 < texture_height - 1):
                texture_pixels = np.ascontiguousarray(
                    texture_pixels[y0:y1 + 1, x0:x1 + 1])
                crop_width = x1 - x0 + 1
                crop_height = y1 - y0 + 1
                triangle_uv = triangle_uv.copy()
                triangle_uv[:, 0] = (
                    (pixel_x - x0) / max(crop_width - 1, 1))
                triangle_uv[:, 1] = 1.0 - (
                    (pixel_y - y0) / max(crop_height - 1, 1))

            # Alpha is only atlas padding for this renderer. Supplying RGB
            # avoids legacy OpenGL drivers treating the texture as transparent
            # black while preserving every referenced source texel.
            if texture_pixels.ndim == 3 and texture_pixels.shape[2] == 4:
                texture_pixels = np.ascontiguousarray(texture_pixels[:, :, :3])
            # A multi-material OBJ atlas can still exceed the renderer's
            # texture limit after cropping (the pavilion atlas is 16401 wide).
            # Resize only the in-memory atlas; normalized UVs remain valid.
            if max(texture_pixels.shape[:2]) > TEXTURE_MAX_SIZE:
                from PIL import Image

                atlas = Image.fromarray(texture_pixels)
                atlas.thumbnail(
                    (TEXTURE_MAX_SIZE, TEXTURE_MAX_SIZE),
                    Image.Resampling[TEXTURE_RESAMPLING])
                print(f"[Mesh] resized render texture from "
                      f"{texture_pixels.shape[1]}x{texture_pixels.shape[0]} "
                      f"to {atlas.width}x{atlas.height}")
                texture_pixels = np.ascontiguousarray(np.asarray(atlas))
            # Open3D's legacy OpenGL renderer expects image row zero at the
            # bottom of the UV domain. Its native OBJ importer performs this
            # vertical flip as well; match that convention for Trimesh images.
            texture_pixels = np.ascontiguousarray(texture_pixels[::-1])
            mesh.triangle_uvs = o3d.utility.Vector2dVector(
                triangle_uv)
            mesh.triangle_material_ids = o3d.utility.IntVector(
                np.zeros(len(target_faces), dtype=np.int32))
            mesh.textures = [o3d.geometry.Image(texture_pixels)]
            print(
                f"[Mesh] transferred source texture atlas: "
                f"{texture_pixels.shape[1]:,}x{texture_pixels.shape[0]:,}, "
                f"UVs={uv_transfer}")

    return mesh


def repair_watertight_trimesh(
    tri_mesh: "trimesh.Trimesh",
) -> Optional["trimesh.Trimesh"]:
    """Compatibility check only; automatic mesh repair is disabled."""
    return tri_mesh if tri_mesh.is_watertight else None


def _obj_material_files(mesh_path: Path) -> list[Path]:
    material_files = []
    with mesh_path.open("r", encoding="utf-8", errors="ignore") as stream:
        for line in stream:
            stripped = line.strip()
            if stripped.lower().startswith("mtllib "):
                name = stripped.split(maxsplit=1)[1].strip()
                material_files.append((mesh_path.parent / name).resolve())
    return material_files


def _mtl_texture_files(material_path: Path) -> list[Path]:
    texture_files = []
    with material_path.open("r", encoding="utf-8", errors="ignore") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            keyword = stripped.split(maxsplit=1)[0].lower()
            if keyword not in {
                    "map_ka", "map_kd", "map_ks", "map_ke", "map_bump",
                    "bump", "disp", "decal", "norm", "map_d", "map_refl"}:
                continue
            tokens = shlex.split(stripped)
            if len(tokens) >= 2:
                # Wavefront map options precede the filename; the final token
                # is the image path for the common exporters supported here.
                texture_files.append(
                    resolve_texture_path(tokens[-1], [material_path.parent]))
    return texture_files


def load_trimesh_as_o3d(
    mesh_path: Path,
) -> "o3d.geometry.TriangleMesh":
    """Load one mesh without modifying it, preserving its appearance."""
    mesh_path = Path(mesh_path).expanduser().resolve()
    if not mesh_path.is_file():
        raise FileNotFoundError(f"Mesh file not found: {mesh_path}")

    material_files = (
        _obj_material_files(mesh_path)
        if mesh_path.suffix.lower() == ".obj" else [])
    adjacent_mtl = mesh_path.with_suffix(".mtl")
    if (mesh_path.suffix.lower() == ".obj" and not material_files and
            adjacent_mtl.is_file()):
        raise ValueError(
            f"[Mesh] {mesh_path.name} does not contain an mtllib reference, "
            f"although {adjacent_mtl.name} exists. Restore the original OBJ "
            "with its mtllib/usemtl/UV records; texture assignments cannot be "
            "reconstructed from the overwritten geometry.")
    missing_materials = [path for path in material_files if not path.is_file()]
    if missing_materials:
        raise FileNotFoundError(
            "[Mesh] referenced material file(s) not found: " +
            ", ".join(str(path) for path in missing_materials))
    texture_files = [
        texture
        for material in material_files
        for texture in _mtl_texture_files(material)
    ]
    missing_textures = sorted({
        path for path in texture_files if not path.is_file()
    })
    if missing_textures:
        raise FileNotFoundError(
            "[Mesh] referenced texture image(s) not found: " +
            ", ".join(str(path) for path in missing_textures))

    # Assimp can consume several gigabytes while expanding embedded textures.
    # Import GLB/GLTF and textured OBJ through Trimesh once instead of loading
    # the same large asset through both Open3D and Trimesh.
    import_with_trimesh = (
        mesh_path.suffix.lower() in {".glb", ".gltf"} or
        bool(texture_files))
    mesh = None
    if not import_with_trimesh:
        mesh = o3d.io.read_triangle_mesh(
            str(mesh_path), enable_post_processing=False)
        if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
            raise ValueError(f"Failed to load a valid mesh from {mesh_path}")

    load_options = {}
    if material_files:
        class AssetResolver(trimesh.resolvers.FilePathResolver):
            def get(self, name):
                if Path(name).suffix.lower() == ".mtl":
                    return super().get(name)
                path = resolve_texture_path(
                    name, [material.parent for material in material_files] + [mesh_path.parent])
                return path.read_bytes()

        load_options["resolver"] = AssetResolver(str(mesh_path))
    topology = trimesh.load(mesh_path, force="scene", process=False, **load_options)
    if isinstance(topology, trimesh.Scene):
        topology = topology.to_mesh()
    if (not isinstance(topology, trimesh.Trimesh) or
            len(topology.vertices) == 0 or len(topology.faces) == 0):
        raise ValueError(f"Failed to load valid mesh topology from {mesh_path}")
    texture_source = topology if import_with_trimesh else None

    if topology.is_watertight:
        print(
            f"[Mesh] watertight preflight passed: {mesh_path} "
            f"(faces={len(topology.faces):,}, "
            f"vertices={len(topology.vertices):,})")
    else:
        print(
            f"[Mesh][WARNING] input mesh is not watertight: {mesh_path} "
            f"(faces={len(topology.faces):,}, "
            f"vertices={len(topology.vertices):,}). Continuing without "
            "automatic repair.")
    if mesh is None:
        mesh = trimesh_to_o3d(
            topology, texture_source=texture_source)

    assert mesh is not None

    if texture_files:
        valid_textures = [
            texture for texture in mesh.textures
            if not texture.is_empty()]
        if not mesh.has_triangle_uvs() or not valid_textures:
            raise ValueError(
                "[Mesh] OBJ/MTL texture files exist, but Open3D did not load "
                "valid triangle UVs and textures.")
        print(
            f"[Mesh] loaded MTL textures: materials={len(material_files):,}, "
            f"images={len(set(texture_files)):,}, "
            f"Open3D textures={len(valid_textures):,}")
    return mesh


def normalize_and_scale_mesh(
    mesh: "o3d.geometry.TriangleMesh",
    target_max_extent: float,
) -> tuple["o3d.geometry.TriangleMesh", np.ndarray]:
    aabb = mesh.get_axis_aligned_bounding_box()
    extents = np.asarray(aabb.get_extent(), dtype=np.float64)
    max_extent = float(extents.max())
    if max_extent < 1e-8:
        raise ValueError("Loaded mesh has near-zero size and cannot be scaled.")

    center = np.asarray(aabb.get_center(), dtype=np.float64)
    mesh.translate(-center)
    scale = target_max_extent / max_extent
    mesh.scale(scale, center=(0.0, 0.0, 0.0))

    scaled_extents = extents * scale
    return mesh, scaled_extents


def create_imported_mesh_object(
    rng: np.random.Generator,
    world_extent: float,
    mesh_path: Path,
) -> Optional[SceneObject]:
    mesh = load_trimesh_as_o3d(mesh_path)
    if mesh is None:
        return None
    target_max_extent = float(rng.uniform(0.6, 1.4))
    mesh, size = normalize_and_scale_mesh(mesh, target_max_extent)

    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    mesh.rotate(axis_angle_rotation(axis, angle), center=(0.0, 0.0, 0.0))

    center = rng.uniform(-0.35 * world_extent, 0.35 * world_extent, size=3)
    mesh.translate(center)
    color = None
    # If visual information is unavailable, fall back to random color.
    if not mesh.has_vertex_colors():
        color = random_color(rng)
        mesh.paint_uniform_color(color.tolist())
    mesh.compute_vertex_normals()
    return SceneObject(mesh=mesh, shape=f"mesh:{mesh_path.name}", color=color, center=center, size=size)


def create_exact_mesh_object(
    mesh_path: Path,
    scale: float = 1.0,
) -> SceneObject:
    """Create one scene object with optional origin-centered uniform scaling."""
    mesh_path = Path(mesh_path).expanduser().resolve()
    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("Mesh scale must be finite and positive.")
    mesh = load_trimesh_as_o3d(mesh_path)
    if scale != 1.0:
        mesh.scale(scale, center=MESH_SCALE_ORIGIN)
    aabb = mesh.get_axis_aligned_bounding_box()
    center = np.asarray(aabb.get_center(), dtype=np.float64)
    size = np.asarray(aabb.get_extent(), dtype=np.float64)
    if not np.all(np.isfinite(size)) or float(size.max()) < 1e-8:
        raise ValueError(
            f"Loaded mesh has invalid or near-zero bounds: {mesh_path}")

    color = None
    if not mesh.has_vertex_colors():
        color = np.array(FALLBACK_MESH_COLOR, dtype=np.float64)
        mesh.paint_uniform_color(color.tolist())
    mesh.compute_vertex_normals()
    print(
        f"[Mesh] using uniform scale={scale:g} about the source origin; bounds "
        f"min={np.asarray(aabb.min_bound).tolist()}, "
        f"max={np.asarray(aabb.max_bound).tolist()}")
    return SceneObject(
        mesh=mesh,
        shape=f"mesh:{mesh_path.name}",
        color=color,
        center=center,
        size=size)


def compute_enclosing_sphere(
    objects: list[SceneObject],
) -> tuple[np.ndarray, float, "o3d.geometry.AxisAlignedBoundingBox"]:
    combined = o3d.geometry.TriangleMesh()
    for obj in objects:
        combined += obj.mesh

    aabb = combined.get_axis_aligned_bounding_box()
    center = np.asarray(aabb.get_center(), dtype=np.float64)
    corners = np.asarray(aabb.get_box_points(), dtype=np.float64)
    radius = float(np.linalg.norm(corners - center, axis=1).max())
    return center, radius, aabb


def split_mesh_by_material_for_rendering(
    mesh: "o3d.geometry.TriangleMesh",
) -> list["o3d.geometry.TriangleMesh"]:
    """Create one legacy-renderer mesh per non-empty texture material."""
    material_ids = np.asarray(mesh.triangle_material_ids, dtype=np.int32)
    triangles = np.asarray(mesh.triangles, dtype=np.int32)
    triangle_uvs = np.asarray(mesh.triangle_uvs, dtype=np.float64)
    if (len(material_ids) != len(triangles) or
            len(triangle_uvs) != 3 * len(triangles) or
            not len(mesh.textures)):
        return [mesh]

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    vertex_colors = np.asarray(mesh.vertex_colors, dtype=np.float64)
    uv_by_triangle = triangle_uvs.reshape(-1, 3, 2)
    render_meshes = []
    for material_id in np.unique(material_ids):
        material_id = int(material_id)
        if not 0 <= material_id < len(mesh.textures):
            continue
        texture = mesh.textures[material_id]
        if texture.is_empty():
            continue
        face_mask = material_ids == material_id
        selected_triangles = triangles[face_mask]
        used_vertices, inverse = np.unique(
            selected_triangles.reshape(-1), return_inverse=True)

        part = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(vertices[used_vertices]),
            o3d.utility.Vector3iVector(inverse.reshape(-1, 3)))
        if mesh.has_vertex_colors():
            part.vertex_colors = o3d.utility.Vector3dVector(
                vertex_colors[used_vertices])
        part.triangle_uvs = o3d.utility.Vector2dVector(
            uv_by_triangle[face_mask].reshape(-1, 2))
        part.triangle_material_ids = o3d.utility.IntVector(
            np.zeros(len(selected_triangles), dtype=np.int32))
        part.textures = [copy.deepcopy(texture)]
        part.compute_vertex_normals()
        render_meshes.append(part)

    if render_meshes:
        print(
            f"[Mesh] prepared {len(render_meshes):,} single-texture "
            "render mesh(es) for Open3D.")
        return render_meshes
    return [mesh]


def fibonacci_sphere(num_points: int, radius: float, center: np.ndarray) -> np.ndarray:
    if num_points == 1:
        return np.array([center + np.array([radius, 0.0, 0.0], dtype=np.float64)])

    points = []
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    for idx in range(num_points):
        z = 1.0 - 2.0 * (idx + 0.5) / num_points
        radial = math.sqrt(max(0.0, 1.0 - z * z))
        theta = golden_angle * idx
        xyz = np.array(
            [math.cos(theta) * radial, math.sin(theta) * radial, z],
            dtype=np.float64,
        )
        points.append(center + radius * xyz)
    return np.asarray(points, dtype=np.float64)


def build_camera_pose(position: np.ndarray, target: np.ndarray) -> CameraPose:
    forward = np.asarray(target - position, dtype=np.float64)
    forward /= np.linalg.norm(forward)

    right = np.cross(WORLD_UP, forward)
    right_norm = np.linalg.norm(right)
    if right_norm < 1e-8:
        fallback_up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        right = np.cross(fallback_up, forward)
        right /= np.linalg.norm(right)
        up = np.cross(forward, right)
    else:
        right /= right_norm
        up = np.cross(forward, right)

    up /= np.linalg.norm(up)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = right
    c2w[:3, 1] = up
    c2w[:3, 2] = forward
    c2w[:3, 3] = position

    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = np.stack([right, up, forward], axis=0)
    w2c[:3, 3] = -w2c[:3, :3] @ position
    return CameraPose(
        position=position,
        target=target,
        right=right,
        up=up,
        forward=forward,
        c2w=c2w,
        w2c=w2c,
    )


def sample_cameras(center: np.ndarray, radius: float, num_cameras: int) -> list[CameraPose]:
    positions = fibonacci_sphere(num_cameras, radius, center)
    return [build_camera_pose(position=pos, target=center) for pos in positions]


def make_camera_intrinsics(
    width: int,
    height: int,
    fov_deg: float,
) -> "o3d.camera.PinholeCameraIntrinsic":
    focal = 0.5 * height / math.tan(math.radians(fov_deg) * 0.5)
    intrinsic = o3d.camera.PinholeCameraIntrinsic()
    intrinsic.set_intrinsics(
        width=width,
        height=height,
        fx=focal,
        fy=focal,
        cx=0.5 * width,
        cy=0.5 * height,
    )
    return intrinsic


def create_camera_frustum(
    pose: CameraPose,
    width: int,
    height: int,
    fov_deg: float,
    scale: float,
    color: tuple[float, float, float] = (0.1, 0.2, 0.95),
) -> "o3d.geometry.LineSet":
    aspect = width / height
    half_h = math.tan(math.radians(fov_deg) * 0.5) * scale
    half_w = half_h * aspect

    cam_points = np.array(
        [
            [0.0, 0.0, 0.0],
            [-half_w, -half_h, scale],
            [half_w, -half_h, scale],
            [half_w, half_h, scale],
            [-half_w, half_h, scale],
        ],
        dtype=np.float64,
    )
    world_points = (pose.c2w[:3, :3] @ cam_points.T).T + pose.position

    lines = np.array(
        [
            [0, 1],
            [0, 2],
            [0, 3],
            [0, 4],
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 1],
        ],
        dtype=np.int32,
    )
    colors = np.tile(np.asarray(color, dtype=np.float64), (len(lines), 1))
    frustum = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(world_points),
        lines=o3d.utility.Vector2iVector(lines),
    )
    frustum.colors = o3d.utility.Vector3dVector(colors)
    return frustum


def build_scene_geometries(
    objects: list[SceneObject],
    center: np.ndarray,
    radius: float,
    cameras: list[CameraPose],
    width: int,
    height: int,
    fov_deg: float,
) -> list:
    geometries = []

    for obj in objects:
        geometries.extend(split_mesh_by_material_for_rendering(obj.mesh))

    enclosure = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=40)
    enclosure.translate(center)
    enclosure = o3d.geometry.LineSet.create_from_triangle_mesh(enclosure)
    enclosure.paint_uniform_color([0.7, 0.7, 0.7])
    geometries.append(enclosure)

    center_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.25 * radius)
    center_frame.translate(center)
    geometries.append(center_frame)

    frustum_scale = 0.18 * radius
    for pose in cameras:
        geometries.append(
            create_camera_frustum(
                pose=pose,
                width=width,
                height=height,
                fov_deg=fov_deg,
                scale=frustum_scale,
            )
        )

    return geometries


def build_combined_scene_mesh(objects: list[SceneObject]) -> "o3d.geometry.TriangleMesh":
    if len(objects) == 1:
        # This generator intentionally contains exactly one object. A deep copy
        # preserves its UVs, material IDs, and texture images.
        combined = copy.deepcopy(objects[0].mesh)
        combined.compute_vertex_normals()
        return combined
    combined = o3d.geometry.TriangleMesh()
    for obj in objects:
        combined += obj.mesh
    combined.compute_vertex_normals()
    return combined


def configure_dataset_render_options(render_option) -> None:
    """Use vertex/texture colors directly without view-dependent lighting."""
    render_option.background_color = np.array(
        [1.0, 1.0, 1.0], dtype=np.float64)
    render_option.light_on = False
    # Environment meshes often represent the ground as a single-sided sheet.
    # Cameras sampled below it must still see that surface in RGB, depth, and
    # normal captures.
    render_option.mesh_show_back_face = True
    render_option.mesh_color_option = o3d.visualization.MeshColorOption.Color


def encode_metric_depth_png(
    depth: np.ndarray,
    scale: float = DEPTH_PNG_SCALE,
) -> tuple[np.ndarray, int]:
    """Encode camera-space Z depth as uint16, reserving zero for background."""
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError("depth must be a 2D array")
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("depth scale must be finite and positive")

    valid = np.isfinite(depth) & (depth > 0.0)
    scaled = np.zeros(depth.shape, dtype=np.float64)
    scaled[valid] = np.rint(depth[valid] * float(scale))
    overflow_count = int(np.count_nonzero(scaled > np.iinfo(np.uint16).max))
    scaled[valid] = np.clip(
        scaled[valid],
        1.0,
        float(np.iinfo(np.uint16).max),
    )
    return scaled.astype(np.uint16), overflow_count


def encode_camera_space_normal_png(
    world_normal_rgb: np.ndarray,
    world_to_camera_rotation: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Rotate Open3D's encoded world normals and return camera-space RGB8."""
    world_normal_rgb = np.asarray(world_normal_rgb, dtype=np.float64)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    rotation = np.asarray(world_to_camera_rotation, dtype=np.float64)
    if world_normal_rgb.ndim != 3 or world_normal_rgb.shape[2] != 3:
        raise ValueError("world_normal_rgb must have shape HxWx3")
    if valid_mask.shape != world_normal_rgb.shape[:2]:
        raise ValueError("normal image and valid mask dimensions must match")
    if rotation.shape != (3, 3):
        raise ValueError("world-to-camera rotation must have shape 3x3")

    world_normals = 2.0 * world_normal_rgb - 1.0
    camera_normals = world_normals @ rotation.T
    lengths = np.linalg.norm(camera_normals, axis=2)
    normal_valid = valid_mask & np.isfinite(lengths) & (lengths > 1e-8)

    encoded = np.zeros(world_normal_rgb.shape, dtype=np.uint8)
    if np.any(normal_valid):
        normalized = (
            camera_normals[normal_valid] /
            lengths[normal_valid, None]
        )
        encoded[normal_valid] = np.rint(
            np.clip(0.5 * (normalized + 1.0), 0.0, 1.0) * 255.0
        ).astype(np.uint8)
    return encoded


def write_png(path: Path, pixels: np.ndarray) -> None:
    pixels = np.ascontiguousarray(pixels)
    if pixels.dtype not in (np.uint8, np.uint16):
        raise ValueError("PNG pixels must be uint8 or uint16")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_image(str(path), o3d.geometry.Image(pixels)):
        raise OSError(f"Failed to write image: {path}")


def render_images(
    geometries: list,
    cameras: list[CameraPose],
    intrinsic: "o3d.camera.PinholeCameraIntrinsic",
    output_dir: Path,
    write_depth: bool = WRITE_DEPTH,
) -> list[str]:
    image_dir = output_dir / "images"
    depth_dir = output_dir / "depth"
    normal_dir = output_dir / "normal"
    output_directories = [image_dir, normal_dir]
    if write_depth:
        output_directories.append(depth_dir)
    for directory in output_directories:
        directory.mkdir(parents=True, exist_ok=True)

    vis = o3d.visualization.Visualizer()
    window_created = vis.create_window(
        window_name="generate_data_simple_offscreen",
        width=intrinsic.width,
        height=intrinsic.height,
        visible=False,
    )
    if not window_created:
        raise RuntimeError("Open3D failed to create the offscreen render window")
    for geom in geometries:
        vis.add_geometry(geom)

    render_option = vis.get_render_option()
    configure_dataset_render_options(render_option)

    view_control = vis.get_view_control()
    params = o3d.camera.PinholeCameraParameters()
    params.intrinsic = intrinsic
    image_names = []
    overflow_count = 0

    for idx, pose in enumerate(cameras):
        params.extrinsic = pose.w2c
        view_control.convert_from_pinhole_camera_parameters(params, allow_arbitrary=True)
        vis.poll_events()
        vis.update_renderer()
        image_name = IMAGE_NAME_FORMAT.format(index=idx)
        image_path = image_dir / image_name
        vis.capture_screen_image(str(image_path), do_render=True)
        depth_float = np.asarray(
            # Open3D's screen-image capture does not reliably refresh the
            # depth buffer exposed by capture_depth_float_buffer. Request an
            # explicit render so each camera receives its own depth and mask.
            vis.capture_depth_float_buffer(do_render=True),
            dtype=np.float32,
        ).copy()
        if write_depth:
            depth_png, frame_overflow_count = encode_metric_depth_png(depth_float)
            overflow_count += frame_overflow_count
            write_png(depth_dir / image_name, depth_png)

        render_option.background_color = np.array(NORMAL_BACKGROUND, dtype=np.float64)
        render_option.light_on = False
        render_option.mesh_color_option = o3d.visualization.MeshColorOption.Normal
        vis.update_renderer()
        world_normal_rgb = np.asarray(
            vis.capture_screen_float_buffer(do_render=True),
            dtype=np.float32,
        ).copy()
        camera_normal_png = encode_camera_space_normal_png(
            world_normal_rgb,
            pose.w2c[:3, :3],
            depth_float > 0.0,
        )
        write_png(normal_dir / image_name, camera_normal_png)

        configure_dataset_render_options(render_option)
        image_names.append(image_name)

    vis.destroy_window()
    if write_depth and overflow_count:
        print(
            "[Render][WARN] clamped "
            f"{overflow_count:,} depth pixels beyond "
            f"{np.iinfo(np.uint16).max / DEPTH_PNG_SCALE:.3f} scene units."
        )
    messages = [f"[Saved] RGB images: {image_dir} ({len(image_names):,})"]
    if write_depth:
        messages.append(
            f"[Saved] Depth images: {depth_dir} ({len(image_names):,}, "
            f"uint16 scale={DEPTH_PNG_SCALE:g})")
    messages.append(
        f"[Saved] Camera-space normal images: {normal_dir} "
        f"({len(image_names):,})")
    print("\n".join(messages))
    return image_names


def rotmat_to_qvec_wxyz(rotation: np.ndarray) -> np.ndarray:
    r = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(r))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s

    qvec = np.array([qw, qx, qy, qz], dtype=np.float64)
    qvec /= np.linalg.norm(qvec)
    if qvec[0] < 0:
        qvec = -qvec
    return qvec


def write_colmap_cameras_bin(
    path: Path,
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> None:
    # COLMAP camera model id: PINHOLE = 1
    camera_id = 1
    model_id = 1
    with path.open("wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<iiQQ", camera_id, model_id, width, height))
        f.write(struct.pack("<dddd", fx, fy, cx, cy))


def write_colmap_images_bin(
    path: Path,
    cameras: list[CameraPose],
    image_names: list[str],
    observations_per_image: list[list[tuple[float, float, int]]],
    camera_id: int = 1,
) -> None:
    if len(cameras) != len(image_names):
        raise ValueError("Number of camera poses and image names must match.")
    if len(observations_per_image) != len(cameras):
        raise ValueError("Number of per-image observations must match number of cameras.")

    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(cameras)))
        for idx, (pose, image_name, observations) in enumerate(
            zip(cameras, image_names, observations_per_image), start=1
        ):
            rotation = pose.w2c[:3, :3]
            translation = pose.w2c[:3, 3]
            qvec = rotmat_to_qvec_wxyz(rotation)

            f.write(
                struct.pack(
                    "<idddddddi",
                    idx,
                    float(qvec[0]),
                    float(qvec[1]),
                    float(qvec[2]),
                    float(qvec[3]),
                    float(translation[0]),
                    float(translation[1]),
                    float(translation[2]),
                    camera_id,
                )
            )
            f.write(image_name.encode("utf-8") + b"\x00")
            f.write(struct.pack("<Q", len(observations)))
            for x, y, point3d_id in observations:
                f.write(struct.pack("<ddq", float(x), float(y), int(point3d_id)))


def write_empty_colmap_points3d_bin(path: Path) -> None:
    with path.open("wb") as f:
        f.write(struct.pack("<Q", 0))


def sample_points_from_objects(
    objects: list[SceneObject],
    points_per_object: int,
) -> tuple[np.ndarray, np.ndarray]:
    all_xyz = []
    all_rgb = []
    for obj in objects:
        mesh = obj.mesh
        if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
            continue

        pcd = mesh.sample_points_uniformly(number_of_points=points_per_object)
        xyz = np.asarray(pcd.points, dtype=np.float64)
        if xyz.size == 0:
            continue

        if pcd.has_colors():
            rgb_f = np.asarray(pcd.colors, dtype=np.float64)
        elif obj.color is not None:
            rgb_f = np.tile(obj.color.reshape(1, 3), (xyz.shape[0], 1))
        else:
            rgb_f = np.full((xyz.shape[0], 3), 0.7, dtype=np.float64)

        rgb = np.clip(np.round(rgb_f * 255.0), 0, 255).astype(np.uint8)
        all_xyz.append(xyz)
        all_rgb.append(rgb)

    if not all_xyz:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.uint8)

    return np.concatenate(all_xyz, axis=0), np.concatenate(all_rgb, axis=0)


def write_colmap_points3d_bin(
    path: Path,
    xyz: np.ndarray,
    rgb: np.ndarray,
    tracks_per_point: list[list[tuple[int, int]]],
) -> None:
    if xyz.shape[0] != rgb.shape[0]:
        raise ValueError("points xyz/rgb size mismatch")
    if len(tracks_per_point) != xyz.shape[0]:
        raise ValueError("tracks_per_point length must match number of points")

    with path.open("wb") as f:
        f.write(struct.pack("<Q", int(xyz.shape[0])))
        for point_id, (pt, color, tracks) in enumerate(zip(xyz, rgb, tracks_per_point), start=1):
            f.write(struct.pack("<Q", point_id))
            f.write(struct.pack("<ddd", float(pt[0]), float(pt[1]), float(pt[2])))
            f.write(struct.pack("<BBB", int(color[0]), int(color[1]), int(color[2])))
            f.write(struct.pack("<d", 0.0))  # reprojection error placeholder
            f.write(struct.pack("<Q", len(tracks)))
            for image_id, point2d_idx in tracks:
                f.write(struct.pack("<ii", int(image_id), int(point2d_idx)))


def build_colmap_observations(
    points_xyz: np.ndarray,
    cameras: list[CameraPose],
    intrinsic: "o3d.camera.PinholeCameraIntrinsic",
) -> tuple[list[list[tuple[float, float, int]]], list[list[tuple[int, int]]]]:
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError("points_xyz must be Nx3")

    intrinsic_mat = np.asarray(intrinsic.intrinsic_matrix, dtype=np.float64)
    fx = float(intrinsic_mat[0, 0])
    fy = float(intrinsic_mat[1, 1])
    cx = float(intrinsic_mat[0, 2])
    cy = float(intrinsic_mat[1, 2])
    width = float(intrinsic.width)
    height = float(intrinsic.height)

    num_points = points_xyz.shape[0]
    tracks_per_point: list[list[tuple[int, int]]] = [[] for _ in range(num_points)]
    observations_per_image: list[list[tuple[float, float, int]]] = []

    for image_id, pose in enumerate(cameras, start=1):
        rotation = pose.w2c[:3, :3]
        translation = pose.w2c[:3, 3]
        cam_xyz = (rotation @ points_xyz.T).T + translation.reshape(1, 3)
        z = cam_xyz[:, 2]
        positive_z = z > 1e-6
        if not np.any(positive_z):
            observations_per_image.append([])
            continue

        u = fx * (cam_xyz[:, 0] / z) + cx
        v = fy * (cam_xyz[:, 1] / z) + cy
        in_view = positive_z & (u >= 0.0) & (u < width) & (v >= 0.0) & (v < height)
        visible_ids = np.where(in_view)[0]
        if visible_ids.size == 0:
            # Keep at least one correspondence per image for parser robustness.
            visible_ids = np.where(positive_z)[0]

        obs: list[tuple[float, float, int]] = []
        for point_idx in visible_ids.tolist():
            point2d_idx = len(obs)
            obs.append((float(u[point_idx]), float(v[point_idx]), int(point_idx + 1)))
            tracks_per_point[point_idx].append((image_id, point2d_idx))
        observations_per_image.append(obs)

    return observations_per_image, tracks_per_point


def write_colmap_sparse_model(
    sparse_dir: Path,
    intrinsic: "o3d.camera.PinholeCameraIntrinsic",
    cameras: list[CameraPose],
    image_names: list[str],
    points_xyz: np.ndarray,
    points_rgb: np.ndarray,
) -> None:
    sparse_dir.mkdir(parents=True, exist_ok=True)
    intrinsic_mat = np.asarray(intrinsic.intrinsic_matrix, dtype=np.float64)
    fx = float(intrinsic_mat[0, 0])
    fy = float(intrinsic_mat[1, 1])
    cx = float(intrinsic_mat[0, 2])
    cy = float(intrinsic_mat[1, 2])

    observations_per_image, tracks_per_point = build_colmap_observations(
        points_xyz=points_xyz,
        cameras=cameras,
        intrinsic=intrinsic,
    )

    write_colmap_cameras_bin(
        sparse_dir / "cameras.bin",
        width=intrinsic.width,
        height=intrinsic.height,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
    )
    write_colmap_images_bin(
        sparse_dir / "images.bin",
        cameras=cameras,
        image_names=image_names,
        observations_per_image=observations_per_image,
    )
    write_colmap_points3d_bin(
        sparse_dir / "points3D.bin",
        xyz=points_xyz,
        rgb=points_rgb,
        tracks_per_point=tracks_per_point,
    )


def draw_scene(geometries: list) -> None:
    o3d.visualization.draw_geometries(
        geometries,
        window_name="Random 3D Scene With Camera Frustums",
        width=1400,
        height=900,
        mesh_show_back_face=True,
    )


def _yaml_value(value):
    """Convert runtime values to portable safe-YAML types."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _yaml_value(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _yaml_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_yaml_value(item) for item in value]
    return value


def capture_cli_hyperparams(parser, args) -> dict:
    """Capture before resolving runtime paths or replacing argument values."""
    required = {action.dest for action in parser._actions if action.required}
    result = {
        name: {
            "value": _yaml_value(value),
            "is_default": name not in required and value == parser.get_default(name),
        }
        for name, value in vars(args).items()
    }
    result["seed"]["note"] = "Currently unused; camera sampling is deterministic."
    result["points_per_object"]["note"] = (
        "Deprecated and ignored; COLMAP determines the sparse point count.")
    return result


def save_hyperparams(
    args, cli_hyperparams, objects, bounds, center, object_radius,
    camera_radius, cameras, intrinsic, sparse_dir, scene_mesh_path,
) -> None:
    """Record the generation configuration before producing dataset assets."""
    def fixed(value):
        return {"value": value, "source": "fixed"}

    def derived(value):
        return {"value": value, "source": "derived"}

    render_option = o3d.visualization.RenderOption()
    configure_dataset_render_options(render_option)
    colmap_options = reconstruction_options(intrinsic, args.colmap_use_gpu)
    dynamic_options = {
        "ImageReader.camera_params", "SiftExtraction.use_gpu", "SiftMatching.use_gpu",
    }
    metadata = {
        "args": cli_hyperparams,
        "effective": {
            "mesh_path": derived(args.mesh_path.expanduser().resolve()),
            "output_dir": derived(args.output_dir.resolve()),
            "colmap_dir": derived(sparse_dir.resolve()),
            "scene_mesh_path": derived(scene_mesh_path.resolve()),
            "colmap_executable": derived(Path(args.colmap_executable).resolve()),
        },
        "scene": {
            "bounds_min": derived(bounds.min_bound),
            "bounds_max": derived(bounds.max_bound),
            "center": derived(center),
            "enclosing_radius": derived(object_radius),
            "scale_origin": fixed(MESH_SCALE_ORIGIN),
            "fallback_color": fixed(FALLBACK_MESH_COLOR),
            "fallback_color_applied": derived(objects[0].color is not None),
        },
        "camera": {
            "sampling": fixed("fibonacci_sphere"),
            "radius": derived(camera_radius),
            "target": derived(center),
            "world_up": fixed(WORLD_UP),
            "intrinsic_matrix": derived(intrinsic.intrinsic_matrix),
            "world_to_camera": derived({
                IMAGE_NAME_FORMAT.format(index=index): pose.w2c
                for index, pose in enumerate(cameras)
            }),
        },
        "render": {
            "backend": fixed("Open3D legacy Visualizer"),
            "background_color": fixed(render_option.background_color),
            "light_on": fixed(render_option.light_on),
            "mesh_show_back_face": fixed(render_option.mesh_show_back_face),
            "mesh_color_option": fixed(str(render_option.mesh_color_option)),
            "image_name_format": fixed(IMAGE_NAME_FORMAT),
            "write_depth": fixed(WRITE_DEPTH),
            "depth": {
                "scale": fixed(DEPTH_PNG_SCALE),
                "dtype": fixed("uint16"),
                "space": fixed("camera Z in scaled scene units"),
                "background": fixed(0),
                "valid_range": fixed([1, np.iinfo(np.uint16).max]),
                "encoding": fixed("round(depth * scale), then clamp to valid_range"),
                "max_scene_depth": derived(np.iinfo(np.uint16).max / DEPTH_PNG_SCALE),
            },
            "normal": {
                "space": fixed("camera"),
                "dtype": fixed("uint8"),
                "background": fixed(NORMAL_BACKGROUND),
                "encoding": fixed("round(clip(0.5 * (unit_normal + 1), 0, 1) * 255)"),
                "valid_mask": fixed("depth > 0 and finite normal length > 1e-8"),
            },
        },
        "mesh_processing": {
            "texture_max_size": fixed(TEXTURE_MAX_SIZE),
            "texture_crop_padding": fixed(TEXTURE_CROP_PADDING),
            "texture_resampling": fixed(TEXTURE_RESAMPLING),
            "texture_crop": fixed("UV-referenced pixels plus padding"),
            "texture_alpha": fixed("discard alpha channel from RGBA textures"),
            "texture_vertical_flip": fixed(True),
            "automatic_repair": fixed(False),
            "trimesh_process": fixed(False),
            "open3d_post_processing": fixed(False),
        },
        "colmap": {
            "stages": fixed(STAGES),
            "min_features": fixed(MIN_FEATURES),
            "min_matches": fixed(MIN_MATCHES),
            "options": {
                stage: {
                    name: (derived(value) if name in dynamic_options else fixed(value))
                    for name, value in options.items()
                }
                for stage, options in colmap_options.items()
            },
        },
    }
    path = args.output_dir / "hyperparams.yaml"
    with path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(_yaml_value(metadata), stream, sort_keys=False, allow_unicode=True)
    print(f"[Saved] Hyperparameters: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate RGB/depth/normal training data from exactly one mesh "
            "with optional uniform scaling."))
    parser.add_argument(
        "--mesh-path",
        type=Path,
        required=True,
        help=(
            "Exact source mesh to render. Its coordinates are preserved "
            "before applying --scale, and the source file is never modified. "
            "OBJ textures are loaded from referenced MTL files."))
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help=(
            "Uniform mesh scale applied about the source origin "
            "(default: 1.0)."))
    parser.add_argument("--num-cameras", type=int, default=80, help="Number of cameras to sample on the enclosing sphere.")
    parser.add_argument("--image-width", type=int, default=1280, help="Rendered image width.")
    parser.add_argument("--image-height", type=int, default=720, help="Rendered image height.")
    parser.add_argument("--fov-deg", type=float, default=60.0, help="Camera vertical field of view in degrees.")
    parser.add_argument("--camera-radius-scale", type=float, default=1.05, help="Extra multiplier applied to the enclosing sphere radius for camera placement.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("script/generated_scene"),
        help=(
            "Dataset root containing images/, depth/, normal/, scene mesh, "
            "and the default sparse/0 model."))
    parser.add_argument("--colmap-dir", type=Path, default=None, help="COLMAP sparse model output directory. Defaults to <output-dir>/sparse/0.")
    parser.add_argument("--scene-mesh-name", type=str, default="scene_mesh.ply",
                        help="Filename for the combined scene mesh saved in <output-dir>.")
    parser.add_argument("--points-per-object", type=int, default=None, help="Deprecated and ignored: COLMAP determines the sparse point count.")
    parser.add_argument("--colmap-executable", default="colmap", help="COLMAP executable path.")
    parser.add_argument("--colmap-use-gpu", type=int, choices=(0, 1), default=1, help="Use GPU for COLMAP extraction and matching (default: 1).")
    parser.add_argument("--skip-render", action="store_true", help="Skip image rendering and only visualize the scene.")
    args = parser.parse_args()
    cli_hyperparams = capture_cli_hyperparams(parser, args)
    if args.num_cameras <= 0:
        raise ValueError("--num-cameras must be positive.")
    if args.points_per_object is not None:
        print("[Deprecated] --points-per-object is ignored; COLMAP determines the sparse point count.")
    if not args.skip_render:
        if args.num_cameras < 2:
            raise ValueError("COLMAP requires --num-cameras >= 2.")
        args.colmap_executable = check_colmap(args.colmap_executable)
    if not math.isfinite(args.scale) or args.scale <= 0.0:
        raise ValueError("--scale must be finite and positive.")

    objects = [create_exact_mesh_object(args.mesh_path, scale=args.scale)]

    center, object_radius, bounds = compute_enclosing_sphere(objects)
    camera_radius = args.camera_radius_scale * object_radius
    cameras = sample_cameras(center=center, radius=camera_radius, num_cameras=args.num_cameras)
    intrinsic = make_camera_intrinsics(
        width=args.image_width,
        height=args.image_height,
        fov_deg=args.fov_deg,
    )

    scene_geometries = build_scene_geometries(
        objects=objects,
        center=center,
        radius=object_radius,
        cameras=cameras,
        width=args.image_width,
        height=args.image_height,
        fov_deg=args.fov_deg,
    )

    if not args.skip_render:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        scene_mesh_path = args.output_dir / args.scene_mesh_name
        sparse_dir = args.colmap_dir if args.colmap_dir is not None else (args.output_dir / "sparse" / "0")
        save_hyperparams(
            args, cli_hyperparams, objects, bounds, center, object_radius,
            camera_radius, cameras, intrinsic, sparse_dir, scene_mesh_path,
        )
        scene_mesh = build_combined_scene_mesh(objects)
        o3d.io.write_triangle_mesh(str(scene_mesh_path), scene_mesh, write_ascii=False)
        print(f"[Saved] Combined scene mesh: {scene_mesh_path}")

        # Dataset images must contain scene objects only. Coordinate frames,
        # camera frustums, and the enclosing sphere are debug geometries kept
        # exclusively in ``scene_geometries`` for the interactive viewer.
        render_geometries = [
            render_mesh
            for obj in objects
            for render_mesh in split_mesh_by_material_for_rendering(obj.mesh)
        ]
        image_names = render_images(
            geometries=render_geometries,
            cameras=cameras,
            intrinsic=intrinsic,
            output_dir=args.output_dir,
            write_depth=WRITE_DEPTH,
        )
        reconstruct_colmap(
            output_dir=args.output_dir,
            executable=args.colmap_executable,
            use_gpu=args.colmap_use_gpu,
            sparse_dir=sparse_dir,
            intrinsic=intrinsic,
            cameras=cameras,
            image_names=image_names,
        )

    draw_scene(scene_geometries)


if __name__ == "__main__":
    main()
