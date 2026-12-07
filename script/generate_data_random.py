import argparse
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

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
    from .colmap_reconstruction import check_colmap, reconstruct_colmap
else:
    from colmap_reconstruction import check_colmap, reconstruct_colmap


WORLD_UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)
DEPTH_PNG_SCALE = 1000.0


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


def create_random_spiky(rng: np.random.Generator) -> tuple["o3d.geometry.TriangleMesh", np.ndarray]:
    """Stellated icosphere: one pointed spike raised from every core face."""
    tip_radius = float(rng.uniform(0.5, 0.9))
    core_radius = tip_radius * float(rng.uniform(0.25, 0.45))
    core = o3d.geometry.TriangleMesh.create_icosahedron(radius=core_radius)
    # 0 subdivisions -> 20 spikes, 1 -> 80 thinner spikes.
    if int(rng.integers(0, 2)) == 1:
        core = core.subdivide_midpoint(number_of_iterations=1)

    vertices = np.asarray(core.vertices, dtype=np.float64)
    vertices = core_radius * vertices / np.linalg.norm(vertices, axis=1, keepdims=True)
    triangles = np.asarray(core.triangles, dtype=np.int64)

    centroids = vertices[triangles].mean(axis=1)
    directions = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)
    spike_lengths = tip_radius * rng.uniform(0.75, 1.0, size=(len(triangles), 1))
    apexes = directions * spike_lengths

    apex_ids = len(vertices) + np.arange(len(triangles))
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    spike_triangles = np.concatenate([
        np.stack([a, b, apex_ids], axis=1),
        np.stack([b, c, apex_ids], axis=1),
        np.stack([c, a, apex_ids], axis=1),
    ])

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.concatenate([vertices, apexes])),
        o3d.utility.Vector3iVector(spike_triangles))
    return mesh, np.full(3, 2.0 * float(spike_lengths.max()), dtype=np.float64)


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
    shape = rng.choice(["box", "cone", "sphere", "spiky"])
    if shape == "box":
        mesh, size = create_random_box(rng)
    elif shape == "cone":
        mesh, size = create_random_cone(rng)
    elif shape == "spiky":
        mesh, size = create_random_spiky(rng)
    else:
        mesh, size = create_random_sphere(rng)

    mesh = apply_random_vertex_texture(mesh, rng)

    if shape != "sphere":
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        mesh.rotate(axis_angle_rotation(axis, angle), center=(0.0, 0.0, 0.0))

    center = rng.uniform(-0.35 * world_extent, 0.35 * world_extent, size=3)
    # center = [0,0,0]
    mesh.translate(center)
    mesh.compute_vertex_normals()
    return SceneObject(
        mesh=mesh,
        shape=shape,
        color=None,
        center=center,
        size=size)


def trimesh_to_o3d(tri_mesh: "trimesh.Trimesh") -> "o3d.geometry.TriangleMesh":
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

    return mesh


def repair_watertight_trimesh(
    tri_mesh: "trimesh.Trimesh",
) -> Optional["trimesh.Trimesh"]:
    """Repair common topology defects without accepting an open result."""
    if tri_mesh.is_watertight:
        return tri_mesh

    # First preserve texture seams and distinct imported normals.
    repaired = tri_mesh.copy()
    repaired.process(validate=True)
    repaired.remove_unreferenced_vertices()
    trimesh.repair.fill_holes(repaired)
    trimesh.repair.fix_normals(repaired, multibody=True)
    if repaired.is_watertight:
        return repaired

    # Some GLBs duplicate otherwise identical vertices at texture/normal seams.
    # Merge those seams only when the less invasive repair was insufficient.
    repaired = tri_mesh.copy()
    repaired.process(validate=True, merge_tex=True, merge_norm=True)
    repaired.remove_unreferenced_vertices()
    trimesh.repair.fill_holes(repaired)
    trimesh.repair.fix_normals(repaired, multibody=True)
    if repaired.is_watertight:
        return repaired
    return None


def load_trimesh_as_o3d(
    mesh_path: Path,
) -> Optional["o3d.geometry.TriangleMesh"]:
    loaded = trimesh.load(mesh_path, force="scene")
    if isinstance(loaded, trimesh.Scene):
        tri_mesh = loaded.to_mesh()
    else:
        tri_mesh = loaded
    if not isinstance(tri_mesh, trimesh.Trimesh) or tri_mesh.vertices.shape[0] == 0:
        raise ValueError(f"Failed to load a valid mesh from {mesh_path}")
    if not tri_mesh.is_watertight:
        original_faces = len(tri_mesh.faces)
        original_vertices = len(tri_mesh.vertices)
        repaired = repair_watertight_trimesh(tri_mesh)
        if repaired is None:
            print(
                f"[Mesh][SKIP] {mesh_path}: automatic watertight repair failed "
                f"(faces={original_faces:,}, vertices={original_vertices:,})."
            )
            return None
        tri_mesh = repaired
        print(
            f"[Mesh][FIX] {mesh_path}: repaired to a watertight mesh "
            f"(faces={original_faces:,}->{len(tri_mesh.faces):,}, "
            f"vertices={original_vertices:,}->{len(tri_mesh.vertices):,})."
        )
    return trimesh_to_o3d(tri_mesh)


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

    combined = o3d.geometry.TriangleMesh()
    for obj in objects:
        combined += obj.mesh
    combined.compute_vertex_normals()
    geometries.append(combined)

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
) -> list[str]:
    image_dir = output_dir / "images"
    depth_dir = output_dir / "depth"
    normal_dir = output_dir / "normal"
    for directory in (image_dir, depth_dir, normal_dir):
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
        image_name = f"camera_{idx:03d}.png"
        image_path = image_dir / image_name
        vis.capture_screen_image(str(image_path), do_render=True)
        depth_float = np.asarray(
            # Open3D's screen-image capture does not reliably refresh the
            # depth buffer exposed by capture_depth_float_buffer. Request an
            # explicit render so each camera receives its own depth and mask.
            vis.capture_depth_float_buffer(do_render=True),
            dtype=np.float32,
        ).copy()
        depth_png, frame_overflow_count = encode_metric_depth_png(depth_float)
        overflow_count += frame_overflow_count
        write_png(depth_dir / image_name, depth_png)

        render_option.background_color = np.zeros(3, dtype=np.float64)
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
    if overflow_count:
        print(
            "[Render][WARN] clamped "
            f"{overflow_count:,} depth pixels beyond "
            f"{np.iinfo(np.uint16).max / DEPTH_PNG_SCALE:.3f} scene units."
        )
    print(
        f"[Saved] RGB images: {image_dir} ({len(image_names):,})\n"
        f"[Saved] Depth images: {depth_dir} ({len(image_names):,}, "
        f"uint16 scale={DEPTH_PNG_SCALE:g})\n"
        f"[Saved] Camera-space normal images: {normal_dir} "
        f"({len(image_names):,})"
    )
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a random 3D scene and sample cameras on an enclosing sphere.")
    parser.add_argument("--num-objects", type=int, default=30, help="Number of random primitive objects to spawn.")
    parser.add_argument("--num-imported-meshes", type=int, default=0, help="Number of .glb meshes to import from script/mesh.")
    parser.add_argument("--mesh-dir", type=Path, default=Path("script/mesh"), help="Directory containing mesh_0001.glb ... mesh_0050.glb.")
    parser.add_argument("--num-cameras", type=int, default=80, help="Number of cameras to sample on the enclosing sphere.")
    parser.add_argument("--world-extent", type=float, default=6.0, help="Approximate extent of the random placement region.")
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
    if args.num_objects <= 0:
        raise ValueError("--num-objects must be positive.")
    if args.num_imported_meshes < 0:
        raise ValueError("--num-imported-meshes must be >= 0.")
    if args.num_cameras <= 0:
        raise ValueError("--num-cameras must be positive.")
    if args.points_per_object is not None:
        print("[Deprecated] --points-per-object is ignored; COLMAP determines the sparse point count.")
    if not args.skip_render:
        if args.num_cameras < 2:
            raise ValueError("COLMAP requires --num-cameras >= 2.")
        args.colmap_executable = check_colmap(args.colmap_executable)

    rng = np.random.default_rng(args.seed)
    objects = [create_random_object(rng, args.world_extent) for _ in range(args.num_objects)]

    mesh_candidates = sorted(args.mesh_dir.glob("mesh_*.glb"))
    if args.num_imported_meshes > 0 and not mesh_candidates:
        raise FileNotFoundError(f"No .glb files found in {args.mesh_dir}")

    imported_mesh_count = 0
    eligible_mesh_paths = mesh_candidates.copy()
    while (
        imported_mesh_count < args.num_imported_meshes
        and eligible_mesh_paths
    ):
        selected_path = Path(rng.choice(eligible_mesh_paths))
        imported_object = create_imported_mesh_object(
            rng, args.world_extent, selected_path)
        if imported_object is None:
            eligible_mesh_paths.remove(selected_path)
            continue
        objects.append(imported_object)
        imported_mesh_count += 1

    if imported_mesh_count < args.num_imported_meshes:
        print(
            "[Mesh][WARN] requested "
            f"{args.num_imported_meshes} imported objects, but only created "
            f"{imported_mesh_count}; all {len(mesh_candidates)} candidate meshes "
            "failed automatic watertight repair."
        )

    center, object_radius, _ = compute_enclosing_sphere(objects)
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
        scene_mesh = build_combined_scene_mesh(objects)
        scene_mesh_path = args.output_dir / args.scene_mesh_name
        o3d.io.write_triangle_mesh(str(scene_mesh_path), scene_mesh, write_ascii=False)
        print(f"[Saved] Combined scene mesh: {scene_mesh_path}")

        # Dataset images must contain scene objects only. Coordinate frames,
        # camera frustums, and the enclosing sphere are debug geometries kept
        # exclusively in ``scene_geometries`` for the interactive viewer.
        render_geometries = [obj.mesh for obj in objects]
        image_names = render_images(
            geometries=render_geometries,
            cameras=cameras,
            intrinsic=intrinsic,
            output_dir=args.output_dir,
        )
        sparse_dir = args.colmap_dir if args.colmap_dir is not None else (args.output_dir / "sparse" / "0")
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
