import numpy as np
from dataclasses import dataclass


def explin(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x > 1.1, x, np.exp(0.909090909091 * x - 0.904689820196))


exp_linear_11_np = explin


@dataclass(frozen=True)
class AngularBin:
    center_dir: np.ndarray
    delta: float

    def __post_init__(self):
        center = np.asarray(self.center_dir, dtype=np.float64).reshape(3)
        norm = np.linalg.norm(center)
        if norm <= 0.0:
            raise ValueError("AngularBin.center_dir must be nonzero")
        object.__setattr__(self, "center_dir", center / norm)
        object.__setattr__(self, "delta", float(self.delta))


@dataclass(frozen=True)
class DenseVoxelGrid:
    corner_values: np.ndarray
    origin: np.ndarray
    voxel_size: np.ndarray

    def __post_init__(self):
        values = np.asarray(self.corner_values, dtype=np.float64)
        if values.ndim != 3 or min(values.shape) < 2:
            raise ValueError("corner_values must have shape (nx+1, ny+1, nz+1)")
        origin = np.asarray(self.origin, dtype=np.float64).reshape(3)
        voxel_size = np.asarray(self.voxel_size, dtype=np.float64).reshape(3)
        if np.any(voxel_size <= 0):
            raise ValueError("voxel_size must be positive in every dimension")
        object.__setattr__(self, "corner_values", values)
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "voxel_size", voxel_size)

    @property
    def shape(self):
        return tuple(int(v - 1) for v in self.corner_values.shape)

    @property
    def bounds_min(self):
        return self.origin

    @property
    def bounds_max(self):
        return self.origin + self.voxel_size * np.asarray(self.shape, dtype=np.float64)

    def voxel_min(self, idx):
        return self.origin + self.voxel_size * np.asarray(idx, dtype=np.float64)

    def voxel_max(self, idx):
        return self.voxel_min(idx) + self.voxel_size

    def voxel_center(self, idx):
        return self.voxel_min(idx) + 0.5 * self.voxel_size

    def voxel_corners(self, idx):
        i, j, k = idx
        return self.corner_values[i:i + 2, j:j + 2, k:k + 2]

    def iter_indices(self):
        nx, ny, nz = self.shape
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    yield (i, j, k)


def voxel_lipschitz_trilinear(V, voxel_size):
    V = np.asarray(V, dtype=np.float64).reshape(2, 2, 2)
    voxel_size = np.asarray(voxel_size, dtype=np.float64).reshape(3)
    if np.any(voxel_size <= 0):
        raise ValueError("voxel_size must be positive in every dimension")

    max_sq = 0.0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                dx = (V[1, b, c] - V[0, b, c]) / voxel_size[0]
                dy = (V[a, 1, c] - V[a, 0, c]) / voxel_size[1]
                dz = (V[a, b, 1] - V[a, b, 0]) / voxel_size[2]
                max_sq = max(max_sq, dx * dx + dy * dy + dz * dz)
    return float(np.sqrt(max_sq))


def trilinear_ray_segment_lipschitz_bound(V, voxel_min, voxel_size, x_in, x_out, K):
    V = np.asarray(V, dtype=np.float64).reshape(2, 2, 2)
    voxel_min = np.asarray(voxel_min, dtype=np.float64).reshape(3)
    voxel_size = np.asarray(voxel_size, dtype=np.float64).reshape(3)
    x_in = np.asarray(x_in, dtype=np.float64).reshape(3)
    x_out = np.asarray(x_out, dtype=np.float64).reshape(3)
    K = int(K)
    if K < 1:
        raise ValueError("K must be >= 1")
    if np.any(voxel_size <= 0):
        raise ValueError("voxel_size must be positive in every dimension")

    ell = float(np.linalg.norm(x_out - x_in))
    if ell <= 0.0:
        return {
            "tau_hat": 0.0,
            "L_v_ray": 0.0,
            "tau_upper": 0.0,
            "alpha_upper": 0.0,
            "coeffs": np.zeros(4, dtype=np.float64),
        }

    q0 = (x_in - voxel_min) / voxel_size
    q1 = (x_out - voxel_min) / voxel_size - q0
    x0, y0, z0 = q0
    x1, y1, z1 = q1

    A0 = V[0, 0, 0]
    Ax = V[1, 0, 0] - V[0, 0, 0]
    Ay = V[0, 1, 0] - V[0, 0, 0]
    Az = V[0, 0, 1] - V[0, 0, 0]
    Axy = V[1, 1, 0] - V[1, 0, 0] - V[0, 1, 0] + V[0, 0, 0]
    Axz = V[1, 0, 1] - V[1, 0, 0] - V[0, 0, 1] + V[0, 0, 0]
    Ayz = V[0, 1, 1] - V[0, 1, 0] - V[0, 0, 1] + V[0, 0, 0]
    Axyz = (
        V[1, 1, 1] - V[1, 1, 0] - V[1, 0, 1] - V[0, 1, 1]
        + V[1, 0, 0] + V[0, 1, 0] + V[0, 0, 1] - V[0, 0, 0])

    xy = np.array([x0 * y0, x0 * y1 + x1 * y0, x1 * y1], dtype=np.float64)
    xz = np.array([x0 * z0, x0 * z1 + x1 * z0, x1 * z1], dtype=np.float64)
    yz = np.array([y0 * z0, y0 * z1 + y1 * z0, y1 * z1], dtype=np.float64)
    coeffs = np.zeros(4, dtype=np.float64)
    coeffs[0] += A0
    coeffs[:2] += Ax * np.array([x0, x1])
    coeffs[:2] += Ay * np.array([y0, y1])
    coeffs[:2] += Az * np.array([z0, z1])
    coeffs[:3] += Axy * xy
    coeffs[:3] += Axz * xz
    coeffs[:3] += Ayz * yz
    coeffs[0] += Axyz * xy[0] * z0
    coeffs[1] += Axyz * (xy[0] * z1 + xy[1] * z0)
    coeffs[2] += Axyz * (xy[1] * z1 + xy[2] * z0)
    coeffs[3] += Axyz * xy[2] * z1

    c0, c1, c2, c3 = coeffs
    candidates = [0.0, 1.0]
    if abs(c3) > 1e-12:
        t_star = -c2 / (3.0 * c3)
        if 0.0 <= t_star <= 1.0:
            candidates.append(float(t_star))
    q_vals = [c1 + 2.0 * c2 * t + 3.0 * c3 * t * t for t in candidates]
    L_v_ray = float(max(abs(v) for v in q_vals) / ell)

    t = (np.arange(K, dtype=np.float64) + 0.5) / K
    p = c0 + c1 * t + c2 * t * t + c3 * t * t * t
    tau_hat = float((ell / K) * np.sum(exp_linear_11_np(p)))
    tau_upper = float(tau_hat + L_v_ray * ell * ell / (2.0 * K))
    alpha_upper = float(1.0 - np.exp(-tau_upper))
    return {
        "tau_hat": tau_hat,
        "L_v_ray": L_v_ray,
        "tau_upper": tau_upper,
        "alpha_upper": alpha_upper,
        "coeffs": coeffs,
    }


def ray_segment_lipschitz_trilinear(V, voxel_min, voxel_size, x_in, x_out):
    return trilinear_ray_segment_lipschitz_bound(
        V, voxel_min, voxel_size, x_in, x_out, K=1)["L_v_ray"]


def _ray_aabb_interval(origin, direction, box_min, box_max, t0=0.0, t1=np.inf):
    t_min = float(t0)
    t_max = float(t1)
    for axis in range(3):
        if abs(direction[axis]) < 1e-14:
            if origin[axis] < box_min[axis] or origin[axis] > box_max[axis]:
                return None
            continue
        inv_d = 1.0 / direction[axis]
        ta = (box_min[axis] - origin[axis]) * inv_d
        tb = (box_max[axis] - origin[axis]) * inv_d
        if ta > tb:
            ta, tb = tb, ta
        t_min = max(t_min, ta)
        t_max = min(t_max, tb)
        if t_min > t_max:
            return None
    return t_min, t_max


def _normalize_ray(ray):
    if isinstance(ray, dict):
        origin = np.asarray(ray.get("origin", np.zeros(3)), dtype=np.float64).reshape(3)
        direction = np.asarray(ray["direction"], dtype=np.float64).reshape(3)
        radius = float(ray["radius"])
    elif len(ray) == 2:
        origin = np.zeros(3, dtype=np.float64)
        direction = np.asarray(ray[0], dtype=np.float64).reshape(3)
        radius = float(ray[1])
    elif len(ray) == 3:
        origin = np.asarray(ray[0], dtype=np.float64).reshape(3)
        direction = np.asarray(ray[1], dtype=np.float64).reshape(3)
        radius = float(ray[2])
    else:
        raise ValueError("ray must be dict, (direction, radius), or (origin, direction, radius)")
    norm = np.linalg.norm(direction)
    if norm <= 0.0:
        raise ValueError("ray direction must be nonzero")
    if radius < 0.0:
        raise ValueError("ray radius must be nonnegative")
    return origin, direction / norm, radius


def ray_voxel_segments(ray, voxel_grid):
    origin, direction, radius = _normalize_ray(ray)
    segments = []
    for idx in voxel_grid.iter_indices():
        interval = _ray_aabb_interval(
            origin,
            direction,
            voxel_grid.voxel_min(idx),
            voxel_grid.voxel_max(idx),
            0.0,
            radius)
        if interval is None:
            continue
        a, b = interval
        if b <= a:
            continue
        x_in = origin + a * direction
        x_out = origin + b * direction
        segments.append((idx, x_in, x_out, b - a))
    segments.sort(key=lambda item: np.linalg.norm(item[1] - origin))
    return segments


def center_ray_tau_upper(ray, voxel_grid, K_per_segment):
    K = int(K_per_segment)
    if K < 1:
        raise ValueError("K_per_segment must be >= 1")
    tau_hat = 0.0
    eps_rad = 0.0
    for idx, x_in, x_out, ell in ray_voxel_segments(ray, voxel_grid):
        V = voxel_grid.voxel_corners(idx)
        out = trilinear_ray_segment_lipschitz_bound(
            V, voxel_grid.voxel_min(idx), voxel_grid.voxel_size, x_in, x_out, K)
        tau_hat += out["tau_hat"]
        eps_rad += out["L_v_ray"] * ell * ell / (2.0 * K)
    return float(tau_hat), float(eps_rad), float(tau_hat + eps_rad)


def precompute_voxel_lipschitz(voxel_grid):
    out = {}
    for idx in voxel_grid.iter_indices():
        out[idx] = voxel_lipschitz_trilinear(
            voxel_grid.voxel_corners(idx),
            voxel_grid.voxel_size)
    return out


def _as_angular_bin(A_j, delta=None):
    if isinstance(A_j, AngularBin):
        return A_j
    if isinstance(A_j, dict):
        return AngularBin(A_j["center_dir"], A_j.get("delta", delta))
    if delta is None:
        raise ValueError("delta must be provided when A_j is a direction")
    return AngularBin(A_j, delta)


def frustum_intersecting_voxels(A_j, r0, r1, voxel_grid):
    angular_bin = _as_angular_bin(A_j)
    center_dir = angular_bin.center_dir
    delta = angular_bin.delta
    r0 = float(r0)
    r1 = float(r1)
    if r1 < r0:
        raise ValueError("r1 must be >= r0")

    hits = set()
    half_diag = 0.5 * float(np.linalg.norm(voxel_grid.voxel_size))
    for idx in voxel_grid.iter_indices():
        c = voxel_grid.voxel_center(idx)
        c_norm = float(np.linalg.norm(c))
        if c_norm + half_diag < r0 or max(c_norm - half_diag, 0.0) > r1:
            continue
        if c_norm <= half_diag:
            hits.add(idx)
            continue
        cos_angle = float(np.clip(np.dot(c / c_norm, center_dir), -1.0, 1.0))
        center_angle = float(np.arccos(cos_angle))
        angular_inflation = float(np.arcsin(min(1.0, half_diag / c_norm)))
        if center_angle <= delta + angular_inflation:
            hits.add(idx)
    return hits


def local_angular_error_bound(A_j, delta_j, radial_edges, voxel_grid, voxel_L_values):
    angular_bin = _as_angular_bin(A_j, delta_j)
    radial_edges = np.asarray(radial_edges, dtype=np.float64)
    if radial_edges.ndim != 1 or len(radial_edges) < 2:
        raise ValueError("radial_edges must be a 1D array with length >= 2")
    eps = 0.0
    for r0, r1 in zip(radial_edges[:-1], radial_edges[1:]):
        voxels = frustum_intersecting_voxels(angular_bin, r0, r1, voxel_grid)
        G = max((float(voxel_L_values[idx]) for idx in voxels), default=0.0)
        eps += G * (float(r1) * float(r1) - float(r0) * float(r0)) * 0.5
    return float(2.0 * np.sin(0.5 * angular_bin.delta) * eps)


def angular_bin_upper_bound(A_j, ray, voxel_grid, K_per_segment, radial_edges, voxel_L_values):
    tau_hat, eps_rad, tau_center_upper = center_ray_tau_upper(
        ray, voxel_grid, K_per_segment)
    angular_bin = _as_angular_bin(A_j)
    eps_ang = local_angular_error_bound(
        angular_bin, angular_bin.delta, radial_edges, voxel_grid, voxel_L_values)
    return {
        "U": float(tau_center_upper + eps_ang),
        "tau_hat": tau_hat,
        "eps_rad": eps_rad,
        "eps_ang": eps_ang,
        "tau_center_upper": tau_center_upper,
    }


def sphere_max_upper_bound(angular_bins, radius, voxel_grid, K_per_segment, radial_edges=None):
    radius = float(radius)
    if radial_edges is None:
        radial_edges = np.linspace(0.0, radius, max(2, int(K_per_segment) + 1))
    voxel_L_values = precompute_voxel_lipschitz(voxel_grid)
    U_per_bin = []
    for A_j in angular_bins:
        angular_bin = _as_angular_bin(A_j)
        ray = (np.zeros(3), angular_bin.center_dir, radius)
        U_per_bin.append(angular_bin_upper_bound(
            angular_bin,
            ray,
            voxel_grid,
            K_per_segment,
            radial_edges,
            voxel_L_values))
    tau_max_upper = max((entry["U"] for entry in U_per_bin), default=0.0)
    alpha_max_upper = float(1.0 - np.exp(-tau_max_upper))
    return float(tau_max_upper), alpha_max_upper, U_per_bin
