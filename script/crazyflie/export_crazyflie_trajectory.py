#!/usr/bin/env python3
"""Export a planned path as Crazyflie 7th-order piecewise polynomials.

Reads a ``planning_result.json`` (``final_trajectory`` waypoints) and fits
it with continuous 7th-order polynomial pieces that start and end at rest.
All pieces form one Crazyflie trajectory, flown by
``script/crazyflie/motion_commander_demo.py``.

Piece count:
    --pieces N        exactly N pieces, least-squares fitted to all planned
                      waypoints, continuous up to --continuity (default 4,
                      snap) at every joint
    --single-piece    same as --pieces 1
    (default)         minimum-snap through a subset of the waypoints (C6
                      joints), as few pieces as keep the fit within
                      --max-deviation, at most --max-pieces

Output (``-o``, JSON, schema ``crazyflie_poly4d_sequence`` v1)::

    {"format": "crazyflie_poly4d_sequence", "version": 1,
     "total_pieces": N, "total_duration": T,
     "trajectories": [
        {"id": 1, "name": ..., "source": ..., "duration": ...,
         "start": [x, y, z], "end": [x, y, z],
         "pieces": [{"duration": T,
                     "x": [c0..c7], "y": [...], "z": [...], "yaw": [...]}, ...]}]}

Coefficients are ascending powers of the piece-local time in seconds, the
same layout as cflib's ``Poly4D`` and the Crazyflie ``poly4d`` memory.
Optional extra outputs: ``--csv`` (uav_trajectories / Crazyswarm CSV) and
``--python-output`` (cflib ``Poly4D`` code).

Example:
    python script/crazyflie/export_crazyflie_trajectory.py \
        ../dataset/test/realworld_test_refine/planning_result.json \
        --pieces 8 --duration 12
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ORDER = 7
NCOEF = ORDER + 1
# Crazyflie trajectory memory is 4 KiB and each poly4d piece is 132 bytes.
CF_MAX_PIECES = 31


def parse_axis_map(spec: str) -> np.ndarray:
    """'x,-z,y' -> 3x3 matrix M so that p_cf = M @ p_planner."""
    names = {"x": 0, "y": 1, "z": 2}
    rows = [s.strip().lower() for s in spec.split(",")]
    if len(rows) != 3:
        raise ValueError(f"--axis-map needs three entries, got {spec!r}")
    mat = np.zeros((3, 3))
    for i, entry in enumerate(rows):
        sign = -1.0 if entry.startswith("-") else 1.0
        axis = entry.lstrip("+-")
        if axis not in names:
            raise ValueError(f"bad axis {entry!r} in --axis-map")
        mat[i, names[axis]] = sign
    if abs(abs(np.linalg.det(mat)) - 1.0) > 1e-9:
        raise ValueError(f"--axis-map {spec!r} is not a permutation")
    return mat


def rdp(points: np.ndarray, tol: float, max_seg: float) -> np.ndarray:
    """Ramer-Douglas-Peucker simplification; returns kept indices.

    Segments longer than max_seg are split at their middle point so long
    pieces do not overshoot when the neighbouring pieces are short.
    """
    keep = np.zeros(len(points), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo < 2:
            continue
        dist = point_segment_distance(points[lo + 1:hi], points[lo], points[hi])
        idx = int(np.argmax(dist))
        if dist[idx] > tol or np.linalg.norm(points[hi] - points[lo]) > max_seg:
            mid = lo + 1 + idx if dist[idx] > tol else (lo + hi) // 2
            keep[mid] = True
            stack.extend([(lo, mid), (mid, hi)])
    return np.flatnonzero(keep)


def point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-18:
        return np.linalg.norm(p - a, axis=-1)
    t = np.clip((p - a) @ ab / denom, 0.0, 1.0)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def distance_to_polyline(samples: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    best = np.full(len(samples), np.inf)
    for a, b in zip(polyline[:-1], polyline[1:]):
        best = np.minimum(best, point_segment_distance(samples, a, b))
    return best


def path_deviation(samples: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Symmetric (Hausdorff-style) distance between the fitted curve and the
    planned path, so both straying and corner cutting are caught."""
    return np.r_[distance_to_polyline(samples, path),
                 distance_to_polyline(path, samples)]


def deriv_row(t: float, k: int) -> np.ndarray:
    """Row r such that r @ coeffs = d^k/dt^k sum_n c_n t^n."""
    row = np.zeros(NCOEF)
    for n in range(k, NCOEF):
        row[n] = math.factorial(n) / math.factorial(n - k) * t ** (n - k)
    return row


def min_snap(waypoints: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """Rest-to-rest minimum-snap fit through waypoints.

    Returns coeffs of shape (num_pieces, dims, 8), ascending powers.
    Constraints: positions at both ends of every piece, zero vel/acc/jerk at
    the start and end, and continuity of derivatives 1..6 at interior knots.
    That is exactly 8 * num_pieces equations, whose solution is the
    unconstrained minimum-snap optimum.
    """
    n_pieces = len(durations)
    dims = waypoints.shape[1]
    size = NCOEF * n_pieces
    A = np.zeros((size, size))
    b = np.zeros((size, dims))
    r = 0

    def block(i):
        return slice(NCOEF * i, NCOEF * (i + 1))

    for i, T in enumerate(durations):
        A[r, block(i)] = deriv_row(0.0, 0)
        b[r] = waypoints[i]
        r += 1
        A[r, block(i)] = deriv_row(T, 0)
        b[r] = waypoints[i + 1]
        r += 1
    for k in (1, 2, 3):
        A[r, block(0)] = deriv_row(0.0, k)
        r += 1
        A[r, block(n_pieces - 1)] = deriv_row(durations[-1], k)
        r += 1
    for i in range(n_pieces - 1):
        for k in range(1, ORDER):
            A[r, block(i)] = deriv_row(durations[i], k)
            A[r, block(i + 1)] = -deriv_row(0.0, k)
            r += 1
    assert r == size
    coeffs = np.linalg.solve(A, b)
    return coeffs.reshape(n_pieces, NCOEF, dims).transpose(0, 2, 1)


def evaluate(coeffs: np.ndarray, durations: np.ndarray, k: int, dt: float):
    """Sample derivative k of the piecewise polynomial; returns (N, dims)."""
    out = []
    for c, T in zip(coeffs, durations):
        ts = np.arange(0.0, T, dt)
        rows = np.stack([deriv_row(t, k) for t in ts])
        out.append(rows @ c.T)
    out.append((deriv_row(durations[-1], k) @ coeffs[-1].T)[None])
    return np.concatenate(out)


def allocate_durations(waypoints: np.ndarray, v: float, a: float) -> np.ndarray:
    lengths = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
    # Trapezoidal-profile time per segment, with extra time for the
    # accelerating first and decelerating last segment.
    t = np.where(lengths > v * v / a, lengths / v + v / a,
                 2.0 * np.sqrt(np.maximum(lengths, 1e-9) / a))
    t[0] *= 1.5
    t[-1] *= 1.5
    return np.maximum(t, 0.05)


def snap_cost(h: np.ndarray) -> np.ndarray:
    """Block-diagonal Q with c^T Q c = integral of squared 4th derivative
    (w.r.t. tau) over all pieces, for coefficients in piece-local w = u / h."""
    a = np.array([math.factorial(n) / math.factorial(n - 4) if n >= 4 else 0.0
                  for n in range(NCOEF)])
    q = np.zeros((NCOEF, NCOEF))
    for i in range(4, NCOEF):
        for j in range(4, NCOEF):
            q[i, j] = a[i] * a[j] / (i + j - 7)
    Q = np.zeros((NCOEF * len(h),) * 2)
    for i, hi in enumerate(h):
        Q[NCOEF * i:NCOEF * (i + 1), NCOEF * i:NCOEF * (i + 1)] = q / hi**7
    return Q


def fit_spline(path: np.ndarray, n_pieces: int, max_vel, max_acc, dt,
               rest_derivs=2, continuity=4, duration=None, smooth=1e-3):
    """Least-squares fit of n_pieces continuous 7th-order pieces to the
    whole dense path.

    Hard constraints: endpoint position and derivatives 1..rest_derivs
    (rest-to-rest), and continuity of derivatives 0..continuity at every
    joint. The remaining freedom minimises the squared distance to all path
    points plus ``smooth`` times the snap integral (scaled to the problem
    size), which keeps pieces with few points from fitting planner noise.

    Each path point gets a fixed time from its arc-length fraction through a
    min-jerk profile (slow at the ends), in a normalised time tau in [0, 1]
    with knots at equal arc length; each piece uses its own local time
    scaled to [0, 1] for conditioning. The result is then scaled to
    ``duration`` if given, else to the shortest duration satisfying the
    limits.
    """
    if 2 * (1 + rest_derivs) > NCOEF:
        raise ValueError("too many endpoint constraints for 7th-order pieces")
    if not 0 <= continuity < ORDER:
        raise ValueError(f"continuity must be 0..{ORDER - 1}")
    dims = path.shape[1]
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    s = arc / arc[-1]
    grid = np.linspace(0.0, 1.0, 4001)
    profile = 10 * grid**3 - 15 * grid**4 + 6 * grid**5
    tau = np.interp(s, profile, grid)
    knots = np.interp(np.linspace(0.0, 1.0, n_pieces + 1), s, tau)
    h = np.diff(knots)
    size = NCOEF * n_pieces

    def row(i, w, k):
        """Derivative k (w.r.t. tau) of piece i at local fraction w."""
        r = np.zeros(size)
        r[NCOEF * i:NCOEF * (i + 1)] = deriv_row(w, k) / h[i] ** k
        return r

    def rows_at(ts):
        idx = np.clip(np.searchsorted(knots, ts, "right") - 1, 0, n_pieces - 1)
        return np.stack([row(i, (t - knots[i]) / h[i], 0) for t, i in zip(ts, idx)])

    C, d = [], []
    for k in range(rest_derivs + 1):
        C += [row(0, 0.0, k), row(n_pieces - 1, 1.0, k)]
        d += [path[0] if k == 0 else np.zeros(dims), path[-1] if k == 0 else np.zeros(dims)]
    for i in range(n_pieces - 1):
        for k in range(continuity + 1):
            C.append(row(i, 1.0, k) - row(i + 1, 0.0, k))
            d.append(np.zeros(dims))
    C, d = np.array(C), np.array(d)

    # Constraints C c = d  <=>  c = c0 + N z with N spanning null(C).
    c0 = np.linalg.lstsq(C, d, rcond=None)[0]
    _, sv, vt = np.linalg.svd(C)
    rank = int((sv > sv[0] * 1e-12).sum())
    null = vt[rank:].T
    Q = snap_cost(h)
    evals, evecs = np.linalg.eigh(Q)
    L = (evecs * np.sqrt(np.clip(evals, 0.0, None))).T  # Q = L^T L
    V = rows_at(tau)
    # Relative weight: data and snap terms of equal magnitude at smooth = 1.
    lam = smooth * np.trace(V.T @ V) / max(np.trace(Q), 1e-300)
    A = np.vstack([V @ null, math.sqrt(lam) * L @ null])
    b = np.vstack([path - V @ c0, -math.sqrt(lam) * L @ c0])
    c = c0 + null @ np.linalg.lstsq(A, b, rcond=None)[0]

    # Back to tau-local coefficients, then to seconds: p(t) = q(t / T).
    coeffs = c.reshape(n_pieces, NCOEF, dims).transpose(0, 2, 1)
    coeffs = coeffs / h[:, None, None] ** np.arange(NCOEF)
    vel = np.linalg.norm(evaluate(coeffs, h, 1, 1e-3), axis=1).max()
    acc = np.linalg.norm(evaluate(coeffs, h, 2, 1e-3), axis=1).max()
    T = duration or max(vel / max_vel, math.sqrt(acc / max_acc), dt)
    return coeffs / T ** np.arange(NCOEF), h * T, vel / T, acc / T**2


def fit(waypoints, max_vel, max_acc, dt, duration=None):
    durations = allocate_durations(waypoints, max_vel, max_acc)
    if duration:
        # Keep the relative time allocation, stretch it to the requested end time.
        durations = durations * (duration / durations.sum())
        coeffs = min_snap(waypoints, durations)
        vel = np.linalg.norm(evaluate(coeffs, durations, 1, dt), axis=1).max()
        acc = np.linalg.norm(evaluate(coeffs, durations, 2, dt), axis=1).max()
        return coeffs, durations, vel, acc
    for _ in range(50):
        coeffs = min_snap(waypoints, durations)
        vel = np.linalg.norm(evaluate(coeffs, durations, 1, dt), axis=1).max()
        acc = np.linalg.norm(evaluate(coeffs, durations, 2, dt), axis=1).max()
        # Scaling time by s scales velocity by 1/s and acceleration by 1/s^2.
        scale = max(vel / max_vel, math.sqrt(acc / max_acc))
        if scale <= 1.0 + 1e-3:
            return coeffs, durations, vel, acc
        durations = durations * scale * 1.02
    raise RuntimeError("could not satisfy velocity/acceleration limits")


def format_coeffs(c) -> str:
    return ", ".join("0" if abs(v) < 1e-12 else f"{v:.9g}" for v in c)


def format_cflib(trajectories: list[dict]) -> str:
    """Trajectories as cflib Poly4D constructor code (list of piece lists)."""
    lines = ["trajectories = []", ""]
    for traj in trajectories:
        lines += [f"# trajectory {traj['id']}: {traj['name']} "
                  f"({traj['duration']:.3f} s)", "trajectory = []", ""]
        for i, piece in enumerate(traj["pieces"]):
            lines.append(f"# piece {i}")
            for name in ("x", "y", "z", "yaw"):
                lines += [f"{name} = Poly4D.Poly([",
                          f"    {format_coeffs(piece[name])}",
                          "])"]
            lines += [f"trajectory.append(Poly4D({piece['duration']:.9g}, x, y, z, yaw))",
                      ""]
        lines += ["trajectories.append(trajectory)", ""]
    return "\n".join(lines)


def write_csv(path: Path, traj: dict) -> None:
    header = ["Duration"] + [f"{ax}^{n}" for ax in ("x", "y", "z", "yaw")
                             for n in range(NCOEF)]
    with path.open("w") as f:
        f.write(",".join(header) + "\n")
        for piece in traj["pieces"]:
            row = [piece["duration"], *piece["x"], *piece["y"], *piece["z"], *piece["yaw"]]
            f.write(",".join(f"{v:.9g}" for v in row) + "\n")


def load_path(planning_result: Path, args) -> np.ndarray:
    result = json.loads(planning_result.read_text())
    if result.get("status") != "success":
        raise SystemExit(f"{planning_result}: planning status is "
                         f"{result.get('status')!r}, not exporting")
    path = np.asarray(result["final_trajectory"], dtype=float)
    path = path[np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-6]]
    if len(path) < 2:
        raise SystemExit(f"{planning_result}: fewer than two distinct waypoints")
    path = (parse_axis_map(args.axis_map) @ path.T).T * args.scale
    return path + np.asarray(args.offset)


def fit_path(path: np.ndarray, args, duration, max_pieces):
    """Fit one trajectory; returns (coeffs, durations, vel, acc, samples,
    deviation, kept waypoint count)."""
    # Tighten the simplification until the fit stays near the planned path,
    # within the piece budget; keep the closest fit if none satisfies both.
    best = None
    tol = args.simplify_tol
    for _ in range(30):
        keep = rdp(path, tol, args.max_segment)
        if len(keep) - 1 <= max_pieces:
            coeffs, durations, vel, acc = fit(path[keep], args.max_vel, args.max_acc,
                                             args.dt, duration)
            samples = evaluate(coeffs, durations, 0, args.dt)
            deviation = path_deviation(samples, path)
            if best is None or deviation.max() < best[5].max():
                best = (coeffs, durations, vel, acc, samples, deviation, len(keep))
            if deviation.max() <= args.max_deviation:
                break
        tol *= 0.75
    if best is None:
        raise SystemExit("cannot fit within --max-pieces; raise --max-segment")
    return best


def fit_n_pieces(path: np.ndarray, n_pieces: int, args, duration):
    """Exactly n_pieces continuous pieces, least-squares fitted to the path."""
    coeffs, durations, vel, acc = fit_spline(
        path, n_pieces, args.max_vel, args.max_acc, args.dt,
        args.rest_derivs, args.continuity, duration,
        smooth=(0.0 if n_pieces == 1 else 1e-3) if args.smooth is None else args.smooth)
    samples = evaluate(coeffs, durations, 0, args.dt)
    return (coeffs, durations, vel, acc, samples, path_deviation(samples, path),
            len(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("planning_result", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="output JSON (default: <input dir>/crazyflie_trajectory.json)")
    parser.add_argument("--pieces", type=int, default=None,
                        help="exact number of continuous 7th-order pieces, "
                             "least-squares fitted to all planned waypoints")
    parser.add_argument("--continuity", type=int, default=4, choices=range(0, ORDER),
                        metavar="{0..6}",
                        help="--pieces: derivatives kept continuous at joints "
                             "(4 = up to snap; 6 can become unstable for many pieces)")
    parser.add_argument("--duration", type=float, default=None,
                        help="total running time t_end [s]; overrides the time chosen "
                             "from --max-vel/--max-acc (limits are then only checked)")
    parser.add_argument("--max-vel", type=float, default=0.5, help="m/s")
    parser.add_argument("--max-acc", type=float, default=1.0, help="m/s^2")
    parser.add_argument("--simplify-tol", type=float, default=0.02,
                        help="initial RDP tolerance in metres (shrunk until the fit "
                             "is within --max-deviation)")
    parser.add_argument("--max-deviation", type=float, default=0.03,
                        help="allowed distance [m] of the polynomial from the planned path")
    parser.add_argument("--max-segment", type=float, default=0.3,
                        help="maximum straight-line length [m] of one piece")
    parser.add_argument("--smooth", type=float, default=None,
                        help="--pieces: snap penalty relative to the fit error "
                             "(default 1e-3, 0 for one piece); higher = smoother and "
                             "shorter, lower = closer to the planned path")
    parser.add_argument("--single-piece", action="store_true",
                        help="one 7th-order polynomial for the whole path (= --pieces 1)")
    parser.add_argument("--rest-derivs", type=int, default=2, choices=(1, 2, 3),
                        help="--pieces: endpoint derivatives forced to zero "
                             "(1=vel, 2=+acc, 3=+jerk; more = fewer DOF for the shape)")
    parser.add_argument("--max-pieces", type=int, default=CF_MAX_PIECES,
                        help="upper bound on pieces when --pieces is not given "
                             "(Crazyflie memory holds 31)")
    parser.add_argument("--axis-map", default="x,y,z",
                        help="planner->Crazyflie axes, e.g. 'x,-z,y' for a y-up scene")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="metric scale applied to planner coordinates")
    parser.add_argument("--offset", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                        help="translation added after axis map/scale (Crazyflie frame)")
    parser.add_argument("--relative", action="store_true",
                        help="shift so the trajectory starts at the origin")
    parser.add_argument("--yaw", type=float, default=0.0, help="constant yaw [rad]")
    parser.add_argument("--dt", type=float, default=0.01,
                        help="sampling step for limit/deviation checks [s]")
    parser.add_argument("--csv", type=Path, default=None,
                        help="also write a Crazyswarm / uav_trajectories CSV")
    parser.add_argument("--python-output", type=Path, default=None,
                        help="also write cflib Poly4D code to this file")
    args = parser.parse_args()

    if args.single_piece:
        if args.pieces not in (None, 1):
            raise SystemExit("use either --pieces or --single-piece")
        args.pieces = 1
    if args.pieces is not None and not 1 <= args.pieces <= CF_MAX_PIECES:
        raise SystemExit(f"--pieces must be 1..{CF_MAX_PIECES} (Crazyflie memory)")

    src = args.planning_result
    path = load_path(src, args)
    if args.relative:
        path = path - path[0]

    if args.pieces is not None:
        fitted = fit_n_pieces(path, args.pieces, args, args.duration)
    else:
        fitted = fit_path(path, args, args.duration, args.max_pieces)
    coeffs, durations, vel, acc, samples, deviation, kept = fitted

    print(f"{src}")
    if args.pieces is not None:
        print(f"  {len(durations)} pieces least-squares fitted to {len(path)} waypoints "
              f"(C{args.continuity} joints), {durations.sum():.2f} s")
    else:
        print(f"  waypoints {len(path)} -> {kept} kept, {len(durations)} pieces "
              f"through them, {durations.sum():.2f} s")
    print(f"  piece durations [s]: {np.round(durations, 3).tolist()}")
    print(f"  max |vel| {vel:.3f} m/s, |acc| {acc:.3f} m/s^2, "
          f"deviation {deviation.max():.3f} m")
    print(f"  start {np.round(samples[0], 4)} -> end {np.round(samples[-1], 4)}")
    if vel > args.max_vel * 1.001 or acc > args.max_acc * 1.001:
        print(f"  WARNING: exceeds --max-vel {args.max_vel} / --max-acc {args.max_acc}")
    if deviation.max() > args.max_deviation:
        print(f"  WARNING: deviation exceeds --max-deviation {args.max_deviation} m")

    yaw = [args.yaw] + [0.0] * ORDER
    trajectories = [{
        "id": 1,
        "name": src.parent.name or src.stem,
        "source": str(src.resolve()),
        "duration": float(durations.sum()),
        "start": samples[0].tolist(),
        "end": samples[-1].tolist(),
        "max_velocity": float(vel),
        "max_acceleration": float(acc),
        "max_deviation": float(deviation.max()),
        "pieces": [{"duration": float(T),
                    "x": c[0].tolist(), "y": c[1].tolist(), "z": c[2].tolist(),
                    "yaw": list(yaw)}
                   for c, T in zip(coeffs, durations)],
    }]

    total_pieces = sum(len(t["pieces"]) for t in trajectories)
    if total_pieces > CF_MAX_PIECES:
        print(f"WARNING: {total_pieces} pieces exceed the Crazyflie trajectory "
              f"memory ({CF_MAX_PIECES})")
    sequence = {
        "format": "crazyflie_poly4d_sequence",
        "version": 1,
        "polynomial_order": ORDER,
        "coefficient_order": "ascending powers of piece-local time [s]",
        "frame": {"axis_map": args.axis_map, "scale": args.scale,
                  "offset": list(args.offset), "relative": args.relative},
        "total_pieces": total_pieces,
        "total_duration": float(sum(t["duration"] for t in trajectories)),
        "trajectories": trajectories,
    }
    output = args.output or src.parent / "crazyflie_trajectory.json"
    output.write_text(json.dumps(sequence, indent=2) + "\n")
    print(f"wrote {output} ({total_pieces} pieces, {sequence['total_duration']:.2f} s)")
    if args.csv:
        write_csv(args.csv, trajectories[0])
        print(f"wrote {args.csv}")
    if args.python_output:
        args.python_output.write_text(format_cflib(trajectories))
        print(f"wrote {args.python_output}")


if __name__ == "__main__":
    main()
