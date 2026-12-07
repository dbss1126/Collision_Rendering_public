#!/usr/bin/env python3
"""Fly a sequence of exported polynomial trajectories on a Crazyflie.

Reads the JSON written by ``script/crazyflie/export_crazyflie_trajectory.py``, uploads
every trajectory into the Crazyflie trajectory memory at once (one
high-level-commander trajectory id each), then takes off, flies to the start
of the first trajectory and runs the trajectories one after another before
landing. Ctrl+C lands the drone.

Absolute mode (default) needs a global position system (Lighthouse, mocap,
Loco) whose frame matches the exported coordinates. With ``--relative`` the
sequence is flown relative to the position after takeoff, so only a local
position estimate (e.g. Flow deck) is needed.

Examples:
    # check the file and print the flight plan without connecting
    python script/crazyflie/motion_commander_demo.py crazyflie_trajectory.json --dry-run

    # fly (default URI radio://0/80/2M/E7E7E7E7E7; override with --uri)
    python script/crazyflie/motion_commander_demo.py crazyflie_trajectory.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

PIECE_BYTES = 132  # 4 axes x 8 float coefficients + float duration
DEFAULT_MEMORY_BYTES = 4096


def load_sequence(path: Path) -> dict:
    sequence = json.loads(path.read_text())
    if sequence.get("format") != "crazyflie_poly4d_sequence":
        raise SystemExit(f"{path} is not a crazyflie_poly4d_sequence file")
    if sequence.get("version") != 1:
        raise SystemExit(f"unsupported sequence version {sequence.get('version')}")
    for traj in sequence["trajectories"]:
        for piece in traj["pieces"]:
            for axis in ("x", "y", "z", "yaw"):
                if len(piece[axis]) != 8:
                    raise SystemExit(f"trajectory {traj['id']}: {axis} needs 8 coefficients")
    return sequence


def poly_value(coeffs, t: float) -> float:
    return float(sum(c * t ** n for n, c in enumerate(coeffs)))


def piece_endpoints(traj: dict):
    first, last = traj["pieces"][0], traj["pieces"][-1]
    start = np.array([first[a][0] for a in ("x", "y", "z")])
    end = np.array([poly_value(last[a], last["duration"]) for a in ("x", "y", "z")])
    return start, end, first["yaw"][0]


def shifted(traj: dict, offset: np.ndarray) -> dict:
    """Copy of traj with offset subtracted from the constant terms."""
    pieces = []
    for piece in traj["pieces"]:
        piece = {k: list(v) if isinstance(v, list) else v for k, v in piece.items()}
        for axis, d in zip(("x", "y", "z"), offset):
            piece[axis][0] -= d
        pieces.append(piece)
    return {**traj, "pieces": pieces}


def build_plan(sequence: dict, args) -> list[tuple]:
    """List of (step, ...) tuples shared by the dry run and the real flight.

    Absolute mode: go_to targets are absolute positions. Relative mode: the
    hover point after takeoff is taken as the start of the first trajectory
    and go_to targets are displacements (flown with relative=True).
    """
    trajectories = sequence["trajectories"]
    start0 = piece_endpoints(trajectories[0])[0]
    height = args.takeoff_height if args.takeoff_height is not None else start0[2]

    plan = [("takeoff", height, args.takeoff_time)]
    position = start0 if args.relative else None
    for traj in trajectories:
        start, end, yaw = piece_endpoints(traj)
        if position is None:
            plan.append(("go_to", start, yaw, args.goto_time, False))
        else:
            dist = np.linalg.norm(start - position)
            if dist > args.goto_tolerance:
                goto_time = max(args.goto_time, dist / args.goto_speed)
                if args.relative:
                    plan.append(("go_to", start - position, 0.0, goto_time, True))
                else:
                    plan.append(("go_to", start, yaw, goto_time, False))
        plan.append(("trajectory", traj["id"], traj["duration"] * args.time_scale,
                     start, end))
        position = end
    plan.append(("land", args.land_time))
    return plan


def print_plan(sequence: dict, plan: list[tuple], args) -> None:
    n_pieces = sum(len(t["pieces"]) for t in sequence["trajectories"])
    if args.relative:
        print("positions below are in the exported frame; the first trajectory "
              "start is mapped to the hover point after takeoff")
    print(f"{len(sequence['trajectories'])} trajectories, {n_pieces} pieces "
          f"({n_pieces * PIECE_BYTES} of {DEFAULT_MEMORY_BYTES} bytes), "
          f"mode {'relative' if args.relative else 'absolute'}")
    total = 0.0
    for step in plan:
        if step[0] == "takeoff":
            print(f"  takeoff to z={step[1]:.3f} m in {step[2]:.1f} s")
            total += step[2]
        elif step[0] == "go_to":
            kind = "by" if step[4] else "to"
            print(f"  go_to {kind} {np.round(step[1], 3)} yaw={step[2]:.2f} "
                  f"in {step[3]:.1f} s")
            total += step[3]
        elif step[0] == "trajectory":
            print(f"  trajectory {step[1]}: {step[2]:.2f} s, "
                  f"{np.round(step[3], 3)} -> {np.round(step[4], 3)}")
            total += step[2] + args.pause
        else:
            print(f"  land in {step[1]:.1f} s")
            total += step[1]
    print(f"  estimated flight time {total:.1f} s")


def upload(cf, trajectories: list[dict]) -> None:
    """Upload all trajectories in one write and define one id per trajectory."""
    from cflib.crazyflie.mem import MemoryElement, Poly4D

    mems = cf.mem.get_mems(MemoryElement.TYPE_TRAJ)
    if not mems:
        raise RuntimeError("Crazyflie has no trajectory memory")
    mem = mems[0]
    pieces = [Poly4D(p["duration"], Poly4D.Poly(p["x"]), Poly4D.Poly(p["y"]),
                     Poly4D.Poly(p["z"]), Poly4D.Poly(p["yaw"]))
              for traj in trajectories for p in traj["pieces"]]
    capacity = getattr(mem, "size", 0) or DEFAULT_MEMORY_BYTES
    if len(pieces) * PIECE_BYTES > capacity:
        raise RuntimeError(f"{len(pieces)} pieces ({len(pieces) * PIECE_BYTES} B) "
                           f"exceed trajectory memory ({capacity} B)")
    mem.trajectory = pieces
    # Older cflib returns None, newer returns False on failure.
    if mem.write_data_sync() is False:
        raise RuntimeError("trajectory upload failed")

    first = 0
    for traj in trajectories:
        cf.high_level_commander.define_trajectory(
            traj["id"], first * PIECE_BYTES, len(traj["pieces"]))
        first += len(traj["pieces"])


def prepare(scf, args) -> None:
    cf = scf.cf
    # Firmware before 2023 needs the high-level commander enabled explicitly.
    try:
        cf.param.set_value("commander.enHighLevel", "1")
    except Exception:
        pass
    if not args.no_reset_estimator:
        from cflib.utils.reset_estimator import reset_estimator
        reset_estimator(scf)
    # Newer firmware/cflib require arming before motors spin.
    platform = getattr(cf, "platform", None)
    if platform is not None and hasattr(platform, "send_arming_request"):
        platform.send_arming_request(True)
        time.sleep(1.0)


def fly(cf, sequence: dict, plan: list[tuple], args) -> None:
    hlc = cf.high_level_commander
    try:
        for step in plan:
            if step[0] == "takeoff":
                _, height, duration = step
                print(f"takeoff to {height:.2f} m")
                hlc.takeoff(height, duration)
                time.sleep(duration + 0.5)
            elif step[0] == "go_to":
                _, target, yaw, duration, relative = step
                print(f"go_to {'by' if relative else 'to'} {np.round(target, 3)}")
                hlc.go_to(*target, yaw, duration, relative=relative)
                time.sleep(duration + 0.5)
            elif step[0] == "trajectory":
                _, traj_id, duration, _, _ = step
                print(f"trajectory {traj_id} ({duration:.2f} s)")
                hlc.start_trajectory(traj_id, time_scale=args.time_scale,
                                     relative=args.relative)
                # start_trajectory returns immediately; wait for it to finish.
                time.sleep(duration + args.pause)
            else:
                _, duration = step
                print("land")
                hlc.land(0.0, duration)
                time.sleep(duration + 0.5)
    except KeyboardInterrupt:
        print("interrupted, landing")
        hlc.land(0.0, args.land_time)
        time.sleep(args.land_time + 0.5)
    finally:
        hlc.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trajectory_json", type=Path,
                        help="output of script/crazyflie/export_crazyflie_trajectory.py")
    parser.add_argument("--uri", default="radio://0/80/2M/E7E7E7E7E7",
                        help="Crazyflie radio URI (default: %(default)s)")
    parser.add_argument("--relative", action="store_true",
                        help="fly relative to the position after takeoff")
    parser.add_argument("--takeoff-height", type=float, default=None,
                        help="default: z of the first trajectory start")
    parser.add_argument("--takeoff-time", type=float, default=2.0)
    parser.add_argument("--land-time", type=float, default=2.0)
    parser.add_argument("--goto-time", type=float, default=3.0,
                        help="minimum time of a go_to between trajectories [s]")
    parser.add_argument("--goto-speed", type=float, default=0.3,
                        help="go_to speed used to lengthen long transfers [m/s]")
    parser.add_argument("--goto-tolerance", type=float, default=0.02,
                        help="skip the go_to when already this close to a start [m]")
    parser.add_argument("--pause", type=float, default=0.5,
                        help="hover time after each trajectory [s]")
    parser.add_argument("--time-scale", type=float, default=1.0,
                        help=">1 flies slower, <1 faster")
    parser.add_argument("--no-reset-estimator", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the flight plan without connecting")
    args = parser.parse_args()

    sequence = load_sequence(args.trajectory_json)
    trajectories = sequence["trajectories"]
    if args.relative:
        # start_trajectory(relative=True) adds the current setpoint, so each
        # trajectory must start at its own origin.
        trajectories = [shifted(t, piece_endpoints(t)[0]) for t in trajectories]
    plan = build_plan(sequence, args)
    print_plan(sequence, plan, args)
    if args.dry_run:
        return

    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

    cflib.crtp.init_drivers()
    cache = Path(__file__).resolve().parent / ".cf_cache"
    with SyncCrazyflie(args.uri, cf=Crazyflie(rw_cache=str(cache))) as scf:
        upload(scf.cf, trajectories)
        prepare(scf, args)
        fly(scf.cf, sequence, plan, args)


if __name__ == "__main__":
    main()
