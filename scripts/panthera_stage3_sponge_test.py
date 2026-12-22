#!/usr/bin/env python3
"""Stage 3 non-VLM 250 Hz anisotropic Cartesian impedance writing test (sponge / soft-tip first!).

Executes the 4 canonical Stage 3 strokes (horizontal cross, vertical cross, closed square, and
single-stroke '4') on the calibrated 3D ``writing_plane`` using 250 Hz impedance + gravity/friction
compensation, then smoothly retracts and parks.

Usage:
  Dry-run preflight (zero motor torque, validates 6-DoF IK + impedance wrench math):
    python scripts/panthera_stage3_sponge_test.py --dry-run

  Supervised live sponge/marker test (requires approved calibration or --allow-unapproved-calibration):
    python scripts/panthera_stage3_sponge_test.py --allow-motion --normal-force-n 1.5
"""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_SRC = REPO_ROOT / "harness" / "src"
if str(HARNESS_SRC) not in sys.path:
    sys.path.insert(0, str(HARNESS_SRC))

from rua_harness.real.panthera.config import (  # noqa: E402
    WritingPlaneConfig,
    load_panthera_config,
)
from rua_harness.real.panthera.controller import (  # noqa: E402
    PantheraController,
    RawPantheraState,
)
from rua_harness.real.panthera.daemon import HARDWARE_LOCK_PATH  # noqa: E402
from rua_harness.real.panthera.strokes import (  # noqa: E402
    stage3_sponge_test_strokes,
    text_to_strokes_2d,
)


class _OfflineSeedReader:
    def __init__(self, q_seed: np.ndarray):
        self._q = np.asarray(q_seed, dtype=float)

    def read_state(self) -> RawPantheraState:
        return RawPantheraState(
            q=self._q.copy(),
            dq=np.zeros(6, dtype=float),
            tau=np.zeros(6, dtype=float),
            gripper_pos_rad=0.4,
        )

    def close(self) -> None:
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--robot-config",
        type=Path,
        default=REPO_ROOT / "harness/config/panthera.local.json",
    )
    ap.add_argument("--size-m", type=float, default=0.05, help="Pattern size in meters (default: 0.05)")
    ap.add_argument("--text", default=None, help="Optional text string instead of default cross+square+'4'")
    ap.add_argument("--normal-force-n", type=float, default=1.2, help="Board pressing force F_n in Newtons (default: 1.2)")
    ap.add_argument("--mode", choices=("mit_compliant", "torque_impedance"), default=None, help="Writing control mode (default: mit_compliant)")
    ap.add_argument("--gripper-torque", type=float, default=None, help="Clamp gripper torque in Nm before writing (default: config 1.5 Nm)")
    ap.add_argument("--no-clamp", action="store_true", help="Skip active gripper close command before writing")
    ap.add_argument("--tilt-deg", type=float, default=None, help="Pen tilt angle from surface normal (default: plane tilt)")
    ap.add_argument("--write-speed", type=float, default=0.04, help="Stroke writing speed m/s (default: 0.04)")
    ap.add_argument("--dry-run", action="store_true", help="Validate IK reachability & bounds without moving the arm")
    ap.add_argument("--offline", action="store_true", help="With --dry-run, use nominal seed instead of querying motors")
    ap.add_argument("--allow-motion", action="store_true", help="Execute live 250 Hz impedance strokes on physical arm")
    ap.add_argument("--allow-unapproved-calibration", action="store_true")
    args = ap.parse_args(argv)

    if not args.dry_run and not args.allow_motion:
        ap.error("Pass --dry-run (safe preflight) or --allow-motion (supervised physical execution).")

    cfg = load_panthera_config(args.robot_config)
    plane = cfg.writing_plane
    if plane is None:
        # Fallback nominal tabletop plane for dry-run inspection only
        z0 = float(cfg.table_guard.get("table_z_m", 0.02)) + 0.03
        plane = WritingPlaneConfig.from_dict(
            {
                "p0": [0.34, 0.0, z0],
                "u_hat": [0.0, -1.0, 0.0],
                "v_hat": [1.0, 0.0, 0.0],
                "n_hat": [0.0, 0.0, 1.0],
                "width_m": 0.16,
                "height_m": 0.12,
                "default_tilt_deg": 12.0,
            }
        )
        assert plane is not None
        if args.allow_motion:
            raise RuntimeError(
                f"writing_plane is not calibrated in {args.robot_config}. "
                "Run scripts/panthera_calibrate_plane.py first!"
            )

    if args.text:
        text_norm = args.text.replace("\\n", "\n")
        raw_strokes = text_to_strokes_2d(text_norm, origin_uv=(0.0, 0.0), char_height_m=args.size_m)
        all_u = [pt[0] for st in raw_strokes for pt in st]
        all_v = [pt[1] for st in raw_strokes for pt in st]
        if all_u and all_v:
            cu = 0.5 * (min(all_u) + max(all_u))
            cv = 0.5 * (min(all_v) + max(all_v))
            strokes_uv = [[(round(u - cu, 5), round(v - cv, 5)) for u, v in st] for st in raw_strokes]
            print(
                f"Centered text {args.text!r}: span={(max(all_u)-min(all_u))*100:.1f} x "
                f"{(max(all_v)-min(all_v))*100:.1f} cm around plane center (0, 0)",
                flush=True,
            )
        else:
            strokes_uv = raw_strokes
    else:
        strokes_uv = stage3_sponge_test_strokes(args.size_m)

    if args.dry_run:
        lock_f = None
        reader = None
        if args.offline:
            reader = _OfflineSeedReader(np.array([0.0, 1.43, 1.38, -1.31, 0.0, 0.0]))
        else:
            lock_f = HARDWARE_LOCK_PATH.open("w")
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        ctrl = PantheraController(cfg, allow_motion=False, state_reader=reader)
        try:
            rep = ctrl.write_strokes(
                strokes_uv,
                plane=plane,
                normal_force_n=args.normal_force_n,
                tilt_deg=args.tilt_deg,
                write_speed_m_s=args.write_speed,
                dry_run=True,
            )
            print("[DRY-RUN] Stage 3 impedance writing preflight OK:")
            print(json.dumps(rep, indent=2))
            return 0
        finally:
            ctrl.close()
            if lock_f is not None:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
                lock_f.close()

    lock_f = HARDWARE_LOCK_PATH.open("w")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock_f.close()
        raise RuntimeError(f"Hardware lock {HARDWARE_LOCK_PATH} is held by another process.") from exc

    ctrl = PantheraController(
        cfg,
        allow_motion=True,
        allow_unapproved_calibration=args.allow_unapproved_calibration,
    )
    try:
        print("=== Stage 3 Live 250 Hz Anisotropic Impedance Writing Test ===", flush=True)
        if not args.no_clamp:
            clamp_tq = cfg.gripper.default_max_torque_nm if args.gripper_torque is None else float(args.gripper_torque)
            print(f"Clamping gripper firmly (max_torque={clamp_tq:.2f} Nm)...", flush=True)
            ctrl.set_gripper(0.0, max_torque_nm=clamp_tq)
        print(f"Pattern: {args.text or 'cross + square + 4'} ({len(strokes_uv)} strokes), F_n={args.normal_force_n:.2f} N", flush=True)
        rep = ctrl.write_strokes(
            strokes_uv,
            plane=plane,
            normal_force_n=args.normal_force_n,
            tilt_deg=args.tilt_deg,
            write_speed_m_s=args.write_speed,
            mode=args.mode,
            dry_run=False,
        )
        print(json.dumps(rep, indent=2))
        return 0
    finally:
        ctrl.close()
        try:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        finally:
            lock_f.close()


if __name__ == "__main__":
    raise SystemExit(main())
