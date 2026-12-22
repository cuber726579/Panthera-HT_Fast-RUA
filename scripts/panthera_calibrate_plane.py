#!/usr/bin/env python3
"""Interactive 4-point 3D writing-plane calibration for Panthera-HT (horizontal, tilted, or vertical board).

Uses 250 Hz pure gravity+friction compensation teach mode so the operator can hand-guide the pen tip
to 4 corners of the writing zone (Bottom-Left, Bottom-Right, Top-Left, Top-Right).
Fits ``WritingPlaneConfig(p0, u_hat, v_hat, n_hat)`` via SVD and merges ONLY ``writing_plane`` into
``harness/config/panthera.local.json`` without touching calibrated ``cameras`` or ``calibration_review``.

Usage:
  Dry-run verification (no hardware motion):
    python scripts/panthera_calibrate_plane.py --dry-run

  Live teach-mode calibration on Panthera-HT (keep one hand near E-stop):
    python scripts/panthera_calibrate_plane.py --robot-config harness/config/panthera.local.json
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
    fit_3d_writing_plane,
    load_panthera_config,
)
from rua_harness.real.panthera.daemon import HARDWARE_LOCK_PATH, PantheraRTRunner  # noqa: E402
from rua_harness.real.panthera.kinematics import PantheraKinematics  # noqa: E402

POINT_PROMPTS = [
    ("BL", "Bottom-Left corner of the writing zone"),
    ("BR", "Bottom-Right corner (+u writing direction from BL)"),
    ("TL", "Top-Left corner (+v upward direction from BL)"),
    ("TR", "Top-Right corner (check planarity & board size)"),
]


def _verify_plane_reachability(
    plane: WritingPlaneConfig,
    kin: PantheraKinematics,
    q_seed: np.ndarray,
    pen_tip_offset_m: float,
) -> dict[str, object]:
    r_tcp = plane.pen_rotation()
    half_u = 0.4 * plane.width_m
    half_v = 0.4 * plane.height_m
    test_uv = [
        (0.0, 0.0),
        (-half_u, -half_v),
        (half_u, -half_v),
        (-half_u, half_v),
        (half_u, half_v),
    ]
    ok_count = 0
    min_sigma = float("inf")
    for u, v in test_uv:
        t = np.eye(4, dtype=float)
        t[:3, :3] = r_tcp
        t[:3, 3] = plane.to_world(u, v, 0.0)
        rep = kin.check_ik_reachability(q_seed, t, tool_offset_m=pen_tip_offset_m)
        if rep.ok:
            ok_count += 1
            min_sigma = min(min_sigma, rep.min_sigma)
    return {
        "reachable": f"{ok_count}/{len(test_uv)}",
        "min_sigma": round(min_sigma, 5) if ok_count else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--robot-config",
        type=Path,
        default=REPO_ROOT / "harness/config/panthera.local.json",
    )
    ap.add_argument(
        "--pen-tip-offset-m",
        type=float,
        default=None,
        help="Override axial pen tip offset along gripper_center_link +X (meters)",
    )
    ap.add_argument("--dry-run", action="store_true", help="Fit a synthetic tabletop plane and check IK without hardware")
    ap.add_argument("--no-save", action="store_true", help="Print fitted plane without writing panthera.local.json")
    args = ap.parse_args(argv)

    cfg = load_panthera_config(args.robot_config)
    tip_offset = cfg.pen_tip_offset_m if args.pen_tip_offset_m is None else float(args.pen_tip_offset_m)
    kin = PantheraKinematics(
        cfg.urdf_path,
        flange_link=cfg.flange_link,
        tcp_link=cfg.tcp_link,
        t_tcp_link_offset=cfg.t_tcp_link_offset,
        pen_tip_offset_m=tip_offset,
        joint_limits=cfg.follower_yaml["robot"]["joint_limits"],
    )

    if args.dry_run:
        z0 = float(cfg.table_guard.get("table_z_m", 0.02)) + 0.03
        # Synthetic 16x12 cm horizontal board centered at (0.34, 0.0, z0)
        pts = np.array(
            [
                [0.28, 0.08, z0],   # BL
                [0.28, -0.08, z0],  # BR (+u = -y)
                [0.40, 0.08, z0],   # TL (+v = +x)
                [0.40, -0.08, z0],  # TR
            ],
            dtype=float,
        )
        plane, rms_m = fit_3d_writing_plane(pts)
        q_seed = np.array([0.0, 1.43, 1.38, -1.31, 0.0, 0.0])
        reach = _verify_plane_reachability(plane, kin, q_seed, tip_offset)
        print("[DRY-RUN] Fitted 3D writing plane:")
        print(json.dumps({"writing_plane": plane.to_dict(), "rms_residual_mm": round(rms_m * 1000.0, 3), **reach}, indent=2))
        return 0

    lock_f = HARDWARE_LOCK_PATH.open("w")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock_f.close()
        raise RuntimeError(f"Hardware lock {HARDWARE_LOCK_PATH} is held by another process.") from exc

    runner = PantheraRTRunner(cfg, rate_hz=250.0)
    runner.start()
    captured: list[np.ndarray] = []
    q_last = np.array(cfg.home_joints_rad, dtype=float)
    try:
        print("=== Panthera-HT 4-Point 3D Writing Plane Calibration ===", flush=True)
        print("Enabling 250 Hz gravity+friction teach mode. Support the arm gently while guiding the pen tip.", flush=True)
        runner.set_teach_mode(True)
        for tag, desc in POINT_PROMPTS:
            input(f"[{tag}] Touch pen tip lightly to {desc}, then press ENTER...")
            snap = runner.snapshot_raw()
            q = np.asarray(snap["q"], dtype=float)
            q_last = q
            fk = kin.forward_kinematics(q, tool_offset_m=tip_offset)
            p_tip = fk.t_base_tcp[:3, 3].copy()
            captured.append(p_tip)
            print(f"    Recorded {tag}: [{p_tip[0]:.4f}, {p_tip[1]:.4f}, {p_tip[2]:.4f}] m", flush=True)

        runner.set_teach_mode(False)
        plane, rms_m = fit_3d_writing_plane(captured)
        reach = _verify_plane_reachability(plane, kin, q_last, tip_offset)
        print("\nFitted 3D writing_plane:")
        print(json.dumps({"writing_plane": plane.to_dict(), "rms_residual_mm": round(rms_m * 1000.0, 3), **reach}, indent=2))
        if rms_m > 0.005:
            print(f"WARNING: RMS residual {rms_m*1000:.2f} mm > 5 mm — verify board flatness and pen rigidity.")

        if not args.no_save:
            raw = json.loads(args.robot_config.read_text(encoding="utf-8"))
            raw["writing_plane"] = plane.to_dict()
            tmp = args.robot_config.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp.replace(args.robot_config)
            print(f"Saved writing_plane into {args.robot_config} (cameras & calibration_review preserved).")
        return 0
    finally:
        runner.close(brake_on_exit=True, park_first=True)
        try:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        finally:
            lock_f.close()


if __name__ == "__main__":
    raise SystemExit(main())
