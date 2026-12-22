"""One-command deterministic Panthera-HT writing runner (zero VLM / zero camera needed).

Supports two effortless modes:
1. Default ``--teach-origin`` (recommended for immediate bring-up):
   Enters zero-stiffness gravity-compensation drag mode so you can hand-drag the pen tip to touch
   the paper at your desired starting point, press Enter, and watch Panthera immediately write!
   Keeping the hand-dragged wrist orientation fixed makes stroke depth 100% invariant to how far
   the pen sticks out of the gripper.
2. Explicit ``--origin x,y,z``:
   Moves to ``(x, y, z)`` at tilted writing posture (``pitch=82 deg``, ``yaw=0``, ``roll=0``)
   using ``pen_tip_offset_m`` and executes the strokes.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Sequence

import numpy as np

from ...benches.pose import rotation_of, shown_angles
from .config import HARNESS_ROOT, load_panthera_config
from .controller import PantheraController, fit_writing_plane
from .strokes import plan_box_strokes, plan_text_strokes


def _parse_xyz(raw: str) -> np.ndarray:
    parts = [float(v.strip()) for v in raw.split(",")]
    if len(parts) != 3:
        raise ValueError("Expected 'x,y,z' in meters, e.g. '0.35,0.0,0.02'")
    return np.asarray(parts, dtype=float)


def execute_stroke_waypoints(
    controller: PantheraController,
    waypoints: Sequence[tuple[Sequence[float], bool]],
    write_rotation: np.ndarray,
    *,
    write_speed_m_s: float = 0.05,
    travel_speed_m_s: float = 0.10,
) -> int:
    """Execute ``[(xyz, is_pen_down), ...]`` waypoints at fixed ``write_rotation``."""
    pose = np.eye(4, dtype=float)
    pose[:3, :3] = np.asarray(write_rotation, dtype=float)
    executed = 0
    for idx, (xyz, is_pen_down) in enumerate(waypoints, start=1):
        pose[:3, 3] = np.asarray(xyz, dtype=float)
        spd = write_speed_m_s if is_pen_down else travel_speed_m_s
        state_tag = "PEN_DOWN" if is_pen_down else "PEN_UP  "
        print(
            f"  [{idx:03d}/{len(waypoints):03d}] {state_tag} -> "
            f"({pose[0,3]:.4f}, {pose[1,3]:.4f}, {pose[2,3]:.4f}) m @ {spd:.2f} m/s",
            flush=True,
        )
        controller.move_tcp(pose, speed_m_s=spd)
        executed += 1
    return executed


def main(argv: list[str] | None = None, *, controller: PantheraController | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Direct Panthera-HT writing script (250 Hz gravity-comp + QP-IK, no VLM required)"
    )
    ap.add_argument(
        "--robot-config",
        type=Path,
        default=HARNESS_ROOT / "config/panthera.local.json",
        help="Panthera JSON config (falls back to panthera.example.json automatically if local doesn't exist)",
    )
    ap.add_argument("--text", default="HI 123", help="Text to write (e.g. 'HI 123' or '你好 123')")
    ap.add_argument("--draw-box", action="store_true", help="Also draw an 8 cm calibration square first")
    ap.add_argument("--box-side-m", type=float, default=0.08, help="Side length of calibration square (m)")
    ap.add_argument("--char-height", type=float, default=0.035, help="Character height in meters (default 0.035)")
    ap.add_argument("--speed", type=float, default=0.05, help="Pen-down writing speed in m/s (default 0.05)")
    ap.add_argument("--travel-speed", type=float, default=0.10, help="Pen-up travel speed in m/s (default 0.10)")
    ap.add_argument("--z-lift", type=float, default=0.015, help="Pen-up lift height in meters (default 0.015)")
    ap.add_argument("--z-press", type=float, default=-0.001, help="Pen-down press offset in meters (default -0.001)")
    ap.add_argument(
        "--grip-pen",
        action="store_true",
        help="Open gripper first, wait for Enter while you insert a marker, then close gripper",
    )
    ap.add_argument(
        "--origin",
        help="Explicit paper origin 'x,y,z' in meters (omit to use interactive gravity-comp hand-drag --teach-origin)",
    )
    ap.add_argument("--pitch", type=float, default=82.0, help="Writing pitch deg when --origin is used (82 = 8 deg tilt)")
    ap.add_argument("--yaw", type=float, default=0.0, help="Writing yaw deg when --origin is used")
    ap.add_argument("--roll", type=float, default=0.0, help="Writing roll deg when --origin is used")
    ap.add_argument("--dry-run", action="store_true", help="Plan and print stroke waypoints without connecting hardware")
    args = ap.parse_args(argv)

    cfg_path = args.robot_config
    if not cfg_path.exists():
        cfg_path = HARNESS_ROOT / "config/panthera.example.json"
    robot_cfg = load_panthera_config(cfg_path)

    if args.dry_run:
        origin = _parse_xyz(args.origin) if args.origin else np.array([0.35, 0.06, 0.02])
        wps: list[tuple[list[float], bool]] = []
        if args.draw_box:
            wps.extend(plan_box_strokes(origin, side_m=args.box_side_m, z_lift_m=args.z_lift, z_press_m=args.z_press))
        wps.extend(
            plan_text_strokes(
                args.text,
                origin,
                char_height_m=args.char_height,
                z_lift_m=args.z_lift,
                z_press_m=args.z_press,
            )
        )
        print(f"[DRY-RUN] Planned {len(wps)} waypoints for text={args.text!r} at origin={origin.tolist()}")
        for i, (pt, down) in enumerate(wps[:12], 1):
            print(f"  {i:02d}: {'DOWN' if down else 'UP  '} {pt}")
        return 0

    own_ctrl = controller is None
    ctrl = controller or PantheraController(robot_cfg, allow_motion=True)
    try:
        if args.grip_pen:
            print("\n[装笔模式] 正在张开夹爪...", flush=True)
            ctrl.set_gripper(1.0)
            input("请将白板笔/记号笔放入夹爪指间（笔尖朝外伸出约 5~7 cm），扶稳后按 Enter 闭合夹爪...")
            ctrl.set_gripper(0.0)
            time.sleep(0.4)
            print("✓ 夹爪已闭合握笔。", flush=True)

        plane_abc: tuple[float, float, float] | None = None
        if args.origin:
            ctrl.set_tool_offset(robot_cfg.pen_tip_offset_m)
            origin_xyz = _parse_xyz(args.origin)
            write_rot = rotation_of(args.pitch, args.yaw, args.roll)
        else:
            # Keep tool_offset_m = 0 and lock the exact hand-dragged wrist rotation so physical pen-nib
            # deltas match TCP deltas 1:1 regardless of how far the pen protrudes!
            ctrl.set_tool_offset(0.0)
            ctrl.set_teach_mode(True)
            plane_samples: list[np.ndarray] = []
            print(
                "\n============================================================\n"
                "【零刚度重力补偿手拖对刀】已开启！现在可以直接用手轻松拖动机械臂：\n"
                "  1. 把笔尖轻轻贴到纸面/白板的【写字起点】（建议在正前方 X=0.30~0.50m，握姿略微倾斜 5~15°）；\n"
                "  2. （可选）如果纸面不平，可在纸面 3 个不同位置输入 'p' + Enter 采样拟合斜面；\n"
                "  3. 将笔尖停在【写字起点】贴住纸面，直接按 Enter 锁定并开始写字！\n"
                "============================================================",
                flush=True,
            )
            while True:
                cmd = input("笔尖贴好起点直接按 Enter 开始（或输入 p 采样斜面点，q 取消）> ").strip().lower()
                if cmd == "q":
                    ctrl.set_teach_mode(False)
                    print("已取消。", flush=True)
                    return 0
                if cmd == "p":
                    pt = ctrl.snapshot()["base_T_tcp"][:3, 3].copy()
                    plane_samples.append(pt)
                    print(f"  已记录纸面点 #{len(plane_samples)}: {np.round(pt, 4).tolist()} m", flush=True)
                    if len(plane_samples) >= 3:
                        plane_abc = fit_writing_plane(plane_samples)
                        print(f"  ✓ 已拟合倾斜纸面 z(x,y) = {plane_abc[0]:.4f}*x + {plane_abc[1]:.4f}*y + {plane_abc[2]:.4f}", flush=True)
                    continue
                break

            snap_touch = ctrl.snapshot()
            ctrl.set_teach_mode(False)
            time.sleep(0.15)
            origin_xyz = snap_touch["base_T_tcp"][:3, 3].copy()
            write_rot = snap_touch["base_T_tcp"][:3, :3].copy()
            pyr = shown_angles(write_rot)
            print(
                f"✓ 已锁定起点 TCP={np.round(origin_xyz, 4).tolist()} m, 握笔姿态 PYR={pyr} deg\n"
                "正在抬笔至安全高度并规划笔画...",
                flush=True,
            )
            lift_pose = snap_touch["base_T_tcp"].copy()
            lift_pose[2, 3] += float(args.z_lift)
            ctrl.move_tcp(lift_pose, speed_m_s=args.travel_speed)

        all_waypoints: list[tuple[list[float], bool]] = []
        if args.draw_box:
            all_waypoints.extend(
                plan_box_strokes(
                    origin_xyz,
                    side_m=args.box_side_m,
                    plane_abc=plane_abc,
                    z_lift_m=args.z_lift,
                    z_press_m=args.z_press,
                )
            )
        if args.text:
            text_origin = origin_xyz.copy()
            if args.draw_box:
                # Offset text inside/beside box when both are requested
                text_origin[1] += 0.32 * float(args.box_side_m)
            all_waypoints.extend(
                plan_text_strokes(
                    args.text,
                    text_origin,
                    char_height_m=args.char_height,
                    plane_abc=plane_abc,
                    z_lift_m=args.z_lift,
                    z_press_m=args.z_press,
                )
            )

        print(f"\n开始书写 {args.text!r}（共 {len(all_waypoints)} 个路径点，按 Ctrl+C 可随时急停）...", flush=True)
        execute_stroke_waypoints(
            ctrl,
            all_waypoints,
            write_rot,
            write_speed_m_s=args.speed,
            travel_speed_m_s=args.travel_speed,
        )

        # Lift +4 cm clear after finishing
        end_snap = ctrl.snapshot()
        clear_pose = end_snap["base_T_tcp"].copy()
        clear_pose[2, 3] += 0.04
        ctrl.move_tcp(clear_pose, speed_m_s=args.travel_speed)
        print("\n✓ 书写完成！机械臂已抬笔保持当前悬停姿态。", flush=True)
        return 0
    except KeyboardInterrupt:
        print("\n检测到 Ctrl+C，立即停止轨迹并保持重力补偿悬停...", flush=True)
        ctrl.stop()
        return 130
    finally:
        if own_ctrl:
            ctrl.close()


if __name__ == "__main__":
    raise SystemExit(main())
