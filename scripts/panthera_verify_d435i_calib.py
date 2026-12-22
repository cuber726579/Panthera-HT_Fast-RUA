#!/usr/bin/env python3
"""Read-only multi-point & 4-corner 3D verification for Panthera-HT D435i Eye-to-Hand calibration.

Does NOT modify panthera.local.json. Uses built-in 250 Hz gravity compensation so the operator
can freely move the arm to multiple poses and touch the 4 outer corners of the stationary 5x5
ChArUco board with the closed white UMI finger tips (default --tool-offset-m 0.005).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_SRC = REPO_ROOT / "harness/src"
if str(HARNESS_SRC) not in sys.path:
    sys.path.insert(0, str(HARNESS_SRC))

from rua_harness.real.panthera.config import load_panthera_config  # noqa: E402
from rua_harness.real.panthera.controller import PantheraController  # noqa: E402

LOCK_PATH = Path("/tmp/panthera_ht_hardware.lock")


def _acquire_lock():
    fp = LOCK_PATH.open("w")
    try:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        fp.close()
        raise RuntimeError(f"硬件锁 {LOCK_PATH} 已被占用，请先关闭其他控制/重力补偿终端。") from exc
    return fp


def _draw_tcp_overlay(
    bgr: np.ndarray,
    K: np.ndarray,
    T_top_base: np.ndarray,
    T_base_tcp: np.ndarray,
    label: str,
) -> tuple[np.ndarray, tuple[float, float]]:
    canvas = bgr.copy()

    def _proj(p_b: np.ndarray) -> tuple[float, float] | None:
        p_c = T_top_base[:3, :3] @ p_b + T_top_base[:3, 3]
        if p_c[2] <= 0.05:
            return None
        return (
            float(K[0, 0] * p_c[0] / p_c[2] + K[0, 2]),
            float(K[1, 1] * p_c[1] / p_c[2] + K[1, 2]),
        )

    p_tcp = T_base_tcp[:3, 3]
    uv = _proj(p_tcp)
    if uv is not None:
        ui, vi = int(round(uv[0])), int(round(uv[1]))
        cv2.circle(canvas, (ui, vi), 9, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.circle(canvas, (ui, vi), 9, (255, 240, 0), 2, cv2.LINE_AA)
        cv2.putText(
            canvas, label, (ui + 12, vi - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 240, 0), 2, cv2.LINE_AA
        )
        for axis_i, (ax_lbl, col) in enumerate((("X", (40, 40, 240)), ("Y", (40, 220, 40)), ("Z", (240, 140, 40)))):
            uv_end = _proj(p_tcp + 0.06 * T_base_tcp[:3, axis_i])
            if uv_end is not None:
                cv2.arrowedLine(
                    canvas, (ui, vi), (int(round(uv_end[0])), int(round(uv_end[1]))), col, 2, cv2.LINE_AA
                )
    return canvas, (uv if uv is not None else (float("nan"), float("nan")))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only verification of D435i Eye-to-Hand calibration")
    ap.add_argument("--robot-config", type=Path, default=REPO_ROOT / "harness/config/panthera.local.json")
    ap.add_argument("--tool-offset-m", type=float, default=0.005, help="0.005 = closed white UMI finger tip front center")
    ap.add_argument("--square-mm", type=float, default=20.0)
    ap.add_argument("--marker-mm", type=float, default=12.0)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/d435i_verify"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    raw = json.loads(args.robot_config.read_text(encoding="utf-8"))
    head = [c for c in raw["cameras"] if c["role"] == "head"][0]
    K = np.asarray(head["K"], dtype=float)
    T_base_top = np.asarray(head["transform"], dtype=float)
    T_top_base = np.linalg.inv(T_base_top)

    if args.dry_run:
        assert K.shape == (3, 3) and T_base_top.shape == (4, 4)
        print(f"[DRY-RUN] Config OK: head serial={head['serial']}, pos={np.round(T_base_top[:3,3],4).tolist()} m")
        return 0

    import pyrealsense2 as rs

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for old in args.out_dir.glob("p*.png"):
        old.unlink()

    print("============================================================", flush=True)
    print("Panthera-HT D435i 外参只读验收（零写入配置，内置 250 Hz 重力补偿）", flush=True)
    print(f"配置: {args.robot_config} | TCP offset = +{args.tool_offset_m*1000:.1f} mm（合拢白指尖最前端）", flush=True)
    print("提示：请勿在其他终端同时运行重力补偿；随时可 Ctrl+C 安全保持位置退出。", flush=True)
    print("============================================================", flush=True)

    lock_fp = _acquire_lock()
    pipe = None
    ctrl = None
    try:
        pipe = rs.pipeline()
        rscfg = rs.config()
        rscfg.enable_device(str(head["serial"]))
        rscfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
        rscfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
        prof = pipe.start(rscfg)
        align = rs.align(rs.stream.color)
        ds = prof.get_device().first_depth_sensor().get_depth_scale()
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        dist = np.asarray(intr.coeffs, dtype=float)

        def grab():
            for _ in range(8):
                fs = align.process(pipe.wait_for_frames(5000))
            bgr = np.asanyarray(fs.get_color_frame().get_data()).copy()
            dep = np.asanyarray(fs.get_depth_frame().get_data()).astype(float) * ds
            return bgr, dep

        cfg = load_panthera_config(args.robot_config)
        ctrl = PantheraController(cfg, allow_motion=True)
        ctrl.set_tool_offset(float(args.tool_offset_m))
        ctrl.set_teach_mode(True)
        print("✓ 已开启 250 Hz 重力补偿拖动模式！", flush=True)

        # 步骤 1：先让用户把机械臂移开，锁定静止标定板 4 个外角作为独立 3D 参考基准
        input("\n[步骤 1/2] 请先手拖机械臂移开（不要挡住标定板），按 Enter 锁定标定板参考角点 > ")
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
        board = cv2.aruco.CharucoBoard((5, 5), args.square_mm / 1000.0, args.marker_mm / 1000.0, aruco_dict)
        det = cv2.aruco.CharucoDetector(board)

        t_samples = []
        r_samples = []
        for _ in range(5):
            bgr0, _ = grab()
            cc, ci, _, _ = det.detectBoard(bgr0)
            if ci is not None and len(ci) >= 6:
                obj, imgp = board.matchImagePoints(cc, ci)
                ok, rvec, tvec = cv2.solvePnP(obj, imgp, K, dist)
                if ok:
                    R_i, _ = cv2.Rodrigues(rvec)
                    T_top_b = np.eye(4)
                    T_top_b[:3, :3] = R_i
                    T_top_b[:3, 3] = tvec.ravel()
                    T_base_b = T_base_top @ T_top_b
                    t_samples.append(T_base_b[:3, 3])
                    r_samples.append(T_base_b[:3, :3])
            time.sleep(0.03)

        corners_base: dict[str, np.ndarray] = {}
        plane_o: np.ndarray | None = None
        plane_n: np.ndarray | None = None
        if t_samples:
            R_avg = np.mean(r_samples, axis=0)
            U, _, Vt = np.linalg.svd(R_avg)
            R_avg = U @ Vt
            if np.linalg.det(R_avg) < 0:
                U[:, -1] *= -1
                R_avg = U @ Vt
            T_base_b = np.eye(4)
            T_base_b[:3, :3] = R_avg
            T_base_b[:3, 3] = np.mean(t_samples, axis=0)
            plane_o = T_base_b[:3, 3]
            plane_n = -T_base_b[:3, 2] if T_base_b[2, 2] < 0 else T_base_b[:3, 2]
            w = 5.0 * args.square_mm / 1000.0
            for name, pt in [("TL", [0, 0, 0]), ("TR", [w, 0, 0]), ("BL", [0, w, 0]), ("BR", [w, w, 0])]:
                corners_base[name] = (T_base_b @ np.append(pt, 1.0))[:3]
            c_mid = (T_base_b @ np.array([w / 2, w / 2, 0.0, 1.0]))[:3]
            print(f"  ✓ 标定板锁定成功（{len(t_samples)} 帧均值），预测中心={np.round(c_mid*1000, 1).tolist()} mm", flush=True)
            for k, v in corners_base.items():
                print(f"    参考外角 {k}: {np.round(v*1000, 1).tolist()} mm", flush=True)
        else:
            print("  ⚠ 未检出完整标定板，仅执行多点 2D 投影与深度验收。", flush=True)

        print(
            "\n[步骤 2/2] 请依次手拖机械臂测以下点（建议测 6–7 个点）：\n"
            "  • 2–3 个黑板不同区域悬空点（左上 / 右上 / 高处，检验多点 2D 投影）\n"
            "  • 用合拢的白色夹爪指尖轻点标定板 4 个外角 TL/TR/BL/BR（检验独立 3D 毫米误差 + 平面高度）\n"
            "  每次手扶稳后按 Enter 采样，全部测完输入 q 退出：",
            flush=True,
        )
        idx = 0
        summary = []
        while True:
            cmd = input(f"\n测试点 #{idx + 1} 扶稳后按 Enter（q 退出）> ").strip().lower()
            if cmd == "q":
                break
            snap_before = ctrl.snapshot(idle=True)
            bgr, dep = grab()
            snap_after = ctrl.snapshot(idle=True)
            dq_deg = float(np.max(np.abs(snap_after["q"] - snap_before["q"])) * 180.0 / math.pi)
            if dq_deg > 1.0:
                print(f"  ⚠ 采样期间晃动 {dq_deg:.2f} deg，请扶稳再按 Enter。", flush=True)
                continue
            idx += 1
            T_tcp = snap_after["base_T_tcp"]
            p_fk = T_tcp[:3, 3]
            canvas, (u, v) = _draw_tcp_overlay(bgr, K, T_top_base, T_tcp, f"P{idx}")
            out_img = args.out_dir / f"p{idx}.png"
            cv2.imwrite(str(out_img), canvas)

            rec = {
                "point": f"P{idx}",
                "fk_mm": [round(float(x), 1) for x in p_fk * 1000.0],
                "px": [round(u, 1), round(v, 1)],
                "image": str(out_img),
            }
            print(f"  ✓ P{idx} | FK={rec['fk_mm']} mm | 投影px=({u:.1f}, {v:.1f}) | 图={out_img}", flush=True)
            if plane_o is not None and corners_base:
                h_mm = float(np.dot(p_fk - plane_o, plane_n) * 1000.0)
                best_k, best_p = min(corners_base.items(), key=lambda kv: float(np.linalg.norm(p_fk - kv[1])))
                diff_mm = (p_fk - best_p) * 1000.0
                err_mm = float(np.linalg.norm(diff_mm))
                rec["height_above_board_mm"] = round(h_mm, 1)
                rec["nearest_corner"] = best_k
                rec["corner_diff_mm"] = [round(float(x), 1) for x in diff_mm]
                rec["corner_err_mm"] = round(err_mm, 1)
                print(
                    f"      距黑板平面高度={h_mm:+.1f} mm | 最近外角={best_k} "
                    f"差值={rec['corner_diff_mm']} mm (3D总误差={err_mm:.1f} mm)",
                    flush=True,
                )
            summary.append(rec)

        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(f"\n✓ 已保存全部 {len(summary)} 个测试点摘要到 {args.out_dir / 'summary.json'}", flush=True)
        input("\n请先将机械臂轻放回桌面安全休息位，放稳后按 Enter 刹车退出 > ")
        ctrl.set_teach_mode(False)
        return 0
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，立即保持当前位置并退出...", flush=True)
        if ctrl is not None:
            ctrl.stop()
        return 130
    finally:
        if pipe is not None:
            try:
                pipe.stop()
            except Exception:
                pass
        if ctrl is not None:
            runner = getattr(ctrl, "_runner", None)
            if runner is not None:
                runner.close(brake_on_exit=True)
            else:
                ctrl.close()
        lock_fp.close()


if __name__ == "__main__":
    raise SystemExit(main())
