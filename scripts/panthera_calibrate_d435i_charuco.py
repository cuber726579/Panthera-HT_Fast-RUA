#!/usr/bin/env python3
"""Self-contained interactive D435i (top) Eye-to-Hand calibration using a 5x5 ChArUco board.

Runs Panthera-HT's 250 Hz gravity-compensation drag-teach mode inside a single owning
process (do NOT start another gravity-compensation script simultaneously!).

Two calibration modes (both keep the ChArUco board stationary on the blackboard):
  1) --mode wrist-bridge (default, fastest, zero touching):
     - Captures clean D435i top frames of the ChArUco board -> T_top_board.
     - Enables gravity-comp drag-teach mode.
     - Operator hovers the wrist D405 camera 18-30 cm above the same ChArUco board
       at 3-5 poses -> T_base_board = T_base_flange @ T_flange_wrist @ T_wrist_board.
     - Solves T_base_top = T_base_board @ inv(T_top_board), writes panthera.local.json,
       and saves a D435i TCP projection verification overlay image!
  2) --mode touch-corners (touch 4 outer corners of the 5x5 ChArUco grid):
     - Captures clean D435i top frames -> T_top_board.
     - Enables gravity-comp drag-teach mode.
     - Operator touches the 4 outer corners of the 5x5 ChArUco grid with TCP / pen tip
       -> Kabsch rigid fit T_base_board -> solves T_base_top & blackboard plane.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_SRC = REPO_ROOT / "harness" / "src"
if str(HARNESS_SRC) not in sys.path:
    sys.path.insert(0, str(HARNESS_SRC))

from rua_harness.real.panthera.config import load_panthera_config, validate_se3
from rua_harness.real.panthera.controller import PantheraController

HARDWARE_LOCK_PATH = Path("/tmp/panthera_ht_hardware.lock")


def _acquire_lock(lock_path: Path = HARDWARE_LOCK_PATH):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fp = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        fp.close()
        raise RuntimeError(
            f"另一个进程正在占用 {lock_path}（切勿同时运行两个机械臂/重力补偿程序！）"
        ) from exc
    return fp


def average_se3(transforms: list[np.ndarray]) -> tuple[np.ndarray, float, float]:
    """Markley quaternion average + Euclidean translation mean -> (T_mean, max_t_mm, max_r_deg)."""
    if not transforms:
        raise ValueError("transforms must be non-empty")
    ts = np.array([T[:3, 3] for T in transforms], dtype=float)
    t_mean = ts.mean(axis=0)
    quats = np.array([Rotation.from_matrix(T[:3, :3]).as_quat() for T in transforms], dtype=float)
    M = np.zeros((4, 4), dtype=float)
    for q in quats:
        M += np.outer(q, q)
    _, eigvecs = np.linalg.eigh(M)
    r_mean = Rotation.from_quat(eigvecs[:, -1]).as_matrix()

    T_mean = np.eye(4, dtype=float)
    T_mean[:3, :3] = r_mean
    T_mean[:3, 3] = t_mean
    T_mean = validate_se3(T_mean, "T_mean")

    max_t_mm = float(np.max(np.linalg.norm(ts - t_mean[None, :], axis=1)) * 1000.0)
    max_r_deg = float(
        max(
            math.degrees((Rotation.from_matrix(T[:3, :3]) * Rotation.from_matrix(r_mean).inv()).magnitude())
            for T in transforms
        )
    )
    return T_mean, max_t_mm, max_r_deg


def kabsch_se3(pts_src: np.ndarray, pts_dst: np.ndarray) -> tuple[np.ndarray, float]:
    """Solve rigid T_dst_src minimizing ||R p_src + t - p_dst||; returns (T, rms_mm)."""
    src = np.asarray(pts_src, dtype=float).reshape(-1, 3)
    dst = np.asarray(pts_dst, dtype=float).reshape(-1, 3)
    c_src, c_dst = src.mean(axis=0), dst.mean(axis=0)
    H = (src - c_src).T @ (dst - c_dst)
    U, _, Vt = np.linalg.svd(H)
    d = float(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = c_dst - R @ c_src
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = t
    T = validate_se3(T, "T_kabsch")
    pred = (R @ src.T).T + t[None, :]
    rms_mm = float(np.sqrt(np.mean(np.sum((pred - dst) ** 2, axis=1))) * 1000.0)
    return T, rms_mm


def fit_plane_from_4pts(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> dict[str, Any]:
    u = p1 - p0
    u = u / float(np.linalg.norm(u))
    n = np.cross(p1 - p0, p2 - p0)
    n = n / float(np.linalg.norm(n))
    if n[2] < 0.0:
        n = -n
    v = np.cross(n, u)
    v = v / float(np.linalg.norm(v))
    res_m = abs(float(np.dot(p3 - p0, n)))
    return {
        "origin": [round(float(x), 6) for x in p0],
        "u_axis": [round(float(x), 6) for x in u],
        "v_axis": [round(float(x), 6) for x in v],
        "normal": [round(float(x), 6) for x in n],
        "default_tilt_deg": 12.0,
        "lift_height_m": 0.025,
        "press_depth_m": 0.0025,
        "residual_m": round(res_m, 6),
    }


def build_charuco(squares_x: int, squares_y: int, square_mm: float, marker_mm: float, dict_name: str):
    ad = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    board = cv2.aruco.CharucoBoard(
        (int(squares_x), int(squares_y)),
        float(square_mm) / 1000.0,
        float(marker_mm) / 1000.0,
        ad,
    )
    det = cv2.aruco.CharucoDetector(board)
    return board, det


def detect_board_pose(bgr: np.ndarray, K: np.ndarray, dist: np.ndarray, board, det, *, min_corners: int = 6):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    cc, ci, mc, mi = det.detectBoard(gray)
    n_c = 0 if ci is None else len(ci)
    n_m = 0 if mi is None else len(mi)
    if n_c < min_corners:
        return None
    obj_pts, img_pts = board.matchImagePoints(cc, ci)
    if len(obj_pts) < min_corners:
        return None
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    reproj_px = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_pts.reshape(-1, 2), axis=1)))
    R, _ = cv2.Rodrigues(rvec)
    T_cam_board = np.eye(4, dtype=float)
    T_cam_board[:3, :3] = R
    T_cam_board[:3, 3] = tvec.reshape(3)
    return {
        "T_cam_board": validate_se3(T_cam_board, "T_cam_board"),
        "markers": n_m,
        "corners": n_c,
        "reproj_px": reproj_px,
    }


class _RSColorReader:
    def __init__(self, serial: str, width: int = 1280, height: int = 720, fps: int = 30):
        import pyrealsense2 as rs

        self.serial = serial
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        prof = self.pipe.start(cfg)
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array(
            [[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]],
            dtype=float,
        )
        self.dist = np.array(intr.coeffs, dtype=float)
        self.width = int(intr.width)
        self.height = int(intr.height)
        for _ in range(10):
            self.pipe.wait_for_frames(5000)

    def read(self) -> np.ndarray:
        f = self.pipe.wait_for_frames(5000)
        return np.asanyarray(f.get_color_frame().get_data()).copy()

    def close(self) -> None:
        try:
            self.pipe.stop()
        except Exception:
            pass


def capture_averaged_board_pose(
    cam: _RSColorReader,
    board,
    det,
    *,
    num_frames: int = 8,
    min_corners: int = 6,
    max_reproj_px: float = 1.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    poses: list[np.ndarray] = []
    reprojs: list[float] = []
    corners_seen: list[int] = []
    markers_seen: list[int] = []
    for _ in range(num_frames * 3):
        bgr = cam.read()
        res = detect_board_pose(bgr, cam.K, cam.dist, board, det, min_corners=min_corners)
        if res is not None and res["reproj_px"] <= max_reproj_px:
            poses.append(res["T_cam_board"])
            reprojs.append(res["reproj_px"])
            corners_seen.append(res["corners"])
            markers_seen.append(res["markers"])
            if len(poses) >= num_frames:
                break
        time.sleep(0.03)
    if len(poses) < max(2, num_frames // 2):
        raise RuntimeError(
            f"相机 {cam.serial} 未能稳定检出 >= {min_corners} 个 ChArUco 角点（仅 {len(poses)} 帧有效）"
        )
    T_avg, spread_mm, rot_deg = average_se3(poses)
    return T_avg, {
        "frames": len(poses),
        "mean_markers": round(float(np.mean(markers_seen)), 1),
        "mean_corners": round(float(np.mean(corners_seen)), 1),
        "mean_reproj_px": round(float(np.mean(reprojs)), 3),
        "frame_spread_mm": round(spread_mm, 3),
        "frame_rot_spread_deg": round(rot_deg, 3),
    }


def _ensure_local_config(target_path: Path, example_path: Path) -> None:
    if not target_path.exists():
        data = json.loads(example_path.read_text(encoding="utf-8"))
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _update_config_json(
    cfg_path: Path,
    T_base_top: np.ndarray,
    K_top: np.ndarray,
    size_top: tuple[int, int],
    top_serial: str,
    wrist_serial: str,
    *,
    writing_plane_dict: dict[str, Any] | None = None,
    calibration_meta: dict[str, Any] | None = None,
) -> None:
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    cams = raw["cameras"]
    updated = False
    if isinstance(cams, list):
        for c in cams:
            role = str(c.get("role", "")).lower()
            if role in ("top", "head", "over_shoulder", "external"):
                c["serial"] = top_serial
                c["transform"] = [[round(float(v), 8) for v in row] for row in T_base_top]
                c["K"] = [[round(float(v), 6) for v in row] for row in K_top]
                c["image_size"] = [int(size_top[0]), int(size_top[1])]
                updated = True
            elif role in ("wrist", "hand"):
                c["serial"] = wrist_serial
    elif isinstance(cams, dict) and "top" in cams:
        cams["top"]["serial"] = top_serial
        cams["top"]["T_base_camera"] = [[round(float(v), 8) for v in row] for row in T_base_top]
        cams["top"]["intrinsics_K"] = [[round(float(v), 6) for v in row] for row in K_top]
        cams["top"]["width"] = int(size_top[0])
        cams["top"]["height"] = int(size_top[1])
        if "wrist" in cams:
            cams["wrist"]["serial"] = wrist_serial
        updated = True
    if not updated:
        raise RuntimeError(f"Could not find top/head camera entry in {cfg_path}")
    if writing_plane_dict is not None:
        raw["writing_plane"] = writing_plane_dict
    if calibration_meta is not None:
        raw["calibration_review"] = {"status": "calibrated_pending_visual_check", **calibration_meta}
    cfg_path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _save_verify_overlay(
    top_bgr: np.ndarray,
    K_top: np.ndarray,
    T_base_top: np.ndarray,
    T_base_tcp: np.ndarray,
    out_path: Path,
) -> None:
    canvas = top_bgr.copy()
    T_top_base = np.linalg.inv(T_base_top)
    def _proj(p_base: np.ndarray) -> tuple[int, int] | None:
        p_c = T_top_base[:3, :3] @ p_base + T_top_base[:3, 3]
        if p_c[2] <= 0.05:
            return None
        u = int(round(K_top[0, 0] * p_c[0] / p_c[2] + K_top[0, 2]))
        v = int(round(K_top[1, 1] * p_c[1] / p_c[2] + K_top[1, 2]))
        return (u, v)

    p_tcp = T_base_tcp[:3, 3]
    uv_tcp = _proj(p_tcp)
    if uv_tcp is not None:
        cv2.circle(canvas, uv_tcp, 10, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.circle(canvas, uv_tcp, 10, (255, 240, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Calibrated TCP", (uv_tcp[0] + 14, uv_tcp[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 240, 0), 2, cv2.LINE_AA)
    for axis_i, (label, col) in enumerate((("X", (40, 40, 240)), ("Y", (40, 220, 40)), ("Z", (240, 140, 40)))):
        uv_end = _proj(p_tcp + 0.08 * T_base_tcp[:3, axis_i])
        if uv_tcp is not None and uv_end is not None:
            cv2.arrowedLine(canvas, uv_tcp, uv_end, col, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"+{label}", uv_end, cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Panthera-HT D435i Eye-to-Hand calibration with built-in 250 Hz gravity comp"
    )
    ap.add_argument("--robot-config", type=Path, default=REPO_ROOT / "harness/config/panthera.local.json")
    ap.add_argument("--mode", choices=("wrist-bridge", "touch-corners"), default="wrist-bridge")
    ap.add_argument("--squares-x", type=int, default=5)
    ap.add_argument("--squares-y", type=int, default=5)
    ap.add_argument("--square-mm", type=float, default=20.0)
    ap.add_argument("--marker-mm", type=float, default=12.0)
    ap.add_argument("--dict", dest="dict_name", default="DICT_5X5_100")
    ap.add_argument("--num-poses", type=int, default=4)
    ap.add_argument("--tool-offset-m", type=float, default=0.0)
    ap.add_argument("--write-config", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.dry_run:
        T_base_top_true = np.eye(4)
        T_base_top_true[:3, :3] = Rotation.from_euler("xyz", [150, 0, -90], degrees=True).as_matrix()
        T_base_top_true[:3, 3] = [0.40, 0.0, 0.72]
        T_base_board_true = np.eye(4)
        T_base_board_true[:3, 3] = [0.35, -0.05, 0.05]
        T_top_board = np.linalg.inv(T_base_top_true) @ T_base_board_true
        T_est = validate_se3(T_base_board_true @ np.linalg.inv(T_top_board))
        assert np.allclose(T_est, T_base_top_true, atol=1e-9)
        pts_b = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0.1, 0.1, 0]], dtype=float)
        pts_w = (T_base_board_true[:3, :3] @ pts_b.T).T + T_base_board_true[:3, 3]
        T_kab, rms = kabsch_se3(pts_b, pts_w)
        assert rms < 1e-6 and np.allclose(T_kab, T_base_board_true, atol=1e-9)
        print("[DRY-RUN] ChArUco Eye-to-Hand bridge & Kabsch math OK")
        return 0

    example_cfg = REPO_ROOT / "harness/config/panthera.example.json"
    _ensure_local_config(args.robot_config, example_cfg)
    cfg = load_panthera_config(args.robot_config)
    top_serial = cfg.cameras["over_shoulder"].serial
    wrist_serial = cfg.cameras["wrist"].serial
    if not top_serial or top_serial == "auto":
        top_serial = "153122074552"
    if not wrist_serial or wrist_serial == "auto":
        wrist_serial = "260522273111"

    board, det = build_charuco(args.squares_x, args.squares_y, args.square_mm, args.marker_mm, args.dict_name)

    print("============================================================", flush=True)
    print(f"Panthera-HT D435i Eye-to-Hand 标定（模式: {args.mode}）", flush=True)
    print(f"标定板: {args.squares_x}x{args.squares_y} {args.dict_name}, square={args.square_mm}mm, marker={args.marker_mm}mm", flush=True)
    print("重要：本脚本已内置 250 Hz 重力补偿拖动模式，请勿在另一终端同时运行重力补偿！", flush=True)
    print("============================================================", flush=True)

    lock_fp = _acquire_lock()
    top_cam: _RSColorReader | None = None
    wrist_cam: _RSColorReader | None = None
    ctrl: PantheraController | None = None

    try:
        print("\n[步骤 1/3] 从顶部 D435i 采集静止标定板位姿（请先确保机械臂未遮挡标定板）...", flush=True)
        top_cam = _RSColorReader(top_serial, 1280, 720, 30)
        T_top_board, top_stats = capture_averaged_board_pose(top_cam, board, det, num_frames=10, min_corners=6)
        print(f"  ✓ D435i 标定板锁定成功: {top_stats}", flush=True)

        ctrl = PantheraController(cfg, allow_motion=True)
        ctrl.set_tool_offset(float(args.tool_offset_m))
        ctrl.set_teach_mode(True)
        print("  ✓ 已启动 250 Hz 重力补偿拖动模式，现在可以直接用手拖动机械臂！", flush=True)

        writing_plane_dict: dict[str, Any] | None = None
        cal_meta: dict[str, Any] = {
            "method": args.mode,
            "board": f"{args.squares_x}x{args.squares_y} {args.dict_name} sq={args.square_mm}mm mk={args.marker_mm}mm",
            "top_detect_stats": top_stats,
        }

        if args.mode == "wrist-bridge":
            wrist_cam = _RSColorReader(wrist_serial, 1280, 720, 30)
            T_flange_wrist = ctrl.kinematics.t_flange_camera.copy()
            T_base_board_list: list[np.ndarray] = []
            print(
                f"\n[步骤 2/3] 请手拖机械臂，让腕部 D405 悬停在标定板正上方 18–30 cm 处，采集 {args.num_poses} 组不同位置/倾角：\n"
                "  （每次扶稳不动后按 Enter 采集；输入 q 取消）",
                flush=True,
            )
            idx = 0
            while idx < args.num_poses:
                cmd = input(f"  姿态 {idx + 1}/{args.num_poses} 摆好后按 Enter（q 退出）> ").strip().lower()
                if cmd == "q":
                    print("已取消标定。")
                    return 0
                try:
                    snap_before = ctrl.snapshot(idle=True)
                    T_wrist_board, w_stats = capture_averaged_board_pose(
                        wrist_cam, board, det, num_frames=6, min_corners=6, max_reproj_px=1.5
                    )
                    snap_after = ctrl.snapshot(idle=True)
                    dq_deg = float(np.max(np.abs(snap_after["q"] - snap_before["q"])) * 180.0 / math.pi)
                    if dq_deg > 1.0:
                        print(f"  ⚠ 采集期间机械臂晃动 {dq_deg:.2f} deg，请扶稳后重采。", flush=True)
                        continue
                    T_base_board_i = validate_se3(
                        snap_after["base_T_flange"] @ T_flange_wrist @ T_wrist_board,
                        f"T_base_board[{idx}]",
                    )
                    T_base_board_list.append(T_base_board_i)
                    idx += 1
                    print(
                        f"  ✓ 姿态 {idx}/{args.num_poses} OK | board_origin={np.round(T_base_board_i[:3, 3], 4).tolist()} m "
                        f"| wrist_corners={w_stats['mean_corners']} reproj={w_stats['mean_reproj_px']}px",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"  ⚠ 腕部未检出足够角点，请调整高度(18-30cm)使标定板完整居中：{exc}", flush=True)

            T_base_board, spread_mm, rot_deg = average_se3(T_base_board_list)
            print(
                f"\n  ✓ {len(T_base_board_list)} 组姿态融合完成：平移离散度={spread_mm:.2f} mm，旋转离散度={rot_deg:.2f} deg",
                flush=True,
            )
            cal_meta["wrist_bridge_poses"] = len(T_base_board_list)
            cal_meta["wrist_bridge_spread_mm"] = round(spread_mm, 3)
            cal_meta["wrist_bridge_rot_spread_deg"] = round(rot_deg, 3)
        else:
            w_m = (args.squares_x * args.square_mm) / 1000.0
            h_m = (args.squares_y * args.square_mm) / 1000.0
            board_corners = np.array(
                [[0.0, 0.0, 0.0], [w_m, 0.0, 0.0], [0.0, h_m, 0.0], [w_m, h_m, 0.0]],
                dtype=float,
            )
            corner_prompts = [
                "角点 1/4: 标定板左上外角 (0, 0) —— 靠近 id=0 左侧黑格的外角",
                "角点 2/4: 标定板右上外角 (+X, 0) —— 沿 id=0->id=1 方向的右上外角",
                "角点 3/4: 标定板左下外角 (0, +Y) —— 靠近 id=7/id=10 的左下外角",
                "角点 4/4: 标定板右下外角 (+X, +Y) —— 靠近 id=11 的右下外角",
            ]
            print(f"\n[步骤 2/3] 请手拖机械臂用活动 TCP（offset={args.tool_offset_m*1000:.1f} mm）依次轻触 5x5 标定板 4 个外角：", flush=True)
            touched: list[np.ndarray] = []
            for label in corner_prompts:
                cmd = input(f"  轻触 {label} 后按 Enter（q 退出）> ").strip().lower()
                if cmd == "q":
                    print("已取消标定。")
                    return 0
                pt = ctrl.snapshot(idle=True)["base_T_tcp"][:3, 3].copy()
                touched.append(pt)
                print(f"    ✓ 记录: {np.round(pt, 5).tolist()} m", flush=True)

            T_base_board, rms_mm = kabsch_se3(board_corners, np.asarray(touched, dtype=float))
            print(f"\n  ✓ 4 角刚体配准完成，RMS 误差 = {rms_mm:.2f} mm", flush=True)
            cal_meta["touch_corners_rms_mm"] = round(rms_mm, 3)
            writing_plane_dict = fit_plane_from_4pts(touched[2], touched[3], touched[0], touched[1])
            print(f"  ✓ 同步拟合黑板 writing_plane（残差={writing_plane_dict['residual_m']*1000:.2f} mm）", flush=True)

        T_base_top = validate_se3(T_base_board @ np.linalg.inv(T_top_board), "T_base_top")
        print("\n[步骤 3/3] 解算完成！顶部 D435i 外参 T_base_camera：", flush=True)
        print(f"  相机光心位置 (base_link): {np.round(T_base_top[:3, 3], 4).tolist()} m", flush=True)
        print(f"  相机光轴朝向 (+Z_cv):     {np.round(T_base_top[:3, 2], 4).tolist()}", flush=True)
        print(json.dumps([[round(float(v), 6) for v in row] for row in T_base_top]), flush=True)

        if args.write_config:
            _update_config_json(
                args.robot_config,
                T_base_top,
                top_cam.K,
                (top_cam.width, top_cam.height),
                top_serial,
                wrist_serial,
                writing_plane_dict=writing_plane_dict,
                calibration_meta=cal_meta,
            )
            print(f"\n✓ 已将新外参 T_base_camera 与实测内参 K 写入 {args.robot_config}", flush=True)

        # Save live verification overlay BEFORE exiting teach mode!
        input("\n请先将机械臂轻放回桌面安全休息位（保持在 D435i 视野内），放稳后按 Enter 生成投影验收图并刹车退出 > ")
        snap_end = ctrl.snapshot(idle=True)
        verify_path = REPO_ROOT / "harness/results/d435i_calib_verify.png"
        _save_verify_overlay(top_cam.read(), top_cam.K, T_base_top, snap_end["base_T_tcp"], verify_path)
        print(f"✓ 已保存 D435i TCP 投影验收图: {verify_path}", flush=True)
        ctrl.set_teach_mode(False)
        return 0
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，立即保持当前位置并退出...", flush=True)
        if ctrl is not None:
            ctrl.stop()
        return 130
    finally:
        if wrist_cam is not None:
            wrist_cam.close()
        if top_cam is not None:
            top_cam.close()
        if ctrl is not None:
            runner = getattr(ctrl, "_runner", None)
            if runner is not None:
                runner.close(brake_on_exit=True)
            else:
                ctrl.close()
        lock_fp.close()


if __name__ == "__main__":
    raise SystemExit(main())
