"""Stage A read-only diagnostic overlays and two-pose wrist D405 FK consistency checker."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ...benches.pose import shown_angles
from ...vision.cameras import Camera
from ...vision.rgbd import DepthView
from .cameras import PantheraCameras
from .controller import PantheraController


def _project_clipped_segment(
    cam: Camera,
    p0_world: np.ndarray,
    p1_world: np.ndarray,
    *,
    near_z: float = 0.015,
) -> tuple[tuple[int, int], tuple[int, int], bool] | None:
    """Project a 3D segment into ``cam``, clipping to ``depth >= near_z`` so partially visible axes draw cleanly."""
    # In rua_harness Camera, camera looks along -Z_local (OpenCV Z_cv = -Z_local)
    l0 = cam.to_camera(p0_world)[0]
    l1 = cam.to_camera(p1_world)[0]
    z0, z1 = -float(l0[2]), -float(l1[2])
    if z0 < near_z and z1 < near_z:
        return None

    p1_stays_inside = z1 >= near_z
    if z0 < near_z:
        t = (near_z - z0) / (z1 - z0)
        l0 = l0 + t * (l1 - l0)
        z0 = near_z
    elif z1 < near_z:
        t = (near_z - z0) / (z1 - z0)
        l1 = l0 + t * (l1 - l0)
        z1 = near_z

    def _to_uv(local_pt: np.ndarray, depth_val: float) -> tuple[int, int]:
        u = cam.fx * float(local_pt[0]) / depth_val + cam.cx
        v = -cam.fy * float(local_pt[1]) / depth_val + cam.cy
        return (int(round(u)), int(round(v)))

    uv0 = _to_uv(l0, z0)
    uv1 = _to_uv(l1, z1)
    # Reject if both endpoints lie way outside the image canvas
    margin = max(cam.width, cam.height)
    if (
        not (-margin <= uv0[0] <= cam.width + margin and -margin <= uv0[1] <= cam.height + margin)
        and not (-margin <= uv1[0] <= cam.width + margin and -margin <= uv1[1] <= cam.height + margin)
    ):
        return None
    return uv0, uv1, p1_stays_inside


def _draw_label(img_bgr: np.ndarray, text: str, xy: tuple[int, int], color_bgr: tuple[int, int, int]) -> None:
    h, w = img_bgr.shape[:2]
    x = int(np.clip(xy[0], 4, max(4, w - 160)))
    y = int(np.clip(xy[1], 14, max(14, h - 6)))
    cv2.putText(img_bgr, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img_bgr, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color_bgr, 1, cv2.LINE_AA)


def _draw_triad(
    img_bgr: np.ndarray,
    cam: Camera,
    origin_xyz: np.ndarray,
    rot_world: np.ndarray,
    axis_len_m: float,
    prefix: str,
    *,
    thickness: int = 2,
) -> dict[str, Any]:
    """Draw a right-handed 3D coordinate triad (+X red, +Y green, +Z blue) on ``img_bgr``."""
    origin = np.asarray(origin_xyz, dtype=float).reshape(3)
    axes = (
        ("X", origin + axis_len_m * rot_world[:, 0], (50, 50, 240)),   # BGR Red
        ("Y", origin + axis_len_m * rot_world[:, 1], (70, 215, 50)),   # BGR Green
        ("Z", origin + axis_len_m * rot_world[:, 2], (250, 140, 50)),  # BGR Blue
    )
    info: dict[str, Any] = {"origin_xyz": origin.tolist(), "origin_px": cam.pixel(origin), "axes_px": {}}
    for axis_name, tip_xyz, color_bgr in axes:
        seg = _project_clipped_segment(cam, origin, tip_xyz)
        if seg is None:
            info["axes_px"][axis_name] = None
            continue
        uv0, uv1, tip_visible = seg
        if tip_visible:
            cv2.arrowedLine(img_bgr, uv0, uv1, color_bgr, thickness, cv2.LINE_AA, tipLength=0.18)
            _draw_label(img_bgr, f"{prefix}+{axis_name}", (uv1[0] + 4, uv1[1] - 4), color_bgr)
        else:
            cv2.line(img_bgr, uv0, uv1, color_bgr, thickness, cv2.LINE_AA)
        info["axes_px"][axis_name] = list(uv1)

    px_o = cam.pixel(origin)
    if px_o is not None:
        uo, vo = int(round(px_o[0])), int(round(px_o[1]))
        cv2.circle(img_bgr, (uo, vo), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img_bgr, (uo, vo), 5, (20, 20, 20), 1, cv2.LINE_AA)
    return info


def _draw_point_marker(
    img_bgr: np.ndarray,
    cam: Camera,
    xyz: np.ndarray,
    label: str,
    color_bgr: tuple[int, int, int],
    *,
    diamond: bool = False,
) -> tuple[float, float] | None:
    pt = np.asarray(xyz, dtype=float).reshape(3)
    px = cam.pixel(pt)
    if px is None:
        return None
    u, v = int(round(px[0])), int(round(px[1]))
    if diamond:
        pts = np.array([[u, v - 8], [u + 8, v], [u, v + 8], [u - 8, v]], dtype=np.int32)
        cv2.polylines(img_bgr, [pts], True, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.polylines(img_bgr, [pts], True, color_bgr, 2, cv2.LINE_AA)
    else:
        cv2.circle(img_bgr, (u, v), 7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.circle(img_bgr, (u, v), 7, color_bgr, 2, cv2.LINE_AA)
    cv2.line(img_bgr, (u - 10, v), (u + 10, v), color_bgr, 1, cv2.LINE_AA)
    cv2.line(img_bgr, (u, v - 10), (u, v + 10), color_bgr, 1, cv2.LINE_AA)
    _draw_label(img_bgr, label, (u + 10, v - 8), color_bgr)
    return px


def render_stage_a_overlays(
    controller: PantheraController,
    cameras: PantheraCameras,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Generate Stage A diagnostic overlays projecting Base axes, TCP, and pen_tip onto head & wrist RGB."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    snap = controller.snapshot(idle=True)
    views = cameras.refresh(("over_shoulder", "wrist"))

    t_tcp = snap["base_T_tcp"]
    t_pen = snap["base_T_pen_tip"]
    tcp_xyz = t_tcp[:3, 3]
    pen_xyz = t_pen[:3, 3]
    pitch, yaw, roll = shown_angles(t_tcp[:3, :3])
    q_deg = [round(math.degrees(float(a)), 2) for a in snap["q"]]
    table_z = controller.table_guard.table_z
    table_ref_xyz = np.array([0.35, 0.0, table_z], dtype=float)

    rendered_bgr: dict[str, np.ndarray] = {}
    projections: dict[str, Any] = {}

    for harness_name, short_label in (("over_shoulder", "head"), ("wrist", "wrist")):
        view = views[harness_name]
        cam = view.camera
        canvas = cv2.cvtColor(view.image, cv2.COLOR_RGB2BGR)

        # 1. Base origin triad [0, 0, 0] (+X/+Y/+Z)
        base_triad = _draw_triad(canvas, cam, np.zeros(3), np.eye(3), 0.12, "Base")
        # 2. Workspace tabletop base-aligned triad [0.35, 0.0, table_z_m] (visible in both head & wrist!)
        tbl_triad = _draw_triad(canvas, cam, table_ref_xyz, np.eye(3), 0.07, "Tbl", thickness=1)
        # 3. Local TCP triad + TCP & pen_tip crosshairs
        tcp_triad = _draw_triad(canvas, cam, tcp_xyz, t_tcp[:3, :3], 0.045, "TCP", thickness=1)

        seg_pen = _project_clipped_segment(cam, tcp_xyz, pen_xyz)
        if seg_pen is not None:
            cv2.line(canvas, seg_pen[0], seg_pen[1], (235, 80, 255), 2, cv2.LINE_AA)

        tcp_px = _draw_point_marker(
            canvas,
            cam,
            tcp_xyz,
            f"TCP ({tcp_xyz[0]:.3f},{tcp_xyz[1]:.3f},{tcp_xyz[2]:.3f})",
            (255, 240, 0),  # BGR Cyan
            diamond=False,
        )
        pen_px = _draw_point_marker(
            canvas,
            cam,
            pen_xyz,
            f"pen_tip (+{snap['pen_tip_offset_m']*1000:.0f}mm)",
            (235, 75, 255),  # BGR Magenta
            diamond=True,
        )

        valid_pct = 100.0 * float(cameras.meta[harness_name]["depth_valid_fraction"])
        hud_lines = [
            f"Panthera Stage-A [{short_label} / {harness_name}] READ-ONLY (writes={controller.write_calls})",
            f"q(deg)={q_deg}  depth_valid={valid_pct:.1f}%",
            f"TCP=({tcp_xyz[0]:.3f}, {tcp_xyz[1]:.3f}, {tcp_xyz[2]:.3f})m  PYR=({pitch:.1f}, {yaw:.1f}, {roll:.1f})deg",
            f"pen_tip=({pen_xyz[0]:.3f}, {pen_xyz[1]:.3f}, {pen_xyz[2]:.3f})m  table_z={table_z:.3f}m",
        ]
        overlay_banner = canvas.copy()
        cv2.rectangle(overlay_banner, (0, 0), (canvas.shape[1], 72), (18, 18, 18), -1)
        cv2.addWeighted(overlay_banner, 0.62, canvas, 0.38, 0, canvas)
        for idx, line in enumerate(hud_lines):
            cv2.putText(
                canvas,
                line,
                (8, 15 + idx * 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (240, 245, 240),
                1,
                cv2.LINE_AA,
            )

        out_file = target_dir / f"check_{short_label}_overlay.png"
        Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).save(out_file)
        rendered_bgr[short_label] = canvas
        projections[short_label] = {
            "overlay_path": str(out_file),
            "tcp_pixel": list(tcp_px) if tcp_px is not None else None,
            "pen_tip_pixel": list(pen_px) if pen_px is not None else None,
            "base_origin_triad": base_triad,
            "table_reference_triad": tbl_triad,
            "tcp_triad": tcp_triad,
            "camera_meta": cameras.meta[harness_name],
        }

    tiled_bgr = np.hstack([rendered_bgr["head"], rendered_bgr["wrist"]])
    tiled_path = target_dir / "check_tiled_overlay.png"
    Image.fromarray(cv2.cvtColor(tiled_bgr, cv2.COLOR_BGR2RGB)).save(tiled_path)

    report = {
        "stage": "Stage A Read-Only Hardware & Camera Check",
        "read_only": not controller.allow_motion,
        "write_calls": controller.write_calls,
        "joints_rad": snap["q"].tolist(),
        "joints_deg": q_deg,
        "gripper": snap["gripper"],
        "T_base_flange": snap["base_T_flange"].tolist(),
        "T_base_tcp": t_tcp.tolist(),
        "T_base_pen_tip": t_pen.tolist(),
        "T_flange_camera": snap["T_flange_camera"].tolist(),
        "T_base_wrist_camera": snap["base_T_wrist_camera"].tolist(),
        "tcp_pyr_deg": [pitch, yaw, roll],
        "table_z_m": table_z,
        "tiled_overlay_path": str(tiled_path),
        "views": projections,
    }
    report_path = target_dir / "check_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


def _detect_aruco_center(rgb: np.ndarray) -> tuple[int | None, tuple[float, float] | None]:
    """Detect the primary ArUco marker center in ``rgb`` if one is placed on the workspace."""
    if not hasattr(cv2, "aruco"):
        return None, None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    for dict_id in (cv2.aruco.DICT_4X4_50, cv2.aruco.DICT_6X6_250, cv2.aruco.DICT_5X5_100):
        aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
        if hasattr(cv2.aruco, "ArucoDetector"):
            detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
            corners, ids, _ = detector.detectMarkers(gray)
        else:  # pragma: no cover - legacy OpenCV fallback
            corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict)
        if ids is not None and len(ids) > 0:
            idx = int(np.argmin(ids.flatten()))
            marker_id = int(ids.flatten()[idx])
            pts = np.asarray(corners[idx], dtype=float).reshape(4, 2)
            center = pts.mean(axis=0)
            return marker_id, (float(center[0]), float(center[1]))
    return None, None


def _pick_valid_depth_pixel(
    view: DepthView,
    preferred_uv: tuple[float, float] | None = None,
) -> tuple[float, float]:
    h, w = view.depth.shape
    cx, cy = (w / 2.0, h / 2.0) if preferred_uv is None else preferred_uv
    u0 = int(np.clip(round(cx), 0, w - 1))
    v0 = int(np.clip(round(cy), 0, h - 1))
    if np.isfinite(view.depth[v0, u0]) and view.depth[v0, u0] > 0.0:
        return (float(u0), float(v0))
    valid_vs, valid_us = np.nonzero(np.isfinite(view.depth) & (view.depth > 0.0))
    if len(valid_us) == 0:
        raise RuntimeError(f"No valid metric depth pixels found in {view.name} camera view")
    dists = (valid_us - cx) ** 2 + (valid_vs - cy) ** 2
    best = int(np.argmin(dists))
    return (float(valid_us[best]), float(valid_vs[best]))


def _back_project_pixel(view: DepthView, uv: tuple[float, float]) -> np.ndarray | None:
    d = view.depth_at(uv)
    if d is None or not math.isfinite(d) or d <= 0.0:
        return None
    pts = view.back_project(
        np.array([float(uv[0])], dtype=float),
        np.array([float(uv[1])], dtype=float),
        np.array([float(d)], dtype=float),
    )
    return pts[0].copy()


def run_two_pose_wrist_check(
    controller: PantheraController,
    cameras: PantheraCameras,
    out_dir: str | Path,
    *,
    pose_transition_fn: Callable[[], None] | None = None,
    landmark_pixel_pose1: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Verify wrist D405 URDF extrinsic + Pinocchio FK consistency across two distinct arm poses.

    1. Captures Pose 1 in passive/read-only mode and back-projects a tabletop landmark from
       ``wrist`` D405 to 3D base coordinates ``P_world_1`` (and cross-checks ``head`` depth).
    2. Prompts the operator (or runs ``pose_transition_fn``) to move Panthera to Pose 2.
    3. Reprojects ``P_world_1`` into Pose 2's ``wrist`` image and compares against Pose 2's
       back-projected 3D world point ``P_world_2``.
    """
    if controller.allow_motion:
        raise ValueError("Two-pose wrist FK consistency check must run in strictly read-only mode")

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    # --- Pose 1 ---
    snap1 = controller.snapshot(idle=True)
    views1 = cameras.refresh(("over_shoulder", "wrist"), step=1)
    wrist1, head1 = views1["wrist"], views1["over_shoulder"]

    aruco_id1, aruco_uv1 = (None, None)
    if landmark_pixel_pose1 is None:
        aruco_id1, aruco_uv1 = _detect_aruco_center(wrist1.image)
    uv1 = _pick_valid_depth_pixel(wrist1, landmark_pixel_pose1 or aruco_uv1)
    p_world_1 = _back_project_pixel(wrist1, uv1)
    if p_world_1 is None:
        raise RuntimeError(f"Failed to back-project wrist Pose 1 pixel {uv1}")

    # Cross-check against head view at Pose 1 if visible
    head_px1 = head1.camera.pixel(p_world_1)
    p_world_head: np.ndarray | None = None
    head_wrist_diff_mm: float | None = None
    if head_px1 is not None:
        p_world_head = _back_project_pixel(head1, head_px1)
        if p_world_head is not None:
            head_wrist_diff_mm = round(1000.0 * float(np.linalg.norm(p_world_head - p_world_1)), 2)

    # --- Transition to Pose 2 ---
    if pose_transition_fn is not None:
        pose_transition_fn()
    else:
        print(
            "\n[Stage A 双姿态腕部 FK 校验] 已采集姿态 1："
            f"landmark_px=({uv1[0]:.1f}, {uv1[1]:.1f}) -> P_base_1={np.round(p_world_1, 4).tolist()} m\n"
            "请在被动/示教模式下手动掰动机械臂至第 2 个不同姿态（保持桌面同一区域在腕部 D405 视野内），"
            "稳定后按 Enter 继续采集姿态 2……",
            flush=True,
        )
        input()

    # --- Pose 2 ---
    snap2 = controller.snapshot(idle=True)
    views2 = cameras.refresh(("wrist",), step=2)
    wrist2 = views2["wrist"]

    uv2_pred = wrist2.camera.pixel(p_world_1)
    if uv2_pred is None:
        raise RuntimeError(
            f"Pose 1 landmark {np.round(p_world_1, 4).tolist()} m projects outside Pose 2 wrist D405 FOV; "
            "keep the tabletop landmark inside the wrist camera view in Pose 2."
        )

    aruco_id2, aruco_uv2 = _detect_aruco_center(wrist2.image)
    aruco_reproj_err_px: float | None = None
    if aruco_id1 is not None and aruco_id2 == aruco_id1 and aruco_uv2 is not None:
        uv2_measure = _pick_valid_depth_pixel(wrist2, aruco_uv2)
        aruco_reproj_err_px = round(
            float(math.hypot(aruco_uv2[0] - uv2_pred[0], aruco_uv2[1] - uv2_pred[1])),
            2,
        )
    else:
        uv2_measure = _pick_valid_depth_pixel(wrist2, uv2_pred)

    p_world_2 = _back_project_pixel(wrist2, uv2_measure)
    if p_world_2 is None:
        raise RuntimeError(f"Failed to back-project wrist Pose 2 pixel {uv2_measure}")

    drift_m = float(np.linalg.norm(p_world_2 - p_world_1))
    flange_shift_m = float(
        np.linalg.norm(snap2["base_T_flange"][:3, 3] - snap1["base_T_flange"][:3, 3])
    )
    flange_turn_deg = math.degrees(
        float(
            (
                Rotation.from_matrix(snap2["base_T_flange"][:3, :3])
                * Rotation.from_matrix(snap1["base_T_flange"][:3, :3]).inv()
            ).magnitude()
        )
    )

    # Render side-by-side comparison overlay
    c1 = cv2.cvtColor(wrist1.image, cv2.COLOR_RGB2BGR)
    c2 = cv2.cvtColor(wrist2.image, cv2.COLOR_RGB2BGR)
    _draw_point_marker(c1, wrist1.camera, p_world_1, f"P1 ({p_world_1[0]:.3f},{p_world_1[1]:.3f},{p_world_1[2]:.3f})", (0, 240, 255))
    _draw_point_marker(c2, wrist2.camera, p_world_1, "P1->Pose2 pred", (0, 240, 255))
    _draw_point_marker(c2, wrist2.camera, p_world_2, f"P2 meas (drift={drift_m*1000:.1f}mm)", (80, 255, 80), diamond=True)
    _draw_label(c1, "Pose 1 (wrist D405)", (10, 20), (255, 255, 255))
    _draw_label(
        c2,
        f"Pose 2 (dFlange={flange_shift_m*100:.1f}cm/{flange_turn_deg:.1f}deg, drift={drift_m*1000:.1f}mm)",
        (10, 20),
        (255, 255, 255),
    )

    comp_path = target_dir / "two_pose_wrist_consistency.png"
    Image.fromarray(cv2.cvtColor(np.hstack([c1, c2]), cv2.COLOR_BGR2RGB)).save(comp_path)

    report = {
        "read_only": True,
        "write_calls": controller.write_calls,
        "pose1_q_rad": snap1["q"].tolist(),
        "pose2_q_rad": snap2["q"].tolist(),
        "flange_translation_change_m": round(flange_shift_m, 5),
        "flange_rotation_change_deg": round(flange_turn_deg, 2),
        "pose1_pixel_uv": [round(uv1[0], 2), round(uv1[1], 2)],
        "pose2_predicted_pixel_uv": [round(uv2_pred[0], 2), round(uv2_pred[1], 2)],
        "pose2_measured_pixel_uv": [round(uv2_measure[0], 2), round(uv2_measure[1], 2)],
        "aruco_marker_id": aruco_id1 if aruco_id1 == aruco_id2 else None,
        "aruco_reprojection_error_px": aruco_reproj_err_px,
        "P_world_pose1_m": [round(float(x), 5) for x in p_world_1],
        "P_world_pose2_m": [round(float(x), 5) for x in p_world_2],
        "P_world_head_m": [round(float(x), 5) for x in p_world_head] if p_world_head is not None else None,
        "head_vs_wrist_diff_mm": head_wrist_diff_mm,
        "wrist_two_pose_drift_m": round(drift_m, 6),
        "wrist_two_pose_drift_mm": round(drift_m * 1000.0, 2),
        "consistent_within_20mm": bool(drift_m <= 0.020),
        "overlay_path": str(comp_path),
    }
    report_path = target_dir / "two_pose_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


READONLY_CHECK_CELLS = """# %%
s = robot.state()
print(s)
assert len(s.at) == 3 and len(s.angles) == 3
assert s.width_m >= 0 and s.step == 0
t = robot.task
print(t)
assert t.step == 0 and t.step_limit > 0
robot.look(marks=[("world", s.at, "TCP")])
for cam in ("over_shoulder", "head", "top", "wrist"):
    img = robot.image(cam)
    dep = robot.depth(cam)
    assert img.shape == (360, 640, 3)
    assert dep.shape == (360, 640)
    print(cam, robot.camera(cam))

# %%
try:
    robot.goto(by=(0, 0, 0.001))
except NotExecuted:
    print("Read-only motion refused as expected")
else:
    raise AssertionError("Read-only motion was not refused")

try:
    robot.gripper("open")
except NotExecuted:
    print("Read-only gripper command refused as expected")
else:
    raise AssertionError("Read-only gripper command was not refused")

dry = robot.goto(by=(0, 0, 0.01), dry_run=True)
assert dry.dry_run and not dry.moved and dry.steps == 0
print("Panthera dry_run preflight verified:", dry)
try:
    robot.write_strokes([[(0.0, 0.0), (0.01, 0.0)]], plane={"p0": [0.34, 0.0, 0.05], "u_hat": [0.0, -1.0, 0.0], "v_hat": [1.0, 0.0, 0.0], "n_hat": [0.0, 0.0, 1.0]})
except NotExecuted:
    print("Read-only write_strokes refused as expected")
else:
    raise AssertionError("Read-only write_strokes was not refused")

print("PANTHERA_STAGE_A_READONLY_OK")
"""
