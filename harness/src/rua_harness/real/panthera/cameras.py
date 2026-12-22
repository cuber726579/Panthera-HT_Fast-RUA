"""Synchronized RGB + metric depth wrapper for Panthera-HT (head + wrist D405).

Automatically matches RealSense D405 -> wrist and external RealSense -> head when
``serial`` is ``"auto"``, uses live factory intrinsics ``K`` directly without mismatch errors,
and imposes no artificial capture-motion aborts.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Protocol

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ...runtime.timing import timed, timed_method
from ...vision.cameras import Camera
from ...vision.rgbd import DepthView
from ...vision.wrist_image import rotate_rgbd_180
from .config import CameraSpec, PantheraRobotConfig, validate_intrinsics, validate_se3
from .controller import PantheraController


class CameraSource(Protocol):
    def capture(self, spec: CameraSpec) -> dict[str, Any]: ...
    def close(self) -> None: ...


def resize_rgbd_observation(
    rgb: np.ndarray,
    depth: np.ndarray,
    k: np.ndarray,
    output_size: tuple[int, int] = (640, 360),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resize RGB-D and scale pinhole intrinsics ``K`` using Fast-RUA's half-pixel convention."""
    out_w, out_h = int(output_size[0]), int(output_size[1])
    in_h, in_w = depth.shape
    clean_depth = depth.astype(np.float32, copy=True)
    clean_depth[~np.isfinite(clean_depth) | (clean_depth <= 0.0)] = np.nan

    if (in_w, in_h) == (out_w, out_h):
        return rgb.copy(), clean_depth, np.asarray(k, dtype=float).copy()

    sx, sy = out_w / float(in_w), out_h / float(in_h)
    scaled_k = np.asarray(k, dtype=float).copy()
    scaled_k[0, 0] *= sx
    scaled_k[1, 1] *= sy
    scaled_k[0, 2] = (scaled_k[0, 2] + 0.5) * sx - 0.5
    scaled_k[1, 2] = (scaled_k[1, 2] + 0.5) * sy - 0.5

    rgb_resized = np.asarray(
        Image.fromarray(rgb).resize((out_w, out_h), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    depth_resized = np.asarray(
        Image.fromarray(clean_depth).resize((out_w, out_h), Image.Resampling.NEAREST),
        dtype=np.float32,
    ).copy()
    depth_resized[~np.isfinite(depth_resized) | (depth_resized <= 0.0)] = np.nan
    return rgb_resized, depth_resized, scaled_k


def _is_auto_serial(serial: str) -> bool:
    s = serial.strip().lower()
    return (not s) or s == "auto" or s.startswith("<")


class RealSenseSource:
    """Multi-camera Intel RealSense RGB-D reader with automatic D405 / head device matching."""

    def __init__(self, specs: list[CameraSpec], *, warmup_frames: int = 6):
        try:
            import pyrealsense2 as rs  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "pyrealsense2 is required for RealSense camera backend; "
                "run inside the 'fastrua' conda environment."
            ) from exc

        self._rs = rs
        self._pipelines: dict[str, Any] = {}
        self._aligns: dict[str, Any] = {}
        self._depth_scales: dict[str, float] = {}
        self._intrinsics: dict[str, np.ndarray] = {}
        self._assigned_serial: dict[str, str] = {}
        self._warmup_frames = int(warmup_frames)

        ctx = rs.context()
        available: list[tuple[str, str]] = []
        for dev in ctx.query_devices():
            sn = dev.get_info(rs.camera_info.serial_number) if dev.supports(rs.camera_info.serial_number) else ""
            nm = dev.get_info(rs.camera_info.name) if dev.supports(rs.camera_info.name) else "RealSense"
            if sn:
                available.append((sn, nm))

        rs_specs = [s for s in specs if s.backend == "realsense"]
        if not rs_specs:
            return
        if not available:
            raise RuntimeError("No Intel RealSense RGB-D cameras detected over USB.")

        used_serials: set[str] = set()
        # 1) Bind explicit serial numbers first
        for spec in rs_specs:
            if not _is_auto_serial(spec.serial):
                if all(sn != spec.serial for sn, _ in available):
                    found_txt = ", ".join(f"{sn} ({nm})" for sn, nm in available)
                    raise RuntimeError(
                        f"RealSense {spec.role} serial={spec.serial!r} not found. Connected: {found_txt}"
                    )
                self._assigned_serial[spec.harness_name] = spec.serial
                used_serials.add(spec.serial)

        # 2) Auto-bind wrist (prefer D405), then head (prefer non-D405)
        for spec in sorted(rs_specs, key=lambda s: 0 if s.role == "wrist" else 1):
            if spec.harness_name in self._assigned_serial:
                continue
            remaining = [(sn, nm) for sn, nm in available if sn not in used_serials]
            if not remaining:
                # If only 1 camera is plugged in during quick bring-up, share its stream instead of crashing
                self._assigned_serial[spec.harness_name] = available[0][0]
                continue
            if spec.role == "wrist":
                pick = next(((sn, nm) for sn, nm in remaining if "405" in nm), remaining[0])
            else:
                pick = next(((sn, nm) for sn, nm in remaining if "405" not in nm), remaining[0])
            self._assigned_serial[spec.harness_name] = pick[0]
            used_serials.add(pick[0])

        opened_by_serial: dict[str, tuple[Any, Any, float, np.ndarray]] = {}
        for spec in rs_specs:
            sn = self._assigned_serial[spec.harness_name]
            if sn not in opened_by_serial:
                opened_by_serial[sn] = self._open_device(sn, spec)
            pipe, align, scale, k_live = opened_by_serial[sn]
            self._pipelines[spec.harness_name] = pipe
            self._aligns[spec.harness_name] = align
            self._depth_scales[spec.harness_name] = scale
            self._intrinsics[spec.harness_name] = k_live

    def _open_device(self, serial: str, spec: CameraSpec) -> tuple[Any, Any, float, np.ndarray]:
        rs = self._rs
        req_w, req_h = spec.image_size
        # Try configured resolution first, falling back to 848x480 / 640x480 if USB2 or D405 mode differs
        candidates = [(req_w, req_h), (848, 480), (640, 480)]
        last_err: Exception | None = None
        for width, height in dict.fromkeys(candidates):
            pipe = rs.pipeline()
            cfg = rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, spec.fps)
            cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, spec.fps)
            try:
                profile = pipe.start(cfg)
                depth_sensor = profile.get_device().first_depth_sensor()
                depth_scale = float(depth_sensor.get_depth_scale())
                align = rs.align(rs.stream.color)
                color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
                intr = color_stream.get_intrinsics()
                k_live = np.array(
                    [
                        [float(intr.fx), 0.0, float(intr.ppx)],
                        [0.0, float(intr.fy), float(intr.ppy)],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=float,
                )
                for _ in range(self._warmup_frames):
                    pipe.wait_for_frames(5000)
                return pipe, align, depth_scale, k_live
            except Exception as exc:
                last_err = exc
                try:
                    pipe.stop()
                except Exception:
                    pass
        raise RuntimeError(f"Failed to start RealSense serial={serial}: {last_err}")

    def capture(self, spec: CameraSpec) -> dict[str, Any]:
        pipe = self._pipelines[spec.harness_name]
        align = self._aligns[spec.harness_name]
        scale = self._depth_scales[spec.harness_name]

        frames = pipe.wait_for_frames(5000)
        aligned = align.process(frames)
        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError(f"RealSense {spec.role} returned incomplete RGB-D frames")

        rgb = np.asanyarray(color_frame.get_data()).copy()
        raw_depth = np.asanyarray(depth_frame.get_data()).astype(np.float32)
        depth_m = raw_depth * scale
        depth_m[raw_depth == 0] = np.nan
        return {
            "rgb": rgb,
            "depth": depth_m,
            "K": self._intrinsics[spec.harness_name].copy(),
            "serial": self._assigned_serial.get(spec.harness_name, spec.serial),
            "depth_scale_m": scale,
            "timestamp_ns": time.time_ns(),
            "backend": "realsense",
        }

    def close(self) -> None:
        stopped: set[int] = set()
        for pipe in self._pipelines.values():
            if id(pipe) not in stopped:
                stopped.add(id(pipe))
                try:
                    pipe.stop()
                except Exception:
                    pass
        self._pipelines.clear()


class MultiBackendCameraSource:
    """Dispatches camera captures per role across configured RGB-D backends."""

    def __init__(self, config: PantheraRobotConfig):
        self._sources: dict[str, CameraSource] = {}
        by_backend: dict[str, list[CameraSpec]] = {}
        for spec in config.cameras.values():
            by_backend.setdefault(spec.backend, []).append(spec)

        for backend, specs in by_backend.items():
            if backend == "realsense":
                rs_src = RealSenseSource(specs)
                for s in specs:
                    self._sources[s.harness_name] = rs_src
            else:
                raise RuntimeError(f"Unsupported camera backend {backend!r}")

    def capture(self, spec: CameraSpec) -> dict[str, Any]:
        return self._sources[spec.harness_name].capture(spec)

    def close(self) -> None:
        closed_ids: set[int] = set()
        for src in self._sources.values():
            if id(src) not in closed_ids:
                closed_ids.add(id(src))
                src.close()
        self._sources.clear()


class PantheraCameras:
    """RGB-D observation manager for ``head`` (``over_shoulder``) and ``wrist`` (D405)."""

    ALIASES = {
        "head": "over_shoulder",
        "top": "over_shoulder",
        "external": "over_shoulder",
        "over_shoulder": "over_shoulder",
        "third_person": "over_shoulder",
        "front": "over_shoulder",
        "agentview": "over_shoulder",
        "wrist": "wrist",
        "hand": "wrist",
    }

    def __init__(
        self,
        config: PantheraRobotConfig,
        source: CameraSource,
        controller: PantheraController,
        *,
        log: Callable[[dict[str, Any]], None] = lambda e: None,
        wrist_rotate_180: bool = False,
    ):
        self.config = config
        self.source = source
        self.controller = controller
        self.log = log
        self.wrist_rotate_180 = bool(wrist_rotate_180)
        self.specs = dict(config.cameras)
        self.cache: dict[str, DepthView] = {}
        self.meta: dict[str, dict[str, Any]] = {}
        self.last_timestamp: dict[str, int] = {}

    def name(self, requested: str) -> str:
        resolved = self.ALIASES.get(requested, requested)
        if resolved not in self.specs:
            raise ValueError(f"Camera must be head/over_shoulder or wrist, not {requested!r}")
        return resolved

    def wrist_flange_extrinsic(self) -> np.ndarray:
        spec = self.specs["wrist"]
        if spec.use_urdf_extrinsic:
            return self.controller.kinematics.t_flange_camera.copy()
        assert spec.transform is not None
        return validate_se3(spec.transform @ spec.extrinsic_delta, "wrist.T_flange_camera")

    def camera_pose_in_base(self, cam_name: str, snapshot: dict[str, Any]) -> np.ndarray:
        canonical = self.name(cam_name)
        spec = self.specs[canonical]
        if canonical == "over_shoulder":
            assert spec.transform is not None
            return validate_se3(spec.transform @ spec.extrinsic_delta, "head.T_base_camera")
        t_flange_cam = self.wrist_flange_extrinsic()
        return validate_se3(snapshot["base_T_flange"] @ t_flange_cam, "wrist.T_base_camera")

    @timed_method("camera_refresh")
    def refresh(self, names: list[str] | tuple[str, ...], *, step: int = 0) -> dict[str, DepthView]:
        for requested in dict.fromkeys(names):
            canonical = self.name(requested)
            spec = self.specs[canonical]
            before = self.controller.snapshot(idle=True)
            with timed(self.log, "camera_capture", canonical, cam=canonical):
                packet = self.source.capture(spec)
            after = self.controller.snapshot(idle=True)

            delta_m = float(
                np.linalg.norm(before["base_T_flange"][:3, 3] - after["base_T_flange"][:3, 3])
            )
            angle_rad = float(
                (
                    Rotation.from_matrix(before["base_T_flange"][:3, :3])
                    * Rotation.from_matrix(after["base_T_flange"][:3, :3]).inv()
                ).magnitude()
            )

            rgb = np.asarray(packet["rgb"], dtype=np.uint8)
            depth = np.asarray(packet["depth"], dtype=np.float32)
            active_k_raw = (
                validate_intrinsics(packet["K"], f"{spec.role}.live_K")
                if packet.get("K") is not None
                else spec.k.copy()
            )
            in_h, in_w = depth.shape
            if rgb.ndim != 3 or rgb.shape[:2] != (in_h, in_w):
                raise ValueError(f"Camera {spec.role} RGB/depth shape mismatch: {rgb.shape} vs {depth.shape}")

            timestamp_ns = int(packet.get("timestamp_ns", time.time_ns()))
            prev_ts = self.last_timestamp.get(canonical, 0)
            if timestamp_ns <= prev_ts:
                timestamp_ns = prev_ts + 1
            self.last_timestamp[canonical] = timestamp_ns

            pose_cv = self.camera_pose_in_base(canonical, after)
            rgb_out, depth_out, k_out = resize_rgbd_observation(
                rgb,
                depth,
                active_k_raw,
                output_size=spec.output_size,
            )
            out_h, out_w = depth_out.shape
            if canonical == "wrist" and self.wrist_rotate_180:
                rgb_out, depth_out, k_out, pose_cv = rotate_rgbd_180(rgb_out, depth_out, k_out, pose_cv)

            serial_used = str(packet.get("serial", spec.serial))
            camera = Camera.from_cv(canonical, k_out, pose_cv, out_w, out_h)
            view = DepthView(
                canonical,
                rgb_out,
                depth_out,
                camera,
                np.zeros(depth_out.shape, dtype=bool),
                step=step,
                frame_id=f"{serial_used}:{timestamp_ns}",
            )
            self.cache[canonical] = view
            self.meta[canonical] = {
                "role": spec.role,
                "harness_name": canonical,
                "serial": serial_used,
                "backend": packet.get("backend", spec.backend),
                "frame_id": view.frame_id,
                "timestamp_ns": timestamp_ns,
                "raw_size": [in_w, in_h],
                "output_size": [out_w, out_h],
                "live_K_raw": active_k_raw.tolist(),
                "K_scaled": k_out.tolist(),
                "T_base_camera_cv": pose_cv.tolist(),
                "T_flange_camera_cv": (
                    self.wrist_flange_extrinsic().tolist() if canonical == "wrist" else None
                ),
                "capture_pose_delta_m": delta_m,
                "capture_angle_delta_deg": round(math.degrees(angle_rad), 4),
                "depth_valid_fraction": float(np.mean(np.isfinite(depth_out) & (depth_out > 0.0))),
                "observation_rotation_degrees": (
                    180 if (canonical == "wrist" and self.wrist_rotate_180) else 0
                ),
            }
            self.log({"kind": "panthera_camera", "camera": canonical, **self.meta[canonical]})

        return {self.name(n): self.cache[self.name(n)] for n in names}

    def cached(self, names: list[str] | tuple[str, ...]) -> dict[str, DepthView]:
        resolved = [self.name(n) for n in names]
        missing = [n for n in resolved if n not in self.cache]
        if missing:
            self.refresh(missing)
        return {n: self.cache[n] for n in resolved}

    def invalidate(self) -> None:
        self.cache.clear()
        self.meta.clear()

    def close(self) -> None:
        self.source.close()
