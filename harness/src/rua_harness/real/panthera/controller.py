"""Panthera-HT controller client with live 250 Hz motion, calibration approval gate, and 3D impedance writing."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import socket
import sys
import time
from typing import Any, Callable, Protocol, Sequence
from urllib.parse import urlparse

import numpy as np

from .config import (
    MAX_SPEED_M_S,
    MIN_SPEED_M_S,
    PantheraRobotConfig,
    WritingPlaneConfig,
    fit_3d_writing_plane,
    validate_se3,
)
from .daemon import PantheraRTRunner
from .kinematics import IKCheckReport, PantheraKinematics
from .strokes import resample_stroke_2d, text_to_strokes_2d


class MotionDisabled(RuntimeError):
    """Raised when motion is requested in a read-only session or with unapproved calibration."""


class PantheraPathRejected(ValueError):
    """Raised when a target pose violates table guard, workspace bounds, or Panthera 6-DoF kinematics."""


def check_calibration_review_for_motion(
    robot_config: PantheraRobotConfig,
    *,
    allow_unapproved: bool = False,
) -> None:
    """Enforce ``docs/real_robot_adaptation.md`` calibration review gate before enabling live motion."""
    if allow_unapproved:
        return
    review = dict(robot_config.calibration_review or {})
    status = str(review.get("status", "unreviewed")).strip().lower()
    if status != "approved":
        raise MotionDisabled(
            f"Motion refused: calibration_review.status is {status!r} (expected 'approved'). "
            "Run read-only --check, inspect the projected camera overlays, and set "
            'calibration_review.status="approved" in panthera.local.json '
            "(or pass --allow-unapproved-calibration for supervised testing)."
        )


@dataclass
class RawPantheraState:
    q: np.ndarray  # (6,) rad
    dq: np.ndarray  # (6,) rad/s
    tau: np.ndarray  # (6,) Nm
    gripper_pos_rad: float
    gripper_vel_rad_s: float = 0.0
    gripper_tau_nm: float = 0.0
    gripper_available: bool = True
    faults: tuple[int, ...] = (0, 0, 0, 0, 0, 0)
    gripper_fault: int = 0
    timestamp_ns: int = 0


class StateReader(Protocol):
    def read_state(self) -> RawPantheraState: ...
    def close(self) -> None: ...


class PantheraReadOnlySDKReader:
    """Read-only wrapper around ``Panthera_lib.Panthera`` for ``--check`` (zero torque writes)."""

    def __init__(self, robot_cfg: PantheraRobotConfig):
        scripts_dir = (robot_cfg.panthera_sdk_dir / "scripts").resolve()
        if not scripts_dir.exists():
            raise FileNotFoundError(f"Panthera SDK scripts directory not found: {scripts_dir}")
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))

        from Panthera_lib.Panthera import Panthera  # type: ignore[import-not-found]

        self._robot = Panthera(str(robot_cfg.follower_config_path))
        if hasattr(self._robot, "set_state_query"):
            try:
                from hightorque_robot import QueryMode  # type: ignore[import-not-found]

                self._robot.set_state_query(QueryMode.FAULT_POS_VEL_TQE)
            except Exception:
                pass
        for _ in range(4):
            self._flush_state_query()
            time.sleep(0.01)

    def _flush_state_query(self) -> None:
        self._robot.send_get_motor_state_cmd()
        if hasattr(self._robot, "motor_send_cmd"):
            self._robot.motor_send_cmd()

    def read_state(self) -> RawPantheraState:
        self._flush_state_query()
        time.sleep(0.004)
        q = np.asarray(self._robot.get_current_pos(), dtype=float)
        dq = np.asarray(self._robot.get_current_vel(), dtype=float)
        tau = np.asarray(self._robot.get_current_torque(), dtype=float)
        joint_states = self._robot.get_current_state()
        faults = tuple(int(getattr(s, "fault", 0)) for s in joint_states)
        g_state = self._robot.get_current_state_gripper()
        return RawPantheraState(
            q=q,
            dq=dq,
            tau=tau,
            gripper_pos_rad=float(getattr(g_state, "position", 0.0)),
            gripper_vel_rad_s=float(getattr(g_state, "velocity", 0.0)),
            gripper_tau_nm=float(getattr(g_state, "torque", 0.0)),
            gripper_available=bool(getattr(self._robot, "has_gripper", False)),
            faults=faults,
            gripper_fault=int(getattr(g_state, "fault", 0)),
            timestamp_ns=time.time_ns(),
        )

    def close(self) -> None:
        self._robot = None


class _RunnerStateAdapter:
    """Adapts an embedded ``PantheraRTRunner`` to the ``StateReader`` protocol."""

    def __init__(self, runner: PantheraRTRunner, *, owned: bool, park_on_close: bool = True):
        self.runner = runner
        self.owned = owned
        self.park_on_close = bool(park_on_close)

    def read_state(self) -> RawPantheraState:
        s = self.runner.snapshot_raw()
        return RawPantheraState(
            q=np.asarray(s["q"], dtype=float),
            dq=np.asarray(s["dq"], dtype=float),
            tau=np.asarray(s.get("tau", [0.0] * 6), dtype=float),
            gripper_pos_rad=float(s.get("gripper_pos_rad", 0.0)),
            gripper_vel_rad_s=float(s.get("gripper_vel_rad_s", 0.0)),
            gripper_tau_nm=float(s.get("gripper_tau_nm", 0.0)),
            gripper_available=bool(s.get("gripper_available", True)),
            faults=tuple(int(v) for v in s.get("faults", [0] * 6)),
            gripper_fault=int(s.get("gripper_fault", 0)),
            timestamp_ns=int(s.get("timestamp_ns", time.time_ns())),
        )

    def close(self) -> None:
        if self.owned:
            self.runner.close(brake_on_exit=True, park_first=self.park_on_close)


class DaemonRPCClient:
    """JSON-line TCP/Unix socket client for an external ``PantheraDaemonServer``."""

    def __init__(self, endpoint: str, *, timeout_s: float = 30.0):
        self.endpoint = endpoint
        self.timeout_s = float(timeout_s)

    def request(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
        parsed = urlparse(self.endpoint)
        raw = (json.dumps(payload) + "\n").encode("utf-8")
        eff_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        if parsed.scheme == "unix":
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(eff_timeout)
            address: Any = parsed.path
        elif parsed.scheme in ("tcp", ""):
            host = parsed.hostname or "127.0.0.1"
            port = parsed.port or 4243
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(eff_timeout)
            address = (host, int(port))
        else:
            raise ValueError(f"Unsupported control_rpc scheme in {self.endpoint!r}")

        with sock:
            sock.connect(address)
            sock.sendall(raw)
            buf = b""
            while b"\n" not in buf:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                buf += chunk
        if not buf:
            raise RuntimeError(f"Empty RPC reply from Panthera daemon at {self.endpoint}")
        resp = json.loads(buf.split(b"\n", 1)[0].decode("utf-8"))
        if not resp.get("ok", False):
            raise RuntimeError(resp.get("error", "Panthera daemon RPC call failed"))
        return resp

    def ping(self) -> bool:
        try:
            return bool(self.request({"op": "ping"}, timeout_s=0.3).get("ok"))
        except OSError:
            return False

    def read_state(self) -> RawPantheraState:
        s = self.request({"op": "snapshot"}, timeout_s=2.0)["state"]
        return RawPantheraState(
            q=np.asarray(s["q"], dtype=float),
            dq=np.asarray(s["dq"], dtype=float),
            tau=np.asarray(s.get("tau", [0.0] * 6), dtype=float),
            gripper_pos_rad=float(s.get("gripper_pos_rad", 0.0)),
            gripper_vel_rad_s=float(s.get("gripper_vel_rad_s", 0.0)),
            gripper_tau_nm=float(s.get("gripper_tau_nm", 0.0)),
            gripper_available=bool(s.get("gripper_available", True)),
            faults=tuple(int(v) for v in s.get("faults", [0] * 6)),
            gripper_fault=int(s.get("gripper_fault", 0)),
            timestamp_ns=int(s.get("timestamp_ns", time.time_ns())),
        )

    def close(self) -> None:
        return None


class PantheraTableGuard:
    """Tabletop floor guard & 3-point tilted writing plane z(x,y) = a*x + b*y + c."""

    def __init__(self, config: dict[str, Any] | None = None):
        cfg = dict(config or {})
        self.enabled = bool(cfg.get("enabled", False))
        self.table_z = float(cfg.get("table_z_m", 0.0))
        self.clearance = float(cfg.get("clearance_m", 0.0))
        self.radius = float(cfg.get("tool_radius_m", 0.0))
        self.scope = str(cfg.get("scope", "controller_ee_only"))
        self.nominal_length = float(cfg.get("nominal_axial_length_m", 0.16605))
        self.plane_abc: tuple[float, float, float] | None = None

    @property
    def minimum_ee_z(self) -> float:
        return self.table_z + self.clearance + self.radius

    def set_plane(self, a: float, b: float, c: float) -> None:
        vals = (float(a), float(b), float(c))
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("Plane coefficients (a, b, c) must be finite")
        self.plane_abc = vals

    def clear_plane(self) -> None:
        self.plane_abc = None

    def z_surface(self, x: float, y: float) -> float:
        if self.plane_abc is None:
            return self.table_z
        a, b, c = self.plane_abc
        return float(a * float(x) + b * float(y) + c)

    def floor_at(self, x: float, y: float) -> float:
        return self.z_surface(x, y) + self.clearance + self.radius

    def check_xyz(self, xyz: np.ndarray) -> None:
        if not self.enabled:
            return
        p = np.asarray(xyz, dtype=float).reshape(3)
        min_z = self.floor_at(float(p[0]), float(p[1]))
        if float(p[2]) < min_z:
            raise PantheraPathRejected(
                f"Table guard refused z={p[2]:.4f} m below floor={min_z:.4f} m "
                f"at (x={p[0]:.3f}, y={p[1]:.3f})"
            )

    def describe(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "frame": "base_link",
            "scope": self.scope,
            "table_z_m": self.table_z,
            "clearance_m": self.clearance,
            "tool_radius_m": self.radius,
            "minimum_ee_z_m": self.minimum_ee_z,
            "nominal_axial_length_m": self.nominal_length,
            "plane_abc": list(self.plane_abc) if self.plane_abc is not None else None,
        }


def fit_writing_plane(points_xyz: list[np.ndarray] | np.ndarray) -> tuple[float, float, float]:
    """Fit ``z_surface(x, y) = a*x + b*y + c`` from >= 3 non-collinear 3D points in base frame."""
    pts = np.asarray(points_xyz, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 3:
        raise ValueError("fit_writing_plane requires an (N, 3) array of at least 3 3D points")
    if not np.all(np.isfinite(pts)):
        raise ValueError("fit_writing_plane points must be finite")

    xy_centered = pts[:, :2] - np.mean(pts[:, :2], axis=0, keepdims=True)
    if np.linalg.matrix_rank(xy_centered, tol=1e-4) < 2:
        raise ValueError("Writing plane calibration points are collinear in (x, y)")

    design = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts), dtype=float)])
    coeffs, _, _, _ = np.linalg.lstsq(design, pts[:, 2], rcond=None)
    return (float(coeffs[0]), float(coeffs[1]), float(coeffs[2]))


class PantheraController:
    """Panthera-HT controller supporting read-only inspection, 250 Hz motion, and 3D impedance writing."""

    def __init__(
        self,
        robot_config: PantheraRobotConfig,
        *,
        allow_motion: bool = False,
        allow_unapproved_calibration: bool = False,
        state_reader: StateReader | None = None,
        rt_runner: PantheraRTRunner | None = None,
        kinematics: PantheraKinematics | None = None,
        log: Callable[[dict[str, Any]], None] = lambda e: None,
    ):
        self.config = robot_config
        self.allow_motion = bool(allow_motion)
        self.allow_unapproved_calibration = bool(allow_unapproved_calibration)
        self.log = log
        self.write_calls = 0
        self.stop_request: Any = None
        self._sequence = 0

        if self.allow_motion:
            check_calibration_review_for_motion(
                self.config,
                allow_unapproved=self.allow_unapproved_calibration,
            )

        joint_limits = self.config.follower_yaml.get("robot", {}).get("joint_limits")
        wrist_cam = self.config.cameras["wrist"]
        self.kinematics = kinematics or PantheraKinematics(
            self.config.urdf_path,
            flange_link=self.config.flange_link,
            tcp_link=self.config.tcp_link,
            camera_joint=wrist_cam.urdf_camera_joint,
            camera_link=wrist_cam.urdf_camera_link,
            t_tcp_link_offset=self.config.t_tcp_link_offset,
            extrinsic_delta=wrist_cam.extrinsic_delta,
            pen_tip_offset_m=self.config.pen_tip_offset_m,
            joint_limits=joint_limits,
        )

        self.table_guard = PantheraTableGuard(self.config.table_guard)
        self.workspace_bounds = self.config.workspace_bounds
        self.writing_plane: WritingPlaneConfig | None = self.config.writing_plane
        self.motion_speed_m_s = float(self.config.motion_speed_m_s)
        self._tool_offset_m = 0.0
        self._last_gripper_goal: float | None = None

        self._rpc: DaemonRPCClient | None = None
        self._runner: PantheraRTRunner | None = rt_runner

        if rt_runner is not None:
            self._reader: StateReader = _RunnerStateAdapter(rt_runner, owned=False)
            self._reader_source = "injected_rt_runner"
        elif state_reader is not None:
            self._reader = state_reader
            self._reader_source = "injected"
        else:
            rpc_client = DaemonRPCClient(self.config.control_rpc)
            if rpc_client.ping():
                self._rpc = rpc_client
                self._reader = rpc_client
                self._reader_source = f"daemon_rpc:{self.config.control_rpc}"
            elif self.allow_motion:
                self._runner = PantheraRTRunner(self.config, rate_hz=250.0)
                self._runner.start()
                self._reader = _RunnerStateAdapter(self._runner, owned=True, park_on_close=True)
                self._reader_source = "embedded_250hz_rt_runner"
            else:
                self._reader = PantheraReadOnlySDKReader(self.config)
                self._reader_source = "panthera_sdk_readonly"

        self._home_tcp: np.ndarray | None = None

    @property
    def tool_offset_m(self) -> float:
        return self._tool_offset_m

    def set_tool_offset(self, z_offset_m: float) -> float:
        val = float(z_offset_m)
        if not math.isfinite(val) or not (-0.05 <= val <= 0.30):
            raise ValueError("tool offset must be within [-0.05, 0.30] meters")
        self._tool_offset_m = val
        self.log({"kind": "panthera_tool_offset", "tool_offset_m": self._tool_offset_m})
        return self._tool_offset_m

    def set_writing_plane(self, a: float, b: float, c: float) -> tuple[float, float, float]:
        self.table_guard.set_plane(a, b, c)
        assert self.table_guard.plane_abc is not None
        self.log({"kind": "panthera_writing_plane", "plane_abc": list(self.table_guard.plane_abc)})
        return self.table_guard.plane_abc

    def calibrate_writing_plane(self, points_xyz: list[np.ndarray] | np.ndarray) -> tuple[float, float, float]:
        a, b, c = fit_writing_plane(points_xyz)
        return self.set_writing_plane(a, b, c)

    def set_writing_plane_3d(self, plane: WritingPlaneConfig) -> WritingPlaneConfig:
        self.writing_plane = plane
        self.log({"kind": "panthera_writing_plane_3d", **plane.to_dict()})
        return plane

    def calibrate_writing_plane_3d(
        self,
        points_xyz: list[np.ndarray] | np.ndarray,
        *,
        normal_hint: list[float] | np.ndarray | None = None,
    ) -> tuple[WritingPlaneConfig, float]:
        plane, rms_m = fit_3d_writing_plane(points_xyz, normal_hint=normal_hint)
        self.set_writing_plane_3d(plane)
        return plane, rms_m

    def z_surface(self, x: float, y: float) -> float:
        return self.table_guard.z_surface(x, y)

    def clamp_speed(self, speed: float | None) -> float:
        cap = min(self.motion_speed_m_s, MAX_SPEED_M_S)
        if speed is None:
            return cap
        val = float(speed)
        if isinstance(speed, bool) or not math.isfinite(val) or val <= 0.0:
            raise ValueError("Motion speed must be a finite positive number (m/s)")
        return min(max(val, MIN_SPEED_M_S), cap)

    def clock(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(float(seconds))

    def snapshot(self, *, idle: bool = False) -> dict[str, Any]:
        del idle
        raw = self._reader.read_state()
        self._sequence += 1
        fk = self.kinematics.forward_kinematics(raw.q, tool_offset_m=self._tool_offset_m)
        if self._home_tcp is None:
            self._home_tcp = fk.t_base_tcp.copy()
        opening = self.config.gripper.pos_rad_to_opening(raw.gripper_pos_rad)
        width_m = self.config.gripper.pos_rad_to_width_m(raw.gripper_pos_rad)
        goal = opening if self._last_gripper_goal is None else self._last_gripper_goal
        ts_ns = int(raw.timestamp_ns) if raw.timestamp_ns > 0 else time.time_ns()

        return {
            "q": fk.q,
            "dq": np.asarray(raw.dq, dtype=float).copy(),
            "tau": np.asarray(raw.tau, dtype=float).copy(),
            "base_T_flange": fk.t_base_flange,
            "base_T_gripper_center": fk.t_base_gripper_center,
            "base_T_tcp": fk.t_base_tcp,
            "base_T_pen_tip": fk.t_base_pen_tip,
            "base_T_wrist_camera": fk.t_base_wrist_camera,
            "T_flange_tcp": fk.t_flange_tcp,
            "T_flange_pen_tip": fk.t_flange_pen_tip,
            "T_flange_camera": fk.t_flange_camera,
            "tool_offset_m": self._tool_offset_m,
            "pen_tip_offset_m": self.config.pen_tip_offset_m,
            "gripper": {
                "available": raw.gripper_available,
                "position_rad": raw.gripper_pos_rad,
                "velocity_rad_s": raw.gripper_vel_rad_s,
                "torque_nm": raw.gripper_tau_nm,
                "opening": opening,
                "requested_opening": goal,
                "width_m": width_m,
                "fault": raw.gripper_fault,
            },
            "faults": list(raw.faults),
            "service": {
                "source": self._reader_source,
                "motion_allowed": self.allow_motion,
                "gripper_motion_allowed": self.allow_motion and raw.gripper_available,
            },
            "packet": {
                "robot": {
                    "timestamps": {
                        "sequence": self._sequence,
                        "timestamp_ns": ts_ns,
                    }
                }
            },
            "read_only": not self.allow_motion,
        }

    def get_state(self) -> dict[str, Any]:
        snap = self.snapshot(idle=True)
        return {
            "T_base_tcp": snap["base_T_tcp"],
            "T_base_flange": snap["base_T_flange"],
            "T_base_pen_tip": snap["base_T_pen_tip"],
            "q": snap["q"],
            "dq": snap["dq"],
            "gripper_opening": snap["gripper"]["opening"],
            "gripper_width_m": snap["gripper"]["width_m"],
        }

    def _tcp_to_gripper_center(self, target_t_base_tcp: np.ndarray) -> np.ndarray:
        axial = np.eye(4, dtype=float)
        axial[0, 3] = float(self._tool_offset_m)
        t_gc_tcp = self.kinematics.t_tcp_link_offset @ axial
        return validate_se3(target_t_base_tcp @ np.linalg.inv(t_gc_tcp), "target_t_base_gc")

    def preflight_tcp(
        self,
        target_t_base_tcp: np.ndarray,
        *,
        q_seed: np.ndarray | None = None,
        speed: float | None = None,
    ) -> tuple[IKCheckReport, float]:
        """Check table guard, workspace bounds, and Panthera 6-DoF IK reachability + jump guard."""
        target = validate_se3(target_t_base_tcp, "target_t_base_tcp")
        eff_speed = self.clamp_speed(speed)
        xyz = target[:3, 3]

        # Check table guard BEFORE generic workspace bounds so tabletop violations report clearly
        self.table_guard.check_xyz(xyz)

        inside, why_box = self.workspace_bounds.contains(xyz)
        if not inside:
            raise PantheraPathRejected(f"Workspace bound violation: {why_box}")

        seed = self.snapshot(idle=True)["q"] if q_seed is None else np.asarray(q_seed, dtype=float)
        ik_report = self.kinematics.check_ik_reachability(
            seed,
            target,
            tool_offset_m=self._tool_offset_m,
            max_joint_jump_deg=self.config.max_joint_jump_deg,
        )
        if not ik_report.ok:
            raise PantheraPathRejected(ik_report.reason)
        return ik_report, eff_speed

    def _require_motion_enabled(self) -> None:
        if not self.allow_motion:
            raise MotionDisabled("Read-only session: Panthera arm and gripper commands are disabled")
        raw = self._reader.read_state()
        if np.any(np.abs(raw.q) > 10.0) or not np.all(np.isfinite(raw.q)):
            raise MotionDisabled(
                f"Panthera motors appear offline/unpowered (raw q={np.round(raw.q, 2).tolist()}). "
                "Power on the arm 24V supply before running motion commands."
            )

    def _resolve_writing_plane(
        self,
        plane: WritingPlaneConfig | dict[str, Any] | None,
    ) -> WritingPlaneConfig:
        if isinstance(plane, WritingPlaneConfig):
            return plane
        if isinstance(plane, dict):
            parsed = WritingPlaneConfig.from_dict(plane)
            if parsed is not None:
                return parsed
        if self.writing_plane is not None:
            return self.writing_plane
        raise PantheraPathRejected(
            "No 3D writing_plane configured. Calibrate with scripts/panthera_calibrate_plane.py "
            "or pass plane=... to write_strokes/write_text."
        )

    def preflight_strokes(
        self,
        strokes_uv: Sequence[Sequence[Sequence[float]]],
        *,
        plane: WritingPlaneConfig | dict[str, Any] | None = None,
        tilt_deg: float | None = None,
        yaw_in_plane_deg: float = 0.0,
        lift_m: float | None = None,
        pen_tip_offset_m: float | None = None,
    ) -> dict[str, Any]:
        """Validate all stroke vertices + lift points against bounds and 6-DoF IK without moving."""
        pl = self._resolve_writing_plane(plane)
        imp = self.config.impedance_writing
        tip_off = float(self.config.pen_tip_offset_m if pen_tip_offset_m is None else pen_tip_offset_m)
        lift = float(imp.lift_m if lift_m is None else lift_m)
        r_tcp = pl.pen_rotation(tilt_deg=tilt_deg, yaw_in_plane_deg=yaw_in_plane_deg)

        q_cur = self.snapshot(idle=True)["q"].copy()
        if len(q_cur) >= 3 and q_cur[1] < 0.35 and q_cur[2] < 0.35:
            q_cur = np.asarray(self.config.home_joints_rad, dtype=float).copy()
        min_sig = float("inf")
        min_margin = float("inf")
        checked_pts = 0

        for s_idx, raw_stroke in enumerate(strokes_uv):
            if len(raw_stroke) < 2:
                continue
            pts_uv = resample_stroke_2d(raw_stroke, step_m=max(0.01, imp.step_m * 5.0))
            key_pts = [
                pl.to_world(pts_uv[0][0], pts_uv[0][1], lift),
                *[pl.to_world(u, v, 0.0) for u, v in pts_uv],
                pl.to_world(pts_uv[-1][0], pts_uv[-1][1], lift),
            ]
            for p_tip in key_pts:
                t_tip = np.eye(4, dtype=float)
                t_tip[:3, :3] = r_tcp
                t_tip[:3, 3] = p_tip
                inside, why_box = self.workspace_bounds.contains(p_tip)
                if not inside:
                    raise PantheraPathRejected(f"Stroke {s_idx} workspace violation: {why_box}")
                rep = self.kinematics.check_ik_reachability(
                    q_cur,
                    t_tip,
                    tool_offset_m=tip_off,
                    max_joint_jump_deg=self.config.max_joint_jump_deg,
                )
                if not rep.ok or rep.q_solution is None:
                    raise PantheraPathRejected(f"Stroke {s_idx} IK failed: {rep.reason}")
                q_cur = rep.q_solution
                min_sig = min(min_sig, rep.min_sigma)
                min_margin = min(min_margin, rep.min_joint_margin_deg)
                checked_pts += 1

        if checked_pts == 0:
            raise PantheraPathRejected("strokes_uv contains no valid strokes with >= 2 points")

        return {
            "ok": True,
            "checked_points": checked_pts,
            "stroke_count": sum(1 for s in strokes_uv if len(s) >= 2),
            "min_sigma": round(min_sig, 5),
            "min_joint_margin_deg": round(min_margin, 2),
            "plane": pl.to_dict(),
        }

    def write_strokes(
        self,
        strokes_uv: Sequence[Sequence[Sequence[float]]],
        *,
        plane: WritingPlaneConfig | dict[str, Any] | None = None,
        normal_force_n: float | None = None,
        tilt_deg: float | None = None,
        yaw_in_plane_deg: float = 0.0,
        write_speed_m_s: float | None = None,
        lift_m: float | None = None,
        pen_tip_offset_m: float | None = None,
        mode: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Preflight and execute 250 Hz anisotropic Cartesian impedance strokes on a 3D plane."""
        pl = self._resolve_writing_plane(plane)
        pre = self.preflight_strokes(
            strokes_uv,
            plane=pl,
            tilt_deg=tilt_deg,
            yaw_in_plane_deg=yaw_in_plane_deg,
            lift_m=lift_m,
            pen_tip_offset_m=pen_tip_offset_m,
        )
        if dry_run:
            return {"moved": False, "dry_run": True, **pre}

        self._require_motion_enabled()
        self.write_calls += 1
        strokes_list = [[[float(p[0]), float(p[1])] for p in s] for s in strokes_uv]
        if self._runner is not None:
            rep = self._runner.execute_impedance_strokes(
                strokes_list,
                pl,
                pen_tip_offset_m=pen_tip_offset_m,
                normal_force_n=normal_force_n,
                tilt_deg=tilt_deg,
                yaw_in_plane_deg=yaw_in_plane_deg,
                write_speed_m_s=write_speed_m_s,
                lift_m=lift_m,
                mode=mode,
            )
        elif self._rpc is not None:
            rep = self._rpc.request(
                {
                    "op": "write_strokes",
                    "strokes_uv": strokes_list,
                    "plane": pl.to_dict(),
                    "pen_tip_offset_m": pen_tip_offset_m,
                    "normal_force_n": normal_force_n,
                    "tilt_deg": tilt_deg,
                    "yaw_in_plane_deg": yaw_in_plane_deg,
                    "write_speed_m_s": write_speed_m_s,
                    "lift_m": lift_m,
                    "mode": mode,
                },
                timeout_s=180.0,
            )["report"]
        else:
            raise MotionDisabled("No active Panthera motion runner attached")

        self.log({"kind": "panthera_write_strokes", **rep})
        return {"moved": True, "dry_run": False, **pre, **rep}

    def write_text(
        self,
        text: str,
        *,
        origin_uv: tuple[float, float] | None = None,
        char_height_m: float = 0.04,
        plane: WritingPlaneConfig | dict[str, Any] | None = None,
        normal_force_n: float | None = None,
        tilt_deg: float | None = None,
        yaw_in_plane_deg: float = 0.0,
        write_speed_m_s: float | None = None,
        lift_m: float | None = None,
        pen_tip_offset_m: float | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Convert text (ASCII/digits/math/Chinese) to 2D strokes on ``plane`` and write via 250 Hz impedance.

        When ``origin_uv`` is ``None``, automatically centers single/multi-line text around ``(0, 0)``.
        """
        text_norm = str(text).replace("\\n", "\n")
        if origin_uv is None:
            raw_strokes = text_to_strokes_2d(text_norm, origin_uv=(0.0, 0.0), char_height_m=char_height_m)
            us = [pt[0] for s in raw_strokes for pt in s]
            vs = [pt[1] for s in raw_strokes for pt in s]
            if us and vs:
                cu = 0.5 * (min(us) + max(us))
                cv = 0.5 * (min(vs) + max(vs))
                strokes_uv = [[(round(u - cu, 5), round(v - cv, 5)) for u, v in s] for s in raw_strokes]
            else:
                strokes_uv = raw_strokes
        else:
            strokes_uv = text_to_strokes_2d(
                text_norm,
                origin_uv=origin_uv,
                char_height_m=char_height_m,
            )
        rep = self.write_strokes(
            strokes_uv,
            plane=plane,
            normal_force_n=normal_force_n,
            tilt_deg=tilt_deg,
            yaw_in_plane_deg=yaw_in_plane_deg,
            write_speed_m_s=write_speed_m_s,
            lift_m=lift_m,
            pen_tip_offset_m=pen_tip_offset_m,
            dry_run=dry_run,
        )
        rep["text"] = str(text)
        return rep

    def set_teach_mode(self, enabled: bool) -> None:
        self._require_motion_enabled()
        self.write_calls += 1
        if self._runner is not None:
            self._runner.set_teach_mode(enabled)
        elif self._rpc is not None:
            self._rpc.request({"op": "teach_mode", "enabled": bool(enabled)})
        else:
            raise MotionDisabled("No active Panthera motion runner attached")

    def move_tcp(self, target_t_base_tcp: np.ndarray, speed_m_s: float | None = None) -> dict[str, Any]:
        self._require_motion_enabled()
        target = validate_se3(target_t_base_tcp, "target_t_base_tcp")
        eff_speed = self.clamp_speed(speed_m_s)
        target_gc = self._tcp_to_gripper_center(target)

        self.write_calls += 1
        if self._runner is not None:
            report = self._runner.move_gripper_center(target_gc, speed_m_s=eff_speed)
        elif self._rpc is not None:
            report = self._rpc.request(
                {"op": "move_gc", "target_t_base_gc": target_gc.tolist(), "speed_m_s": eff_speed},
                timeout_s=60.0,
            )["report"]
        else:
            raise MotionDisabled("No active Panthera motion runner attached")

        self.log({"kind": "panthera_move_tcp", "target_xyz": target[:3, 3].tolist(), "speed_m_s": eff_speed, "report": report})
        return report

    def move_joints(self, q_goal: Sequence[float] | np.ndarray, *, duration_s: float = 2.5) -> dict[str, Any]:
        self._require_motion_enabled()
        q_vec = np.asarray(q_goal, dtype=float).reshape(6)
        self.write_calls += 1
        if self._runner is not None:
            return self._runner.move_joints(q_vec, duration_s=duration_s)
        if self._rpc is not None:
            return self._rpc.request(
                {"op": "move_joints", "q_goal": q_vec.tolist(), "duration_s": float(duration_s)},
                timeout_s=60.0,
            )["state"]
        raise MotionDisabled("No active Panthera motion runner attached")

    def park(self, *, duration_s: float | None = None) -> dict[str, Any]:
        self._require_motion_enabled()
        self.write_calls += 1
        if self._runner is not None:
            return self._runner.park(duration_s=duration_s)
        if self._rpc is not None:
            return self._rpc.request({"op": "park", "duration_s": duration_s}, timeout_s=60.0)["state"]
        raise MotionDisabled("No active Panthera motion runner attached")

    def set_gripper(self, opening: float, *, max_torque_nm: float | None = None) -> dict[str, Any]:
        self._require_motion_enabled()
        goal_opening = float(np.clip(float(opening), 0.0, 1.0))
        target_rad = self.config.gripper.opening_to_pos_rad(goal_opening)
        self._last_gripper_goal = goal_opening
        self.write_calls += 1
        if self._runner is not None:
            self._runner.command_gripper(target_rad, max_torque_nm=max_torque_nm)
        elif self._rpc is not None:
            self._rpc.request({"op": "gripper", "pos_rad": target_rad}, timeout_s=5.0)
        else:
            raise MotionDisabled("No active Panthera motion runner attached")
        snap = self.snapshot(idle=True)
        return snap["gripper"]

    def gripper(self, opening: float) -> dict[str, Any]:
        return self.set_gripper(opening)

    def home(self) -> dict[str, Any]:
        self._require_motion_enabled()
        if self._home_tcp is None:
            self.snapshot(idle=True)
        assert self._home_tcp is not None
        return self.move_tcp(self._home_tcp, speed_m_s=self.motion_speed_m_s)

    def stop(self) -> None:
        if not self.allow_motion:
            return None
        try:
            if self._runner is not None:
                self._runner.stop_motion()
            elif self._rpc is not None:
                self._rpc.request({"op": "stop"}, timeout_s=1.0)
        except Exception:
            pass
        return None

    def close(self) -> None:
        if self._reader is not None:
            self._reader.close()
