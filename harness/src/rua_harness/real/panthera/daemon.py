"""250 Hz real-time control runner & optional TCP RPC server for HighTorque Panthera-HT.

Wraps ``Panthera_lib.Panthera`` + ``PinocchioOSQPIK`` (``qp_ik.py``) + continuous URDF gravity
& friction compensation + 250 Hz anisotropic Cartesian impedance writing on a 3D writing plane,
with conservative joint speed caps (<= 0.50 rad/s default) and drop-proof ``park()`` teardown.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
import json
import math
from pathlib import Path
import signal
import socketserver
import sys
import threading
import time
from typing import Any, Sequence
from urllib.parse import urlparse

import numpy as np
from scipy.spatial.transform import Rotation

from .config import (
    FrictionCompConfig,
    HARD_MAX_JOINT_VEL_RAD_S,
    ImpedanceWritingConfig,
    PantheraRobotConfig,
    WritingPlaneConfig,
    load_panthera_config,
    validate_se3,
)
from .strokes import resample_stroke_2d

HARDWARE_LOCK_PATH = Path("/tmp/panthera_ht_hardware.lock")


def _skew(v: np.ndarray) -> np.ndarray:
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=float,
    )


def compute_friction_torque(
    dq: np.ndarray,
    cfg: FrictionCompConfig,
) -> np.ndarray:
    """Smooth Coulomb + viscous friction feedforward torque (Nm)."""
    dq_vec = np.asarray(dq, dtype=float)
    if not cfg.enabled:
        return np.zeros_like(dq_vec)
    n = dq_vec.shape[0]
    fc = np.asarray(cfg.fc_nm[:n], dtype=float)
    fv = np.asarray(cfg.fv_nms[:n], dtype=float)
    db = max(1e-3, float(cfg.vel_deadband_rad_s))
    tau = fc * np.tanh(dq_vec / db) + fv * dq_vec
    tau[np.abs(dq_vec) < 0.25 * db] = 0.0
    return tau


def compute_normal_force_feedforward_torque(
    *,
    robot: Any,
    q: np.ndarray,
    plane: WritingPlaneConfig,
    pen_tip_offset_m: float,
    normal_force_n: float,
    max_press_torque_nm: float = 4.0,
) -> np.ndarray:
    """Compute smooth normal pressing feedforward torque ``J_tip^T (-F_n * n_hat)`` on commanded ``q``."""
    f_n = max(0.0, float(normal_force_n))
    if f_n <= 0.0:
        return np.zeros(int(robot.motor_count), dtype=float)
    q_vec = np.asarray(q, dtype=float)
    fk = robot.forward_kinematics(q_vec)
    r_gc = np.asarray(fk["transform"], dtype=float)[:3, :3]
    r_offset = r_gc[:, 0] * float(pen_tip_offset_m)
    j_gc = np.asarray(robot.get_jacobian(q_vec), dtype=float)
    j_tip_pos = j_gc[:3, :] - _skew(r_offset) @ j_gc[3:, :]
    tau_press = j_tip_pos.T @ (-f_n * plane.n_hat)
    cap = abs(float(max_press_torque_nm))
    return np.clip(tau_press, -cap, cap)


def compute_cartesian_impedance_torque(
    *,
    robot: Any,
    q: np.ndarray,
    dq: np.ndarray,
    p_tip_des: np.ndarray,
    r_tip_des: np.ndarray,
    plane: WritingPlaneConfig,
    imp: ImpedanceWritingConfig,
    friction: FrictionCompConfig,
    pen_tip_offset_m: float,
    v_tip_des: np.ndarray | None = None,
    normal_force_n: float | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute 250 Hz anisotropic Cartesian impedance + gravity + friction joint torque (Nm).

    Stiff along board tangent ``(u_hat, v_hat)`` (``K_t``) for crisp lettering, compliant along
    outward board normal ``n_hat`` (``K_n``) with regulated pressing force ``-F_n * n_hat``.
    """
    q_vec = np.asarray(q, dtype=float)
    dq_vec = np.asarray(dq, dtype=float)
    fk = robot.forward_kinematics(q_vec)
    t_gc = np.asarray(fk["transform"], dtype=float)
    p_gc = t_gc[:3, 3]
    r_gc = t_gc[:3, :3]

    r_offset = r_gc[:, 0] * float(pen_tip_offset_m)
    p_tip = p_gc + r_offset

    j_gc = np.asarray(robot.get_jacobian(q_vec), dtype=float)
    j_tip = j_gc.copy()
    j_tip[:3, :] = j_gc[:3, :] - _skew(r_offset) @ j_gc[3:, :]

    twist_tip = j_tip @ dq_vec
    v_tip = twist_tip[:3]
    w_tip = twist_tip[3:]

    v_des = np.zeros(3, dtype=float) if v_tip_des is None else np.asarray(v_tip_des, dtype=float).reshape(3)
    e_p = np.asarray(p_tip_des, dtype=float).reshape(3) - p_tip
    e_v = v_des - v_tip

    n_hat = plane.n_hat
    penetration_m = float(np.dot(plane.p0 - p_tip, n_hat))
    e_n_scalar = float(np.dot(e_p, n_hat))
    ev_n_scalar = float(np.dot(e_v, n_hat))
    e_n = e_n_scalar * n_hat
    ev_n = ev_n_scalar * n_hat
    e_t = e_p - e_n
    ev_t = e_v - ev_n

    f_press = imp.normal_force_n if normal_force_n is None else float(normal_force_n)
    f_press = float(np.clip(f_press, 0.0, imp.max_normal_force_n))

    f_t = imp.k_tangent_n_m * e_t + imp.d_tangent_ns_m * ev_t
    t_norm = float(np.linalg.norm(f_t))
    if t_norm > imp.max_tangent_force_n:
        f_t = f_t * (imp.max_tangent_force_n / t_norm)

    f_n_scalar = imp.k_normal_n_m * e_n_scalar + imp.d_normal_ns_m * ev_n_scalar - f_press
    f_n_scalar = float(np.clip(f_n_scalar, -imp.max_normal_force_n, imp.max_normal_force_n))
    f_n = f_n_scalar * n_hat

    e_rot = Rotation.from_matrix(np.asarray(r_tip_des, dtype=float) @ r_gc.T).as_rotvec()
    m_rot = imp.k_rot_nm_rad * e_rot - imp.d_rot_nms_rad * w_tip

    wrench = np.concatenate([f_t + f_n, m_rot])
    tau_imp = j_tip.T @ wrench
    del friction  # Omit sign-flipping Coulomb friction during contact
    tau_grav = np.asarray(robot.get_Gravity(q_vec), dtype=float)

    max_tau = np.asarray(robot.max_torque, dtype=float)
    tau_total = np.clip(tau_grav + tau_imp, -max_tau, max_tau)
    diag = {
        "tangent_err_mm": float(np.linalg.norm(e_t) * 1000.0),
        "normal_err_mm": float(abs(e_n_scalar) * 1000.0),
        "penetration_mm": float(penetration_m * 1000.0),
        "rot_err_deg": float(math.degrees(float(np.linalg.norm(e_rot)))),
        "f_normal_cmd_n": float(-f_n_scalar),
    }
    return tau_total, diag


@dataclass
class _DiffIKStepResult:
    joint_position: np.ndarray
    joint_velocity: np.ndarray
    position_error: float
    rotation_error: float


class _BoundedDLSFallbackIK:
    """Zero-OSQP bounded damped-least-squares differential IK fallback matching PinocchioOSQPIK.step()."""

    def __init__(self, robot: Any, *, max_joint_velocity: float = 0.50, damping: float = 1.5e-2):
        self.robot = robot
        self.count = int(robot.motor_count)
        self.damping = float(damping)
        vel_cap = min(float(max_joint_velocity), HARD_MAX_JOINT_VEL_RAD_S)
        vel_lim = np.full(self.count, vel_cap, dtype=float)
        if getattr(robot, "velocity_limits", None) is not None:
            vel_lim = np.minimum(vel_lim, np.asarray(robot.velocity_limits, dtype=float))
        self.velocity_limit = vel_lim
        self.lower = np.asarray(robot.joint_limits["lower"], dtype=float) if robot.joint_limits else None
        self.upper = np.asarray(robot.joint_limits["upper"], dtype=float) if robot.joint_limits else None

    def reset(self) -> None:
        return None

    def step(self, joint: np.ndarray, target_transform: np.ndarray, dt: float, feedforward_twist=None):
        q = np.asarray(joint, dtype=float)
        target = np.asarray(target_transform, dtype=float)
        ff = np.zeros(6, dtype=float) if feedforward_twist is None else np.asarray(feedforward_twist, dtype=float)
        cur = np.asarray(self.robot.forward_kinematics(q)["transform"], dtype=float)
        jac = np.asarray(self.robot.get_jacobian(q), dtype=float)

        pos_err_vec = target[:3, 3] - cur[:3, 3]
        rot_err_vec = Rotation.from_matrix(target[:3, :3] @ cur[:3, :3].T).as_rotvec()
        twist = np.concatenate([7.0 * pos_err_vec + ff[:3], 5.0 * rot_err_vec + ff[3:]])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + (self.damping ** 2) * np.eye(6), twist)
        dq = np.clip(dq, -self.velocity_limit, self.velocity_limit)
        q_next = q + dq * dt
        if self.lower is not None and self.upper is not None:
            q_next = np.clip(q_next, self.lower + 0.005, self.upper - 0.005)
            dq = (q_next - q) / dt
        ach = np.asarray(self.robot.forward_kinematics(q_next)["transform"], dtype=float)
        p_err = float(np.linalg.norm(target[:3, 3] - ach[:3, 3]))
        r_err = float(Rotation.from_matrix(target[:3, :3] @ ach[:3, :3].T).magnitude())
        return _DiffIKStepResult(q_next, dq, p_err, r_err)


def quintic_unit_profile(s: float) -> tuple[float, float]:
    """Quintic polynomial u(s) in [0, 1] with zero endpoint velocity/acceleration; returns (u, du/ds)."""
    if s <= 0.0:
        return 0.0, 0.0
    if s >= 1.0:
        return 1.0, 0.0
    s2 = s * s
    s3 = s2 * s
    s4 = s3 * s
    s5 = s4 * s
    u = 10.0 * s3 - 15.0 * s4 + 6.0 * s5
    du = 30.0 * s2 - 60.0 * s3 + 30.0 * s4
    return u, du


class PantheraRTRunner:
    """250 Hz background real-time MIT + gravity/friction comp + QP-IK + impedance controller."""

    def __init__(
        self,
        robot_cfg: PantheraRobotConfig,
        *,
        rate_hz: float = 250.0,
        robot_instance: Any | None = None,
        ik_solver: Any | None = None,
    ):
        self.config = robot_cfg
        self.rate_hz = float(rate_hz)
        self.dt = 1.0 / self.rate_hz
        self.max_joint_vel_rad_s = min(float(robot_cfg.max_joint_vel_rad_s), HARD_MAX_JOINT_VEL_RAD_S)

        if robot_instance is None:
            scripts_dir = (robot_cfg.panthera_sdk_dir / "scripts").resolve()
            if str(scripts_dir) not in sys.path:
                sys.path.insert(0, str(scripts_dir))
            from Panthera_lib.Panthera import Panthera  # type: ignore[import-not-found]

            self.robot = Panthera(str(robot_cfg.follower_config_path))
            if hasattr(self.robot, "set_state_query"):
                try:
                    from hightorque_robot import QueryMode  # type: ignore[import-not-found]

                    self.robot.set_state_query(QueryMode.FAULT_POS_VEL_TQE)
                except Exception:
                    pass
        else:
            self.robot = robot_instance

        if ik_solver is None:
            scripts_dir = (robot_cfg.panthera_sdk_dir / "scripts").resolve()
            if str(scripts_dir) not in sys.path:
                sys.path.insert(0, str(scripts_dir))
            try:
                from Panthera_lib.qp_ik import PinocchioOSQPIK  # type: ignore[import-not-found]

                self.ik = PinocchioOSQPIK(
                    self.robot,
                    position_weight=120.0,
                    rotation_weight=4.0,
                    position_gain=7.0,
                    rotation_gain=5.0,
                    damping=1e-3,
                    smoothness=1.5e-2,
                    max_joint_velocity=self.max_joint_vel_rad_s,
                    max_joint_acceleration=3.0,
                    max_linear_velocity=min(0.25, max(0.08, float(robot_cfg.motion_speed_m_s))),
                    max_angular_velocity=0.8,
                )
            except ImportError:
                self.ik = _BoundedDLSFallbackIK(self.robot, max_joint_velocity=self.max_joint_vel_rad_s)
        else:
            self.ik = ik_solver

        self._kp = np.asarray(getattr(self.robot, "kp", self.config.mit_kp), dtype=float)
        self._kd = np.asarray(getattr(self.robot, "kd", self.config.mit_kd), dtype=float)
        self._torque_kp = np.asarray(
            getattr(self.robot, "torque_kp", np.zeros(self.robot.motor_count)),
            dtype=float,
        )
        self._torque_kd = np.asarray(
            getattr(self.robot, "torque_kd", np.zeros(self.robot.motor_count)),
            dtype=float,
        )
        self._teach_tau_limit = np.minimum(
            np.asarray(self.robot.max_torque, dtype=float),
            np.array([15.0, 30.0, 30.0, 15.0, 5.0, 5.0], dtype=float)[: self.robot.motor_count],
        )
        self._lower = (
            np.asarray(self.robot.joint_limits["lower"], dtype=float)
            if getattr(self.robot, "joint_limits", None)
            else np.full(self.robot.motor_count, -math.pi)
        )
        self._upper = (
            np.asarray(self.robot.joint_limits["upper"], dtype=float)
            if getattr(self.robot, "joint_limits", None)
            else np.full(self.robot.motor_count, math.pi)
        )

        for _ in range(4):
            self.robot.send_get_motor_state_cmd()
            if hasattr(self.robot, "motor_send_cmd"):
                self.robot.motor_send_cmd()
            time.sleep(0.01)

        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._teach_mode = False
        self._estopped = False

        q_init = np.asarray(self.robot.get_current_pos(), dtype=float).copy()
        self._q_hold = q_init.copy()
        self._q_latest = q_init.copy()
        self._dq_latest = np.asarray(self.robot.get_current_vel(), dtype=float).copy()
        self._tau_latest = np.asarray(self.robot.get_current_torque(), dtype=float).copy()
        g_init = self.robot.get_current_state_gripper()
        self._gripper_pos_rad = float(getattr(g_init, "position", self.config.gripper.open_pos_rad))
        self._gripper_vel_rad_s = float(getattr(g_init, "velocity", 0.0))
        self._gripper_tau_nm = float(getattr(g_init, "torque", 0.0))
        self._gripper_goal_rad: float | None = None
        self._gripper_max_torque_nm: float | None = None
        self._gripper_pending = False
        self._gripper_hold_tick = 0
        # If the gripper starts partially closed around a pre-clamped tool/pen, actively
        # energize clamping torque immediately so the tool cannot slip when writing begins.
        init_opening = self.config.gripper.pos_rad_to_opening(self._gripper_pos_rad)
        if 0.04 < init_opening < 0.70:
            self._gripper_goal_rad = float(self.config.gripper.close_pos_rad)
            self._gripper_max_torque_nm = float(self.config.gripper.default_max_torque_nm)
            self._gripper_pending = True

        # Active Cartesian position trajectory state
        self._traj_active = False
        self._traj_t0 = 0.0
        self._traj_duration = 0.0
        self._traj_settle_s = 0.20
        self._traj_start_T = np.eye(4, dtype=float)
        self._traj_goal_T = np.eye(4, dtype=float)
        self._traj_rotvec = np.zeros(3, dtype=float)
        self._traj_done_event = threading.Event()
        self._traj_done_event.set()
        self._traj_error: str | None = None

        # Active 250 Hz Cartesian impedance writing state
        self._imp_active = False
        self._imp_plane: WritingPlaneConfig | None = None
        self._imp_points_world: list[np.ndarray] = []
        self._imp_vel_world: list[np.ndarray] = []
        self._imp_r_des = np.eye(3, dtype=float)
        self._imp_pen_tip_offset_m = float(robot_cfg.pen_tip_offset_m)
        self._imp_normal_force_n = float(robot_cfg.impedance_writing.normal_force_n)
        self._imp_mode = str(robot_cfg.impedance_writing.mode)
        self._imp_f_scales: list[float] = []
        self._imp_tau_bias = np.zeros(self.robot.motor_count, dtype=float)
        self._imp_idx = 0
        self._imp_done_event = threading.Event()
        self._imp_done_event.set()
        self._imp_error: str | None = None
        self._imp_max_tangent_err_mm = 0.0
        self._imp_max_penetration_mm = 0.0
        self._imp_ticks = 0

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._estopped = False
        self._thread = threading.Thread(target=self._loop, name="panthera-250hz-rt", daemon=True)
        self._thread.start()

    def park(self, *, duration_s: float | None = None) -> dict[str, Any]:
        """Smoothly move to ``config.park_joints_rad`` at <= ``max_joint_vel_rad_s`` before braking."""
        q_park = np.asarray(self.config.park_joints_rad, dtype=float).reshape(self.robot.motor_count)
        with self._lock:
            q_now = self._q_latest.copy()
        max_delta = float(np.max(np.abs(q_park - q_now)))
        if max_delta < 0.02:
            return self.snapshot_raw()
        # Quintic peak velocity is 1.875 * delta / T => T >= 2.0 * delta / max_joint_vel
        min_dur = max(1.0, 2.0 * max_delta / self.max_joint_vel_rad_s)
        dur = min_dur if duration_s is None else max(min_dur, float(duration_s))
        return self.move_joints(q_park, duration_s=dur)

    def close(self, *, brake_on_exit: bool = False, park_first: bool = False) -> None:
        if park_first and self._running:
            try:
                self.park()
            except Exception:
                pass
        self._running = False
        self._traj_done_event.set()
        self._imp_done_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if brake_on_exit:
            try:
                self.robot.set_brake()
            except Exception:
                pass

    def set_teach_mode(self, enabled: bool) -> None:
        """Toggle zero-stiffness pure gravity+friction-compensation hand-drag mode."""
        with self._lock:
            self._teach_mode = bool(enabled)
            self._traj_active = False
            self._imp_active = False
            self._traj_done_event.set()
            self._imp_done_event.set()
            self._q_hold = self._q_latest.copy()
            self.ik.reset()

    def stop_motion(self) -> None:
        """Immediate soft E-stop: cancel active trajectory/impedance and hold current measured q."""
        with self._lock:
            self._traj_active = False
            self._imp_active = False
            self._teach_mode = False
            self._q_hold = self._q_latest.copy()
            self.ik.reset()
            self._traj_done_event.set()
            self._imp_done_event.set()

    def snapshot_raw(self) -> dict[str, Any]:
        with self._lock:
            return {
                "q": self._q_latest.tolist(),
                "dq": self._dq_latest.tolist(),
                "tau": self._tau_latest.tolist(),
                "gripper_pos_rad": self._gripper_pos_rad,
                "gripper_vel_rad_s": self._gripper_vel_rad_s,
                "gripper_tau_nm": self._gripper_tau_nm,
                "gripper_available": bool(getattr(self.robot, "has_gripper", True)),
                "faults": [0] * int(self.robot.motor_count),
                "gripper_fault": 0,
                "teach_mode": self._teach_mode,
                "timestamp_ns": time.time_ns(),
            }

    def command_gripper(self, pos_rad: float, *, wait_s: float = 0.35, max_torque_nm: float | None = None) -> dict[str, Any]:
        with self._lock:
            self._gripper_goal_rad = float(pos_rad)
            self._gripper_max_torque_nm = None if max_torque_nm is None else float(max_torque_nm)
            self._gripper_pending = True
        if wait_s > 0.0:
            time.sleep(float(wait_s))
        return self.snapshot_raw()

    def move_gripper_center(
        self,
        target_t_base_gc: np.ndarray,
        *,
        speed_m_s: float = 0.08,
        angular_speed_rad_s: float = 0.6,
        timeout_extra_s: float = 4.0,
    ) -> dict[str, Any]:
        """Execute a smooth quintic Cartesian move of ``gripper_center_link`` and wait for completion."""
        goal = validate_se3(target_t_base_gc, "target_t_base_gc")
        spd = max(0.005, float(speed_m_s))
        ang_spd = max(0.1, min(float(angular_speed_rad_s), self.max_joint_vel_rad_s * 1.5))

        with self._lock:
            self._teach_mode = False
            self._imp_active = False
            fk_now = self.robot.forward_kinematics(self._q_hold)
            start_T = np.asarray(fk_now["transform"], dtype=float).copy()
            dist_m = float(np.linalg.norm(goal[:3, 3] - start_T[:3, 3]))
            rot_delta = Rotation.from_matrix(goal[:3, :3] @ start_T[:3, :3].T)
            rotvec = rot_delta.as_rotvec()
            ang_rad = float(np.linalg.norm(rotvec))

            duration = max(0.10, 1.5 * dist_m / spd, 1.5 * ang_rad / ang_spd)
            self.ik.reset()
            self._traj_start_T = start_T
            self._traj_goal_T = goal
            self._traj_rotvec = rotvec
            self._traj_duration = duration
            self._traj_t0 = time.perf_counter()
            self._traj_error = None
            self._traj_active = True
            self._traj_done_event.clear()

        finished = self._traj_done_event.wait(timeout=duration + self._traj_settle_s + float(timeout_extra_s))
        if not finished:
            self.stop_motion()
            raise TimeoutError(f"Panthera Cartesian trajectory timed out after {duration:.2f} s")

        with self._lock:
            err_msg = self._traj_error
            q_end = self._q_latest.copy()

        if err_msg:
            raise RuntimeError(f"Panthera RT loop error: {err_msg}")

        fk_end = self.robot.forward_kinematics(q_end)
        end_T = np.asarray(fk_end["transform"], dtype=float)
        pos_err = float(np.linalg.norm(goal[:3, 3] - end_T[:3, 3]))
        return {
            "elapsed_seconds": duration,
            "pos_err_m": pos_err,
            "blocked": False,
            "q": q_end.tolist(),
        }

    def move_joints(self, q_goal: np.ndarray, *, duration_s: float = 2.5) -> dict[str, Any]:
        """Smooth quintic joint-space interpolation respecting ``max_joint_vel_rad_s``."""
        q_target = np.asarray(q_goal, dtype=float).reshape(self.robot.motor_count)
        q_target = np.clip(q_target, self._lower + 0.005, self._upper - 0.005)
        with self._lock:
            self._teach_mode = False
            self._traj_active = False
            self._imp_active = False
            q_start = self._q_hold.copy()

        max_delta = float(np.max(np.abs(q_target - q_start)))
        min_dur = max(0.2, 2.0 * max_delta / self.max_joint_vel_rad_s)
        dur = max(min_dur, float(duration_s))

        t0 = time.perf_counter()
        while self._running:
            elapsed = time.perf_counter() - t0
            s = min(1.0, elapsed / dur)
            u, _ = quintic_unit_profile(s)
            with self._lock:
                self._q_hold = q_start + u * (q_target - q_start)
            if s >= 1.0:
                break
            time.sleep(self.dt)
        time.sleep(0.08)
        return self.snapshot_raw()

    def _run_impedance_segment(
        self,
        points_world: list[np.ndarray],
        r_des: np.ndarray,
        plane: WritingPlaneConfig,
        *,
        pen_tip_offset_m: float,
        normal_force_n: float,
        write_speed_m_s: float,
        mode: str | None = None,
        tau_bias: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Stream a single contact stroke at 250 Hz (default: compliant firmware MIT + F_n feedforward)."""
        imp = self.config.impedance_writing
        eff_mode = str(imp.mode if mode is None else mode).strip().lower()
        pts = [np.asarray(p, dtype=float).reshape(3) for p in points_world]
        if len(pts) < 2:
            return {"ticks": 0, "max_tangent_err_mm": 0.0, "max_penetration_mm": 0.0}

        step_ds = max(1e-4, float(write_speed_m_s) * self.dt)
        dense_pts: list[np.ndarray] = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            seg = b - a
            dist = float(np.linalg.norm(seg))
            n_steps = max(1, int(math.ceil(dist / step_ds)))
            for i in range(1, n_steps + 1):
                dense_pts.append(a + (i / n_steps) * seg)

        # Smooth force ramp-in and ramp-out pads at stroke start & end (zero touch/lift impulse)
        pad = max(2, int(imp.ramp_s * self.rate_hz))
        f_scales = (
            [float(i + 1) / float(pad) for i in range(pad)]
            + [1.0] * len(dense_pts)
            + [float(pad - 1 - i) / float(pad) for i in range(pad)]
        )
        dense_pts = [dense_pts[0]] * pad + dense_pts + [dense_pts[-1]] * pad
        vels: list[np.ndarray] = []
        for i in range(len(dense_pts)):
            if i == 0 or i == len(dense_pts) - 1:
                vels.append(np.zeros(3, dtype=float))
            else:
                vels.append((dense_pts[i + 1] - dense_pts[i - 1]) / (2.0 * self.dt))

        est_dur = len(dense_pts) * self.dt
        bias_vec = (
            np.zeros(self.robot.motor_count, dtype=float)
            if tau_bias is None
            else np.asarray(tau_bias, dtype=float).reshape(self.robot.motor_count).copy()
        )
        with self._lock:
            self._teach_mode = False
            self._traj_active = False
            self.ik.reset()
            self._imp_mode = eff_mode
            self._imp_plane = plane
            self._imp_points_world = dense_pts
            self._imp_vel_world = vels
            self._imp_f_scales = f_scales
            self._imp_tau_bias = bias_vec
            self._imp_r_des = np.asarray(r_des, dtype=float).copy()
            self._imp_pen_tip_offset_m = float(pen_tip_offset_m)
            self._imp_normal_force_n = float(normal_force_n)
            self._imp_idx = 0
            self._imp_error = None
            self._imp_max_tangent_err_mm = 0.0
            self._imp_max_penetration_mm = 0.0
            self._imp_ticks = 0
            self._imp_active = True
            self._imp_done_event.clear()

        finished = self._imp_done_event.wait(timeout=est_dur + 5.0)
        if not finished:
            self.stop_motion()
            raise TimeoutError(f"Panthera writing stroke timed out after {est_dur:.2f} s")

        with self._lock:
            err = self._imp_error
            if eff_mode != "mit_compliant":
                self._q_hold = self._q_latest.copy()
            stats = {
                "ticks": int(self._imp_ticks),
                "max_tangent_err_mm": round(float(self._imp_max_tangent_err_mm), 3),
                "max_penetration_mm": round(float(self._imp_max_penetration_mm), 3),
            }
        if err:
            raise RuntimeError(f"Panthera impedance writing error: {err}")
        return stats

    def execute_impedance_strokes(
        self,
        strokes_uv: Sequence[Sequence[Sequence[float]]],
        plane: WritingPlaneConfig,
        *,
        pen_tip_offset_m: float | None = None,
        normal_force_n: float | None = None,
        tilt_deg: float | None = None,
        yaw_in_plane_deg: float = 0.0,
        write_speed_m_s: float | None = None,
        lift_m: float | None = None,
        mode: str | None = None,
    ) -> dict[str, Any]:
        """Execute multi-stroke writing on ``plane``: quintic pen-up travel + 250 Hz compliant contact."""
        imp = self.config.impedance_writing
        eff_mode = str(imp.mode if mode is None else mode).strip().lower()
        tip_off = float(self.config.pen_tip_offset_m if pen_tip_offset_m is None else pen_tip_offset_m)
        f_n = float(imp.normal_force_n if normal_force_n is None else normal_force_n)
        w_spd = float(imp.write_speed_m_s if write_speed_m_s is None else write_speed_m_s)
        lift = float(imp.lift_m if lift_m is None else lift_m)
        r_tcp = plane.pen_rotation(tilt_deg=tilt_deg, yaw_in_plane_deg=yaw_in_plane_deg)

        def _tip_to_gc_pose(p_tip_world: np.ndarray) -> np.ndarray:
            t_gc = np.eye(4, dtype=float)
            t_gc[:3, :3] = r_tcp
            t_gc[:3, 3] = np.asarray(p_tip_world, dtype=float) - r_tcp[:, 0] * tip_off
            return t_gc

        t0 = time.perf_counter()
        executed_strokes = 0
        total_ticks = 0
        max_t_err = 0.0
        max_pen = 0.0

        # If arm starts near folded park pose (q2, q3 near 0), smoothly raise in joint space
        # to home_joints_rad first to avoid folded singularity and >95 deg single-step IK jumps.
        snap_start = self.snapshot_raw()
        q_start = np.asarray(snap_start["q"], dtype=float)
        if len(q_start) >= 3 and q_start[1] < 0.35 and q_start[2] < 0.35:
            self.move_joints(np.asarray(self.config.home_joints_rad, dtype=float))

        valid_strokes = [resample_stroke_2d(s, step_m=imp.step_m) for s in strokes_uv if len(s) >= 2]
        if not valid_strokes:
            return {
                "strokes_executed": 0,
                "impedance_ticks": 0,
                "max_tangent_err_mm": 0.0,
                "max_penetration_mm": 0.0,
                "normal_force_n": round(f_n, 3),
                "elapsed_seconds": 0.0,
                "blocked": False,
            }
        # Ensure active firm gripper clamping before touching the board (prevents pen slip!)
        if getattr(self.robot, "has_gripper", False):
            cur_open = self.config.gripper.pos_rad_to_opening(self._gripper_pos_rad)
            if cur_open < 0.75:
                clamp_tq = max(float(self.config.gripper.default_max_torque_nm), 2.0)
                self.command_gripper(
                    float(self.config.gripper.close_pos_rad),
                    wait_s=0.15,
                    max_torque_nm=clamp_tq,
                )

        # Safe high pre-approach (+5 cm above lift) so initial orientation change never clips the board
        u_first, v_first = valid_strokes[0][0]
        self.move_gripper_center(
            _tip_to_gc_pose(plane.to_world(u_first, v_first, lift + 0.05)),
            speed_m_s=imp.travel_speed_m_s,
        )

        for pts_uv in valid_strokes:
            pts_world = [plane.to_world(u, v, 0.0) for u, v in pts_uv]
            p_start_above = plane.to_world(pts_uv[0][0], pts_uv[0][1], lift)
            p_start_touch = pts_world[0]
            p_end_above = plane.to_world(pts_uv[-1][0], pts_uv[-1][1], lift)

            # 1) Move above stroke start
            self.move_gripper_center(_tip_to_gc_pose(p_start_above), speed_m_s=imp.travel_speed_m_s)
            # Capture hover torque bias if running optional pure-torque mode
            tau_bias = np.zeros(self.robot.motor_count, dtype=float)
            if eff_mode == "torque_impedance":
                time.sleep(0.05)
                snap_h = self.snapshot_raw()
                q_h = np.asarray(snap_h["q"], dtype=float)
                tau_h = np.asarray(snap_h["tau"], dtype=float)
                tau_bias = np.clip(tau_h - np.asarray(self.robot.get_Gravity(q_h), dtype=float), -4.0, 4.0)
            # 2) Gently approach board surface
            self.move_gripper_center(_tip_to_gc_pose(p_start_touch), speed_m_s=imp.touch_speed_m_s)
            # 3) Trace stroke under 250 Hz compliant control
            try:
                seg_stats = self._run_impedance_segment(
                    pts_world,
                    r_tcp,
                    plane,
                    pen_tip_offset_m=tip_off,
                    normal_force_n=f_n,
                    write_speed_m_s=w_spd,
                    mode=eff_mode,
                    tau_bias=tau_bias,
                )
            finally:
                # Always retract vertically along +n_hat after contact
                self.move_gripper_center(_tip_to_gc_pose(p_end_above), speed_m_s=imp.retract_speed_m_s)

            executed_strokes += 1
            total_ticks += seg_stats["ticks"]
            max_t_err = max(max_t_err, seg_stats["max_tangent_err_mm"])
            max_pen = max(max_pen, seg_stats["max_penetration_mm"])

        # Final high retract (+5 cm above lift) clear of the board
        u_last, v_last = valid_strokes[-1][-1]
        self.move_gripper_center(
            _tip_to_gc_pose(plane.to_world(u_last, v_last, lift + 0.05)),
            speed_m_s=imp.retract_speed_m_s,
        )

        return {
            "control_mode": eff_mode,
            "strokes_executed": executed_strokes,
            "impedance_ticks": total_ticks,
            "max_tangent_err_mm": round(max_t_err, 3),
            "max_penetration_mm": round(max_pen, 3),
            "normal_force_n": round(f_n, 3),
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "blocked": False,
        }

    def _step_control_once(self) -> None:
        self.robot.send_get_motor_state_cmd()
        q_meas = np.asarray(self.robot.get_current_pos(), dtype=float)
        dq_meas = np.asarray(self.robot.get_current_vel(), dtype=float)
        tau_meas = np.asarray(self.robot.get_current_torque(), dtype=float)
        g_state = self.robot.get_current_state_gripper()

        with self._lock:
            self._q_latest = q_meas
            self._dq_latest = dq_meas
            self._tau_latest = tau_meas
            self._gripper_pos_rad = float(getattr(g_state, "position", self._gripper_pos_rad))
            self._gripper_vel_rad_s = float(getattr(g_state, "velocity", 0.0))
            self._gripper_tau_nm = float(getattr(g_state, "torque", 0.0))

            self._gripper_hold_tick += 1
            should_refresh_clamp = (
                self._gripper_goal_rad is not None
                and abs(self._gripper_goal_rad - float(self.config.gripper.close_pos_rad)) < 0.05
                and (self._gripper_hold_tick % 50 == 0)
            )
            if (self._gripper_pending or should_refresh_clamp) and self._gripper_goal_rad is not None:
                self._gripper_pending = False
                if getattr(self.robot, "has_gripper", False):
                    max_tqu = (
                        self.config.gripper.default_max_torque_nm
                        if self._gripper_max_torque_nm is None
                        else self._gripper_max_torque_nm
                    )
                    self.robot.gripper_control(
                        self._gripper_goal_rad,
                        self.config.gripper.default_vel_rad_s,
                        max_tqu,
                    )

            if self._teach_mode:
                tau_g = np.asarray(self.robot.get_Gravity(q_meas), dtype=float)
                tau_f = compute_friction_torque(dq_meas, self.config.friction_comp)
                tau_cmd = np.clip(tau_g + tau_f, -self._teach_tau_limit, self._teach_tau_limit)
                q_safe = np.clip(q_meas, self._lower + 1e-3, self._upper - 1e-3)
                self.robot.pos_vel_tqe_kp_kd(
                    q_safe,
                    np.zeros_like(q_meas),
                    tau_cmd,
                    self._torque_kp,
                    self._torque_kd,
                )
                return

            if self._imp_active and self._imp_plane is not None:
                if self._imp_idx >= len(self._imp_points_world):
                    self._imp_active = False
                    if self._imp_mode != "mit_compliant":
                        self._q_hold = q_meas.copy()
                    self._imp_done_event.set()
                else:
                    idx = self._imp_idx
                    p_des = self._imp_points_world[idx]
                    v_des = self._imp_vel_world[idx]
                    f_scale = self._imp_f_scales[idx] if idx < len(self._imp_f_scales) else 1.0
                    self._imp_idx += 1
                    imp_cfg = self.config.impedance_writing
                    try:
                        fk_m = self.robot.forward_kinematics(q_meas)
                        t_gc_m = np.asarray(fk_m["transform"], dtype=float)
                        p_tip_m = t_gc_m[:3, 3] + t_gc_m[:3, 0] * self._imp_pen_tip_offset_m
                        penetration_mm = float(np.dot(self._imp_plane.p0 - p_tip_m, self._imp_plane.n_hat) * 1000.0)
                        e_p_m = p_des - p_tip_m
                        e_t_m = e_p_m - float(np.dot(e_p_m, self._imp_plane.n_hat)) * self._imp_plane.n_hat
                        tangent_err_mm = float(np.linalg.norm(e_t_m) * 1000.0)

                        self._imp_ticks += 1
                        self._imp_max_tangent_err_mm = max(self._imp_max_tangent_err_mm, tangent_err_mm)
                        self._imp_max_penetration_mm = max(self._imp_max_penetration_mm, penetration_mm)

                        if penetration_mm > imp_cfg.max_penetration_m * 1000.0:
                            self._imp_error = (
                                f"Penetration safety abort: {penetration_mm:.1f} mm > "
                                f"{imp_cfg.max_penetration_m * 1000.0:.1f} mm"
                            )
                            self._imp_active = False
                            self._q_hold = q_meas.copy()
                            self._imp_done_event.set()
                        elif self._imp_mode == "mit_compliant":
                            # Option A: onboard 20 kHz softened MIT PD + QP-IK + smooth ramped F_n feedforward
                            t_gc_des = np.eye(4, dtype=float)
                            t_gc_des[:3, :3] = self._imp_r_des
                            t_gc_des[:3, 3] = p_des - self._imp_r_des[:, 0] * self._imp_pen_tip_offset_m
                            ff_twist = np.zeros(6, dtype=float)
                            ff_twist[:3] = v_des
                            ik_res = self.ik.step(self._q_hold, t_gc_des, self.dt, feedforward_twist=ff_twist)
                            self._q_hold = ik_res.joint_position.copy()
                            dq_cmd = ik_res.joint_velocity.copy()

                            tau_grav = np.asarray(self.robot.get_Gravity(self._q_hold), dtype=float)
                            tau_press = compute_normal_force_feedforward_torque(
                                robot=self.robot,
                                q=self._q_hold,
                                plane=self._imp_plane,
                                pen_tip_offset_m=self._imp_pen_tip_offset_m,
                                normal_force_n=self._imp_normal_force_n * f_scale,
                                max_press_torque_nm=imp_cfg.max_press_torque_nm,
                            )
                            tau_cmd = np.clip(tau_grav + tau_press, -self.robot.max_torque, self.robot.max_torque)
                            kp_w = np.asarray(imp_cfg.write_mit_kp[: self.robot.motor_count], dtype=float)
                            kd_w = np.asarray(imp_cfg.write_mit_kd[: self.robot.motor_count], dtype=float)
                            self.robot.pos_vel_tqe_kp_kd(self._q_hold, dq_cmd, tau_cmd, kp_w, kd_w)
                            return
                        else:
                            # Option B: conservative pure-torque Cartesian impedance + hover payload bias
                            tau_imp, _ = compute_cartesian_impedance_torque(
                                robot=self.robot,
                                q=q_meas,
                                dq=dq_meas,
                                p_tip_des=p_des,
                                r_tip_des=self._imp_r_des,
                                plane=self._imp_plane,
                                imp=imp_cfg,
                                friction=self.config.friction_comp,
                                pen_tip_offset_m=self._imp_pen_tip_offset_m,
                                v_tip_des=v_des,
                                normal_force_n=self._imp_normal_force_n * f_scale,
                            )
                            tau_imp = np.clip(
                                tau_imp + self._imp_tau_bias,
                                -self.robot.max_torque,
                                self.robot.max_torque,
                            )
                            q_safe = np.clip(q_meas, self._lower + 1e-3, self._upper - 1e-3)
                            kd_imp = np.asarray(
                                imp_cfg.joint_kd_damping[: self.robot.motor_count],
                                dtype=float,
                            )
                            self.robot.pos_vel_tqe_kp_kd(
                                q_safe,
                                np.zeros_like(q_meas),
                                tau_imp,
                                self._torque_kp,
                                kd_imp,
                            )
                            return
                    except Exception as exc:
                        self._imp_error = str(exc)
                        self._imp_active = False
                        self._q_hold = q_meas.copy()
                        self._imp_done_event.set()

            dq_cmd = np.zeros_like(self._q_hold)
            if self._traj_active:
                elapsed = time.perf_counter() - self._traj_t0
                s = min(1.0, elapsed / max(1e-6, self._traj_duration))
                u, du_ds = quintic_unit_profile(s)
                du_dt = du_ds / max(1e-6, self._traj_duration)

                p_des = self._traj_start_T[:3, 3] + u * (
                    self._traj_goal_T[:3, 3] - self._traj_start_T[:3, 3]
                )
                r_des = (
                    Rotation.from_rotvec(u * self._traj_rotvec).as_matrix()
                    @ self._traj_start_T[:3, :3]
                )
                t_des = np.eye(4, dtype=float)
                t_des[:3, :3] = r_des
                t_des[:3, 3] = p_des

                ff = np.zeros(6, dtype=float)
                ff[:3] = du_dt * (self._traj_goal_T[:3, 3] - self._traj_start_T[:3, 3])
                ff[3:] = du_dt * self._traj_rotvec

                try:
                    ik_res = self.ik.step(self._q_hold, t_des, self.dt, feedforward_twist=ff)
                    self._q_hold = ik_res.joint_position.copy()
                    dq_cmd = ik_res.joint_velocity.copy()
                    settled = (
                        s >= 1.0
                        and (ik_res.position_error <= 1.2e-3 and ik_res.rotation_error <= 0.015)
                    ) or (elapsed >= self._traj_duration + self._traj_settle_s)
                    if settled:
                        self._traj_active = False
                        self._traj_done_event.set()
                except Exception as exc:
                    self._traj_error = str(exc)
                    self._traj_active = False
                    self._traj_done_event.set()

            q_cmd = self._q_hold.copy()

        tau_ff = np.asarray(self.robot.get_Gravity(q_cmd), dtype=float) + compute_friction_torque(
            dq_cmd, self.config.friction_comp
        )
        tau_ff = np.clip(tau_ff, -self.robot.max_torque, self.robot.max_torque)
        self.robot.pos_vel_tqe_kp_kd(q_cmd, dq_cmd, tau_ff, self._kp, self._kd)

    def _loop(self) -> None:
        next_tick = time.perf_counter()
        while self._running:
            try:
                self._step_control_once()
            except Exception as exc:
                with self._lock:
                    self._traj_error = str(exc)
                    self._imp_error = str(exc)
                    self._traj_active = False
                    self._imp_active = False
                    self._traj_done_event.set()
                    self._imp_done_event.set()
            next_tick += self.dt
            sleep_s = next_tick - time.perf_counter()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            else:
                next_tick = time.perf_counter()


class _DaemonTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def serve_daemon(
    robot_cfg: PantheraRobotConfig,
    *,
    rate_hz: float = 250.0,
    park_on_exit: bool = True,
) -> None:
    """Run ``PantheraRTRunner`` as a standalone JSON-line TCP RPC server on ``control_rpc``."""
    parsed = urlparse(robot_cfg.control_rpc)
    host = parsed.hostname or "127.0.0.1"
    port = int(parsed.port or 4243)

    lock_f = HARDWARE_LOCK_PATH.open("w")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock_f.close()
        raise RuntimeError(
            f"Another Panthera hardware process already holds {HARDWARE_LOCK_PATH}. "
            "Stop it before starting the daemon."
        ) from exc

    runner = PantheraRTRunner(robot_cfg, rate_hz=rate_hz)
    runner.start()

    class Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            raw = self.rfile.readline()
            if not raw:
                return
            try:
                req = json.loads(raw.decode("utf-8"))
                op = req.get("op")
                if op == "ping":
                    resp: dict[str, Any] = {"ok": True}
                elif op == "snapshot":
                    resp = {"ok": True, "state": runner.snapshot_raw()}
                elif op == "move_gc":
                    rep = runner.move_gripper_center(
                        np.asarray(req["target_t_base_gc"], dtype=float),
                        speed_m_s=float(req.get("speed_m_s", 0.08)),
                    )
                    resp = {"ok": True, "report": rep}
                elif op == "move_joints":
                    st = runner.move_joints(
                        np.asarray(req["q_goal"], dtype=float),
                        duration_s=float(req.get("duration_s", 2.5)),
                    )
                    resp = {"ok": True, "state": st}
                elif op == "park":
                    st = runner.park(duration_s=req.get("duration_s"))
                    resp = {"ok": True, "state": st}
                elif op == "write_strokes":
                    plane = WritingPlaneConfig.from_dict(req["plane"])
                    if plane is None:
                        raise ValueError("write_strokes requires a valid writing_plane")
                    rep = runner.execute_impedance_strokes(
                        req["strokes_uv"],
                        plane,
                        pen_tip_offset_m=req.get("pen_tip_offset_m"),
                        normal_force_n=req.get("normal_force_n"),
                        tilt_deg=req.get("tilt_deg"),
                        yaw_in_plane_deg=float(req.get("yaw_in_plane_deg", 0.0)),
                        write_speed_m_s=req.get("write_speed_m_s"),
                        lift_m=req.get("lift_m"),
                        mode=req.get("mode"),
                    )
                    resp = {"ok": True, "report": rep}
                elif op == "gripper":
                    st = runner.command_gripper(float(req["pos_rad"]))
                    resp = {"ok": True, "state": st}
                elif op == "teach_mode":
                    runner.set_teach_mode(bool(req.get("enabled", False)))
                    resp = {"ok": True}
                elif op == "stop":
                    runner.stop_motion()
                    resp = {"ok": True}
                else:
                    resp = {"ok": False, "error": f"Unknown daemon op {op!r}"}
            except Exception as exc:
                resp = {"ok": False, "error": str(exc)}
            self.wfile.write((json.dumps(resp) + "\n").encode("utf-8"))

    print(
        f"[panthera.daemon] 250 Hz gravity+friction + QP-IK + impedance daemon listening on {host}:{port} "
        f"(max_joint_vel={runner.max_joint_vel_rad_s:.2f} rad/s)",
        flush=True,
    )
    srv = _DaemonTCPServer((host, port), Handler)

    def _handle_signal(signum, _frame) -> None:
        print(f"\n[panthera.daemon] Signal {signum} received — parking smoothly before exit...", flush=True)
        threading.Thread(target=srv.shutdown, daemon=True).start()

    prev_int = signal.signal(signal.SIGINT, _handle_signal)
    prev_term = signal.signal(signal.SIGTERM, _handle_signal)
    try:
        srv.serve_forever()
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        srv.server_close()
        runner.close(brake_on_exit=True, park_first=park_on_exit)
        try:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        finally:
            lock_f.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Panthera-HT 250 Hz gravity+impedance control daemon")
    ap.add_argument("--robot-config", type=Path, required=True)
    ap.add_argument("--rate-hz", type=float, default=250.0)
    ap.add_argument("--no-park-on-exit", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_panthera_config(args.robot_config)
    serve_daemon(cfg, rate_hz=args.rate_hz, park_on_exit=not args.no_park_on_exit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
