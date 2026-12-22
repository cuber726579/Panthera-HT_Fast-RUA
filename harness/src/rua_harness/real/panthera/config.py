"""Configuration loader and strict geometric/safety validators for Panthera-HT."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Fast-RUA repository root: harness/src/rua_harness/real/panthera/config.py -> parents[5]
FAST_RUA_ROOT = Path(__file__).resolve().parents[5]
HARNESS_ROOT = Path(__file__).resolve().parents[4]

MIN_SPEED_M_S = 0.01
MAX_SPEED_M_S = 0.25
DEFAULT_SPEED_M_S = 0.08

DEFAULT_MAX_JOINT_VEL_RAD_S = 0.50
HARD_MAX_JOINT_VEL_RAD_S = 1.00
DEFAULT_MAX_JOINT_JUMP_DEG = 95.0

DEFAULT_HOME_JOINTS_RAD = (0.0, 0.85, 1.35, -0.95, 0.0, 0.0)
DEFAULT_PARK_JOINTS_RAD = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def validate_intrinsics(k_raw: Any, name: str = "K") -> np.ndarray:
    """Validate a 3x3 pinhole camera intrinsic matrix."""
    k = np.asarray(k_raw, dtype=float)
    if k.shape != (3, 3) or not np.all(np.isfinite(k)):
        raise ValueError(f"{name} must be a finite 3x3 intrinsic matrix")
    if k[0, 0] <= 0.0 or k[1, 1] <= 0.0:
        raise ValueError(f"{name} focal lengths fx, fy must be positive")
    if not np.allclose(k[2], [0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError(f"{name} bottom row must be [0, 0, 1]")
    if abs(k[0, 1]) > 1e-3 or abs(k[1, 0]) > 1e-6:
        raise ValueError(f"{name} off-diagonal skew terms must be zero")
    return k.copy()


def validate_se3(mat_raw: Any, name: str = "transform", *, atol: float = 1e-4) -> np.ndarray:
    """Validate a 4x4 right-handed rigid homogeneous transform in meters."""
    mat = np.asarray(mat_raw, dtype=float)
    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
        raise ValueError(f"{name} must be a finite 4x4 matrix")
    if not np.allclose(mat[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError(f"{name} bottom row must be [0, 0, 0, 1]")
    rot = mat[:3, :3]
    if not np.allclose(rot.T @ rot, np.eye(3), atol=atol):
        raise ValueError(f"{name} rotation block must be orthonormal (R^T R = I)")
    det = float(np.linalg.det(rot))
    if not math.isclose(det, 1.0, abs_tol=atol):
        raise ValueError(f"{name} rotation block must be right-handed (det=+1, got {det:.6f})")
    u, _, vt = np.linalg.svd(rot)
    clean_rot = u @ np.diag([1.0, 1.0, float(np.linalg.det(u @ vt))]) @ vt
    clean = np.eye(4, dtype=float)
    clean[:3, :3] = clean_rot
    clean[:3, 3] = mat[:3, 3]
    return clean


def resolve_config_path(raw_path: str | Path, *, config_dir: Path | None = None) -> Path:
    """Resolve a path relative to Fast-RUA root first, then config file directory."""
    p = Path(raw_path).expanduser()
    if p.is_absolute():
        return p.resolve()
    candidate_root = (FAST_RUA_ROOT / p).resolve()
    if candidate_root.exists():
        return candidate_root
    if config_dir is not None:
        candidate_cfg = (config_dir / p).resolve()
        if candidate_cfg.exists():
            return candidate_cfg
    return candidate_root


def _unit_vec(v: Any, name: str) -> np.ndarray:
    arr = np.asarray(v, dtype=float).reshape(3)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 3-vector")
    norm = float(np.linalg.norm(arr))
    if norm < 1e-8:
        raise ValueError(f"{name} must be non-zero")
    return arr / norm


@dataclass(frozen=True)
class WritingPlaneConfig:
    """3D writing surface plane frame in robot ``base_link`` coordinates (horizontal, tilted, or vertical).

    Right-handed basis:
      - ``p0``: origin on the writing surface (meters)
      - ``u_hat``: writing right direction (+u)
      - ``v_hat``: writing up direction (+v)
      - ``n_hat = u_hat x v_hat``: outward surface normal pointing away from the board toward the robot
    """

    p0: np.ndarray
    u_hat: np.ndarray
    v_hat: np.ndarray
    n_hat: np.ndarray
    width_m: float = 0.24
    height_m: float = 0.16
    default_tilt_deg: float = 12.0

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "WritingPlaneConfig | None":
        if not cfg:
            return None
        data = dict(cfg)
        if data.get("p0") is None:
            return None
        p0 = np.asarray(data["p0"], dtype=float).reshape(3)
        if not np.all(np.isfinite(p0)):
            raise ValueError("writing_plane.p0 must be a finite 3-vector")
        u_hat = _unit_vec(data.get("u_hat", [0.0, -1.0, 0.0]), "writing_plane.u_hat")
        n_raw = _unit_vec(data.get("n_hat", [0.0, 0.0, 1.0]), "writing_plane.n_hat")
        # Gram-Schmidt orthonormalization preserving n_hat and projecting u_hat into plane
        u_proj = u_hat - float(np.dot(u_hat, n_raw)) * n_raw
        u_hat = _unit_vec(u_proj, "writing_plane.u_hat (projected)")
        v_hat = _unit_vec(np.cross(n_raw, u_hat), "writing_plane.v_hat")
        if data.get("v_hat") is not None:
            v_given = _unit_vec(data["v_hat"], "writing_plane.v_hat")
            if float(np.dot(v_hat, v_given)) < 0.0:
                u_hat = -u_hat
                v_hat = _unit_vec(np.cross(n_raw, u_hat), "writing_plane.v_hat")
        n_hat = _unit_vec(np.cross(u_hat, v_hat), "writing_plane.n_hat")
        width_m = float(data.get("width_m", 0.24))
        height_m = float(data.get("height_m", 0.16))
        tilt_deg = float(data.get("default_tilt_deg", 12.0))
        if width_m <= 0.0 or height_m <= 0.0:
            raise ValueError("writing_plane width_m and height_m must be positive")
        if not (0.0 <= tilt_deg <= 45.0):
            raise ValueError("writing_plane.default_tilt_deg must be within [0, 45] deg")
        return cls(
            p0=p0.copy(),
            u_hat=u_hat,
            v_hat=v_hat,
            n_hat=n_hat,
            width_m=width_m,
            height_m=height_m,
            default_tilt_deg=tilt_deg,
        )

    def to_world(self, u: float, v: float, n: float = 0.0) -> np.ndarray:
        """Map plane coordinates ``(u, v, n)`` in meters to ``base_link`` 3D position."""
        return self.p0 + float(u) * self.u_hat + float(v) * self.v_hat + float(n) * self.n_hat

    def world_to_uvn(self, xyz: np.ndarray) -> np.ndarray:
        """Project a ``base_link`` 3D point onto ``(u, v, n)`` plane coordinates."""
        rel = np.asarray(xyz, dtype=float).reshape(3) - self.p0
        return np.array(
            [
                float(np.dot(rel, self.u_hat)),
                float(np.dot(rel, self.v_hat)),
                float(np.dot(rel, self.n_hat)),
            ],
            dtype=float,
        )

    def pen_rotation(
        self,
        *,
        tilt_deg: float | None = None,
        yaw_in_plane_deg: float = 0.0,
    ) -> np.ndarray:
        """Right-handed TCP rotation ``R_base_tcp`` aligned to the plane with ``tilt_deg`` from ``-n_hat``.

        Matches Panthera-HT / ``rua_harness.benches.pose`` convention:
          - Column 0 (+X): pen approach axis pointing toward ``-n_hat``, tilted by ``tilt_deg`` toward ``+v_hat``
            (for a horizontal table ``n_hat=[0,0,1], u_hat=[0,-1,0], v_hat=[1,0,0]`` and ``tilt_deg=12``,
            this produces exact ``pitch=78 deg, yaw=0 deg, roll=0 deg``).
          - Column 1 (+Y): finger closure axis (``-u_hat`` at ``yaw_in_plane_deg=0``).
          - Column 2 (+Z): ``+X x +Y``.
        """
        tilt_rad = math.radians(self.default_tilt_deg if tilt_deg is None else float(tilt_deg))
        yaw_rad = math.radians(float(yaw_in_plane_deg))
        u_rot = math.cos(yaw_rad) * self.u_hat + math.sin(yaw_rad) * self.v_hat
        v_rot = -math.sin(yaw_rad) * self.u_hat + math.cos(yaw_rad) * self.v_hat

        x_axis = _unit_vec(
            math.cos(tilt_rad) * (-self.n_hat) + math.sin(tilt_rad) * v_rot,
            "pen_rotation.x_axis",
        )
        y_axis = _unit_vec(-u_rot, "pen_rotation.y_axis")
        z_axis = _unit_vec(np.cross(x_axis, y_axis), "pen_rotation.z_axis")
        y_axis = _unit_vec(np.cross(z_axis, x_axis), "pen_rotation.y_axis")
        return np.column_stack([x_axis, y_axis, z_axis])

    def to_dict(self) -> dict[str, Any]:
        return {
            "p0": [round(float(x), 6) for x in self.p0],
            "u_hat": [round(float(x), 6) for x in self.u_hat],
            "v_hat": [round(float(x), 6) for x in self.v_hat],
            "n_hat": [round(float(x), 6) for x in self.n_hat],
            "width_m": round(float(self.width_m), 4),
            "height_m": round(float(self.height_m), 4),
            "default_tilt_deg": round(float(self.default_tilt_deg), 2),
        }


def fit_3d_writing_plane(
    points_xyz: list[np.ndarray] | np.ndarray,
    *,
    normal_hint: list[float] | np.ndarray | None = None,
    default_tilt_deg: float = 12.0,
) -> tuple[WritingPlaneConfig, float]:
    """Fit a 3D writing plane via SVD from >= 3 non-collinear points in ``base_link`` frame.

    Works for horizontal tabletops, angled easels, and vertical whiteboards.
    If 4 corner points are provided in order ``[BL, BR, TL, TR]`` (or 3 points ``[BL, BR, TL]``),
    ``u_hat`` aligns with ``BR - BL`` and ``v_hat`` with ``TL - BL``.
    Returns ``(WritingPlaneConfig, rms_residual_m)``.
    """
    pts = np.asarray(points_xyz, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 3:
        raise ValueError("fit_3d_writing_plane requires an (N, 3) array of at least 3 points")
    if not np.all(np.isfinite(pts)):
        raise ValueError("fit_3d_writing_plane points must be finite")

    centroid = np.mean(pts, axis=0)
    centered = pts - centroid
    _, svals, vt = np.linalg.svd(centered, full_matrices=False)
    if svals[1] < 1e-4:
        raise ValueError("Writing plane calibration points are collinear")

    n_hat = vt[2].copy()
    if normal_hint is not None:
        hint = _unit_vec(normal_hint, "normal_hint")
        if float(np.dot(n_hat, hint)) < 0.0:
            n_hat = -n_hat
    else:
        # Tabletop: outward normal points +Z; vertical board in front of arm: points -X toward base
        if abs(float(n_hat[2])) >= 0.5:
            if n_hat[2] < 0.0:
                n_hat = -n_hat
        elif float(n_hat[0]) > 0.0:
            n_hat = -n_hat

    # Derive u_hat (right) from ordered corner points when available, else project robot right [0,-1,0]
    u_candidate = pts[1] - pts[0]
    u_proj = u_candidate - float(np.dot(u_candidate, n_hat)) * n_hat
    if float(np.linalg.norm(u_proj)) < 1e-4:
        ref = np.array([0.0, -1.0, 0.0], dtype=float)
        if abs(float(np.dot(ref, n_hat))) > 0.9:
            ref = np.array([1.0, 0.0, 0.0], dtype=float)
        u_proj = ref - float(np.dot(ref, n_hat)) * n_hat
    u_hat = _unit_vec(u_proj, "u_hat")
    v_hat = _unit_vec(np.cross(n_hat, u_hat), "v_hat")
    if pts.shape[0] >= 3:
        v_obs = pts[2] - pts[0]
        if float(np.dot(v_obs, v_hat)) < 0.0:
            # Keep right-handedness (u x v = n) by checking if normal_hint was omitted
            if normal_hint is None:
                n_hat = -n_hat
                v_hat = _unit_vec(np.cross(n_hat, u_hat), "v_hat")
            else:
                u_hat = -u_hat
                v_hat = _unit_vec(np.cross(n_hat, u_hat), "v_hat")
    n_hat = _unit_vec(np.cross(u_hat, v_hat), "n_hat")

    residuals = centered @ n_hat
    rms_m = float(np.sqrt(np.mean(residuals ** 2)))
    u_coords = centered @ u_hat
    v_coords = centered @ v_hat
    width_m = max(0.05, float(np.max(u_coords) - np.min(u_coords)))
    height_m = max(0.05, float(np.max(v_coords) - np.min(v_coords)))

    plane = WritingPlaneConfig(
        p0=centroid,
        u_hat=u_hat,
        v_hat=v_hat,
        n_hat=n_hat,
        width_m=width_m,
        height_m=height_m,
        default_tilt_deg=float(default_tilt_deg),
    )
    return plane, rms_m


@dataclass(frozen=True)
class ImpedanceWritingConfig:
    """250 Hz compliant contact writing parameters on a 3D plane.

    Modes:
      - ``mit_compliant`` (default, recommended for Panthera-HT USB-CDC): keeps onboard 20 kHz
        motor MIT PD active at softened writing gains (``write_mit_kp``/``write_mit_kd``) with
        smoothly ramped normal pressing force feedforward ``J_tip^T (-F_n * n_hat)`` + gravity comp.
      - ``torque_impedance`` (optional): pure torque outer-loop impedance with conservative
        Panthera-safe gains and hover static torque bias compensation.
    """

    mode: str = "mit_compliant"
    write_mit_kp: tuple[float, ...] = (20.0, 34.0, 40.0, 16.0, 10.0, 7.0)
    write_mit_kd: tuple[float, ...] = (2.5, 4.0, 4.5, 2.0, 1.2, 0.8)
    max_press_torque_nm: float = 4.0
    ramp_s: float = 0.08
    k_tangent_n_m: float = 90.0
    d_tangent_ns_m: float = 4.5
    k_normal_n_m: float = 50.0
    d_normal_ns_m: float = 3.0
    k_rot_nm_rad: float = 4.0
    d_rot_nms_rad: float = 0.35
    normal_force_n: float = 1.2
    max_normal_force_n: float = 4.0
    max_tangent_force_n: float = 18.0
    max_penetration_m: float = 0.012
    lift_m: float = 0.015
    touch_speed_m_s: float = 0.025
    write_speed_m_s: float = 0.045
    travel_speed_m_s: float = 0.08
    retract_speed_m_s: float = 0.06
    step_m: float = 0.002
    joint_kd_damping: tuple[float, ...] = (0.4, 0.4, 0.3, 0.2, 0.15, 0.1)

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "ImpedanceWritingConfig":
        d = dict(cfg or {})
        mode = str(d.get("mode", "mit_compliant")).strip().lower()
        if mode not in ("mit_compliant", "torque_impedance"):
            raise ValueError(f"impedance_writing.mode must be mit_compliant or torque_impedance, got {mode!r}")
        wkp = tuple(float(v) for v in d.get("write_mit_kp", (20.0, 34.0, 40.0, 16.0, 10.0, 7.0)))
        wkd = tuple(float(v) for v in d.get("write_mit_kd", (2.5, 4.0, 4.5, 2.0, 1.2, 0.8)))
        kd = tuple(float(v) for v in d.get("joint_kd_damping", (0.4, 0.4, 0.3, 0.2, 0.15, 0.1)))
        if len(wkp) != 6 or len(wkd) != 6 or len(kd) != 6:
            raise ValueError("impedance_writing joint gain arrays must each have 6 elements")
        out = cls(
            mode=mode,
            write_mit_kp=wkp,
            write_mit_kd=wkd,
            max_press_torque_nm=float(d.get("max_press_torque_nm", 4.0)),
            ramp_s=max(0.02, float(d.get("ramp_s", 0.08))),
            k_tangent_n_m=float(d.get("k_tangent_n_m", 90.0)),
            d_tangent_ns_m=float(d.get("d_tangent_ns_m", 4.5)),
            k_normal_n_m=float(d.get("k_normal_n_m", 50.0)),
            d_normal_ns_m=float(d.get("d_normal_ns_m", 3.0)),
            k_rot_nm_rad=float(d.get("k_rot_nm_rad", 4.0)),
            d_rot_nms_rad=float(d.get("d_rot_nms_rad", 0.35)),
            normal_force_n=float(d.get("normal_force_n", 1.2)),
            max_normal_force_n=float(d.get("max_normal_force_n", 4.0)),
            max_tangent_force_n=float(d.get("max_tangent_force_n", 18.0)),
            max_penetration_m=float(d.get("max_penetration_m", 0.012)),
            lift_m=float(d.get("lift_m", 0.015)),
            touch_speed_m_s=float(d.get("touch_speed_m_s", 0.025)),
            write_speed_m_s=float(d.get("write_speed_m_s", 0.045)),
            travel_speed_m_s=float(d.get("travel_speed_m_s", 0.08)),
            retract_speed_m_s=float(d.get("retract_speed_m_s", 0.06)),
            step_m=float(d.get("step_m", 0.002)),
            joint_kd_damping=kd,
        )
        if not (0.0 <= out.normal_force_n <= out.max_normal_force_n <= 8.0):
            raise ValueError("impedance_writing normal force limits invalid")
        if not (0.002 <= out.max_penetration_m <= 0.03):
            raise ValueError("impedance_writing.max_penetration_m must be in [0.002, 0.03] m")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "write_mit_kp": list(self.write_mit_kp),
            "write_mit_kd": list(self.write_mit_kd),
            "max_press_torque_nm": self.max_press_torque_nm,
            "ramp_s": self.ramp_s,
            "k_tangent_n_m": self.k_tangent_n_m,
            "d_tangent_ns_m": self.d_tangent_ns_m,
            "k_normal_n_m": self.k_normal_n_m,
            "d_normal_ns_m": self.d_normal_ns_m,
            "k_rot_nm_rad": self.k_rot_nm_rad,
            "d_rot_nms_rad": self.d_rot_nms_rad,
            "normal_force_n": self.normal_force_n,
            "max_normal_force_n": self.max_normal_force_n,
            "max_tangent_force_n": self.max_tangent_force_n,
            "max_penetration_m": self.max_penetration_m,
            "lift_m": self.lift_m,
            "touch_speed_m_s": self.touch_speed_m_s,
            "write_speed_m_s": self.write_speed_m_s,
            "travel_speed_m_s": self.travel_speed_m_s,
            "retract_speed_m_s": self.retract_speed_m_s,
            "step_m": self.step_m,
            "joint_kd_damping": list(self.joint_kd_damping),
        }


@dataclass(frozen=True)
class FrictionCompConfig:
    """Joint Coulomb + viscous friction compensation feedforward."""

    enabled: bool = True
    fc_nm: tuple[float, ...] = (0.25, 0.25, 0.20, 0.12, 0.08, 0.06)
    fv_nms: tuple[float, ...] = (0.08, 0.08, 0.06, 0.04, 0.03, 0.02)
    vel_deadband_rad_s: float = 0.02

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "FrictionCompConfig":
        d = dict(cfg or {})
        fc = tuple(float(v) for v in d.get("fc_nm", (0.25, 0.25, 0.20, 0.12, 0.08, 0.06)))
        fv = tuple(float(v) for v in d.get("fv_nms", (0.08, 0.08, 0.06, 0.04, 0.03, 0.02)))
        if len(fc) != 6 or len(fv) != 6:
            raise ValueError("friction_comp.fc_nm and fv_nms must each contain 6 values")
        return cls(
            enabled=bool(d.get("enabled", True)),
            fc_nm=fc,
            fv_nms=fv,
            vel_deadband_rad_s=max(1e-3, float(d.get("vel_deadband_rad_s", 0.02))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "fc_nm": list(self.fc_nm),
            "fv_nms": list(self.fv_nms),
            "vel_deadband_rad_s": self.vel_deadband_rad_s,
        }


@dataclass(frozen=True)
class CameraSpec:
    role: str  # canonical internal role: 'head' or 'wrist'
    harness_name: str  # 'over_shoulder' or 'wrist'
    backend: str  # 'realsense', 'orbbec', 'zed', or 'mock'
    serial: str
    fps: int
    image_size: tuple[int, int]  # (width, height)
    output_size: tuple[int, int]  # (width, height), default (640, 360)
    k: np.ndarray
    transform_name: str
    transform: np.ndarray | None
    use_urdf_extrinsic: bool
    urdf_parent_link: str
    urdf_camera_joint: str
    urdf_camera_link: str
    extrinsic_delta: np.ndarray
    use_live_intrinsics_in_readonly: bool = True
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class WorkspaceBounds:
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float
    enabled: bool = False

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "WorkspaceBounds":
        data = dict(cfg or {})
        enabled = bool(data.get("enabled", False))
        x = data.get("x_m", [0.10, 0.78])
        y = data.get("y_m", [-0.55, 0.55])
        z = data.get("z_m", [-0.15, 0.70])
        for axis, pair in (("x_m", x), ("y_m", y), ("z_m", z)):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"workspace_bounds.{axis} must be [min, max]")
            lo, hi = float(pair[0]), float(pair[1])
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
                raise ValueError(f"workspace_bounds.{axis} must be finite with min < max")
        return cls(
            x_min=float(x[0]),
            x_max=float(x[1]),
            y_min=float(y[0]),
            y_max=float(y[1]),
            z_min=float(z[0]),
            z_max=float(z[1]),
            enabled=enabled,
        )

    def contains(self, xyz: np.ndarray) -> tuple[bool, str]:
        p = np.asarray(xyz, dtype=float).reshape(3)
        if not np.all(np.isfinite(p)):
            return False, "non-finite target coordinates"
        if not self.enabled:
            return True, "ok"
        if not (self.x_min <= p[0] <= self.x_max):
            return False, f"x={p[0]:.4f} m outside workspace [{self.x_min:.3f}, {self.x_max:.3f}] m"
        if not (self.y_min <= p[1] <= self.y_max):
            return False, f"y={p[1]:.4f} m outside workspace [{self.y_min:.3f}, {self.y_max:.3f}] m"
        if not (self.z_min <= p[2] <= self.z_max):
            return False, f"z={p[2]:.4f} m outside workspace [{self.z_min:.3f}, {self.z_max:.3f}] m"
        return True, "ok"

    def describe(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "x_m": [self.x_min, self.x_max],
            "y_m": [self.y_min, self.y_max],
            "z_m": [self.z_min, self.z_max],
        }


@dataclass(frozen=True)
class GripperConfig:
    max_width_m: float = 0.082
    open_pos_rad: float = 1.6
    close_pos_rad: float = 0.0
    pad_advance_m: float = 0.0
    default_vel_rad_s: float = 0.5
    default_max_torque_nm: float = 0.5

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "GripperConfig":
        data = dict(cfg or {})
        out = cls(
            max_width_m=float(data.get("max_width_m", 0.082)),
            open_pos_rad=float(data.get("open_pos_rad", 1.6)),
            close_pos_rad=float(data.get("close_pos_rad", 0.0)),
            pad_advance_m=float(data.get("pad_advance_m", 0.0)),
            default_vel_rad_s=float(data.get("default_vel_rad_s", 0.5)),
            default_max_torque_nm=float(data.get("default_max_torque_nm", 0.5)),
        )
        if out.max_width_m <= 0.0 or not math.isfinite(out.max_width_m):
            raise ValueError("gripper.max_width_m must be finite and positive")
        if math.isclose(out.open_pos_rad, out.close_pos_rad, abs_tol=1e-6):
            raise ValueError("gripper.open_pos_rad and close_pos_rad must differ")
        if out.pad_advance_m < 0.0 or not math.isfinite(out.pad_advance_m):
            raise ValueError("gripper.pad_advance_m must be finite and non-negative")
        return out

    def pos_rad_to_opening(self, pos_rad: float) -> float:
        """Normalize raw gripper motor position (rad) to [0.0 (closed), 1.0 (open)]."""
        span = self.open_pos_rad - self.close_pos_rad
        raw = (float(pos_rad) - self.close_pos_rad) / span
        return float(np.clip(raw, 0.0, 1.0))

    def opening_to_pos_rad(self, opening: float) -> float:
        """Map normalized opening [0.0..1.0] to Panthera gripper motor target (rad)."""
        val = float(np.clip(float(opening), 0.0, 1.0))
        return float(self.close_pos_rad + val * (self.open_pos_rad - self.close_pos_rad))

    def pos_rad_to_width_m(self, pos_rad: float) -> float:
        """Estimate physical finger gap (meters) from raw gripper motor angle."""
        return float(self.max_width_m * self.pos_rad_to_opening(pos_rad))


@dataclass(frozen=True)
class PantheraRobotConfig:
    can_interface: str
    panthera_sdk_dir: Path
    follower_config_path: Path
    urdf_path: Path
    control_rpc: str
    pen_tip_offset_m: float
    motion_speed_m_s: float
    mit_kp: tuple[float, ...]
    mit_kd: tuple[float, ...]
    flange_link: str
    tcp_link: str
    t_tcp_link_offset: np.ndarray
    gripper: GripperConfig
    cameras: dict[str, CameraSpec]  # keyed by harness_name: 'over_shoulder', 'wrist'
    table_guard: dict[str, Any]
    workspace_bounds: WorkspaceBounds
    calibration_review: dict[str, Any]
    follower_yaml: dict[str, Any]
    raw: dict[str, Any]
    writing_plane: WritingPlaneConfig | None = None
    impedance_writing: ImpedanceWritingConfig = field(default_factory=ImpedanceWritingConfig)
    friction_comp: FrictionCompConfig = field(default_factory=FrictionCompConfig)
    home_joints_rad: tuple[float, ...] = DEFAULT_HOME_JOINTS_RAD
    park_joints_rad: tuple[float, ...] = DEFAULT_PARK_JOINTS_RAD
    max_joint_vel_rad_s: float = DEFAULT_MAX_JOINT_VEL_RAD_S
    max_joint_jump_deg: float = DEFAULT_MAX_JOINT_JUMP_DEG


def _normalize_cameras_input(raw_cams: Any) -> list[dict[str, Any]]:
    """Support both list-style ``cameras: [{role: ...}, ...]`` and dict-style ``cameras: {top: {...}, wrist: {...}}``."""
    if isinstance(raw_cams, list):
        return [dict(c) for c in raw_cams]
    if isinstance(raw_cams, dict):
        out: list[dict[str, Any]] = []
        for role_key, entry in raw_cams.items():
            c = dict(entry or {})
            c.setdefault("role", role_key)
            out.append(c)
        return out
    raise ValueError("Provide exactly two camera configs: one head/top/external and one wrist")


def load_panthera_config(
    source: str | Path | dict[str, Any],
    *,
    require_files: bool = True,
    require_gripper_installed: bool = True,
) -> PantheraRobotConfig:
    """Load and validate a Panthera-HT adapter JSON config (targets Panthera-HT_SDK v1 by default)."""
    config_dir: Path | None = None
    if isinstance(source, (str, Path)):
        cfg_path = Path(source).expanduser().resolve()
        config_dir = cfg_path.parent
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    elif isinstance(source, dict):
        raw = dict(source)
    else:
        raise TypeError(f"Unsupported config source: {type(source)!r}")

    sdk_dir = resolve_config_path(
        raw.get("panthera_sdk_dir", "../Panthera-HT_SDK/panthera_python"),
        config_dir=config_dir,
    )
    follower_path = resolve_config_path(
        raw.get(
            "follower_config_path",
            "../Panthera-HT_SDK/panthera_python/robot_param/Follower.yaml",
        ),
        config_dir=config_dir,
    )

    follower_yaml: dict[str, Any] = {}
    if follower_path.exists():
        follower_yaml = yaml.safe_load(follower_path.read_text(encoding="utf-8")) or {}
        if require_gripper_installed:
            installed = follower_yaml.get("robot", {}).get("gripper_installed")
            if installed is not True:
                raise ValueError(
                    f"Follower.yaml ({follower_path}) must set robot.gripper_installed: true "
                    f"(got {installed!r})"
                )
    elif require_files:
        raise FileNotFoundError(f"Panthera Follower.yaml not found: {follower_path}")

    if "urdf_path" in raw and raw["urdf_path"]:
        urdf_path = resolve_config_path(raw["urdf_path"], config_dir=config_dir)
    elif follower_yaml.get("urdf", {}).get("file_path"):
        urdf_path = (follower_path.parent / follower_yaml["urdf"]["file_path"]).resolve()
    else:
        urdf_path = resolve_config_path(
            "../Panthera-HT_SDK/panthera_python/Panthera-HT_description_V1.1.0/urdf/"
            "Panthera-HT_description_V1.1.0_follower.urdf",
            config_dir=config_dir,
        )
    if require_files and not urdf_path.exists():
        raise FileNotFoundError(f"Panthera URDF not found: {urdf_path}")

    pen_tip_offset_m = float(raw.get("pen_tip_offset_m", 0.065))
    if not math.isfinite(pen_tip_offset_m) or not (0.0 <= pen_tip_offset_m <= 0.30):
        raise ValueError("pen_tip_offset_m must be within [0.0, 0.30] meters")

    motion_speed_m_s = float(raw.get("motion_speed_m_s", DEFAULT_SPEED_M_S))
    if (
        isinstance(raw.get("motion_speed_m_s"), bool)
        or not math.isfinite(motion_speed_m_s)
        or not (MIN_SPEED_M_S <= motion_speed_m_s <= MAX_SPEED_M_S)
    ):
        raise ValueError(
            f"motion_speed_m_s must be within [{MIN_SPEED_M_S}, {MAX_SPEED_M_S}] m/s"
        )

    max_joint_vel_rad_s = float(raw.get("max_joint_vel_rad_s", DEFAULT_MAX_JOINT_VEL_RAD_S))
    if not math.isfinite(max_joint_vel_rad_s) or not (0.05 <= max_joint_vel_rad_s <= HARD_MAX_JOINT_VEL_RAD_S):
        raise ValueError(
            f"max_joint_vel_rad_s must be within [0.05, {HARD_MAX_JOINT_VEL_RAD_S}] rad/s "
            f"(got {max_joint_vel_rad_s!r})"
        )

    max_joint_jump_deg = float(raw.get("max_joint_jump_deg", DEFAULT_MAX_JOINT_JUMP_DEG))
    if not math.isfinite(max_joint_jump_deg) or not (10.0 <= max_joint_jump_deg <= 180.0):
        raise ValueError("max_joint_jump_deg must be within [10, 180] deg")

    home_joints_rad = tuple(float(v) for v in raw.get("home_joints_rad", DEFAULT_HOME_JOINTS_RAD))
    park_joints_rad = tuple(float(v) for v in raw.get("park_joints_rad", DEFAULT_PARK_JOINTS_RAD))
    if len(home_joints_rad) != 6 or len(park_joints_rad) != 6:
        raise ValueError("home_joints_rad and park_joints_rad must each contain 6 joint angles")

    tool_cfg = dict(raw.get("tool_frame") or {})
    flange_link = str(tool_cfg.get("flange_link", "link6"))
    tcp_link = str(tool_cfg.get("tcp_link", "gripper_center_link"))
    t_tcp_link_offset = validate_se3(
        tool_cfg.get("T_tcp_link_offset", np.eye(4)),
        "tool_frame.T_tcp_link_offset",
    )

    gripper = GripperConfig.from_dict(raw.get("gripper"))
    workspace_bounds = WorkspaceBounds.from_dict(raw.get("workspace_bounds"))
    writing_plane = WritingPlaneConfig.from_dict(raw.get("writing_plane"))
    impedance_writing = ImpedanceWritingConfig.from_dict(raw.get("impedance_writing"))
    friction_comp = FrictionCompConfig.from_dict(raw.get("friction_comp"))

    cam_entries = _normalize_cameras_input(raw.get("cameras"))
    if len(cam_entries) != 2:
        raise ValueError("Provide exactly two camera configs: one head/top/external and one wrist")

    cameras: dict[str, CameraSpec] = {}
    for c in cam_entries:
        raw_role = str(c.get("role", "")).strip().lower()
        if raw_role in ("head", "top", "external", "over_shoulder", "third_person"):
            role = "head"
            harness_name = "over_shoulder"
            expected_tf = "T_base_camera"
        elif raw_role in ("wrist", "hand"):
            role = "wrist"
            harness_name = "wrist"
            expected_tf = "T_flange_camera"
        else:
            raise ValueError(f"Unknown camera role {raw_role!r}; expected 'head'/'top' or 'wrist'")

        if harness_name in cameras:
            raise ValueError(f"Duplicate camera role for {harness_name!r}")

        if c.get("translation_units", "meters") != "meters":
            raise ValueError(f"Camera {role} translation_units must be 'meters'")

        tf_name = str(c.get("transform_name", expected_tf))
        if tf_name != expected_tf:
            raise ValueError(f"Camera {role} transform_name must be {expected_tf!r}, got {tf_name!r}")

        img_size = c.get("image_size", [1280, 720])
        out_size = c.get("output_size", [640, 360])
        for label, sz in (("image_size", img_size), ("output_size", out_size)):
            if (
                not isinstance(sz, (list, tuple))
                or len(sz) != 2
                or int(sz[0]) <= 0
                or int(sz[1]) <= 0
            ):
                raise ValueError(f"Camera {role} {label} must be [width, height] > 0")

        k_mat = validate_intrinsics(c["K"], f"cameras[{role}].K")
        use_urdf_extrinsic = bool(c.get("use_urdf_extrinsic", role == "wrist"))
        transform_mat: np.ndarray | None = None
        if c.get("transform") is not None:
            transform_mat = validate_se3(c["transform"], f"cameras[{role}].transform")
        elif not use_urdf_extrinsic:
            raise ValueError(f"Camera {role} requires a 4x4 'transform' when use_urdf_extrinsic=False")

        extrinsic_delta = validate_se3(
            c.get("extrinsic_delta", np.eye(4)),
            f"cameras[{role}].extrinsic_delta",
        )

        cameras[harness_name] = CameraSpec(
            role=role,
            harness_name=harness_name,
            backend=str(c.get("backend", "realsense")).strip().lower(),
            serial=str(c.get("serial", "")).strip(),
            fps=int(c.get("fps", 30)),
            image_size=(int(img_size[0]), int(img_size[1])),
            output_size=(int(out_size[0]), int(out_size[1])),
            k=k_mat,
            transform_name=tf_name,
            transform=transform_mat,
            use_urdf_extrinsic=use_urdf_extrinsic,
            urdf_parent_link=str(c.get("urdf_parent_link", flange_link)),
            urdf_camera_joint=str(c.get("urdf_camera_joint", "camera_joint")),
            urdf_camera_link=str(c.get("urdf_camera_link", "camera_link")),
            extrinsic_delta=extrinsic_delta,
            use_live_intrinsics_in_readonly=bool(c.get("use_live_intrinsics_in_readonly", True)),
            raw=c,
        )

    if set(cameras) != {"over_shoulder", "wrist"}:
        raise ValueError("Configuration must define one head/top/external camera and one wrist camera")

    mit_kp = tuple(float(v) for v in raw.get("mit_kp", [30.0, 50.0, 60.0, 25.0, 15.0, 10.0]))
    mit_kd = tuple(float(v) for v in raw.get("mit_kd", [3.0, 5.0, 6.0, 2.5, 1.5, 1.0]))
    if len(mit_kp) != 6 or len(mit_kd) != 6:
        raise ValueError("mit_kp and mit_kd must each contain 6 joint gain values")

    return PantheraRobotConfig(
        can_interface=str(raw.get("serial_port", raw.get("can_interface", "/dev/ttyACM"))),
        panthera_sdk_dir=sdk_dir,
        follower_config_path=follower_path,
        urdf_path=urdf_path,
        control_rpc=str(raw.get("control_rpc", "tcp://127.0.0.1:4243")),
        pen_tip_offset_m=pen_tip_offset_m,
        motion_speed_m_s=motion_speed_m_s,
        mit_kp=mit_kp,
        mit_kd=mit_kd,
        flange_link=flange_link,
        tcp_link=tcp_link,
        t_tcp_link_offset=t_tcp_link_offset,
        gripper=gripper,
        cameras=cameras,
        table_guard=dict(raw.get("table_guard") or {}),
        workspace_bounds=workspace_bounds,
        calibration_review=dict(raw.get("calibration_review") or {}),
        follower_yaml=follower_yaml,
        raw=raw,
        writing_plane=writing_plane,
        impedance_writing=impedance_writing,
        friction_comp=friction_comp,
        home_joints_rad=home_joints_rad,
        park_joints_rad=park_joints_rad,
        max_joint_vel_rad_s=max_joint_vel_rad_s,
        max_joint_jump_deg=max_joint_jump_deg,
    )
