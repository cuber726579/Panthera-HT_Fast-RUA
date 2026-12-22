"""URDF forward/inverse kinematics and integrated D405 wrist camera extrinsic extraction.

Supports Pinocchio when installed (the primary runtime in the ``panthera`` conda environment),
with an exact pure-NumPy/SciPy URDF kinematic chain + geometric Jacobian fallback so offline
unit tests also run in minimal Python environments.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .config import validate_se3

try:
    import pinocchio as pin
except ImportError:  # pragma: no cover - exercised in non-pinocchio test envs
    pin = None


_COMMENTED_CAMERA_BLOCK_RE = re.compile(
    r"<!--\s*(<link\s+name=[\"']camera_link[\"']>.*?</joint>)\s*-->",
    flags=re.DOTALL,
)


def uncomment_urdf_camera_xml(urdf_xml: str) -> str:
    """Enable the built-in D405 ``camera_link`` / ``camera_joint`` block if commented out in V1.1.0 URDF."""
    return _COMMENTED_CAMERA_BLOCK_RE.sub(r"\1", urdf_xml)


def _parse_floats(attr: str | None, default: tuple[float, ...]) -> np.ndarray:
    if not attr:
        return np.asarray(default, dtype=float)
    vals = [float(v) for v in attr.strip().split()]
    if len(vals) != len(default):
        raise ValueError(f"Expected {len(default)} floats in URDF attribute {attr!r}")
    return np.asarray(vals, dtype=float)


def _origin_to_se3(origin_elem: ET.Element | None) -> np.ndarray:
    xyz = _parse_floats(None if origin_elem is None else origin_elem.get("xyz"), (0.0, 0.0, 0.0))
    rpy = _parse_floats(None if origin_elem is None else origin_elem.get("rpy"), (0.0, 0.0, 0.0))
    mat = np.eye(4, dtype=float)
    # URDF rpy="r p y" convention: fixed-axis roll (X) -> pitch (Y) -> yaw (Z) = Rz(y) @ Ry(p) @ Rx(r)
    mat[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    mat[:3, 3] = xyz
    return mat


def extract_urdf_d405_extrinsic(
    urdf_path: str | Path,
    *,
    parent_link: str = "link6",
    camera_joint: str = "camera_joint",
    camera_link: str = "camera_link",
    extrinsic_delta: np.ndarray | None = None,
) -> np.ndarray:
    """Extract ``T_{parent_link}_{camera_link}`` directly from Panthera-HT_description_V1.1.0 URDF.

    Handles both uncommented URDFs and the default V1.1.0 URDF where ``camera_link`` and
    ``camera_joint`` are wrapped in an XML comment block. Composes an optional 4x4
    ``extrinsic_delta`` on the right (in the optical camera frame).
    """
    urdf_file = Path(urdf_path)
    xml_text = uncomment_urdf_camera_xml(urdf_file.read_text(encoding="utf-8"))
    root = ET.fromstring(xml_text)

    # Build parent map to compose any fixed-joint chain from parent_link -> camera_link
    parent_of: dict[str, tuple[str, np.ndarray, str, str]] = {}
    for joint in root.findall("joint"):
        jname = joint.get("name", "")
        jtype = joint.get("type", "fixed")
        p_el, c_el = joint.find("parent"), joint.find("child")
        if p_el is None or c_el is None:
            continue
        p_name, c_name = p_el.get("link", ""), c_el.get("link", "")
        parent_of[c_name] = (p_name, _origin_to_se3(joint.find("origin")), jname, jtype)

    if camera_link not in parent_of:
        raise ValueError(
            f"Camera link {camera_link!r} (joint {camera_joint!r}) not found in URDF {urdf_file}"
        )

    t_parent_cam = np.eye(4, dtype=float)
    cursor = camera_link
    visited: set[str] = set()
    saw_expected_joint = False
    while cursor != parent_link:
        if cursor in visited or cursor not in parent_of:
            raise ValueError(
                f"No fixed kinematic path from {parent_link!r} to {camera_link!r} in {urdf_file}"
            )
        visited.add(cursor)
        p_name, t_step, jname, jtype = parent_of[cursor]
        if jtype != "fixed":
            raise ValueError(
                f"Joint {jname!r} between {parent_link!r} and {camera_link!r} is not fixed ({jtype})"
            )
        if jname == camera_joint:
            saw_expected_joint = True
        t_parent_cam = t_step @ t_parent_cam
        cursor = p_name

    if camera_joint and not saw_expected_joint:
        raise ValueError(
            f"Resolved {parent_link!r}->{camera_link!r} without traversing expected joint {camera_joint!r}"
        )

    if extrinsic_delta is not None:
        delta = validate_se3(extrinsic_delta, "extrinsic_delta")
        t_parent_cam = t_parent_cam @ delta

    return validate_se3(t_parent_cam, f"T_{parent_link}_{camera_link}")


@dataclass(frozen=True)
class _URDFJoint:
    name: str
    jtype: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


@dataclass
class FKSnapshot:
    q: np.ndarray
    t_base_flange: np.ndarray  # base_link -> link6
    t_base_gripper_center: np.ndarray  # base_link -> gripper_center_link
    t_base_tcp: np.ndarray  # base_link -> active TCP (includes tool_offset_m along +approach)
    t_base_pen_tip: np.ndarray  # base_link -> pen tip (always uses pen_tip_offset_m along +approach)
    t_base_wrist_camera: np.ndarray  # base_link -> D405 optical frame
    t_flange_tcp: np.ndarray  # link6 -> active TCP
    t_flange_pen_tip: np.ndarray  # link6 -> pen tip
    t_flange_camera: np.ndarray  # link6 -> D405 optical frame


@dataclass
class IKCheckReport:
    ok: bool
    reason: str
    q_solution: np.ndarray | None
    pos_err_m: float
    rot_err_deg: float
    min_sigma: float
    min_joint_margin_deg: float


class PantheraKinematics:
    """Forward kinematics, Jacobian, gravity torque, and damped-least-squares IK preflight."""

    def __init__(
        self,
        urdf_path: str | Path,
        *,
        base_link: str = "base_link",
        flange_link: str = "link6",
        tcp_link: str = "gripper_center_link",
        camera_joint: str = "camera_joint",
        camera_link: str = "camera_link",
        t_tcp_link_offset: np.ndarray | None = None,
        extrinsic_delta: np.ndarray | None = None,
        pen_tip_offset_m: float = 0.065,
        joint_limits: dict[str, list[float]] | None = None,
    ):
        self.urdf_path = Path(urdf_path).resolve()
        self.base_link = base_link
        self.flange_link = flange_link
        self.tcp_link = tcp_link
        self.camera_joint = camera_joint
        self.camera_link = camera_link
        self.t_tcp_link_offset = (
            np.eye(4, dtype=float)
            if t_tcp_link_offset is None
            else validate_se3(t_tcp_link_offset, "t_tcp_link_offset")
        )
        self.pen_tip_offset_m = float(pen_tip_offset_m)

        raw_xml = self.urdf_path.read_text(encoding="utf-8")
        self._xml_with_cam = uncomment_urdf_camera_xml(raw_xml)
        self._parse_xml_tree(self._xml_with_cam, joint_limits=joint_limits)

        self.t_flange_camera = extract_urdf_d405_extrinsic(
            self.urdf_path,
            parent_link=self.flange_link,
            camera_joint=self.camera_joint,
            camera_link=self.camera_link,
            extrinsic_delta=extrinsic_delta,
        )

        # Initialize Pinocchio models when available:
        # - _pin_kin_model includes uncommented camera_link for frame placement checks
        # - _pin_dyn_model uses original URDF XML so dynamics match Follower.yaml URDF mass config
        self._pin_kin_model = None
        self._pin_kin_data = None
        self._pin_dyn_model = None
        self._pin_dyn_data = None
        if pin is not None:
            self._pin_kin_model = pin.buildModelFromXML(self._xml_with_cam)
            self._pin_kin_data = self._pin_kin_model.createData()
            self._pin_dyn_model = pin.buildModelFromXML(raw_xml)
            self._pin_dyn_data = self._pin_dyn_model.createData()
            self._pin_dyn_model.gravity.linear = np.array([0.0, 0.0, -9.81])

    def _parse_xml_tree(
        self,
        xml_text: str,
        *,
        joint_limits: dict[str, list[float]] | None = None,
    ) -> None:
        root = ET.fromstring(xml_text)
        links = {el.get("name", "") for el in root.findall("link")}
        for required in (self.base_link, self.flange_link, self.tcp_link):
            if required not in links:
                raise ValueError(f"Required link {required!r} missing from URDF {self.urdf_path}")

        self._parent_joint: dict[str, _URDFJoint] = {}
        self._children: dict[str, list[_URDFJoint]] = {name: [] for name in links}
        for jel in root.findall("joint"):
            jname = jel.get("name", "")
            jtype = jel.get("type", "fixed")
            parent = jel.find("parent").get("link", "")
            child = jel.find("child").get("link", "")
            origin = _origin_to_se3(jel.find("origin"))
            axis = _parse_floats(
                None if jel.find("axis") is None else jel.find("axis").get("xyz"),
                (0.0, 0.0, 0.0),
            )
            lim = jel.find("limit")
            lower = float(lim.get("lower", "-3.14159265359")) if lim is not None else -math.pi
            upper = float(lim.get("upper", "3.14159265359")) if lim is not None else math.pi
            jobj = _URDFJoint(jname, jtype, parent, child, origin, axis, lower, upper)
            self._parent_joint[child] = jobj
            self._children.setdefault(parent, []).append(jobj)

        # Extract ordered active joint chain from base_link to tcp_link
        chain: list[_URDFJoint] = []
        cur = self.tcp_link
        while cur != self.base_link:
            j = self._parent_joint[cur]
            if j.jtype != "fixed":
                chain.append(j)
            cur = j.parent
        chain.reverse()
        self.joint_names = tuple(j.name for j in chain)
        self.nq = len(self.joint_names)
        if self.nq != 6:
            raise ValueError(f"Expected 6-DoF Panthera joint chain, found {self.nq}: {self.joint_names}")

        if joint_limits and "lower" in joint_limits and "upper" in joint_limits:
            lo = np.asarray(joint_limits["lower"], dtype=float)
            hi = np.asarray(joint_limits["upper"], dtype=float)
            if lo.shape != (self.nq,) or hi.shape != (self.nq,):
                raise ValueError(f"joint_limits must have length {self.nq}")
            self.joint_lower = lo.copy()
            self.joint_upper = hi.copy()
        else:
            self.joint_lower = np.asarray([j.lower for j in chain], dtype=float)
            self.joint_upper = np.asarray([j.upper for j in chain], dtype=float)

        # Fixed transform from flange_link (link6) -> tcp_link (gripper_center_link)
        self.t_flange_gripper_center = self._fixed_relative_transform(self.flange_link, self.tcp_link)

    def _fixed_relative_transform(self, parent_link: str, child_link: str) -> np.ndarray:
        t_rel = np.eye(4, dtype=float)
        cur = child_link
        while cur != parent_link:
            j = self._parent_joint[cur]
            if j.jtype != "fixed":
                raise ValueError(f"Non-fixed joint {j.name!r} between {parent_link!r} and {child_link!r}")
            t_rel = j.origin @ t_rel
            cur = j.parent
        return t_rel

    def flange_to_tcp_transform(self, tool_offset_m: float = 0.0) -> np.ndarray:
        """Compute ``T_{flange}_{tcp}`` with axial ``tool_offset_m`` along TCP +X (approach)."""
        axial = np.eye(4, dtype=float)
        axial[0, 3] = float(tool_offset_m)
        return self.t_flange_gripper_center @ self.t_tcp_link_offset @ axial

    def _forward_all_frames_numpy(self, q: np.ndarray) -> dict[str, np.ndarray]:
        q_map = {name: float(q[idx]) for idx, name in enumerate(self.joint_names)}
        placements: dict[str, np.ndarray] = {self.base_link: np.eye(4, dtype=float)}
        stack = [self.base_link]
        while stack:
            parent = stack.pop()
            t_parent = placements[parent]
            for j in self._children.get(parent, ()):
                t_joint = j.origin.copy()
                if j.jtype in ("revolute", "continuous"):
                    angle = q_map.get(j.name, 0.0)
                    axis = j.axis / float(np.linalg.norm(j.axis))
                    r_motion = Rotation.from_rotvec(axis * angle).as_matrix()
                    t_motion = np.eye(4, dtype=float)
                    t_motion[:3, :3] = r_motion
                    t_joint = t_joint @ t_motion
                elif j.jtype == "prismatic":
                    disp = q_map.get(j.name, 0.0)
                    t_motion = np.eye(4, dtype=float)
                    t_motion[:3, 3] = j.axis * disp
                    t_joint = t_joint @ t_motion
                placements[j.child] = t_parent @ t_joint
                stack.append(j.child)
        return placements

    def forward_kinematics(self, q: np.ndarray, *, tool_offset_m: float = 0.0) -> FKSnapshot:
        """Evaluate all key Panthera frames at joint vector ``q`` (6 rad)."""
        q_vec = np.asarray(q, dtype=float).reshape(self.nq)
        if not np.all(np.isfinite(q_vec)):
            raise ValueError("Joint positions q must be finite")

        if self._pin_kin_model is not None:
            q_pin = np.zeros(self._pin_kin_model.nq, dtype=float)
            for i, jname in enumerate(self.joint_names):
                jid = self._pin_kin_model.getJointId(jname)
                idx_q = self._pin_kin_model.joints[jid].idx_q
                q_pin[idx_q] = q_vec[i]
            pin.forwardKinematics(self._pin_kin_model, self._pin_kin_data, q_pin)
            pin.updateFramePlacements(self._pin_kin_model, self._pin_kin_data)
            t_base_flange = self._pin_kin_data.oMf[
                self._pin_kin_model.getFrameId(self.flange_link)
            ].homogeneous.copy()
            t_base_gc = self._pin_kin_data.oMf[
                self._pin_kin_model.getFrameId(self.tcp_link)
            ].homogeneous.copy()
        else:
            frames = self._forward_all_frames_numpy(q_vec)
            t_base_flange = frames[self.flange_link].copy()
            t_base_gc = frames[self.tcp_link].copy()

        t_flange_tcp = self.flange_to_tcp_transform(tool_offset_m=tool_offset_m)
        t_flange_pen = self.flange_to_tcp_transform(tool_offset_m=self.pen_tip_offset_m)
        t_base_tcp = t_base_flange @ t_flange_tcp
        t_base_pen = t_base_flange @ t_flange_pen
        t_base_cam = t_base_flange @ self.t_flange_camera

        return FKSnapshot(
            q=q_vec.copy(),
            t_base_flange=t_base_flange,
            t_base_gripper_center=t_base_gc,
            t_base_tcp=t_base_tcp,
            t_base_pen_tip=t_base_pen,
            t_base_wrist_camera=t_base_cam,
            t_flange_tcp=t_flange_tcp,
            t_flange_pen_tip=t_flange_pen,
            t_flange_camera=self.t_flange_camera.copy(),
        )

    def jacobian_world_aligned(self, q: np.ndarray, *, tool_offset_m: float = 0.0) -> np.ndarray:
        """Compute 6x6 world-aligned geometric Jacobian [v_xyz; omega_xyz] at the active TCP."""
        q_vec = np.asarray(q, dtype=float).reshape(self.nq)
        frames = self._forward_all_frames_numpy(q_vec)
        p_tcp = (frames[self.flange_link] @ self.flange_to_tcp_transform(tool_offset_m))[:3, 3]

        jac = np.zeros((6, self.nq), dtype=float)
        for idx, jname in enumerate(self.joint_names):
            # Find joint whose name == jname
            j = next(j_obj for j_obj in self._parent_joint.values() if j_obj.name == jname)
            t_joint_origin = frames[j.parent] @ j.origin
            p_j = t_joint_origin[:3, 3]
            axis_local = j.axis / float(np.linalg.norm(j.axis))
            axis_world = t_joint_origin[:3, :3] @ axis_local
            jac[:3, idx] = np.cross(axis_world, p_tcp - p_j)
            jac[3:, idx] = axis_world
        return jac

    def gravity_torque(self, q: np.ndarray) -> np.ndarray:
        """Compute gravity compensation torque G(q) in Nm via Pinocchio."""
        q_vec = np.asarray(q, dtype=float).reshape(self.nq)
        if self._pin_dyn_model is None:
            raise RuntimeError("Pinocchio is required for live gravity torque computation")
        return np.asarray(
            pin.computeGeneralizedGravity(self._pin_dyn_model, self._pin_dyn_data, q_vec),
            dtype=float,
        ).copy()

    def check_ik_reachability(
        self,
        q_seed: np.ndarray,
        target_t_base_tcp: np.ndarray,
        *,
        tool_offset_m: float = 0.0,
        max_iter: int = 120,
        pos_tol_m: float = 1.5e-3,
        rot_tol_deg: float = 1.0,
        damping: float = 2e-2,
        min_sigma_limit: float = 0.008,
        joint_margin_rad: float = 0.01,
        max_joint_jump_deg: float = 95.0,
    ) -> IKCheckReport:
        """Singularity-damped, joint-limit-aware IK reachability check seeded from ``q_seed``."""
        target = validate_se3(target_t_base_tcp, "target_t_base_tcp")
        q_seed_vec = np.asarray(q_seed, dtype=float).reshape(self.nq).copy()
        q = q_seed_vec.copy()
        lo = self.joint_lower + float(joint_margin_rad)
        hi = self.joint_upper - float(joint_margin_rad)
        q = np.clip(q, lo, hi)

        for _ in range(max_iter):
            fk = self.forward_kinematics(q, tool_offset_m=tool_offset_m)
            cur = fk.t_base_tcp
            pos_err_vec = target[:3, 3] - cur[:3, 3]
            rot_err_vec = Rotation.from_matrix(target[:3, :3] @ cur[:3, :3].T).as_rotvec()
            pos_err = float(np.linalg.norm(pos_err_vec))
            rot_err_deg = math.degrees(float(np.linalg.norm(rot_err_vec)))
            if pos_err <= pos_tol_m and rot_err_deg <= rot_tol_deg:
                jac = self.jacobian_world_aligned(q, tool_offset_m=tool_offset_m)
                sigmas = np.linalg.svd(jac, compute_uv=False)
                min_sigma = float(np.min(sigmas))
                margin_rad = float(np.min(np.minimum(q - self.joint_lower, self.joint_upper - q)))
                if min_sigma < min_sigma_limit:
                    return IKCheckReport(
                        ok=False,
                        reason=f"Near wrist/arm kinematic singularity (min_sigma={min_sigma:.4f} < {min_sigma_limit:.4f})",
                        q_solution=q,
                        pos_err_m=pos_err,
                        rot_err_deg=rot_err_deg,
                        min_sigma=min_sigma,
                        min_joint_margin_deg=round(math.degrees(margin_rad), 2),
                    )
                max_jump_deg = float(np.max(np.abs(np.degrees(q - q_seed_vec))))
                if max_jump_deg > float(max_joint_jump_deg):
                    return IKCheckReport(
                        ok=False,
                        reason=(
                            f"Joint jump {max_jump_deg:.1f} deg exceeds limit "
                            f"{float(max_joint_jump_deg):.1f} deg (elbow/wrist flip guard)"
                        ),
                        q_solution=None,
                        pos_err_m=pos_err,
                        rot_err_deg=rot_err_deg,
                        min_sigma=round(min_sigma, 5),
                        min_joint_margin_deg=round(math.degrees(margin_rad), 2),
                    )
                return IKCheckReport(
                    ok=True,
                    reason="IK preflight OK",
                    q_solution=q,
                    pos_err_m=pos_err,
                    rot_err_deg=rot_err_deg,
                    min_sigma=round(min_sigma, 5),
                    min_joint_margin_deg=round(math.degrees(margin_rad), 2),
                )

            err6 = np.concatenate([pos_err_vec, rot_err_vec])
            jac = self.jacobian_world_aligned(q, tool_offset_m=tool_offset_m)
            lam = damping * (1.0 + 0.25 / (float(np.linalg.norm(err6)) + 0.05))
            dq = jac.T @ np.linalg.solve(jac @ jac.T + (lam ** 2) * np.eye(6), err6)
            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.25:
                dq *= 0.25 / step_norm
            q = np.clip(q + dq, lo, hi)

        fk = self.forward_kinematics(q, tool_offset_m=tool_offset_m)
        pos_err = float(np.linalg.norm(target[:3, 3] - fk.t_base_tcp[:3, 3]))
        rot_err_deg = math.degrees(
            float(Rotation.from_matrix(target[:3, :3] @ fk.t_base_tcp[:3, :3].T).magnitude())
        )
        jac = self.jacobian_world_aligned(q, tool_offset_m=tool_offset_m)
        min_sigma = float(np.min(np.linalg.svd(jac, compute_uv=False)))
        margin_rad = float(np.min(np.minimum(q - self.joint_lower, self.joint_upper - q)))
        return IKCheckReport(
            ok=False,
            reason=(
                f"Target pose unreachable within Panthera 6-DoF joint limits "
                f"(pos_err={pos_err*1000:.1f} mm, rot_err={rot_err_deg:.1f} deg)"
            ),
            q_solution=None,
            pos_err_m=pos_err,
            rot_err_deg=rot_err_deg,
            min_sigma=round(min_sigma, 5),
            min_joint_margin_deg=round(math.degrees(margin_rad), 2),
        )
