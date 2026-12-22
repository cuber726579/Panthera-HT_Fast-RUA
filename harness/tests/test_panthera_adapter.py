"""Unit & end-to-end tests for the HighTorque Panthera-HT Fast-RUA adapter and 250 Hz writing loop."""

from __future__ import annotations

import copy
import inspect
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from rua_harness.benches.pose import angles_of, rotation_of
from rua_harness.real.franka import robolab_proxy as franka_robolab_proxy
from rua_harness.real.panthera import proxy as panthera_proxy
from rua_harness.real.panthera.cameras import CameraSpec
from rua_harness.real.panthera.config import (
    FAST_RUA_ROOT,
    HARNESS_ROOT,
    WritingPlaneConfig,
    fit_3d_writing_plane,
    load_panthera_config,
)
from rua_harness.real.panthera.controller import (
    MotionDisabled,
    PantheraController,
    PantheraPathRejected,
    RawPantheraState,
    fit_writing_plane,
)
from rua_harness.real.panthera.daemon import (
    PantheraRTRunner,
    compute_cartesian_impedance_torque,
    compute_friction_torque,
)
from rua_harness.real.panthera.kinematics import (
    PantheraKinematics,
    extract_urdf_d405_extrinsic,
)
from rua_harness.real.panthera.session import PantheraSession, main as panthera_main
from rua_harness.real.panthera.strokes import (
    parse_makemeahanzi_medians,
    plan_box_strokes,
    plan_text_strokes,
    resample_stroke_2d,
    stage3_sponge_test_strokes,
    text_to_strokes_2d,
)
from rua_harness.runtime import card as runtime_card


class MockPantheraStateReader:
    """In-memory mock of Panthera 6-DoF + gripper encoder feedback."""

    def __init__(self, q_init: list[float] | np.ndarray, gripper_pos_rad: float = 1.6):
        self.q = np.asarray(q_init, dtype=float).copy()
        self.gripper_pos_rad = float(gripper_pos_rad)
        self.closed = False

    def set_q(self, q_new: list[float] | np.ndarray) -> None:
        self.q = np.asarray(q_new, dtype=float).copy()

    def read_state(self) -> RawPantheraState:
        return RawPantheraState(
            q=self.q.copy(),
            dq=np.zeros(6, dtype=float),
            tau=np.zeros(6, dtype=float),
            gripper_pos_rad=self.gripper_pos_rad,
            gripper_vel_rad_s=0.0,
            gripper_tau_nm=0.0,
            gripper_available=True,
            timestamp_ns=time.time_ns(),
        )

    def close(self) -> None:
        self.closed = True


class SimulatedPantheraSDKRobot:
    """Pinocchio-backed mock of ``Panthera_lib.Panthera`` verifying 250 Hz MIT, QP-IK & impedance."""

    def __init__(self, cfg, q_init: np.ndarray):
        import pinocchio as pin

        self.model = pin.buildModelFromUrdf(str(cfg.urdf_path))
        self.model.gravity.linear = np.array([0.0, 0.0, -9.81])
        self.data = self.model.createData()
        self._pin = pin
        self.motor_count = 6
        self.has_gripper = True
        self.end_effector_frame_id = self.model.getFrameId("gripper_center_link")

        r_yaml = cfg.follower_yaml["robot"]
        self.joint_limits = {
            "lower": np.asarray(r_yaml["joint_limits"]["lower"], dtype=float),
            "upper": np.asarray(r_yaml["joint_limits"]["upper"], dtype=float),
        }
        self.max_torque = np.asarray(r_yaml["max_torque"], dtype=float)
        self.velocity_limits = np.asarray(r_yaml["velocity_limits"], dtype=float)
        self.acceleration_limits = np.asarray(
            r_yaml.get("acceleration_limits", r_yaml.get("acceleration")),
            dtype=float,
        )

        self._q = np.asarray(q_init, dtype=float).copy()
        self._dq = np.zeros(6, dtype=float)
        self._tau = np.zeros(6, dtype=float)
        self._gripper_pos = 1.6
        self.gripper_commands: list[tuple[float, float | None]] = []
        self.mit_commands = 0
        self.torque_only_commands = 0
        self.state_flushes = 0
        self.last_tqe = np.zeros(6, dtype=float)
        self.braked = False

    def send_get_motor_state_cmd(self) -> None:
        return None

    def motor_send_cmd(self) -> bool:
        self.state_flushes += 1
        return True

    def get_current_pos(self) -> np.ndarray:
        return self._q.copy()

    def get_current_vel(self) -> np.ndarray:
        return self._dq.copy()

    def get_current_torque(self) -> np.ndarray:
        return self._tau.copy()

    def get_current_state_gripper(self):
        return SimpleNamespace(position=self._gripper_pos, velocity=0.0, torque=0.0, fault=0)

    def forward_kinematics(self, q=None) -> dict:
        qv = self._q if q is None else np.asarray(q, dtype=float)
        self._pin.forwardKinematics(self.model, self.data, qv)
        self._pin.updateFramePlacements(self.model, self.data)
        oMf = self.data.oMf[self.end_effector_frame_id]
        return {
            "position": oMf.translation.tolist(),
            "rotation": oMf.rotation.copy(),
            "transform": oMf.homogeneous.copy(),
            "joint_angles": qv.copy(),
        }

    def get_jacobian(self, q=None) -> np.ndarray:
        qv = self._q if q is None else np.asarray(q, dtype=float)
        self._pin.forwardKinematics(self.model, self.data, qv)
        self._pin.updateFramePlacements(self.model, self.data)
        return np.asarray(
            self._pin.computeFrameJacobian(
                self.model,
                self.data,
                qv,
                self.end_effector_frame_id,
                self._pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
            ),
            dtype=float,
        )

    def get_Gravity(self, q=None) -> np.ndarray:
        qv = self._q if q is None else np.asarray(q, dtype=float)
        return np.asarray(
            self._pin.computeGeneralizedGravity(self.model, self.data, qv),
            dtype=float,
        ).copy()

    def pos_vel_tqe_kp_kd(self, pos, vel, tqe, kp, kd) -> bool:
        self.mit_commands += 1
        self.last_tqe = np.asarray(tqe, dtype=float).copy()
        kp_arr = np.asarray(kp, dtype=float)
        if np.any(kp_arr > 0.0):
            self._q = np.asarray(pos, dtype=float).copy()
            self._dq = np.asarray(vel, dtype=float).copy()
        else:
            self.torque_only_commands += 1
            # Quasi-static damped compliance response to non-gravity wrench
            tau_net = self.last_tqe - self.get_Gravity(self._q)
            self._dq = np.clip(0.05 * tau_net, -0.35, 0.35)
            self._q = np.clip(
                self._q + self._dq * 0.004,
                self.joint_limits["lower"] + 1e-3,
                self.joint_limits["upper"] - 1e-3,
            )
        self._tau = self.last_tqe.copy()
        return True

    def gripper_control(self, pos, vel, max_tqu=None) -> bool:
        del vel
        self.gripper_commands.append((float(pos), None if max_tqu is None else float(max_tqu)))
        self._gripper_pos = float(pos)
        return True

    def set_brake(self) -> None:
        self.braked = True


class SyntheticTabletopCameraSource:
    """Ray-casts exact metric depth to a horizontal tabletop z = table_z_m in base frame."""

    def __init__(self, controller: PantheraController, *, table_z_m: float = 0.0):
        self.controller = controller
        self.table_z_m = float(table_z_m)
        self._counter = 0

    def capture(self, spec: CameraSpec) -> dict:
        self._counter += 1
        snap = self.controller.snapshot(idle=True)
        w, h = spec.image_size
        k = spec.k.copy()

        if spec.role == "head":
            assert spec.transform is not None
            t_base_cam = spec.transform @ spec.extrinsic_delta
        else:
            t_base_cam = snap["base_T_flange"] @ self.controller.kinematics.t_flange_camera

        us = np.arange(w, dtype=np.float32)
        vs = np.arange(h, dtype=np.float32)
        uu, vv = np.meshgrid(us, vs)
        rx_cam = (uu - float(k[0, 2])) / float(k[0, 0])
        ry_cam = (vv - float(k[1, 2])) / float(k[1, 1])
        rz_cam = np.ones_like(uu)

        r_wc = t_base_cam[:3, :3]
        o_w = t_base_cam[:3, 3]
        dz_world = r_wc[2, 0] * rx_cam + r_wc[2, 1] * ry_cam + r_wc[2, 2] * rz_cam
        with np.errstate(divide="ignore", invalid="ignore"):
            z_cv = (self.table_z_m - float(o_w[2])) / dz_world
        depth = np.where((z_cv > 0.04) & (z_cv < 3.0) & np.isfinite(z_cv), z_cv, np.nan).astype(np.float32)

        px_w = float(o_w[0]) + depth * (r_wc[0, 0] * rx_cam + r_wc[0, 1] * ry_cam + r_wc[0, 2])
        py_w = float(o_w[1]) + depth * (r_wc[1, 0] * rx_cam + r_wc[1, 1] * ry_cam + r_wc[1, 2])
        checker = ((np.floor(np.nan_to_num(px_w, nan=0.0) / 0.05) + np.floor(np.nan_to_num(py_w, nan=0.0) / 0.05)) % 2 == 0)
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[:, :] = np.where(
            checker[..., None],
            np.array([215, 220, 225], dtype=np.uint8),
            np.array([170, 180, 190], dtype=np.uint8),
        )
        rgb[~np.isfinite(depth)] = np.array([45, 50, 58], dtype=np.uint8)

        return {
            "rgb": rgb,
            "depth": depth,
            "K": k,
            "timestamp_ns": time.time_ns() + self._counter,
            "backend": "synthetic_mock",
        }

    def close(self) -> None:
        return None


def test_core_harness_and_franka_strictly_untouched():
    proc = subprocess.run(
        ["git", "-C", str(FAST_RUA_ROOT), "diff", "--name-only"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip() == "", f"Tracked Fast-RUA files were modified: {proc.stdout}"


def test_panthera_prompt_folder_and_session_compliance():
    prompt_dir = HARNESS_ROOT / "prompts" / "panthera"
    for fname in ("01-world.md", "02-seeing.md", "03-responding.md"):
        assert (prompt_dir / fname).exists(), f"Missing Panthera prompt file {fname}"
    prompt_text = runtime_card.system_prompt("panthera")
    assert "Panthera-HT" in prompt_text
    assert "robot.write_strokes" in prompt_text

    cfg = load_panthera_config(HARNESS_ROOT / "config/panthera.example.json")
    sess = PantheraSession(cfg, "Inspect workspace")
    assert sess.prompt_folder() == "panthera"


def test_frozen_robot_proxy_contract_matches_franka():
    franka_methods = {
        name: inspect.signature(member)
        for name, member in inspect.getmembers(franka_robolab_proxy.Robot)
        if not name.startswith("_") and callable(member)
    }
    panthera_methods = {
        name: inspect.signature(member)
        for name, member in inspect.getmembers(panthera_proxy.Robot)
        if not name.startswith("_") and callable(member)
    }
    # Every frozen Franka method must exist with exact identical signature
    for name, sig in franka_methods.items():
        assert name in panthera_methods, f"Missing frozen Franka method {name}"
        assert panthera_methods[name] == sig, f"Signature mismatch for {name}"
    assert set(panthera_methods) - set(franka_methods) == {"write_strokes", "write_text"}
    for prop in ("task", "things"):
        assert isinstance(getattr(panthera_proxy.Robot, prop), property)


def test_config_templates_top_alias_and_calibration_gate(tmp_path: Path):
    example_path = HARNESS_ROOT / "config/panthera.example.json"
    settings_path = HARNESS_ROOT / "config/panthera.settings.example.json"
    assert example_path.exists()
    assert settings_path.exists()

    cfg = load_panthera_config(example_path)
    assert cfg.can_interface == "/dev/ttyACM"
    assert cfg.max_joint_vel_rad_s <= 0.50
    assert cfg.max_joint_jump_deg == 95.0
    assert set(cfg.cameras) == {"over_shoulder", "wrist"}
    assert cfg.workspace_bounds.enabled is False
    assert cfg.table_guard.get("enabled") is False

    # Test dict-style cameras with 'top' role alias
    raw_dict = json.loads(example_path.read_text(encoding="utf-8"))
    cams_list = raw_dict["cameras"]
    raw_dict["cameras"] = {
        "top": {**cams_list[0], "role": "top"},
        "wrist": cams_list[1],
    }
    cfg_top = load_panthera_config(raw_dict)
    assert set(cfg_top.cameras) == {"over_shoulder", "wrist"}

    # Test calibration_review approval gate refuses motion unless approved or overridden
    reader = MockPantheraStateReader([0.0, 1.0, 1.5, -1.0, 0.0, 0.0])
    with pytest.raises(MotionDisabled, match="calibration_review.status"):
        PantheraController(cfg, allow_motion=True, state_reader=reader)

    # Override succeeds
    ctrl_override = PantheraController(
        cfg, allow_motion=True, allow_unapproved_calibration=True, state_reader=reader
    )
    assert ctrl_override.allow_motion is True
    ctrl_override.close()

    # Approved config succeeds without override
    raw_approved = copy.deepcopy(raw_dict)
    raw_approved["calibration_review"] = {"status": "approved"}
    cfg_approved = load_panthera_config(raw_approved)
    ctrl_ok = PantheraController(cfg_approved, allow_motion=True, state_reader=reader)
    assert ctrl_ok.allow_motion is True
    ctrl_ok.close()

    # Table guard is checked before workspace bounds
    raw_guard = copy.deepcopy(raw_approved)
    raw_guard["table_guard"] = {"enabled": True, "table_z_m": 0.05, "clearance_m": 0.01}
    raw_guard["workspace_bounds"] = {"enabled": True, "x_m": [0.1, 0.7], "y_m": [-0.5, 0.5], "z_m": [0.06, 0.6]}
    ctrl_g = PantheraController(load_panthera_config(raw_guard), allow_motion=False, state_reader=reader)
    t_low = np.eye(4, dtype=float)
    t_low[:3, :3] = rotation_of(78.0, 0.0, 0.0)
    t_low[:3, 3] = [0.34, 0.0, 0.03]
    with pytest.raises(PantheraPathRejected, match="Table guard refused"):
        ctrl_g.preflight_tcp(t_low)
    ctrl_g.close()

    # Rejects Follower.yaml with gripper_installed: false
    bad_follower = tmp_path / "Follower_no_gripper.yaml"
    bad_follower.write_text("robot:\n  gripper_installed: false\n", encoding="utf-8")
    raw_bad = json.loads(example_path.read_text(encoding="utf-8"))
    raw_bad["follower_config_path"] = str(bad_follower)
    with pytest.raises(ValueError, match="gripper_installed: true"):
        load_panthera_config(raw_bad)


def test_urdf_fk_3d_plane_jump_guard_and_strokes():
    cfg = load_panthera_config(HARNESS_ROOT / "config/panthera.example.json")
    t_l6_cam = extract_urdf_d405_extrinsic(cfg.urdf_path)
    assert np.allclose(t_l6_cam[:3, 3], [0.077383, 0.00875, 0.065752], atol=1e-5)
    assert np.allclose(t_l6_cam[:3, 0], [0.0, -1.0, 0.0], atol=1e-4)

    kin = PantheraKinematics(
        cfg.urdf_path,
        pen_tip_offset_m=cfg.pen_tip_offset_m,
        joint_limits=cfg.follower_yaml["robot"]["joint_limits"],
    )
    fk0 = kin.forward_kinematics(np.zeros(6))
    assert angles_of(fk0.t_base_tcp[:3, :3]) == (0.0, 0.0, 0.0)
    assert np.allclose(fk0.t_base_tcp[:3, :3], rotation_of(0.0, 0.0, 0.0), atol=1e-7)

    # 3D WritingPlaneConfig horizontal fit -> pen_rotation(12 deg) == pitch=78, yaw=0, roll=0
    pts_h = np.array(
        [
            [0.28, 0.06, 0.05],
            [0.28, -0.06, 0.05],
            [0.36, 0.06, 0.05],
            [0.36, -0.06, 0.05],
        ],
        dtype=float,
    )
    plane_h, rms_h = fit_3d_writing_plane(pts_h)
    assert rms_h < 1e-6
    assert np.allclose(plane_h.n_hat, [0.0, 0.0, 1.0], atol=1e-5)
    r_pen = plane_h.pen_rotation(tilt_deg=12.0)
    assert np.allclose(r_pen, rotation_of(78.0, 0.0, 0.0), atol=1e-5)

    # 3D WritingPlaneConfig vertical whiteboard fit
    pts_v = np.array(
        [
            [0.42, 0.08, 0.15],
            [0.42, -0.08, 0.15],
            [0.42, 0.08, 0.30],
            [0.42, -0.08, 0.30],
        ],
        dtype=float,
    )
    plane_v, rms_v = fit_3d_writing_plane(pts_v)
    assert rms_v < 1e-6
    assert np.allclose(plane_v.n_hat, [-1.0, 0.0, 0.0], atol=1e-5)

    # >95 deg joint jump guard check
    q_far = np.array([-1.8, 0.8, 1.2, -0.8, 0.0, 0.0])
    q_target = np.array([1.2, 1.2, 1.5, -1.2, 0.0, 0.0])
    t_target = kin.forward_kinematics(q_target).t_base_tcp
    rep_jump = kin.check_ik_reachability(q_far, t_target, max_joint_jump_deg=95.0)
    assert not rep_jump.ok and ("jump" in rep_jump.reason.lower() or "unreachable" in rep_jump.reason.lower())

    # Strokes: Stage 3 sponge pattern returns 4 strokes; 2D text strokes & resampling work
    s3 = stage3_sponge_test_strokes(0.05)
    assert len(s3) == 4
    resamp = resample_stroke_2d([(0.0, 0.0), (0.02, 0.0)], step_m=0.002)
    assert len(resamp) >= 11
    s2d = text_to_strokes_2d("HI 4", char_height_m=0.03)
    assert len(s2d) >= 5

    # Legacy 3D plane stroke planner still works
    plane = (0.02, -0.01, 0.03)
    wps = plan_text_strokes("你好 123", [0.35, 0.05, 0.03], char_height_m=0.03, plane_abc=plane)
    assert len(wps) > 25
    assert wps[0][1] is False and wps[-1][1] is False
    mmh = parse_makemeahanzi_medians([[[100, 800], [900, 800]], [[512, 850], [512, 100]]])
    assert len(mmh) == 2
    assert len(plan_box_strokes([0.35, 0.0, 0.02], side_m=0.08)) == 7


def test_impedance_torque_and_live_250hz_writing_episode(tmp_path: Path):
    """Verify friction comp, 250 Hz anisotropic Cartesian impedance writing, park(), and closed-loop episode."""
    raw = json.loads((HARNESS_ROOT / "config/panthera.example.json").read_text(encoding="utf-8"))
    raw["calibration_review"] = {"status": "approved"}
    raw["writing_plane"] = {
        "p0": [0.32, 0.02, 0.05],
        "u_hat": [0.0, -1.0, 0.0],
        "v_hat": [1.0, 0.0, 0.0],
        "n_hat": [0.0, 0.0, 1.0],
        "width_m": 0.14,
        "height_m": 0.12,
        "default_tilt_deg": 12.0,
    }
    cfg_file = tmp_path / "panthera_approved.json"
    cfg_file.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    cfg = load_panthera_config(cfg_file)

    q_init = np.array([0.0, 1.43, 1.38, -1.31, 0.0, 0.0])
    sim_robot = SimulatedPantheraSDKRobot(cfg, q_init)

    # Direct unit test of friction comp & Cartesian impedance wrench torque
    tau_f = compute_friction_torque(np.array([0.2, -0.2, 0.0, 0.1, -0.1, 0.001]), cfg.friction_comp)
    assert tau_f[0] > 0.0 and tau_f[1] < 0.0 and tau_f[2] == 0.0 and tau_f[5] == 0.0

    assert cfg.writing_plane is not None
    tau_imp, diag = compute_cartesian_impedance_torque(
        robot=sim_robot,
        q=q_init,
        dq=np.zeros(6),
        p_tip_des=cfg.writing_plane.to_world(0.0, 0.0, 0.0),
        r_tip_des=cfg.writing_plane.pen_rotation(),
        plane=cfg.writing_plane,
        imp=cfg.impedance_writing,
        friction=cfg.friction_comp,
        pen_tip_offset_m=cfg.pen_tip_offset_m,
    )
    assert np.all(np.isfinite(tau_imp))
    assert diag["f_normal_cmd_n"] > 0.0

    runner = PantheraRTRunner(cfg, rate_hz=250.0, robot_instance=sim_robot)
    runner.start()

    holder: dict[str, PantheraController] = {}

    def _ctrl_factory(robot_cfg, *, allow_motion=False, allow_unapproved_calibration=False, log=lambda e: None):
        ctrl = PantheraController(
            robot_cfg,
            allow_motion=allow_motion,
            allow_unapproved_calibration=allow_unapproved_calibration,
            rt_runner=runner,
            log=log,
        )
        holder["ctrl"] = ctrl
        return ctrl

    def _src_factory(robot_cfg, _log_dir):
        return SyntheticTabletopCameraSource(holder["ctrl"], table_z_m=0.0)

    try:
        script_file = tmp_path / "live_write_cell.py"
        script_file.write_text(
            """# %%
s0 = robot.state()
g_close = robot.gripper("close")
assert g_close.opening == 0.0
dry = robot.write_text("1", origin_uv=(0.0, 0.0), char_height_m=0.025, dry_run=True)
assert dry["ok"] and dry["dry_run"] and dry["steps"] == 0
res = robot.write_text("1", origin_uv=(0.0, 0.0), char_height_m=0.025, normal_force_n=1.5)
assert res["moved"] and res["strokes_executed"] >= 1 and res["impedance_ticks"] > 10
g_open = robot.gripper("open")
assert g_open.opening == 1.0
print("LIVE_PANTHERA_IMPEDANCE_WRITE_OK")
""",
            encoding="utf-8",
        )

        results_dir = tmp_path / "live_results"
        rc = panthera_main(
            [
                "--robot-config",
                str(cfg_file),
                "--results",
                str(results_dir),
                "--allow-motion",
                "--task-skill",
                "write_blackboard_panthera",
                "--script",
                str(script_file),
            ],
            controller_factory=_ctrl_factory,
            source_factory=_src_factory,
        )
        assert rc == 0
        assert sim_robot.mit_commands > 30
        assert sim_robot.mit_commands > 50 and float(np.linalg.norm(sim_robot.last_tqe)) > 0.1

        # Verify drop-proof park() smoothly reaches park_joints_rad
        runner.park(duration_s=0.3)
        assert np.allclose(sim_robot.get_current_pos(), cfg.park_joints_rad, atol=0.05)
    finally:
        runner.close(brake_on_exit=True)
        assert sim_robot.braked is True


def test_readonly_check_two_pose_and_stage3_dry_runs(tmp_path: Path):
    example_path = HARNESS_ROOT / "config/panthera.example.json"
    q_pose1 = np.array([0.0, 1.05, 1.65, -1.15, 0.0, 0.0])
    q_pose2 = np.array([0.16, 1.12, 1.72, -1.18, -0.14, 0.18])
    reader = MockPantheraStateReader(q_pose1, gripper_pos_rad=1.6)
    holder: dict[str, PantheraController] = {}

    def _ctrl_factory(robot_cfg, *, allow_motion=False, allow_unapproved_calibration=False, log=lambda e: None):
        ctrl = PantheraController(
            robot_cfg,
            allow_motion=allow_motion,
            allow_unapproved_calibration=allow_unapproved_calibration,
            state_reader=reader,
            log=log,
        )
        holder["ctrl"] = ctrl
        return ctrl

    def _src_factory(robot_cfg, _log_dir):
        return SyntheticTabletopCameraSource(holder["ctrl"], table_z_m=0.0)

    results_dir = tmp_path / "results"
    rc = panthera_main(
        ["--robot-config", str(example_path), "--results", str(results_dir), "--check"],
        controller_factory=_ctrl_factory,
        source_factory=_src_factory,
    )
    assert rc == 0

    reader.set_q(q_pose1)
    rc_two = panthera_main(
        ["--robot-config", str(example_path), "--results", str(results_dir), "--check-two-pose"],
        controller_factory=_ctrl_factory,
        source_factory=_src_factory,
        pose_transition_fn=lambda: reader.set_q(q_pose2),
    )
    assert rc_two == 0
    two_report = json.loads(
        (results_dir / "panthera-two-pose-check" / "two_pose_report.json").read_text(encoding="utf-8")
    )
    assert two_report["wrist_two_pose_drift_mm"] < 2.0

    # Dry-run CLI verification for Stage 3 scripts
    for cmd in (
        [sys.executable, str(FAST_RUA_ROOT / "scripts/panthera_calibrate_plane.py"), "--robot-config", str(example_path), "--dry-run"],
        [sys.executable, str(FAST_RUA_ROOT / "scripts/panthera_stage3_sponge_test.py"), "--robot-config", str(example_path), "--dry-run", "--offline"],
        [sys.executable, str(FAST_RUA_ROOT / "scripts/test_panthera_write_box.py"), "--dry-run", "--draw-box", "--text", "你好 123"],
    ):
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        assert "[DRY-RUN]" in proc.stdout

def test_preclamped_marker_detected_as_holding():
    cfg = load_panthera_config(HARNESS_ROOT / "config/panthera.example.json")
    reader = MockPantheraStateReader([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], gripper_pos_rad=0.384)
    ctrl = PantheraController(cfg, allow_motion=False, state_reader=reader)
    from rua_harness.real.panthera.cameras import PantheraCameras
    from rua_harness.real.panthera.host import PantheraHost

    cams = PantheraCameras(cfg, SyntheticTabletopCameraSource(ctrl, table_z_m=0.0), ctrl)
    host = PantheraHost(ctrl, cams, "Write HI 123")
    st = host.state()
    assert st.holding is True
    assert st.goal == 0.0
    assert 0.015 < st.width_m < 0.025
    cams.close()
    ctrl.close()

def test_preclamped_runner_auto_energizes_gripper_torque():
    cfg = load_panthera_config(HARNESS_ROOT / "config/panthera.example.json")
    sim_robot = SimulatedPantheraSDKRobot(cfg, np.array([0.0, 1.43, 1.38, -1.31, 0.0, 0.0]))
    sim_robot._gripper_pos = 0.388  # ~20 mm marker barrel pre-clamped
    runner = PantheraRTRunner(cfg, rate_hz=250.0, robot_instance=sim_robot)
    runner.start()
    try:
        time.sleep(0.08)
        assert len(sim_robot.gripper_commands) >= 1
        pos_cmd, tq_cmd = sim_robot.gripper_commands[0]
        assert pos_cmd == cfg.gripper.close_pos_rad
        assert tq_cmd is not None and tq_cmd >= cfg.gripper.default_max_torque_nm
    finally:
        runner.close()
