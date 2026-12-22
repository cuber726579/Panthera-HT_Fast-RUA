"""Panthera-HT ArmHost and backend preserving Fast-RUA's frozen RoboLab API + impedance writing."""

from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any, Callable

import numpy as np
from scipy.spatial.transform import Rotation

from ...benches import results as R
from ...benches.armhost import (
    ArmHost,
    HOLD_MIN_M,
    PRESSING,
    brief,
    opening_of,
    point_of,
    speed_of,
    vector_of,
)
from ...benches.pose import turn_deg
from ...errors import Refused
from ...kernel.host import CallFailed
from ...vision.rgbd import DepthScene
from .cameras import PantheraCameras
from .config import MAX_SPEED_M_S, MIN_SPEED_M_S
from .controller import MotionDisabled, PantheraController, PantheraPathRejected

CALLS = (
    "goto",
    "arc",
    "gripper",
    "home",
    "wait",
    "find",
    "measure",
    "to_world",
    "to_pixel",
    "task",
    "state",
    "image",
    "depth",
    "look",
    "camera",
    "things",
    "write_strokes",
    "write_text",
)
MOTIONS = ("goto", "arc", "gripper", "home", "write_strokes", "write_text")


def _rigid_4x4(pose: np.ndarray) -> np.ndarray:
    mat = np.asarray(pose, dtype=float)
    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
        raise Refused("Target pose must be a finite 4x4 homogeneous matrix")
    return mat.copy()


class PantheraBackend:
    """Adapter between ``ArmHost`` and ``PantheraController``."""

    def __init__(
        self,
        controller: PantheraController,
        cameras: PantheraCameras,
        instruction: str,
        step_limit: int,
        log: Callable[[dict[str, Any]], None],
    ):
        self.controller = controller
        self.cameras = cameras
        self.log = log
        self.step = 0
        self.step_limit = int(step_limit)
        self.failure: str | None = None
        self.pad_advance_m = float(controller.config.gripper.pad_advance_m)

        self.refresh()
        self.home = self.proprio["tcp"].copy()
        self.asked_rotation = self.home[:3, :3].copy()
        self.facts = {
            "instruction": instruction,
            "robot": "HighTorque Panthera-HT 6-DoF",
            "frame": "base_link",
            "table_height_m": controller.table_guard.table_z,
            "control_profile": "panthera_robolab",
            "tcp_calibrated": True,
            "tool_offset_m": controller.tool_offset_m,
            "pen_tip_offset_m": controller.config.pen_tip_offset_m,
            "pad_advance_m": self.pad_advance_m,
            "closure_compensation": bool(self.pad_advance_m > 0.0),
            "motion_speed_source": "operator configuration",
            "motion_speed_m_s": controller.motion_speed_m_s,
            "max_joint_vel_rad_s": controller.config.max_joint_vel_rad_s,
            "writing_plane": (
                controller.writing_plane.to_dict() if controller.writing_plane is not None else None
            ),
            "width_source": f"nominal {controller.config.gripper.max_width_m*1000:.0f} mm Panthera parallel gripper",
            "step_s": 1.0 / 15.0,
            "physical_success_judge": "operator",
            "limits": (
                f"Panthera 6-DoF Pinocchio/OSQP IK; workspace={controller.workspace_bounds.describe()}; "
                f"max {controller.motion_speed_m_s:.2f} m/s cap, {controller.config.max_joint_vel_rad_s:.2f} rad/s"
            ),
        }

    @property
    def over(self) -> bool:
        return self.failure is not None or self.step >= self.step_limit

    def over_reason(self) -> str:
        return self.failure or "Action budget exhausted; success is judged by the operator"

    def fail(self, reason: str) -> None:
        self.failure = reason

    def refresh(self) -> dict[str, Any]:
        self.snapshot = self.controller.snapshot(idle=True)
        g = self.snapshot["gripper"]
        self.proprio = {
            "tcp": self.snapshot["base_T_tcp"].copy(),
            "width": float(g["width_m"]),
        }
        self.command = float(g["requested_opening"])
        return self.proprio

    def reply(self, result: dict[str, Any] | None = None) -> dict[str, Any]:
        self.refresh()
        return {
            "result": result,
            "proprio": self.proprio,
            "level": 1.0 - 2.0 * self.command,
            "grip_goal": self.command,
            "log": [],
        }

    @staticmethod
    def normalize_grip(value: float | None) -> float | None:
        if value is None:
            return None
        val = float(value)
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise Refused("Gripper opening must be within [0.0, 1.0] or 'open'/'close'")
        return val

    def _safe_speed(self, speed: float | None) -> float:
        cap = min(self.controller.motion_speed_m_s, MAX_SPEED_M_S)
        if speed is None:
            return cap
        return min(max(float(speed), MIN_SPEED_M_S), cap)

    def _dry_reply(
        self,
        *,
        ok: bool,
        why: str,
        effective: np.ndarray | None = None,
        compensation: float = 0.0,
        end: np.ndarray | None = None,
    ) -> dict[str, Any]:
        res: dict[str, Any] = {
            "moved": False,
            "reached": False,
            "blocked": False,
            "steps": 0,
            "err_m": 0.0,
            "err_deg": 0.0,
            "reach": {"ok": bool(ok), "why": why},
        }
        if effective is not None:
            res["effective_target"] = effective[:3, 3].tolist()
            res["compensation_m"] = compensation
        if end is not None:
            res["end"] = end
        return {
            "result": res,
            "proprio": self.proprio,
            "level": 1.0 - 2.0 * self.command,
            "grip_goal": self.command,
            "log": [],
        }

    def goto(
        self,
        pose: np.ndarray,
        grip: float | None = None,
        dry_run: bool = False,
        speed: float | None = None,
    ) -> dict[str, Any]:
        eff_speed = self._safe_speed(speed)
        if not dry_run:
            if not self.controller.allow_motion:
                raise MotionDisabled("Read-only session: Panthera arm and gripper commands are disabled")
            if self.failure:
                raise MotionDisabled("Previous motion failed; no further motion in this session")

        target = _rigid_4x4(pose)
        grip_val = self.normalize_grip(grip)
        self.refresh()

        closure = None if grip_val is None or abs(grip_val - self.command) <= 0.02 else 1.0 - grip_val
        compensation = (
            self.pad_advance_m
            if (closure is not None and closure >= 0.5 and self.pad_advance_m > 0.0)
            else 0.0
        )
        effective = target.copy()
        if compensation > 0.0:
            effective[:3, 3] = effective[:3, 3] - compensation * effective[:3, 0]

        if dry_run:
            try:
                ik_rep, _ = self.controller.preflight_tcp(
                    effective,
                    q_seed=self.snapshot["q"],
                    speed=eff_speed,
                )
            except (PantheraPathRejected, Refused) as exc:
                self.log({"kind": "panthera_ik_preflight", "op": "goto", "dry_run": True, "ok": False, "reason": str(exc)})
                return self._dry_reply(ok=False, why=str(exc), effective=effective, compensation=compensation)

            why = (
                f"IK preflight OK (pos_err={ik_rep.pos_err_m*1000:.2f} mm, "
                f"min_sigma={ik_rep.min_sigma:.5f}, min_joint_margin={ik_rep.min_joint_margin_deg:.2f} deg)"
            )
            self.log({"kind": "panthera_ik_preflight", "op": "goto", "dry_run": True, "ok": True, "reason": why})
            return self._dry_reply(ok=True, why=why, effective=effective, compensation=compensation)

        self.controller.preflight_tcp(effective, q_seed=self.snapshot["q"], speed=eff_speed)

        t0 = self.controller.clock()
        if grip_val is not None:
            self.controller.set_gripper(grip_val)
        rep = self.controller.move_tcp(effective, speed_m_s=eff_speed)
        elapsed = max(0.0, self.controller.clock() - t0)
        spent = min(max(1, math.ceil(elapsed * 15.0)), max(1, self.step_limit - self.step))
        self.step += spent
        self.cameras.invalidate()
        self.refresh()

        actual = self.proprio["tcp"]
        blocked = bool(rep.get("blocked", False))
        self.asked_rotation = effective[:3, :3].copy()
        return self.reply(
            {
                "moved": True,
                "reached": not blocked,
                "blocked": blocked,
                "steps": spent,
                "err_m": float(np.linalg.norm(actual[:3, 3] - effective[:3, 3])),
                "err_deg": turn_deg(actual[:3, :3], effective[:3, :3]),
                "reach": {"ok": True, "why": "Panthera daemon trajectory executed"},
                "effective_target": effective[:3, 3].tolist(),
                "compensation_m": compensation,
            }
        )

    def call(self, op: str, **args: Any) -> dict[str, Any]:
        if op == "state":
            return self.reply()
        if op == "goto":
            return self.goto(**args)
        if op == "gripper":
            opening = self.normalize_grip(args["opening"])
            assert opening is not None
            if not self.controller.allow_motion:
                raise MotionDisabled("Read-only session: Panthera arm and gripper commands are disabled")
            if self.failure:
                raise MotionDisabled("Previous motion failed; no further motion in this session")
            t0 = self.controller.clock()
            self.controller.set_gripper(opening)
            elapsed = max(0.0, self.controller.clock() - t0)
            steps = min(max(1, math.ceil(elapsed * 15.0)), max(1, self.step_limit - self.step))
            self.step += steps
            self.cameras.invalidate()
            goal = 1.0 - 2.0 * opening
            return self.reply(
                {
                    "moved": True,
                    "reached": True,
                    "blocked": False,
                    "steps": steps,
                    "width": self.proprio["width"],
                    "level": goal,
                    "goal": goal,
                }
            )
        if op == "home":
            out = self.goto(self.home)
            out["result"].update(
                goal=self.home,
                home_m=out["result"]["err_m"],
                home_deg=out["result"]["err_deg"],
            )
            return out
        if op == "wait":
            n = args["n"]
            if type(n) is not int or not (1 <= n <= 400) or self.step + n > self.step_limit:
                raise Refused("wait requires 1..400 steps within the remaining budget")
            for _ in range(n):
                if self.controller.stop_request is not None:
                    self.controller.stop_request.check()
                self.controller.sleep(1.0 / 15.0)
                self.step += 1
            self.cameras.invalidate()
            return self.reply({"steps": n})
        if op == "arc":
            dry_run = bool(args.get("dry_run"))
            arc_speed = self._safe_speed(args.get("speed"))
            start = self.proprio["tcp"].copy()
            center = np.asarray(args["center"], dtype=float)
            axis = np.asarray(args["axis"], dtype=float)
            axis = axis / float(np.linalg.norm(axis))
            angle = float(args["angle"])
            radius = float(np.linalg.norm(start[:3, 3] - center))
            n = max(1, int(math.ceil(max(radius * abs(angle) / 0.01, abs(angle) / 0.1))))
            if n > 200:
                raise Refused("Arc requires too many waypoints")

            targets: list[np.ndarray] = []
            for i in range(1, n + 1):
                rot = Rotation.from_rotvec(axis * angle * (i / n)).as_matrix()
                t_wp = start.copy()
                t_wp[:3, :3] = rot @ start[:3, :3]
                t_wp[:3, 3] = center + rot @ (start[:3, 3] - center)
                targets.append(t_wp)

            def _preflight_all() -> tuple[float, float]:
                q_cur = self.snapshot["q"].copy()
                min_sig = float("inf")
                min_margin = float("inf")
                for wp in targets:
                    rep, _ = self.controller.preflight_tcp(wp, q_seed=q_cur, speed=arc_speed)
                    assert rep.q_solution is not None
                    q_cur = rep.q_solution
                    min_sig = min(min_sig, rep.min_sigma)
                    min_margin = min(min_margin, rep.min_joint_margin_deg)
                return min_sig, min_margin

            if dry_run:
                try:
                    min_sig, min_margin = _preflight_all()
                except PantheraPathRejected as exc:
                    self.log({"kind": "panthera_ik_preflight", "op": "arc", "dry_run": True, "ok": False, "reason": str(exc)})
                    return self._dry_reply(ok=False, why=str(exc), end=targets[-1])
                why = f"IK preflight OK (min_sigma={min_sig:.5f}, min_joint_margin={min_margin:.2f} deg)"
                return self._dry_reply(ok=True, why=why, end=targets[-1])

            _preflight_all()
            before = self.step
            out = None
            for idx, wp in enumerate(targets):
                out = self.goto(wp, grip=args.get("grip") if idx == 0 else None, speed=arc_speed)
            assert out is not None
            out["result"].update(end=targets[-1], steps=self.step - before)
            return out

        if op == "write_strokes":
            dry_run = bool(args.get("dry_run", False))
            if not dry_run:
                if not self.controller.allow_motion:
                    raise MotionDisabled("Read-only session: Panthera write_strokes is disabled")
                if self.failure:
                    raise MotionDisabled("Previous motion failed; no further motion in this session")
            t0 = self.controller.clock()
            rep = self.controller.write_strokes(
                args["strokes_uv"],
                plane=args.get("plane"),
                normal_force_n=args.get("normal_force_n"),
                tilt_deg=args.get("tilt_deg"),
                yaw_in_plane_deg=float(args.get("yaw_in_plane_deg", 0.0)),
                write_speed_m_s=args.get("write_speed_m_s"),
                lift_m=args.get("lift_m"),
                pen_tip_offset_m=args.get("pen_tip_offset_m"),
                dry_run=dry_run,
            )
            if not dry_run:
                elapsed = max(0.0, self.controller.clock() - t0)
                spent = min(max(1, math.ceil(elapsed * 15.0)), max(1, self.step_limit - self.step))
                self.step += spent
                self.cameras.invalidate()
                rep["steps"] = spent
            else:
                rep["steps"] = 0
            return self.reply(rep)

        if op == "write_text":
            dry_run = bool(args.get("dry_run", False))
            if not dry_run:
                if not self.controller.allow_motion:
                    raise MotionDisabled("Read-only session: Panthera write_text is disabled")
                if self.failure:
                    raise MotionDisabled("Previous motion failed; no further motion in this session")
            t0 = self.controller.clock()
            rep = self.controller.write_text(
                args["text"],
                origin_uv=(None if args.get("origin_uv") is None else tuple(args["origin_uv"])),
                char_height_m=float(args.get("char_height_m", 0.04)),
                plane=args.get("plane"),
                normal_force_n=args.get("normal_force_n"),
                tilt_deg=args.get("tilt_deg"),
                yaw_in_plane_deg=float(args.get("yaw_in_plane_deg", 0.0)),
                write_speed_m_s=args.get("write_speed_m_s"),
                lift_m=args.get("lift_m"),
                pen_tip_offset_m=args.get("pen_tip_offset_m"),
                dry_run=dry_run,
            )
            if not dry_run:
                elapsed = max(0.0, self.controller.clock() - t0)
                spent = min(max(1, math.ceil(elapsed * 15.0)), max(1, self.step_limit - self.step))
                self.step += spent
                self.cameras.invalidate()
                rep["steps"] = spent
            else:
                rep["steps"] = 0
            return self.reply(rep)

        raise Refused(f"Unknown Panthera operation {op!r}")


class PantheraHost(ArmHost):
    """Single-arm ``ArmHost`` exposing Fast-RUA's frozen ``robot.*`` API + 250 Hz impedance writing."""

    backend_type = PantheraBackend
    public = CALLS
    cams = ("over_shoulder", "wrist")
    aliases = {
        "head": "over_shoulder",
        "top": "over_shoulder",
        "external": "over_shoulder",
        "third_person": "over_shoulder",
        "front": "over_shoulder",
        "agentview": "over_shoulder",
        "hand": "wrist",
    }
    step_s = 1.0 / 15.0

    def __init__(
        self,
        controller: PantheraController,
        cameras: PantheraCameras,
        instruction: str,
        *,
        step_limit: int = 2000,
        attach: Callable[..., Any] = lambda *a: None,
        log: Callable[[dict[str, Any]], None] = lambda e: None,
        record_state: Callable[[dict[str, Any]], None] = lambda e: None,
        sam3_url: str = "",
    ):
        self.controller = controller
        self.cameras = cameras
        self.record_state = record_state
        self.finger_stroke_m = float(controller.config.gripper.max_width_m)
        self.backend = self.backend_type(controller, cameras, instruction, step_limit, log)
        cameras.refresh(self.cams)
        scene = (
            DepthScene(sam3_url, cams=list(self.cams), check_cam=cameras.name, log=log)
            if sam3_url
            else None
        )
        opened = {
            "facts": self.backend.facts,
            "start": self.backend.proprio,
            "level": 1.0 - 2.0 * self.backend.command,
        }
        super().__init__(self.backend, opened, scene=scene, attach=attach, log=log)
        self.camera_names = list(self.cams)
        start_w = self._width()
        if (self.backend.command <= 0.02 and start_w > HOLD_MIN_M) or (
            HOLD_MIN_M < start_w < 0.70 * self.finger_stroke_m
        ):
            self.holding = True
            self.grip_goal = 0.0
            self.backend.command = 0.0
            self.held_width = self.grasp_width = start_w

    @property
    def step(self) -> int:
        return self.backend.step

    @property
    def over(self) -> bool:
        return self.backend.over

    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        try:
            if name in MOTIONS or name == "state":
                self._call("state")
            result = super().dispatch(name, args, kwargs)
            if (name in MOTIONS and not kwargs.get("dry_run")) or name in ("state", "wait"):
                self._record()
            return result
        except PantheraPathRejected as exc:
            if self.backend.failure:
                raise CallFailed("RobotError", f"{self.backend.failure}; {exc}") from exc
            raise CallFailed(
                "NotExecuted",
                f"Move NOT executed: {exc}; no arm/gripper command sent for this call. Revise the proposed path.",
            ) from exc
        except MotionDisabled as exc:
            raise CallFailed("NotExecuted", str(exc)) from exc
        except (RuntimeError, TimeoutError) as exc:
            raise CallFailed("RobotError", str(exc)) from exc
        except ValueError as exc:
            raise CallFailed("ValueError", str(exc)) from exc

    def _write_strokes(
        self,
        strokes_uv,
        *,
        plane=None,
        normal_force_n=None,
        tilt_deg=None,
        yaw_in_plane_deg=0.0,
        write_speed_m_s=None,
        lift_m=None,
        pen_tip_offset_m=None,
        dry_run=False,
    ):
        res = self._call(
            "write_strokes",
            strokes_uv=strokes_uv,
            plane=plane,
            normal_force_n=normal_force_n,
            tilt_deg=tilt_deg,
            yaw_in_plane_deg=yaw_in_plane_deg,
            write_speed_m_s=write_speed_m_s,
            lift_m=lift_m,
            pen_tip_offset_m=pen_tip_offset_m,
            dry_run=bool(dry_run),
        )["result"]
        return res

    def _write_text(
        self,
        text,
        *,
        origin_uv=None,
        char_height_m=0.04,
        plane=None,
        normal_force_n=None,
        tilt_deg=None,
        yaw_in_plane_deg=0.0,
        write_speed_m_s=None,
        lift_m=None,
        pen_tip_offset_m=None,
        dry_run=False,
    ):
        res = self._call(
            "write_text",
            text=text,
            origin_uv=origin_uv,
            char_height_m=char_height_m,
            plane=plane,
            normal_force_n=normal_force_n,
            tilt_deg=tilt_deg,
            yaw_in_plane_deg=yaw_in_plane_deg,
            write_speed_m_s=write_speed_m_s,
            lift_m=lift_m,
            pen_tip_offset_m=pen_tip_offset_m,
            dry_run=bool(dry_run),
        )["result"]
        return res

    def _goto(
        self,
        xyz=None,
        *,
        by=None,
        pitch=None,
        yaw=None,
        roll=None,
        grip=None,
        speed=None,
        dry_run=False,
    ):
        v = speed_of(speed)
        if any(a is not None for a in (pitch, yaw, roll)):
            return super()._goto(
                xyz,
                by=by,
                pitch=pitch,
                yaw=yaw,
                roll=roll,
                grip=grip,
                speed=speed,
                dry_run=dry_run,
            )
        tcp = self._tcp().copy()
        p = tcp[:3, 3].copy() if xyz is None else point_of(xyz)
        if by is not None:
            p = p + vector_of(by, "by")
        pose = tcp.copy()
        pose[:3, 3] = p
        pose[:3, :3] = self.backend.asked_rotation.copy()
        opening = None if grip is None else opening_of(grip)
        res = self._call("goto", pose=pose, grip=opening, dry_run=bool(dry_run), speed=v)["result"]
        move = self._move(res, p, self.asked, bool(dry_run), rot=pose[:3, :3])
        eff_speed = self.backend._safe_speed(v)
        self.log(
            {
                "kind": "goto",
                "target": p,
                "target_rotation": pose[:3, :3],
                "speed": eff_speed,
                "grip": opening,
                "dry_run": bool(dry_run),
                "result": brief(res),
            }
        )
        if res.get("moved") and opening is not None:
            self._grip_asked(opening, tcp)
        if not res.get("moved") and not dry_run:
            raise CallFailed("NotExecuted", str(move))
        return move

    def _record(self) -> None:
        s = self.backend.snapshot
        self.record_state(
            dict(
                profile=self.backend.facts["control_profile"],
                **asdict(super()._state()),
                T_base_tcp=self.proprio["tcp"].tolist(),
                T_base_flange=s["base_T_flange"].tolist(),
                T_base_gripper_center=s["base_T_gripper_center"].tolist(),
                T_base_pen_tip=s["base_T_pen_tip"].tolist(),
                T_flange_tcp=s["T_flange_tcp"].tolist(),
                T_flange_camera=s["T_flange_camera"].tolist(),
                tool_offset_m=s["tool_offset_m"],
                service=s["service"],
                joints_rad=s["q"].tolist(),
                joint_velocities_rad_s=s["dq"].tolist(),
                joint_torques_nm=s["tau"].tolist(),
                gripper_raw=s["gripper"],
                read_only=not self.controller.allow_motion,
            )
        )

    def state(self):
        self._call("state")
        self._slipped(False)
        self._record()
        return super()._state()

    def _state(self):
        self._slipped(False)
        return super()._state()

    def task(self) -> dict[str, Any]:
        return dict(
            self.facts,
            read_only=not self.controller.allow_motion,
            table_guard=self.controller.table_guard.describe(),
            workspace_bounds=self.controller.workspace_bounds.describe(),
        )

    def views(self, cams=None):
        return self.cameras.cached(list(self.cams) if cams is None else cams)

    def _look(self, cams="all", **kwargs):
        names = (
            list(self.cams)
            if cams in ("all", None)
            else [cams]
            if isinstance(cams, str)
            else list(cams)
        )
        self.cameras.refresh(names, step=self.step)
        return super()._look(cams, **kwargs)

    def _image(self, cam):
        self.cameras.refresh([self.check_cam(cam)], step=self.step)
        return super()._image(cam)

    def _move(self, res, target, angles, dry_run, rot=None):
        effective = res.get("effective_target", target)
        result = super()._move(res, effective, angles, dry_run, rot)
        result.notes = [n for n in result.notes if n != PRESSING]
        return result

    def _grip_asked(self, opening, start):
        if opening == self.grip_goal and opening == 0.0 and self.holding:
            return
        super()._grip_asked(opening, start)
        if opening == 0.0:
            self.holding = self._width() > HOLD_MIN_M
            self.held_width = self.grasp_width = self._width() if self.holding else None
            if self.scene is not None and self.holding:
                self.scene.grasped(self._tcp())

    def _gripper(self, opening):
        if opening_of(opening) == 0.0 and self.grip_goal == 0.0 and self.holding:
            res = self._call("gripper", opening=0.0)["result"]
            notes = self._slipped()
            result = R.Grip(
                opening=0.0,
                width_m=round(self._width(), 4),
                holding=self.holding,
                goal=0.0,
                steps=res["steps"],
                steps_left=self._left(),
                notes=notes,
            )
        else:
            result = super()._gripper(opening)
        result.notes.append("width_m estimated from Panthera parallel gripper angle")
        return result
