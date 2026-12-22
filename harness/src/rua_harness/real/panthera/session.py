"""RuaHarness episode integration and CLI entry point for HighTorque Panthera-HT."""

from __future__ import annotations

import argparse
import copy
from contextlib import nullcontext
import fcntl
import json
from pathlib import Path
import tempfile
import time
from typing import Any, Callable

import numpy as np

from ...runtime.session import Session
from .cameras import CameraSource, MultiBackendCameraSource, PantheraCameras
from .config import HARNESS_ROOT, PantheraRobotConfig, load_panthera_config
from .controller import MotionDisabled, PantheraController, check_calibration_review_for_motion
from .daemon import HARDWARE_LOCK_PATH
from .diagnostics import (
    READONLY_CHECK_CELLS,
    render_stage_a_overlays,
    run_two_pose_wrist_check,
)
from .host import PantheraHost


def _acquire_hardware_lock() -> Any:
    """Acquire non-blocking exclusive hardware lock shared with calibration scripts and daemon."""
    lock_f = HARDWARE_LOCK_PATH.open("w")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock_f.close()
        raise RuntimeError(
            f"Another Panthera hardware process already holds {HARDWARE_LOCK_PATH}. "
            "Close any running calibration script, daemon, or episode first."
        ) from exc
    return lock_f


def _release_hardware_lock(lock_f: Any) -> None:
    if lock_f is None:
        return
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
    finally:
        lock_f.close()


def load_panthera_task_skill(name: str | None) -> dict[str, str] | None:
    """Resolve ``--task-skill <name>`` from ``harness/skills/panthera/``, ``harness/skills/``, or ``franka/``."""
    if not name:
        return None
    skill_name = name[:-3] if name.endswith(".md") else name
    candidates = [
        HARNESS_ROOT / "skills" / "panthera" / f"{skill_name}.md",
        HARNESS_ROOT / "skills" / f"{skill_name}.md",
        HARNESS_ROOT / "skills" / "franka" / f"{skill_name}.md",
    ]
    for path in candidates:
        if path.exists():
            text = path.read_text(encoding="utf-8").strip()
            if not text:
                raise ValueError(f"Task skill file is empty: {path}")
            return {"name": skill_name, "path": str(path), "text": text}
    raise ValueError(
        f"Unknown task skill {name!r}; searched {[str(p) for p in candidates]}"
    )


class PantheraSession(Session):
    bench = "panthera"
    proxy = "rua_harness.real.panthera.proxy"
    deadline_budgets = 1

    def __init__(
        self,
        robot_config: PantheraRobotConfig | dict[str, Any] | str | Path,
        instruction: str,
        *,
        name: str = "inspect",
        allow_motion: bool = False,
        allow_unapproved_calibration: bool = False,
        step_limit: int = 2000,
        task_skill: str | None = None,
        wrist_rotate_180: bool = False,
        emit_diagnostics: bool = False,
        controller_factory: Callable[..., PantheraController] | None = None,
        source_factory: Callable[[PantheraRobotConfig, Path], CameraSource] | None = None,
    ):
        super().__init__({"task_name": name})
        self.robot_config = (
            robot_config
            if isinstance(robot_config, PantheraRobotConfig)
            else load_panthera_config(robot_config)
        )
        self._instruction = instruction
        self.allow_motion = bool(allow_motion)
        self.allow_unapproved_calibration = bool(allow_unapproved_calibration)
        self._step_limit = int(step_limit)
        self.task_skill = load_panthera_task_skill(task_skill)
        self.wrist_rotate_180 = bool(wrist_rotate_180)
        self.emit_diagnostics = bool(emit_diagnostics)
        self.controller_factory = controller_factory
        self.source_factory = source_factory

        self.controller: PantheraController | None = None
        self.cameras: PantheraCameras | None = None
        self.host: PantheraHost | None = None
        self.rec: Any = None
        self.lock: Any = None
        self.stop_request: Any = None
        self.operator_stop: dict[str, Any] | None = None
        self.diagnostic_report: dict[str, Any] | None = None

    def record_name(self) -> str:
        return f"panthera-{self.info['task_name']}"

    def prompt_folder(self) -> str:
        # Strict docs/real_robot_adaptation.md compliance: dedicated Panthera prompt folder
        return "panthera"

    def open(self, settings, rec, attach) -> None:
        self.rec = rec
        if self.allow_motion:
            check_calibration_review_for_motion(
                self.robot_config,
                allow_unapproved=self.allow_unapproved_calibration,
            )

        if self.controller_factory is None:
            self.lock = _acquire_hardware_lock()

        if self.task_skill:
            rec.write_text("task_skill.md", self.task_skill["text"])
            rec.write_json("task_skill.json", {k: self.task_skill[k] for k in ("name", "path")})
            rec.event({"kind": "panthera_task_skill", "name": self.task_skill["name"]})

        factory = self.controller_factory or PantheraController
        try:
            with self.stop_request.defer() if self.stop_request is not None else nullcontext():
                try:
                    self.controller = factory(
                        self.robot_config,
                        allow_motion=self.allow_motion,
                        allow_unapproved_calibration=self.allow_unapproved_calibration,
                        log=rec.event,
                    )
                except TypeError:
                    # Backwards-compatible with custom test controller factories
                    self.controller = factory(
                        self.robot_config,
                        allow_motion=self.allow_motion,
                        log=rec.event,
                    )
                self.controller.stop_request = self.stop_request

            self.controller.snapshot(idle=True)
            source: CameraSource | None = None
            try:
                with self.stop_request.defer() if self.stop_request is not None else nullcontext():
                    if self.source_factory is None:
                        source = MultiBackendCameraSource(self.robot_config)
                    else:
                        source = self.source_factory(self.robot_config, rec.dir)
                    self.cameras = PantheraCameras(
                        self.robot_config,
                        source,
                        self.controller,
                        log=rec.event,
                        wrist_rotate_180=self.wrist_rotate_180,
                    )
            except BaseException:
                if source is not None and self.cameras is None:
                    source.close()
                raise

            self.host = PantheraHost(
                self.controller,
                self.cameras,
                self.instruction,
                step_limit=self.step_limit,
                attach=attach,
                log=rec.event,
                record_state=rec.state,
                sam3_url=settings.sam3_url,
            )

            if self.emit_diagnostics:
                self.diagnostic_report = render_stage_a_overlays(
                    self.controller,
                    self.cameras,
                    rec.dir / "diagnostics",
                )
                rec.event(
                    {
                        "kind": "panthera_stage_a_diagnostics",
                        "report_path": self.diagnostic_report["report_path"],
                    }
                )
        except BaseException:
            if self.lock is not None:
                _release_hardware_lock(self.lock)
                self.lock = None
            raise

    def close(self) -> None:
        try:
            if self.host is not None and self.host.scene is not None:
                self.host.scene.close()
            if self.cameras is not None:
                self.cameras.close()
        finally:
            try:
                if self.controller is not None:
                    if self.rec is not None:
                        self.rec.write_json(
                            "controller-audit.json",
                            {
                                "read_only": not self.allow_motion,
                                "write_rpc_calls": self.controller.write_calls,
                                "close_sends_robot_commands": False,
                            },
                        )
                    self.controller.close()
            finally:
                if self.lock is not None:
                    _release_hardware_lock(self.lock)
                    self.lock = None

    def conclude(self, timeout_s: float) -> dict[str, Any]:
        del timeout_s
        return self.verdict

    @property
    def step(self) -> int:
        return 0 if self.host is None else self.host.step

    @property
    def step_limit(self) -> int:
        return self._step_limit

    @property
    def instruction(self) -> str:
        return self._instruction

    @property
    def over(self) -> bool:
        return self.host is not None and self.host.over

    @property
    def verdict(self) -> dict[str, Any]:
        return {"success": None, "step": self.step, "step_limit": self.step_limit}

    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        if self.stop_request is not None:
            self.stop_request.check()
        assert self.host is not None
        return self.host.dispatch(name, args, kwargs)

    def card(self, settings) -> tuple[str, dict[str, Any]]:
        del settings
        assert self.host is not None
        lines = [
            "# Panthera-HT task card",
            f"Instruction (authoritative): {self.instruction!r}",
            f"Robot: {self.host.facts['robot']}; native step budget: {self.step_limit}.",
            f"Start hand pose: {self.host._state()}",
            f"Table height (m): {self.controller.table_guard.table_z:.4f}" if self.controller else "",
            "Initial images: over_shoulder (alias: top/head), wrist. Native RealSense RGB-D.",
            "No object ground truth or task-specific solution is exposed.",
        ]
        if self.host.holding:
            lines.append(
                f"Gripper is ALREADY HOLDING an object (gap ~{self.host._width()*1000:.1f} mm). "
                "Do NOT open the gripper or search for another marker if the wrist camera shows a marker held."
            )
        if self.controller and self.controller.writing_plane is not None:
            lines.append(
                f"Calibrated 3D writing_plane is loaded and used automatically by robot.write_text() / robot.write_strokes(): "
                f"{self.controller.writing_plane.to_dict()}"
            )
        if self.task_skill:
            lines += ["", "## Task-specific skill", "", self.task_skill["text"]]
        return (
            "\n".join(line for line in lines if line != ""),
            {
                "task": self.info["task_name"],
                "read_only": not self.allow_motion,
                "control_profile": "panthera_robolab",
                "wrist_rotate_180": self.wrist_rotate_180,
                "task_skill": self.task_skill["name"] if self.task_skill else None,
            },
        )

    def start_pictures(self):
        assert self.cameras is not None
        return [(n, v.image) for n, v in self.cameras.cache.items()]

    def frames(self):
        assert self.host is not None
        return {n: v.image for n, v in self.host.views(self.host.camera_names).items()}

    def tools(self):
        tools = copy.deepcopy(super().tools())
        finish = next(t["function"] for t in tools if t["function"]["name"] == "finish")
        finish["parameters"]["properties"]["status"]["enum"].append("done")
        finish["description"] = "End the session and report observed results; no automatic physical success judge."
        return tools

    def report(self, finish):
        return {
            "agent_report": finish,
            "success": None,
            "evaluation": {"source": "none"},
            "task_skill": self.task_skill["name"] if self.task_skill else None,
            "operator_stop": self.operator_stop,
            "read_only": not self.allow_motion,
            "write_rpc_calls": 0 if self.controller is None else self.controller.write_calls,
        }

    def over_text(self) -> str:
        return "Session action budget exhausted; no automatic result evaluation."

    def timing_note(self) -> str:
        return "The real world does not pause. Read-only sessions never command arm or gripper motion."

    def finished_text(self) -> str:
        return "Session finished. The robot receives no automatic home, stop or gripper command."


def _parse_pixel_pair(raw: str | None) -> tuple[float, float] | None:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise ValueError("--landmark-pixel must be formatted as 'u,v' (e.g. '320,180')")
    return (float(parts[0]), float(parts[1]))


def _run_readonly_sam3_check(
    robot_cfg: PantheraRobotConfig,
    *,
    sam3_url: str,
    query: str,
    out_dir: Path,
    wrist_rotate_180: bool = False,
    controller_factory: Callable[..., PantheraController] | None = None,
    source_factory: Callable[[PantheraRobotConfig, Path], CameraSource] | None = None,
) -> dict[str, Any]:
    """Read-only Stage 1 live SAM3 + 3D tabletop depth verification (zero motor torque)."""
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    lock_f = _acquire_hardware_lock() if controller_factory is None else None
    ctrl = (controller_factory or PantheraController)(robot_cfg, allow_motion=False)
    src: CameraSource | None = None
    cams: PantheraCameras | None = None
    host: PantheraHost | None = None
    try:
        src = (
            MultiBackendCameraSource(robot_cfg)
            if source_factory is None
            else source_factory(robot_cfg, out_dir)
        )
        cams = PantheraCameras(robot_cfg, src, ctrl, wrist_rotate_180=wrist_rotate_180)
        host = PantheraHost(
            ctrl,
            cams,
            instruction=f"Read-only SAM3 3D perception check for {query!r}",
            sam3_url=sam3_url,
        )
        views = cams.refresh(["over_shoulder", "wrist"], step=0)
        top_view = views["over_shoulder"]

        # Sample central workspace depth to estimate physical table/board z in base_link
        h, w = top_view.depth.shape
        sample_zs: list[float] = []
        for vv in range(int(h * 0.25), int(h * 0.80), 12):
            for uu in range(int(w * 0.20), int(w * 0.80), 12):
                d = float(top_view.depth[vv, uu])
                if not np.isfinite(d) or d <= 0.15 or d >= 2.0:
                    continue
                spot = host.dispatch("to_world", ("over_shoulder", (float(uu), float(vv))), {})
                pt_w = spot.xyz
                if pt_w is not None and 0.18 <= pt_w[0] <= 0.65 and -0.35 <= pt_w[1] <= 0.35 and -0.15 <= pt_w[2] <= 0.25:
                    sample_zs.append(float(pt_w[2]))
        table_z_est = round(float(np.median(sample_zs)), 4) if sample_zs else None
        table_z_p10 = round(float(np.percentile(sample_zs, 10)), 4) if sample_zs else None
        table_z_p90 = round(float(np.percentile(sample_zs, 90)), 4) if sample_zs else None

        masks = host.dispatch("find", ("over_shoulder", query), {})
        measured = None
        if masks:
            thing = host.dispatch("measure", (masks[0],), {"cams": "auto"})
            measured = {
                "center": [round(float(x), 4) for x in thing.center],
                "top": round(float(thing.top), 4),
                "size": [round(float(x), 4) for x in thing.size],
                "grip_yaw": round(float(thing.grip_yaw), 2),
                "views": list(thing.views),
            }

        # Render annotated overlay image
        vis = cv2.cvtColor(top_view.image.copy(), cv2.COLOR_RGB2BGR)
        for idx, m in enumerate(masks):
            bx = m.box
            cv2.rectangle(
                vis,
                (int(bx[0]), int(bx[1])),
                (int(bx[2]), int(bx[3])),
                (0, 255, 0),
                2,
            )
            cv2.putText(
                vis,
                f"#{idx} {query} ({m.score:.2f})",
                (int(bx[0]), max(18, int(bx[1]) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
        status_line = f"query='{query}' hits={len(masks)} table_z_med={table_z_est}m"
        cv2.putText(vis, status_line, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
        overlay_path = out_dir / "sam3_check_overlay.png"
        cv2.imwrite(str(overlay_path), vis)

        report = {
            "read_only": True,
            "write_rpc_calls": ctrl.write_calls,
            "sam3_url": sam3_url,
            "query": query,
            "mask_count": len(masks),
            "masks": [
                {
                    "score": round(float(m.score), 4),
                    "box": [round(float(x), 1) for x in m.box],
                    "center_px": [round(0.5 * (float(m.box[0]) + float(m.box[2])), 1), round(0.5 * (float(m.box[1]) + float(m.box[3])), 1)],
                }
                for m in masks
            ],
            "measured_first": measured,
            "workspace_depth_samples": len(sample_zs),
            "estimated_table_z_median_m": table_z_est,
            "estimated_table_z_p10_m": table_z_p10,
            "estimated_table_z_p90_m": table_z_p90,
            "overlay_path": str(overlay_path),
        }
        report_path = out_dir / "sam3_check_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["report_path"] = str(report_path)
        return report
    finally:
        if host is not None and host.scene is not None:
            host.scene.close()
        if cams is not None:
            cams.close()
        elif src is not None:
            src.close()
        ctrl.close()
        _release_hardware_lock(lock_f)


def _run_stage2_smoke_test(
    robot_cfg: PantheraRobotConfig,
    *,
    allow_unapproved: bool = False,
    test_gripper: bool = False,
    lift_m: float = 0.02,
    controller_factory: Callable[..., PantheraController] | None = None,
) -> dict[str, Any]:
    """Stage 2 supervised gentle motion smoke test: +2 cm vertical lift -> return -> optional gripper."""
    check_calibration_review_for_motion(robot_cfg, allow_unapproved=allow_unapproved)
    lock_f = _acquire_hardware_lock() if controller_factory is None else None
    ctrl = (controller_factory or PantheraController)(
        robot_cfg,
        allow_motion=True,
        allow_unapproved_calibration=allow_unapproved,
    )
    try:
        s0 = ctrl.snapshot(idle=True)
        t0 = s0["base_T_tcp"].copy()
        t_up = t0.copy()
        t_up[2, 3] += float(lift_m)

        ctrl.preflight_tcp(t_up, q_seed=s0["q"], speed=0.04)
        rep_up = ctrl.move_tcp(t_up, speed_m_s=0.04)
        time.sleep(0.2)
        rep_back = ctrl.move_tcp(t0, speed_m_s=0.04)

        grip_report = None
        if test_gripper:
            g0 = ctrl.set_gripper(1.0)
            time.sleep(0.4)
            g1 = ctrl.set_gripper(0.2)
            time.sleep(0.4)
            g2 = ctrl.set_gripper(1.0)
            grip_report = {"open1": g0["width_m"], "partial_close": g1["width_m"], "open2": g2["width_m"]}

        return {
            "ok": True,
            "lift_m": float(lift_m),
            "start_xyz": [round(float(x), 4) for x in t0[:3, 3]],
            "up_report": rep_up,
            "return_report": rep_back,
            "gripper": grip_report,
        }
    finally:
        ctrl.close()
        _release_hardware_lock(lock_f)


def main(
    argv: list[str] | None = None,
    *,
    controller_factory: Callable[..., PantheraController] | None = None,
    source_factory: Callable[[PantheraRobotConfig, Path], CameraSource] | None = None,
    pose_transition_fn: Callable[[], None] | None = None,
) -> int:
    from ...runtime.episode import Episode, Settings

    ap = argparse.ArgumentParser(
        description="HighTorque Panthera-HT 6-DoF backend for Fast-RUA; strictly read-only by default"
    )
    ap.add_argument(
        "--robot-config",
        type=Path,
        default=HARNESS_ROOT / "config/panthera.local.json",
        help="Path to calibrated Panthera JSON config",
    )
    ap.add_argument("--config", type=Path, help="RuaHarness model settings JSON")
    ap.add_argument(
        "--task",
        default="Inspect both cameras and the Panthera-HT state without moving anything.",
    )
    ap.add_argument("--task-skill", help="Optional task skill name under harness/skills/panthera/ or harness/skills/")
    ap.add_argument("--name", default="inspect")
    ap.add_argument("--script", type=Path, help="Scripted Python cells; no model server needed")
    ap.add_argument(
        "--check",
        action="store_true",
        help="Run Stage 1 read-only hardware/camera check and output projected overlays (zero motor torque)",
    )
    ap.add_argument(
        "--check-two-pose",
        action="store_true",
        help="Run Stage 1 read-only two-pose wrist D405 FK consistency check in passive/teach mode",
    )
    ap.add_argument(
        "--check-sam3",
        action="store_true",
        help="Run Stage 1 read-only live SAM3 3D perception & tabletop depth check (zero motor torque)",
    )
    ap.add_argument(
        "--sam3-query",
        default="marker",
        help="Object prompt for --check-sam3 (default: 'marker')",
    )
    ap.add_argument(
        "--sam3-url",
        default="http://127.0.0.1:18300",
        help="SAM3 HTTP endpoint for --check-sam3 (default: http://127.0.0.1:18300)",
    )
    ap.add_argument(
        "--smoke-test-motion",
        action="store_true",
        help="Stage 2 supervised gentle +2 cm lift/return smoke test (requires --allow-motion)",
    )
    ap.add_argument(
        "--test-gripper",
        action="store_true",
        help="Include open/close gripper check during --smoke-test-motion",
    )
    ap.add_argument(
        "--allow-unapproved-calibration",
        action="store_true",
        help="Override calibration_review.status=='approved' gate for supervised bring-up testing",
    )
    ap.add_argument(
        "--landmark-pixel",
        help="Optional 'u,v' pixel in Pose 1 wrist image (640x360) for --check-two-pose",
    )
    ap.add_argument("--results", type=Path, default=HARNESS_ROOT / "results")
    ap.add_argument("--step-limit", type=int, default=2000)
    ap.add_argument(
        "--manual-stop",
        action="store_true",
        help="Enable interactive q / Ctrl+C soft E-stop and record saving",
    )
    ap.add_argument(
        "--wrist-rotate-180",
        action="store_true",
        help="Rotate wrist D405 RGB-D by 180 deg if physically mounted inverted",
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--read-only", action="store_true", help="Explicit default; all motor writes refused")
    mode.add_argument("--allow-motion", action="store_true", help="Enable motion writes (requires approved calibration)")
    args = ap.parse_args(argv)

    if args.step_limit < 1:
        ap.error("--step-limit must be positive")
    if (args.check or args.check_two_pose or args.check_sam3) and (args.allow_motion or args.script):
        ap.error("--check / --check-two-pose / --check-sam3 cannot be combined with --allow-motion or --script")
    if args.smoke_test_motion and not args.allow_motion:
        ap.error("--smoke-test-motion requires explicit --allow-motion")
    if not args.robot_config.exists():
        ap.error(
            f"Missing Panthera config: {args.robot_config}\n"
            f"Copy {HARNESS_ROOT / 'config/panthera.example.json'} -> {args.robot_config} first."
        )

    robot_cfg = load_panthera_config(args.robot_config)

    if args.check_sam3:
        out_dir = args.results / "panthera-sam3-check"
        report = _run_readonly_sam3_check(
            robot_cfg,
            sam3_url=args.sam3_url,
            query=args.sam3_query,
            out_dir=out_dir,
            wrist_rotate_180=args.wrist_rotate_180,
            controller_factory=controller_factory,
            source_factory=source_factory,
        )
        print(json.dumps(report, indent=2))
        print(f"SAM3 check overlay saved to: {report['overlay_path']}")
        return 0

    if args.smoke_test_motion:
        rep = _run_stage2_smoke_test(
            robot_cfg,
            allow_unapproved=args.allow_unapproved_calibration,
            test_gripper=args.test_gripper,
            controller_factory=controller_factory,
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.check_two_pose:
        out_dir = args.results / "panthera-two-pose-check"
        out_dir.mkdir(parents=True, exist_ok=True)
        lock_f = _acquire_hardware_lock() if controller_factory is None else None
        ctrl = (controller_factory or PantheraController)(robot_cfg, allow_motion=False)
        src: CameraSource | None = None
        cams: PantheraCameras | None = None
        try:
            src = (
                MultiBackendCameraSource(robot_cfg)
                if source_factory is None
                else source_factory(robot_cfg, out_dir)
            )
            cams = PantheraCameras(
                robot_cfg,
                src,
                ctrl,
                wrist_rotate_180=args.wrist_rotate_180,
            )
            report = run_two_pose_wrist_check(
                ctrl,
                cams,
                out_dir,
                pose_transition_fn=pose_transition_fn,
                landmark_pixel_pose1=_parse_pixel_pair(args.landmark_pixel),
            )
            print(json.dumps(report, indent=2))
            print(f"Two-pose wrist FK overlay saved to: {report['overlay_path']}")
            return 0
        finally:
            if cams is not None:
                cams.close()
            elif src is not None:
                src.close()
            ctrl.close()
            _release_hardware_lock(lock_f)

    cfg_dict = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    temp_script_dir: tempfile.TemporaryDirectory[str] | None = None
    try:
        if args.check:
            temp_script_dir = tempfile.TemporaryDirectory(prefix="panthera-check-")
            check_script_path = Path(temp_script_dir.name) / "panthera_stage_a_check.py"
            check_script_path.write_text(READONLY_CHECK_CELLS, encoding="utf-8")
            cfg_dict["script"] = str(check_script_path)
        elif args.script:
            cfg_dict["script"] = str(args.script.resolve())

        settings = Settings.from_config(cfg_dict)
        if args.check:
            settings.script = cfg_dict["script"]
        if not settings.script:
            if settings.api_base == "https://api.example.com/v1":
                ap.error("Model endpoint is not configured. Use --check, --script or --config.")
            settings.api_key()

        session = PantheraSession(
            robot_cfg,
            args.task,
            name=args.name,
            allow_motion=args.allow_motion,
            allow_unapproved_calibration=args.allow_unapproved_calibration,
            step_limit=args.step_limit,
            task_skill=args.task_skill,
            wrist_rotate_180=args.wrist_rotate_180,
            emit_diagnostics=args.check,
            controller_factory=controller_factory,
            source_factory=source_factory,
        )

        if args.manual_stop:
            from .operator_stop import PantheraOperatorEpisode

            episode = PantheraOperatorEpisode(session, settings, args.results)
        else:
            episode = Episode(session, settings, args.results)

        episode.run()
        print(episode.rec.dir)
        if session.diagnostic_report is not None:
            print(f"Stage A overlays: {session.diagnostic_report['tiled_overlay_path']}")
            print(f"Stage A report:   {session.diagnostic_report['report_path']}")

        failed_cell = False
        cells_file = episode.rec.dir / "cells.jsonl"
        if cells_file.exists():
            failed_cell = any(
                json.loads(line).get("error")
                for line in cells_file.read_text(encoding="utf-8").splitlines()
            )
        if episode.end == "operator_stop":
            return 2 if (session.operator_stop is None or episode.errors) else 130
        return int(episode.end in ("error", "gateway_error") or bool(failed_cell))
    finally:
        if temp_script_dir is not None:
            temp_script_dir.cleanup()
