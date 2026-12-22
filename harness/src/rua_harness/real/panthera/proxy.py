"""The ``robot`` object a cell sees on physical Panthera-HT.

Preserves all 15 frozen RoboLab methods 1:1 with ``real/franka/robolab_proxy.py`` and adds
Panthera-HT's 250 Hz anisotropic Cartesian impedance writing methods ``write_strokes`` and
``write_text``.

Units: metres, degrees. Arm frame: origin at ``base_link``, ``+x`` forward toward the workspace,
``+y`` left, ``+z`` up. Pixels are ``(x, y) = (column, row)`` from the top-left corner.
"""

from __future__ import annotations

import builtins
from typing import Any, Callable

from ...benches import results as _results  # noqa: F401
from ...robot import results as _perception  # noqa: F401  (loaded before sandbox confinement)
from ...robot.proxy import NotExecuted, RobotError  # noqa: F401
from .strokes import (
    plan_box_strokes,
    plan_text_strokes,
    stage3_sponge_test_strokes,
    text_to_strokes_2d,
)

# Expose deterministic text/box/2D stroke planners directly inside sandboxed Python cells
builtins.plan_text_strokes = plan_text_strokes  # type: ignore[attr-defined]
builtins.plan_box_strokes = plan_box_strokes  # type: ignore[attr-defined]
builtins.text_to_strokes_2d = text_to_strokes_2d  # type: ignore[attr-defined]
builtins.stage3_sponge_test_strokes = stage3_sponge_test_strokes  # type: ignore[attr-defined]


class Robot:
    def __init__(self, call: Callable[[str, tuple, dict], Any]):
        self._call = call

    # -- motion (uses the step budget) -----------------------------------------------------------
    def goto(self, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None, speed=None, dry_run=False):
        """Move the grasp point (between the finger pads, or active tool tip) to ``xyz`` with the
        given angles, in a straight line.
        """
        return self._call(
            "goto",
            (xyz,),
            dict(by=by, pitch=pitch, yaw=yaw, roll=roll, grip=grip, speed=speed, dry_run=dry_run),
        )

    def arc(self, center, angle, *, axis=(0, 0, 1), grip=None, speed=None, dry_run=False):
        """Swing the grasp point by ``angle`` degrees around the line through ``center`` along
        ``axis`` ('x', 'y', 'z' or a direction), turning the hand with it by the same angle.
        """
        return self._call(
            "arc",
            (center, angle),
            dict(axis=axis, grip=grip, speed=speed, dry_run=dry_run),
        )

    def gripper(self, opening):
        """Open or close the gripper: 'open', 'close' or 0/1 (1 = fully open, 8.2 cm between the
        pads). Returns a Grip (.holding, .width_m).
        """
        return self._call("gripper", (opening,), {})

    def home(self):
        """Return to the initial tool pose along a Cartesian route; clear obstacles first."""
        return self._call("home", (), {})

    def wait(self, n):
        """Hold everything still for n steps (one step = 1/15 s of real elapsed time), n <= 400."""
        return self._call("wait", (n,), {})

    # -- Panthera 250 Hz Cartesian impedance writing ---------------------------------------------
    def write_strokes(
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
        """Execute 2D plane strokes ``[[(u, v), ...], ...]`` (metres) under 250 Hz anisotropic
        Cartesian impedance on the calibrated 3D ``writing_plane`` (or explicit ``plane`` dict).
        """
        return self._call(
            "write_strokes",
            (strokes_uv,),
            dict(
                plane=plane,
                normal_force_n=normal_force_n,
                tilt_deg=tilt_deg,
                yaw_in_plane_deg=yaw_in_plane_deg,
                write_speed_m_s=write_speed_m_s,
                lift_m=lift_m,
                pen_tip_offset_m=pen_tip_offset_m,
                dry_run=dry_run,
            ),
        )

    def write_text(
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
        """Render ``text`` (ASCII/digits/math/Chinese) into 2D strokes and write via 250 Hz
        anisotropic Cartesian impedance on the calibrated 3D writing plane.
        """
        return self._call(
            "write_text",
            (text,),
            dict(
                origin_uv=origin_uv,
                char_height_m=char_height_m,
                plane=plane,
                normal_force_n=normal_force_n,
                tilt_deg=tilt_deg,
                yaw_in_plane_deg=yaw_in_plane_deg,
                write_speed_m_s=write_speed_m_s,
                lift_m=lift_m,
                pen_tip_offset_m=pen_tip_offset_m,
                dry_run=dry_run,
            ),
        )

    # -- perception (free: no steps) -------------------------------------------------------------
    def find(self, cam, text=None, *, at=None, points=None, labels=None, box=None):
        """Outline objects in one camera's current picture with SAM3.

        cam: 'over_shoulder' (or 'top'/'head') or 'wrist'. Returns a list of Mask.
        """
        return self._call("find", (cam, text), dict(at=at, points=points, labels=labels, box=box))

    def measure(self, target, *, cams="auto"):
        """Measure an object in 3-D from the depth of the cameras that see it.

        Returns a Thing (.center, .top, .size, .grip_yaw, .views).
        """
        return self._call("measure", (target,), dict(cams=cams))

    def to_world(self, cam, xy, *, z=None, pair=None):
        """The point seen at pixel ``xy`` of camera ``cam``, from the depth image, plane z, or stereo pair.
        Returns a Spot (.xyz, .source, .warning).
        """
        return self._call("to_world", (cam, xy), dict(z=z, pair=pair))

    def to_pixel(self, xyz, cam):
        """Pixel (x, y) where point ``xyz`` appears in ``cam`` now, or None if out of view."""
        return self._call("to_pixel", (xyz, cam), {})

    # -- reading ---------------------------------------------------------------------------------
    @property
    def task(self):
        """The task: instruction, step budget (used / left), the hand's start pose."""
        return self._call("task", (), {})

    def state(self):
        """The robot now: grasp point and angles, gripper and holding, distance from start pose, step budget."""
        return self._call("state", (), {})

    def image(self, cam):
        """The current RGB picture of a camera as a numpy array (360, 640, 3), uint8."""
        return self._call("image", (cam,), {})

    def depth(self, cam):
        """The current depth picture of a camera (360, 640), float32: metres along optical axis."""
        return self._call("depth", (cam,), {})

    def look(self, cams="all", *, grid=False, marks=None, masks=None, crop=None, zoom=None, tile=False, note=None):
        """Attach the current picture(s) to this cell's result, so you can see them."""
        return self._call(
            "look",
            (cams,),
            dict(grid=grid, marks=marks, masks=masks, crop=crop, zoom=zoom, tile=tile, note=note),
        )

    def camera(self, cam):
        """Camera model: focal length (px), image centre, pose in the arm frame now."""
        return self._call("camera", (cam,), {})

    @property
    def things(self):
        """Every object measured so far in this episode (latest measurement of each)."""
        return self._call("things", (), {})

    def __repr__(self) -> str:
        return (
            "robot: goto, arc, gripper, home, wait, write_strokes, write_text | "
            "find, measure, to_world, to_pixel | "
            "task, state, image, depth, look, camera, things"
        )
