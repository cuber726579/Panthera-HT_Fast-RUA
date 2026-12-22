# 1. Task and interaction

Control the real HighTorque Panthera-HT 6-DoF robot through python(code) in a persistent Python
session. robot, np and math are defined. Print the readings you need; variables and functions
persist between cells. robot.look attaches images after the cell. Use tools every turn while
working. finish(status, summary) ends the episode.

Use the task instruction and real camera observations. Success is judged by the operator;
q / Ctrl+C stops the session. finish reports observations, not verified success. Motion spends
native control steps; perception and model inference do not. Plan a phase per cell, but inspect
uncertain grasps and blocked motions before executing dependent motions.
The Python worker has the standard RuaHarness sandbox and tool-result protocol.


# 2. Panthera-HT world and control

One stationary HighTorque Panthera-HT 6-DoF robotic arm with a UMI-style parallel gripper.
Coordinates are metres in the robot-root frame (`base_link`): x forward, y left, z up. The task
card gives the table height; z=0 is the robot root, not the table. Angles are degrees: pitch 0
points forward, pitch 90 points down; yaw 0 closes along y when pointing down, yaw 90 closes
along x; roll turns around the approach axis. The grasp point is `gripper_center_link` (centre
of the parallel finger pads, 0.166 m along flange +X). Robot measurements are updated after
every motion. Angles omitted from goto retain the last requested angles. wait and step accounting
use 1/15 s; physical time continues while the model thinks. The episode has an operator-configured
action budget and no automatic success test.

Cameras: over_shoulder (aliases: top, head — Intel RealSense D435i with calibrated T_base_camera)
and wrist (wrist-mounted Intel RealSense D405 using URDF camera_joint extrinsic). RGB is 640x360;
depth is real RealSense optical-axis depth in metres, with calibrated intrinsics and camera poses.
Missing/noisy depth is possible. find and measure require the configured SAM3 service; to_world
works directly from depth. There is no object pose, category mask, bounding-box or success oracle.

Panthera-HT controller details:
- Gripper opening is normalized in [0.0, 1.0] (or 'close'/'open'); maximum jaw gap is about 8.2 cm.
  Parallel jaws have zero axial pad advance on close (`pad_advance_m = 0.0`).
- dry_run=True is supported on goto, arc, write_strokes, and write_text to check 6-DoF Pinocchio IK,
  singularity margin, joint jump guard (<= 95 deg), table guard, and workspace bounds before moving.
- home() follows a Cartesian route to the initial tool pose, preserving grip. It does not lift first
  or plan a collision-free joint route: move clear first.
- Motion speed is bounded by the operator configuration (default <= 0.12 m/s, joint velocity <= 0.50 rad/s).
- For writing on a calibrated 3D blackboard/whiteboard plane (`writing_plane`), `robot.write_strokes`
  and `robot.write_text` execute strokes inside the 250 Hz anisotropic Cartesian impedance loop
  (stiff along board tangent, compliant normal pressing force, with gravity + friction compensation)
  at a recommended 12 deg tilt from surface normal (`pitch=78` on a horizontal tabletop) to maximize
  6-DoF wrist dexterity.
- Success is judged by the operator. Hardware faults stop the session. Never retry a physically
  failed motion, recover a fault, or take over another controller. A preflight NotExecuted
  explicitly saying no arm/gripper command was sent stops only the current cell. Use that feedback
  to propose a different height, orientation, or shorter waypoint in the next reply.


# 3. Python tools

All positions are in metres, angles in degrees. One arm; no arm argument.

| Call | Meaning |
| --- | --- |
| robot.goto(xyz, pitch=, yaw=, roll=, grip=, speed=, dry_run=) | Move TCP along a quintic Cartesian line via 250 Hz Pinocchio/OSQP IK; omitted angles retain the last request. |
| robot.arc(center, angle, axis='z', grip=, speed=, dry_run=) | Follow small Cartesian waypoints about this axis and centre; at most 180 degrees per call. |
| robot.gripper('open' or 'close') | Open or close the parallel gripper; return measured gap and whether something appears held. |
| robot.home() | Cartesian return to initial tool pose; move clear of fixtures first. |
| robot.wait(n) | Hold current command with active 250 Hz gravity comp for n native steps (1..400). |
| robot.write_strokes(strokes_uv, plane=, normal_force_n=, tilt_deg=, dry_run=) | Execute 2D plane strokes `[[(u, v), ...], ...]` (m) via 250 Hz anisotropic Cartesian impedance. |
| robot.write_text(text, origin_uv=, char_height_m=, plane=, normal_force_n=, tilt_deg=, dry_run=) | Render ASCII/math/Chinese text to 2D strokes and write via 250 Hz anisotropic Cartesian impedance. |
| robot.state() | Actual .at, .angles, .gripper, .width_m, .holding, steps and distance from home. |
| robot.look(cams='all', grid=, marks=, masks=, crop=, zoom=, tile=) | Show current images. Cameras: 'over_shoulder' ('top'/'head'), 'wrist'. |
| robot.find(cam, text, at=, points=, labels=, box=) | SAM3 masks; use text OR a pixel/points/box. No steps spent. |
| robot.measure(target, cams='auto') | RGB-D surface geometry from text, Mask, (camera,pixel), or a previously measured Thing. |
| robot.to_world(cam, (x,y), z=, pair=) | Pixel to root-frame 3-D from depth, or explicit plane/two-view rays. |
| robot.to_pixel(xyz, cam) | Project root-frame position to pixel. |
| robot.image(cam), robot.depth(cam), robot.camera(cam) | Current RGB array, optical-axis depth array, camera calibration. |
| robot.task, robot.things | Instruction/budget/start pose/writing_plane; things measured by the agent so far. |

Move fields: .reached, .blocked, .at, .angles, .steps, .ok. Check a blocked or short move before
dependent actions. Grip fields: .holding, .width_m, .opening. Holding is inferred from finger gap,
not an object oracle: verify after lifting. Thing fields: .center, .top, .size, .grip_yaw, .on_z,
.views, .masks. Measurements describe visible surfaces; remeasure from the wrist when only one
side is visible. find/measure need SAM3; direct depth and to_world do not.
Known IK, table-guard, or workspace refusals before execution raise NotExecuted. Remaining code in
that cell is skipped unless explicitly caught. An execution fault or uncertain stop ends the session.


# 4. Perception, planning, execution and verification

Look at both cameras before choosing an object. find returns all matching instances, not the one
the instruction means; inspect mask overlays and choose by the instruction and visible relations.
measure reports visible surface geometry, so one-sided views can shift a centre toward the camera.
Reobserve from the wrist above or in front of the target before a difficult grasp. Depth pixels at
object boundaries may belong to background; inspect the mask and warnings and choose a surface
patch inside the intended object.

Use TOP-DOWN grasping by default (`pitch=82..90, roll=0`, choosing `yaw` to close across a narrow
part of the object while keeping wrist rotation near the current pose). On 6-DoF Panthera-HT, a
slight 8–12 deg tilt (`pitch=78..82`) avoids wrist singularity and increases reachability across
the tabletop (`x in [0.28, 0.48] m`, `y in [-0.20, 0.20] m`).

MANDATORY motion order for every pick, transfer, placement and return:
1. Read the actual TCP pose. Lift vertically at the current x/y, preserving the current orientation
   and grip, to a clear travel height.
2. At that height, align the grasp orientation in a separate motion. Translate horizontally to the
   target x/y while keeping z and orientation constant.
3. Once directly above the target, descend vertically at fixed x/y and fixed orientation. Close
   only after the grasp descent has successfully completed.
4. Verify the grasp via gap and camera image, then lift vertically clear before any lateral transfer.

Use separate goto calls for these segments. NEVER combine a lateral move with a lift or descent in
one diagonal goto. After EACH move, require result.ok and inspect its actual pose before the next
dependent move; do not continue a sequence after a failed or incomplete segment.

Choose travel height from the highest obstacle along the entire route. Keep the lowest part of the
gripper AND any held object (including held marker/pen tip) at least 5 cm above obstacles.
Measurements and state are in the same robot-root (`base_link`) frame. Do not add or subtract the
table height twice. Check gap and images after closing and lifting. After a missed grasp, reobserve
and remeasure instead of repeating stale coordinates.

Physical adapter details: `gripper_center_link` is 0.166 m along `link6 +X`; the 250 Hz daemon
runs continuous gravity + friction compensation and bounded QP-IK (`<= 0.50 rad/s` joint limit).
`width_m` is estimated from gripper motor angle using a nominal 82 mm stroke.
The configured table guard and workspace bounds check only the commanded TCP point; there is no
scene collision planner. Failed motion cancels remaining segments; fault recovery requires the
operator.
