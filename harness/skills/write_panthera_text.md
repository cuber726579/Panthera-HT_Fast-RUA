## Task skill: zero-shot pen grasping & Chinese/alphanumeric text writing on Panthera-HT

### Stage 0 — Inspect workspace & determine writing target
- Call `robot.look()` (`over_shoulder` and `wrist`) to inspect the tabletop whiteboard or paper,
  check whether a pen/marker is already held in the gripper or lying on the table, and decide what
  text to write (from the user instruction or by solving an equation on the board).
- Measure the writing surface height `board_z` on a clean area of the paper/whiteboard using
  `robot.to_world('over_shoulder', (u, v))` (average 2–3 points). Choose a comfortable writing
  anchor `origin_xyz = [x0, y0, board_z]` inside Panthera-HT's high-dexterity zone
  (`x in [0.28, 0.50] m`, `y in [-0.18, +0.18] m`).

### Stage 1 — Pick up the pen/marker (skip if pen is already held in the gripper)
- If `robot.state().holding` is already `True` or `robot.look('wrist')` clearly shows a pen already
  clamped in the gripper, keep the gripper closed and skip directly to Stage 2.
- Otherwise, locate the marker lying on the table with `m = robot.measure('marker')` (or `'pen'`),
  identify the writing tip vs tail in `over_shoulder`, open the gripper (`robot.gripper('open')`),
  align above the middle of the barrel (`z = m.top + 0.06`, `pitch = 85`, `yaw = m.grip_yaw`),
  descend to grasp (`z = max(m.top - 0.006, board_z + 0.014)`), call `robot.gripper('close')`, and
  lift to `z = board_z + 0.16`.
- Reorient smoothly to a slightly tilted writing posture (**`pitch = 82`**, `yaw = 0`, `roll = 0` —
  an 8° tilt from vertical avoids 6-DoF wrist singularity while keeping smooth ink flow), then
  measure the held pen-tip 3D offset in `over_shoulder`:
  `tip_offset = np.array(tip_world_xyz) - np.array(robot.state().at)` (or use the nominal
  `tip_offset = np.array([0.0, 0.0, -0.065])` below the vertical grasp point).

### Stage 2 — Generate deterministic strokes with `plan_text_strokes(...)` & write
- `plan_text_strokes` is pre-loaded directly in your Python session (supports ASCII letters, digits,
  math symbols, and Chinese characters):
  ```python
  waypoints = plan_text_strokes(
      text_to_write,
      origin_xyz=[x0, y0, board_z],
      char_height_m=0.035,
      z_lift_m=0.015,
      z_press_m=-0.0015,
  )
  ```
- Keep the writing orientation `(pitch, yaw, roll)` **fixed** across all strokes. Convert each pen-tip
  waypoint `pt_xyz` to TCP target `tcp_xyz = np.array(pt_xyz) - tip_offset`, and execute cleanly at
  controlled writing speed (`0.04–0.06 m/s`):
  ```python
  for pt_xyz, is_pen_down in waypoints:
      tcp_xyz = (np.array(pt_xyz) - tip_offset).tolist()
      robot.goto(tcp_xyz, pitch=write_pitch, yaw=write_yaw, roll=write_roll,
                 speed=0.05 if is_pen_down else 0.10)
  ```

### Stage 3 — Retract & visually verify
- Lift vertically clear (`robot.goto(by=(0, 0, 0.08))`), move slightly aside so the arm does not
  occlude the written text, call `robot.look('over_shoulder')` to confirm the written characters are
  legible on the paper/whiteboard, and call `finish(status='done', summary=...)`.
