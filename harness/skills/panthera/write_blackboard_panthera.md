## Task skill: zero-shot blackboard / whiteboard writing on HighTorque Panthera-HT 6-DoF

### Stage 0 — Check whether a marker is ALREADY held (DO THIS FIRST!)
- Call `s = robot.state()` and inspect the initial `wrist` and `over_shoulder` images.
- **CRITICAL**: If `s.holding` is `True` OR the `wrist` image clearly shows a marker already
  clamped between the white UMI gripper fingers:
  - **DO NOT** call `robot.measure("marker")`!
  - **DO NOT** call `robot.gripper("open")`!
  - **DO NOT** call `robot.goto(...)` to pre-position the arm before writing — `robot.write_text(...)`
    automatically handles safe high pre-approach, firm 2.5 Nm gripper clamping, 250 Hz compliant
    writing, and final high retract!
  - **SKIP Stage 1 completely and go straight to Stage 2 in the very next cell!**

### Stage 1 — Only if fingers are EMPTY: pick up a reachable marker
- Only run this stage when BOTH `s.holding` is `False` AND the `wrist` camera shows empty fingers.
- Locate a reachable marker inside workspace bounds (`x in [0.15, 0.55]`, `y in [-0.38, 0.38]`) via
  `robot.find("over_shoulder", "marker")` + `robot.measure(...)`.
- Follow lift -> align/transfer -> vertical descend -> `robot.gripper("close")` -> verify `holding` -> lift.

### Stage 2 — Preflight (`dry_run=True`) & write directly with 250 Hz compliant control
- The operator-calibrated 3D `writing_plane` and tuned writing force (`normal_force_n=3.0`) are
  already loaded in the controller and used automatically by `robot.write_text(...)`.
- Leave `origin_uv=None` (default) so `robot.write_text(...)` **automatically centers** single-line
  or multi-line (`\n`) text on the whiteboard!
- For short text (e.g. `"HI 123"`) or two-line phrases (e.g. `"Merry\nChristmas"`), use
  `char_height_m=0.04` (reduce to `0.032` only if `dry_run=True` says out of reach).
- Run preflight and execute directly in ONE clean cell:
  ```python
  text_to_write = "Merry\nChristmas"
  chk = robot.write_text(
      text_to_write,
      char_height_m=0.04,
      normal_force_n=3.0,
      tilt_deg=12.0,
      dry_run=True,
  )
  print("Preflight:", chk)
  assert chk["ok"], chk
  res = robot.write_text(
      text_to_write,
      char_height_m=0.04,
      normal_force_n=3.0,
      tilt_deg=12.0,
  )
  print("Write result:", res)
  ```

### Stage 3 — Retract, visually verify, and finish
- Call `robot.home()` (or lift `by=(0, 0, 0.08)` if needed so the arm does not block `over_shoulder`),
  call `robot.look("over_shoulder")` to verify the written text is legible on the whiteboard, and
  immediately call `finish(status="done", summary=...)`.
