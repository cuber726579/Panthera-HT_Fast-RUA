# Project Plan: Panthera-HT 6-DoF Real-Robot Adapter & Zero-Shot Writing Skill for Fast-RUA

## 1. Objective
Integrate the HighTorque **Panthera-HT** 6-DoF robotic arm (`Panthera-HT-V2_SDK`) into `Fast-RUA` (`rua_harness`) to perform zero-shot tabletop/whiteboard pen-grasping and Chinese/alphanumeric writing tasks (extending `write_whiteboard_math` to general text writing), without modifying core `rua_harness` modules or retraining model checkpoints.

## 2. Mandatory Context Files to Inspect First
Before writing any code, inspect these files in the workspace to ground all imports, types, and conventions:
1. `Fast-RUA/docs/real_robot_adaptation.md` & `Fast-RUA/docs/real_robot.md`
2. `Fast-RUA/harness/src/rua_harness/benches/pose.py` (canonical coordinate & RPY conventions)
3. `Fast-RUA/harness/src/rua_harness/real/franka/` (reference adapter architecture, CLI flags, RPC boundary)
4. `Fast-RUA/harness/config/fr3.example.json` & `franka.settings.example.json`
5. `Fast-RUA/harness/skills/` (inspect `write_whiteboard_math` skill format)
6. `Panthera-HT-V2_SDK/panthera_python/scripts/Panthera_lib/Panthera.py` (SDK class, `Follower.yaml` loading, state getters, control modes)
7. `Panthera-HT-V2_SDK/panthera_python/scripts/Panthera_lib/qp_ik.py` (Pinocchio + OSQP IK implementation)
8. `Panthera-HT-V2_SDK/panthera_python/scripts/2_gravity_compensation_control.py` (gravity compensation usage)
9. `Panthera-HT-V2_SDK/panthera_python/Panthera-HT_description_V1.1.0/` (URDF frames, gripper links, and integrated D405 wrist camera frame)

## 3. Four Hard Engineering Rules
1. **Strict Isolation:** NEVER modify core `rua_harness` packages or `harness/src/rua_harness/real/franka/`. Place all new adapter code under `harness/src/rua_harness/real/panthera/`, new configs under `harness/config/panthera*.example.json`, new skills under `harness/skills/`, and tests under `harness/tests/test_panthera_adapter.py`.
2. **Frozen API & Geometric Contract:** Keep all `robot.*` tool signatures (`goto`, `arc`, `gripper`, `look`, `find`, `measure`, `to_world`, `to_pixel`), return schemas, and units identical to `real/franka/`. Strictly align to `benches/pose.py` world/base convention: right-handed metric (meters), `+X` forward toward workspace, `+Y` left, `+Z` up, and exact RPY conventions.
3. **Decoupled Real-Time Control Loop & Native SDK Reuse:** NEVER send raw CAN motor frames directly from the blocking VLM sandbox process. Run a dedicated high-frequency background daemon (200-500 Hz) wrapping `Panthera.py`, `qp_ik.py`, and URDF gravity compensation so the arm actively holds position with zero gravity sag while the VLM thinks.
4. **Staged Safety Gates (STOP & WAIT):** Implement and verify one stage at a time (Stage A -> B -> C -> D -> E). At the end of each stage, run unit tests / read-only diagnostics, summarize verification commands, and STOP for human hardware sign-off before implementing live motion for the next stage.

## 4. Target Module Design

### A. `harness/src/rua_harness/real/panthera/`
- `daemon.py`: High-frequency (250 Hz+) RPC/ZeroMQ control server wrapping `Panthera` (`Follower.yaml` with `gripper_installed: true`) and `Panthera-HT_description_V1.1.0` URDF:
  - Continuous gravity compensation feedforward (`tau_ff`) every tick to prevent 6-DoF arm sag during extended reach.
  - Quintic polynomial Cartesian trajectory interpolation for smooth stroke corners without servo chatter.
  - Singularity-damped, joint-limit-aware IK reusing `qp_ik.py` / Pinocchio seeded from current `q`.
  - Safety guards: `table_z_m` floor clamp, 3D workspace bounding box, max Cartesian speed cap (default `0.08 m/s`), joint velocity clamps, and immediate soft E-stop on `q` / `Ctrl+C` or watchdog timeout.
- `controller.py`: Thin client matching `real/franka` controller interface:
  - Maps `rua_harness` Cartesian `goto` / `arc` poses (`pose.py` frame) to Panthera TCP frame.
  - Supports switchable TCP offset `set_tool_offset(z_offset_m)` (0.0 m during pre-grasp, `pen_tip_offset_m` when writing) and optional planar surface Z-correction `z_surface(x, y) = a*x + b*y + c` calibrated from 3 tabletop/whiteboard points so strokes stay at constant pressure across tilted surfaces.
  - Normalizes Panthera gripper open/close range to match `rua_harness` `gripper()` semantics.
- `cameras.py`: Synchronized RGB + metric depth wrapper (`pyrealsense2` / Orbbec / ZED configurable):
  - `head`: external over-shoulder RGB-D camera using calibrated `T_base_camera`.
  - `wrist`: wrist-mounted Intel RealSense D405 using live FK + the integrated D405 camera frame transform (`T_flange_camera`) extracted directly from `Panthera-HT_description_V1.1.0` URDF (with optional extrinsic delta override in JSON config).
- `strokes.py`: Pure-Python deterministic vector text-to-strokes helper exposed in the sandbox environment:
  - Supports ASCII/math symbols (single-line Hershey strokes) and Chinese characters (parses single-line centerline / Make-Me-a-Hanzi SVG stroke medians).
  - Function `plan_text_strokes(text, origin_xyz, char_height_m=0.035, plane_abc=None, z_lift_m=0.015, z_press_m=-0.0015)` returning clean waypoint sequences `[(xyz, is_pen_down), ...]` aligned to the writing plane.
- `__main__.py` (plus `host.py` / `proxy.py` wiring as needed by `real/franka`):
  - Full CLI parity with `python3 -m rua_harness.real.panthera`: supports `--check` (strictly read-only, zero motor torque change), `--allow-motion`, `--manual-stop`, `--robot-config`, `--config`, `--task-skill`, and `--task`.

### B. Configs & Writing Skill
- `harness/config/panthera.example.json` & `harness/config/panthera.settings.example.json`: Template configs including `Follower.yaml` path, URDF path, camera serials & intrinsics `K`, `T_base_camera`, `table_z_m`, workspace bounds, and `pen_tip_offset_m`.
- `harness/skills/write_panthera_text.md`: Task skill guiding Fast-RUA to:
  1. Call `robot.look()` to inspect the paper/whiteboard and determine target content & layout anchor.
  2. Call `robot.find()` + `robot.measure()` to locate the marker/pen, pick it up, and reorient the wrist with a slight 5-10 deg tilt from vertical (avoiding 6-DoF wrist singularity while keeping smooth ink flow).
  3. Measure the writing area reference point, generate waypoints via `plan_text_strokes(...)`, and execute pen-up / pen-down `robot.goto(...)` loops at controlled writing speed (`0.04-0.06 m/s`).
  4. Retract to clear view and call `robot.look()` to visually verify legibility and completeness.

## 5. Staged Execution Plan & Acceptance Gates

### Stage A: Mock Unit Tests & Read-Only Hardware Check (START HERE)
- Implement config loaders, URDF FK + D405 frame extraction, `cameras.py`, read-only `controller.py` state reader, and `--check` mode.
- Output diagnostic overlay images projecting the base axes, TCP point, and `pen_tip` point onto both `head` and `wrist` RGB views, plus a two-pose wrist FK consistency check script.
- Add pytest unit tests (`harness/tests/test_panthera_adapter.py`) mocking `Panthera` SDK and cameras.
- **Gate A:** All unit tests pass; provide exact CLI command for human to run `--check` on physical Panthera in teach/passive mode. **STOP and wait for confirmation.**

### Stage B: Daemon, Gravity Compensation & Free-Space Micro-Motion
- Implement `daemon.py` real-time loop, gravity compensation, `qp_ik` integration, `table_z_m` & bounding-box guards, and E-stop handling.
- Add a standalone smoke-test CLI flag `--smoke-test-motion` that moves `goto(by=[0, 0, 0.03])` and back in safe free space at `0.05 m/s` and toggles `gripper('open')` / `gripper('close')`.
- **Gate B:** Verify zero sag during 10 s hold, accurate ±3 cm axis directions (`+X` forward, `+Y` left, `+Z` up), and instant E-stop. **STOP and wait for confirmation.**

### Stage C: SAM3 3D Perception Read-Only Dry-Run
- Wire `sam3_service.sh` (port 18300) into the Panthera read-only harness check.
- Provide a dry-run script running `robot.find("marker")` and `robot.measure(...)` on tabletop landmarks without motion, printing metric `(x, y, z)` in Panthera base frame.
- **Gate C:** Human confirms physical tape-measure vs. `robot.measure` discrepancy is under 5 mm. **STOP and wait for confirmation.**

### Stage D: Plane Calibration & Deterministic Blind Writing (No VLM)
- Implement 3-point writing plane fitting `z_surface(x, y)` and `strokes.py` (ASCII + Chinese SVG median stroke parser).
- Provide a deterministic test script `scripts/test_panthera_write_box.py` (with pen pre-mounted in spring holder) that draws a 10 cm calibration square + `"你好 123"` on the board/paper.
- **Gate D:** Corners close cleanly, stroke depth is uniform across the entire 10 cm span, and no wrist IK singularity occurs. **STOP and wait for confirmation.**

### Stage E: Closed-Loop Fast-RUA Execution
- Finalize `write_panthera_text.md` skill and end-to-end launcher script `examples/eval/eval_panthera_real.sh`.
- First validate simple closed-loop marker grasp with lightweight `Fast-RUA-4B-SFT` or `9B-SFT` (`SPEC_METHOD=none`), then switch to `Fast-RUA-27B-Real` (+ `DFlash2` on port 18080 & `local_gateway.py` on port 48710) for full visual reasoning + pen grasping + writing.
