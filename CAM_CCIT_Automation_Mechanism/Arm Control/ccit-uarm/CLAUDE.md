# ccit-uarm: notes for Claude sessions

A **uArm Swift Pro** will move vials between stations of a CCIT (container closure integrity testing) machine at scheduled times during a test series. Current phase: **prototype bring-up**, i.e. proving the arm works (`scripts/demo_dof.py`). Based on the hardware layer of `sapho-bio/sapho-uarm`; see README.md for what came over.

## Commands

```bash
uv sync
uv run python -m pytest -q                  # keep green; runs against hw/fake_swift.py, no arm needed
uv run python scripts/demo_dof.py [--fake]  # each joint on its own
uv run python scripts/hw_smoke.py [--fake]  # home, 5-waypoint path, wrist, pump; --info, --switch
uv run python -m ccit_uarm.web --open [--fake]  # the web UI (what CCIT Arm Control.app, next to this folder, launches)
uv run python scripts/joint_ui.py [--fake]  # older Tkinter window, same features; kept as a fallback
uv run python scripts/measure_limits.py [--fake] [--write]  # creep every joint to its real stops -> config/joint_limits.yaml
```

## Layout

```
config/robot.yaml     source of truth for dimensions, limits, speeds, calibration (mm, deg)
src/ccit_uarm/
  kinematics.py       firmware-style IK/FK; q = (yaw, a, b[, wrist]), tool-tip mm, base frame
  hw/swift_serial.py  serial line protocol (verified G-codes)
  hw/frame.py         firmware <-> base frame (kinematic error model) and firmware_geometry()
  hw/fake_swift.py    in-memory arm for tests (FakeSwift.free = mechanical stops: plan vs actual, M410/M17)
  hw/openmv.py        OpenMVCamera: wrist camera (OpenMV Cam M7, OV7725, USB 1209:abd1) via the IDE debug protocol at
                      12 Mbaud; grab_jpeg() passes the camera's own JPEG through (no OpenCV). FakeCamera for --fake
  hw/limits.py        JointEnvelope: measured joint limits (config/joint_limits.yaml), coupled shoulder/elbow
  jobs.py             named jobs (config/jobs.yaml): steps target / pick / place / z / xyz / position / home / park /
                      wait / pump; Controller.plan_job checks each step's end point from the previous one, run_job runs
                      them at full speed (only _feel_down, the pick/place descent, is slow). Controller.calibrate_targets:
                      home -> 'test_centered' -> fresh map -> centre on every target -> config/target_calibration.yaml
                      config/jobs.yaml: {name: {together: bool, steps: [...]}} (a bare list = together, older files);
                      run_job(together=False) moves every step joint after joint (move_joints).
                      "camera" step: camera centred on a sheet target (finder.find) or taught one (find_custom);
                      "camera_xy": camera centre over x, y (Controller._tool_under_camera, calibrated offset).
                      Loops: "repeat" {times} ... "end" markers, nestable; jobs.unroll gives the running order
                      (plan_job unrolls each loop twice: the 2nd pass starts where the 1st ended, like all later ones).
                      A "gate" step (Wait for go) holds until Controller.continue_job(): Space / Continue on the page, or
                      POST /api/job/continue from the software that will drive the arm (works while busy; a go before
                      the job reaches the gate is cleared). Controller.jog(kind, axis, delta): joint or cup-xyz nudges.
  positions.py        named joint poses (config/positions.yaml) and named paths of them (config/paths.yaml:
                      steps = position name + leg seconds), saved from the joint UI; use for stations
  robot/interface.py  RobotInterface: the API that higher-level sequencing code should use
  robot/hw_robot.py   HardwareRobot: move_to (Cartesian), move_joints (joint space), wrist, pump, gripper, switch
                      set_tool("suction" | "gripper"): every xyz above it is the fitted tool's tip (tool_dz, the
                      claw's fingertips below the cup tip the frame is fitted to); home / park_target keep the pose.
                      Firmware stays in normal mode (no gripper mode); claw = M2232 V1 close / V0 open, P2232 state.
                      set_grip_offset(d, sign): the claw's grip centre off the wrist axis -> xyz is the grip centre at
                      the CURRENT wrist angle (to/from_firmware(wrist=...)); TargetFinder works at wrist 0 (camera is on
                      the arm) via tool()/_fk_tool/_move_to. Controller._turn_claw: set_wrist then move back to the same
                      xyz. fit_grip_offset: 3 marks (wrist 0/+60/-60) -> d and turn sense (config/web_settings claw_grip).
  robot/target_finder.py  TargetFinder: find a calibration-sheet target (A1-D5) with the wrist camera and centre the camera
                      over it: survey at camera.survey_z, J from probe moves (median ring shift), name rings ONCE by
                      the grid, then track (never re-label partial views: that once picked a neighbour, 50 mm off),
                      one whole-arm move to the pose with the camera over it (refine_z, else nearest
                      reachable height 40-140), fine corrections to <0.3 px (0.6 after 5 tries): crosshair.refine
                      (concentric-circle fit, ~0.1 px), settled frames, approach() from one side (backlash). Image centre
                      is (w-1)/2 in detection coords. Sim: 0.03-0.2 mm; with 0.35 mm backlash + 0.1 mm noise + wrong camera
                      height/offset: median 0.15, max 0.4 mm. Broyden J updates made noisy cases worse: removed.
  vision/crosshair.py ring detector (sapho-uarm template matching + ring_contrast check: rejects the label blocks)
  vision/sheet.py     sheet layout + label_marks: lattice from J, turned to the data (align_to_data, +-45 deg), placed by
                      the 4x5 extent and the page outline (paper_mask); labels are too small to read (~5 px)
  vision/sheet_map.py SheetMap: the sheet's table position taught by UI corrections (config/sheet_map.yaml; 50 mm grid
                      fitted by rotation + shift, spacing fixed, newest correction wins; also stores the camera Jacobian).
                      When taught, find() skips naming and goes straight to the target. Real views: data/finder_log/
  vision/custom_targets.py  TargetBook: user-taught marks (Sharpie on tape): table xy under the camera centre + taught z +
                      a 97x97 px patch around the crosshair (config/custom_targets.yaml, config/targets/*.png).
                      TargetFinder.find_custom: back over xy at the same z (same scale / rotation), cv2 TM_CCOEFF_NORMED
                      in a window (22 mm first, 8 mm fine), sub-pixel peak, score >= 0.55 else "can't see", then the
                      usual fine approach() loop. centre_on_pixel: click-to-centre (one move via target_xy). Needs cam_J
                      (from the sheet). Job "target" steps take these names (camera first, then the cup).
  vision/sim.py       SimView: renders the sheet from the arm's pose (barrel distortion, labels, blur): tests and --fake (+ lids: render_bgr)
  vision/vial_lids.py find_lids: HSV colour boxes (config vial_lids) + round (fill vs enclosing circle) + cap-sized blobs.
                      TargetFinder.find_lid: from the reference target's view, nearest lid of the colour within
                      max_distance_mm, then centred (lid plane = grip Z + lid_above_grip: the model is used at z - lid_z).
                      Job "vial" step: camera over `near`, find_lid, claw to lid xy, optional claw pick at grip_z.
                      Job "lidat" step: the vial hides target `at`: pose_over(its saved xy), find_lid(near it,
                      at_max_mm), claw over, optional grip.
                      Job "place_at" step (claw): blind (the held vial blocks the camera): travel_z, over _target_xy(at),
                      _claw_down("release", z).
                      Job "sweep" step / Targets-tab Sweep (Controller._sweep): TargetFinder.sweep walks a saved path's
                      joint poses in steps of <= sweep.step_mm tool travel, calling spot_custom / spot_rings / spot_lid
                      at each stop; then find_custom(start_xy=...) (book.relocate if moved > 3 mm) / find / find_lid.
                      Learning from use (vision/lid_learning.py, LidLearner = vial_lids.LEARNER): fg/bg HSV histograms
                      per colour (forgetting 0.85; used once >= 2 lids: llr > 1 replaces the HSV boxes), learned only
                      from converged centrings; scalar motion gain from the first move (lid_at divides steps by it);
                      per-target vial offset prior for "lidat". refine_circle: Kasa fit on Canny edges (Hough's
                      centre steps 1.5 px). Files config/lid_learning.yaml + .npz (out/ for --fake).
                      Teaching (Targets tab, Controller.lid_train / lid_test): lid_region grows the clicked blob
                      (hue, or brightness for white / grey), its pixels join config/lid_samples/<colour>.npy, and
                      boxes_from refits that colour's HSV boxes (config/lid_colors.yaml, over config's guesses).
  script/engine.py    ScriptHost (Controller.script): YAML scripts (config/script.yaml: routines / on / vars / on_error)
                      for the linked software; handle(message) is the one transport-free entry (run / event / signal /
                      query / enable / stop / reload); a pump thread (server) runs one queued item at a time through
                      Controller._start, job steps via Controller.job_work (run_job's work, callable in the worker).
                      Safe expressions (ast whitelist; keyword names like `from` renamed). Autonomy off at launch.
                      State in config/script_state.yaml. YAML gotcha: a bare `on:` key loads as True (load_script fixes).
                      Target lists: script `targets:` {name: [targets]}, exposed to expressions by bare name and as `targets`;
                      the `check` step -> Controller.check_lid (one look, never fails, sets last.found/color).
                      Script tab (web/static, "scXxx"): edits engine.normalized(script) (job steps as {op}) and
                      saves via Controller.script_save -> engine.to_yaml (short forms); text mode saves as typed.
  script/link.py      FolderLink (inbox/outbox JSON files); HTTP is POST /api/link (web/server.py). scripts/link.py: CLI.
  robot/limit_finder.py  LimitFinder: the survey behind measure_limits.py (creep_joint, table guard)
  web/controller.py   Controller: UI-free arm logic (one worker thread; preview / plan_path are pure)
  web/camera.py       CameraFeed: camera on its own thread, grabs only while a page watches; MJPEG at /api/camera/stream
  web/server.py       stdlib HTTP server on 127.0.0.1:8765: JSON API + static/ page; single instance;
                      auto-disconnect watchdog: parks + exits when no page has polled for the time set on the
                      page (config/web_settings.yaml; default 30 min, min 2: background tabs poll ~1/min)
  web/static/         index.html: two tabs, Joint control and XYZ control (cup tip xyz in the base frame;
                      Controller.preview_xyz / move_xyz; arm_drawing feeds the live top + side view). The one camera card
                      is moved between the tabs' slots (#slotJoint / #slotXyz), so there is a single MJPEG stream.
                       (SaphoBio brand: Dark Teal #12262A, Soft Green #D2FFC8, Sage #B8CACE,
                      Light Blue #E5F1F7, White #F9FBFB; Aspekta + Roboto Mono, bundled) + logos
scripts/              CLI entry points
```

## Conventions

- Units: mm, deg in config and APIs (rad inside `kinematics`).
- Base frame: origin at the centre of the base footprint at table level, z up, x forward, yaw ±90°. Map to the firmware frame **only inside `HardwareRobot`**.
- Joints: `a` is the lower arm's elevation and `b` the upper arm's depression, both absolute from horizontal (parallel linkage keeps the tool level). Encoders: `P2200 -> B L R` with yaw = B − 90, a = L, b = R.
- Match the style: dataclasses, short docstrings that say *why*, no speculative abstractions.

## Hardware gotchas (learned in sapho-uarm, Sept–Oct 2026; don't relearn them)

- **Opening the port resets the arm and it drops.** Every hardware script ends with `HardwareRobot.park()`. Bytes sent during the ~1 s bootloader window wedge the firmware, so `SwiftSerial` waits 3 s.
- Firmware 3.2.0: **`G0` blocks** until the move ends (the `ok` is the completion signal). An unreachable G0 answers `ok E22` and is skipped. F is in mm/min. Ramps are ~25 mm/s².
- `P2220` is the **planned** position (always equals the last target). The `P2200` encoder angles are the physical truth.
- The firmware's reach is tighter than the config's `kinematics`: a ≤ 130°, b ≥ 0 (upper arm never above horizontal), tool offsets 56.65 / 74.55 mm (`hardware.firmware_geometry`). Every move is pre-checked against it.
- G0 is a straight line. Long moves between far-apart yaws pass close to the base and become unreachable. Travel in joint space (`move_joints`) or through an arc at r ≥ 150 mm.
- **Smooth motion (2026-12-08): joint moves are `G2202 N0..2 V<deg> F<deg/min>` with softened ramps.** The firmware's Marlin planner works in joint degrees. It chops every Cartesian G0 into segments at 100/s, and `SLOWDOWN` (min segment time 20 ms) stretches segments whenever the 16-block buffer is under half full. G0 speed therefore follows the buffer level and wobbles. Host-streamed steps made the base jitter, and waiting after each step made it stutter. `G2202` puts one block in the planner, giving a clean trapezoid. Its only flaw was normal mode's ramps (200 deg/s², jerk 5 deg/s, ~900 mm/s² at the tool), so `configure_motion` sends `M204 T30` (saved to EEPROM; G0 segments use it too) and `M205 X1 Z1` (RAM) at connect. `G2202` is answered as soon as it's queued and does **no limit check**. Several joints go one after another (`_joint_order`). Host-side PID makes no sense: the steppers run open-loop under the planner. Source: github.com/uArm-Developer/SwiftProForArduino (Marlin_main.cpp `line_to_destination`, `case 2202`, `gcode_M204/M205`; planner.cpp SLOWDOWN; uArmParams.h `MODE_NORMAL_*`).
- **Joint limits are coupled and the firmware's constants are wrong for this arm (2026-12-08).** The shoulder stopped physically at a = 78° with b > 45°, inside the firmware's 0–130°. `config/joint_limits.yaml` (measured by `measure_limits.py`) holds shoulder ranges per elbow angle and elbow ranges per shoulder angle. Between rows the **stricter** row applies, and outside the rows nothing is allowed. `_check_joints` enforces it, and `move_joints` checks every leg at 1° steps. Park bypasses it. Measuring: `creep_joint` sends one slow `G2202` (no limit check), polls `P2200`, and on a stall sends `M410` (quickstop, acted on at once) then `M17` (waits 1 s, then `update_current_pos()` re-reads the encoders into the plan, which is required after lost steps).
- **Never let the arm leave the firmware's own limit box (2026-12-08, the first real limit survey hung the arm).** (1) `P2200` readings are **clamped** by `get_current_angle` to base 0–180 (yaw ±90), shoulder 0–135.6, elbow 0–119.9: a joint driven past them reads as if it stopped, so it looks like a stall, and an `M17` resync then writes the wrong position into the firmware. (2) `G2202` builds its target from `inverse_kinematics(current_position)` for **all** joints, and that IK returns −1 outside its limits, leaving garbage. After that, moves don't happen and the firmware stops answering (power-cycle it). (3) Its IK also refuses poses inside a **height-dependent minimum reach**: `s − front_offset < get_radius_from_height(z + down_offset)` (`hw/frame.py::firmware_reach_slack`). This isn't a joint limit. The survey's second run hung at shoulder 80 / elbow 89.3, 15 mm inside it. All moves now keep `hardware.firmware_reach_margin` (3 mm) clear. `creep_joint` refuses starts and targets outside the firmware's box or reach, and aborts if a joint it didn't command moves. `LimitFinder` searches 0.5° / 2 mm inside them (reason `firmware`), with the tool tip ≥ 30 mm above the table by the model.
- **Speed profiles (2026-12-10):** the gentle ramps above (M204 T30, jerk 1, 50 mm/s, 20 deg/s) were too slow for the user. The web UI applies a profile from Settings (`Controller.MOTION_PROFILES`, saved in config/web_settings.yaml, default "fast": 120 mm/s, 50 deg/s, 140 deg/s^2, jerk 3; "max" = the firmware's own normal-mode ramps 200 / 5). It overrides `hardware.*speed*`, `joint_accel/jerk` and `accel` on the robot at connect and re-sends M204/M205. The firmware's feedrate caps (Configuration.h: 2000 per joint axis) are far above these, so the open-loop steppers are the limit: after every UI action the controller compares encoders with the plan and warns at > 3 deg (lost steps). Scripts still use config/robot.yaml's gentle values. Camera searches move at the set speed while getting near (travel, mapping views, the move over the target, corrections while > 8 px off) and switch to Gentle for the fine moves (probes, last corrections): TargetFinder's `motion(kind)` hook -> `Controller._search_motion`; `_gently` restores the set speed afterwards. At Fast everywhere, the tiny stop-start moves made the arm and camera shake (user, 2026-12-10). **Ramps without EEPROM (2026-12-10):** `M204 T` is saved to EEPROM by the firmware (gcode_M204), so `configure_motion` sends it once per connection at a fixed ceiling (200, the firmware's normal mode) and sets the real ramp with `M201 X Y Z` (per-joint acceleration caps: the planner cuts each block's acceleration so no axis exceeds its cap, planner.cpp ~l.963; RAM only) plus `M205` jerk (RAM). `HardwareRobot.set_ramps`. Speeds are per move (F) anyway. Job steps may carry their own "speed" profile (jobs.py).
- **Moving several joints at once (2026-12-08):** the firmware has no multi-joint joint-space command. `G2202` moves one joint. The only single-block multi-joint path (`line_to_destination_play_mode`) is internal to record/playback mode, and `G2201/2204/2205` are Cartesian. So `move_joints_together` sends one G0 (a straight cup line; the whole line is checked by `check_line`). It's less even than `move_joints` (SLOWDOWN), and its duration is approximate (speed solved from `accel`/`min_line_speed`). The UI falls back to one-at-a-time when the line isn't allowed.
- **Wrist camera (2026-12-08):** automatic exposure must stay on. With sapho-uarm's lock after warm-up, the white page came out saturated and the targets vanished. **Measured from real frames** (tests/data/real_z*.png): 16 mm rings at 1.69 / 2.0 / 2.79 px/mm with the cup at z 140 / 110 / 80, so f ~257 px and the camera only ~12 mm above the cup tip (sapho's 55 mm / 233 px were estimates). The finder fits f and that height itself (`scale_at`, from ring sizes), and the lens's barrel distortion k1 (~-0.3, from rings shrinking off-centre; `undistort`). Image down = radially outward on this mount. The view at z 110 holds only ~3 x 3 targets, so naming them from one view was ambiguous: the first Find **maps the sheet** (`map_sheet`: looks past the outermost rows / columns until 4 x 5 are seen, or blank paper past one end settles it) and saves it in config/sheet_map.yaml. Glare bands cross the glossy page; template scores alone pick noise on it, `ring_contrast` doesn't (`best_scale`). Reading the 4 mm labels was tried on a real frame: D4 won only narrowly over B4, so it isn't used.
- **A dragged joint is a coupled stop (2026-12-10):** lowering the shoulder with the elbow at ~0 deg, the linkage hit its own limit at shoulder ~30 deg and pushed the elbow 3 deg. `creep_joint` used to abort and ask for a power cycle; now (other joint moved 2-10 deg) it sends M410 + M17 (re-reads every encoder into the plan: the dragged motor lost steps) and reports a stall, so the survey backs off and goes on. Over 10 deg still aborts.
- **A power-cycled arm leaves a dead serial port (2026-12-10):** the app kept polling it ("Device not configured" on every /api/state) and couldn't reconnect until restarted. `Controller._lost_arm` now drops the robot on any OSError / SerialException (poll or action) and the page offers Retry; `connect()` closes a stale robot first. Limit tests are saved in out/ after every sweep and can be reopened for review after a restart (Limits -> Review an earlier result).
- The wrist servo (`G2202 N3`, 90 = centred) answers even when `M2203 N3` says detached, and it doesn't report arrival. Wait ~1 s.
- The limit switch (`P2233`) read V1 constantly on this arm in Sept 2026 (barrel stuck up or switch jammed). Check it with `hw_smoke.py --switch` before relying on it.
- The arm drops off USB now and then: replug it. Without 12 V the MCU answers but the motors don't move (`P2234`).
