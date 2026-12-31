# ccit-uarm

Robotic-arm control for the **CCIT Automation Mechanism**: a uArm Swift Pro that moves vials between stations on a schedule during a container-closure-integrity test series.

**Status: prototype bring-up.** The current goal is to confirm the arm works. Vial handling and scheduling come next.

## Origin

This repo is based on [sapho-bio/sapho-uarm](https://github.com/sapho-bio/sapho-uarm), a vial pick-and-place project for the same arm. Only the **hardware layer** was carried over. The MuJoCo simulation, the MLX vision model and the camera code belonged to that task and were left out.

| Here | From sapho-uarm | Changes |
|---|---|---|
| `hw/swift_serial.py` | as is | serial line protocol (`#n gcode` → `$n ok ...`), reply/report separation, boot quiet period |
| `hw/frame.py` | as is | firmware ↔ base-frame error model; `firmware_geometry()` now carries the firmware's joint limits too |
| `hw/fake_swift.py` | as is | in-memory arm for tests; now IKs with the firmware geometry, like the real firmware |
| `kinematics.py` | trimmed | sim-joint mapping removed |
| `robot/interface.py` | trimmed | `get_image` removed |
| `robot/hw_robot.py` | extended | camera removed; **smooth joint moves** added (`move_joints` via firmware `G2202` with softened ramps, `get_joints`, `commanded_joints`) |
| `config/robot.yaml` | trimmed | sim/camera blocks removed; calibration (`hardware.frame`) kept: see the note in the file |

## Quick start

```bash
uv sync
uv run python -m pytest -q                       # 17 tests against the fake arm, a few seconds
uv run python scripts/demo_dof.py --fake         # the DOF demo with no arm attached
uv run python scripts/hw_smoke.py --info         # real arm: connect and print device info only
uv run python scripts/demo_dof.py                # real arm: sweep each joint on its own
uv run python -m ccit_uarm.web --open            # real arm: the web control page (--fake works); or double-click the app
uv run python scripts/joint_ui.py                # real arm: the older Tkinter window (same features)
uv run python scripts/measure_limits.py --write  # real arm: measure the true joint limits (~10-15 min)
```

(`uv run pytest` can fail to import the package; `uv run python -m pytest` works.)

## The degree-of-freedom demo

`scripts/demo_dof.py` goes home, then to a neutral pose (yaw 0°, lower arm 70°, upper arm 30°), and moves **one joint at a time** while the others hold still:

1. **Base yaw**: ±30° about the vertical axis
2. **Lower arm (shoulder)**: ±15°
3. **Upper arm (elbow)**: ±15°
4. **Wrist servo**: ±45° end-effector rotation

After each extreme it prints the commanded joints next to the encoder readings (`P2200`). That shows the moving joint tracked its target and the others stayed put. Options: `--only base wrist`, `--base-amp`, `--arm-amp`, `--wrist-amp`, `--joint-speed` (deg/s), `--pump` (pulse the suction pump at the end).

Each sweep leg is one firmware joint move (`G2202`): one ramp up, a steady cruise, one ramp down, with nothing else moving. At connect, the arm's ramps are softened to 30 deg/s² with a 1 deg/s start (`hardware.joint_accel`, `joint_jerk`). The firmware's defaults are meant for millimetres but are applied in degrees, which shakes the arm. Every target is checked against the joint limits and the z floor before it is sent, since `G2202` does no checks of its own.

## Joint limits

The firmware's limit constants (shoulder 0–130°, elbow 0–90°, elbow interior 10–151°) don't match this arm. The shoulder physically stopped at 78° with the elbow above 45°, well inside those numbers, and the range of each arm joint depends on the other. `scripts/measure_limits.py` measures the real envelope:

- **Base:** swept once, both directions.
- **Shoulder:** swept at several elbow angles (`--upper`, default 0, 15 … 75°).
- **Elbow:** swept at several shoulder angles (`--lower`, default 20, 40 … 120°).

The search stays just inside the firmware's own limits: beyond them the firmware reports clamped joint readings, and its joint command breaks, so it can't go there anyway. Sweeps that reach them end as `firmware`. Each joint creeps at 4°/s while its encoder is watched. When the encoder stops following, the move is aborted (`M410`), the firmware's position is re-read from the encoders (`M17`), and the joint backs off 3°. The tool is never driven within 15 mm of the table; a sweep that gets there ends as `table`, not `stall`. Results go to `out/` for review. With `--write` they're also installed as `config/joint_limits.yaml`, and from then on every move, every point along it, and the window are checked against them, with a 3° margin. Between two measured rows the stricter one applies, so add rows where you need more room. Park is never refused by these limits. Try `--fake` first for a dry run with made-up stops.

## Web control page (CCIT Arm Control.app)

**CCIT Arm Control.app** (next to this folder, in `sapho-automation/CAM_CCIT_Automation_Mechanism/Arm Control/`) starts the arm controller in the background, with no Terminal window, and opens its page in your browser. It's the SaphoBio-branded version of everything below: joint control with live per-joint limit bars, move time, "Move joints together", saved positions, timed paths, saved paths and the Limits view. Opening the app again while it's running just reopens the page. **Wrist camera:** the page shows the OpenMV Cam M7 on the end effector live (about 20 fps, 320×240), with centre guides and a snapshot button. The camera has its own USB cable and is found by its USB ID (1209:abd1). The controller talks to it through the OpenMV IDE's debug protocol, with nothing installed on the camera (`hw/openmv.py`, from sapho-uarm). Close the OpenMV IDE first: only one program can hold the camera at a time. The camera turns with the base, so the picture rotates as the arm swings.

**Jogging:** − / + beside each joint (Joint control: base, shoulder, elbow, wrist; steps 0.5 / 1 / 5 / 10°) and each axis (XYZ control: the cup straight along X / Y / Z; 0.5–25 mm). Click to nudge from where the arm is, hold to keep going; every limit applies, and the target fields follow the arm.

**XYZ control tab:** type where the suction cup's tip should go, in mm: origin at the centre of the arm's base at table level, Z up, X out along the arm (and the camera) when the base is at 0°, Y 90° to the left of X. Same checks, auto-filled shortest move time and live camera as the joint tab; the cup travels in a straight line when the limits allow, else one joint at a time. A live drawing (top view and the arm's own plane) shows the axes, the arm now and the target.

**Suction cup (both tabs):** Pump on / Release, live pump and tip-switch state, and Pick here / Place here / Touch: the cup goes straight down in 2 mm steps until its tip switch feels contact (at most the depth you set, never past the limits or the floor), grabs, lets go or just reports the height, and comes back up.

**Claw (Settings → Tool):** the arm takes either the suction cup or the uArm claw (gripper). With the claw set, every position is the point between its fingertips (15.5 mm below the cup's tip by the config, until measured: jog the closed claw down until the fingertips just touch the table and press **Fingertips are touching the table**). Home and Park keep the same arm pose. The grip card offers Open / Close and **Grip here** / **Release here** at a Z you give: the claw can't feel contact, so it goes straight down to that Z slowly, closes or opens, and comes back up. Turn its fingers with the wrist. Each tool keeps its own camera calibration (`config/sheet_map.yaml`, `config/sheet_map_claw.yaml`): after fitting the claw, Find a target, put the fingertips on its cross, and save the camera offset. Jobs get **Claw pick (grip at Z)**, **Claw place (release at Z)**, **Open / Close claw** and **Turn the wrist** steps; a job with the other tool's grip steps shows them as errors and doesn't run.

**Look for lid colour at a target (Jobs):** for vials standing right on a taught target (or sheet target), hiding it: the camera goes over the target's saved position, finds the lid of the chosen colour there (within 30 mm, `vial_lids.at_max_mm`; if not in view, it looks again from higher up), puts the claw over it and, with grab, picks it at the grip Z. The second version, *…claw turned (crowded vials)*, turns the wrist to a set angle (as on Joint control: 0 = fingers along the arm) once the claw is over the lid and before it goes down, so the fingers fit between neighbouring vials; the rest of the arm moves so the claw's centre stays over the lid. That needs to know how far the claw's centre is off the wrist's turning axis: **Measure grip centre** on the claw card (centre the claw over a mark with the wrist at 0, +60 and −60°, pressing Mark each time). **Turn the claw to … keeping its centre in place** tries it by hand; the *Turn the wrist* job step does the same with the claw fitted.

**Place vial at a target (no camera) (Jobs, claw):** while the claw holds a vial, the vial blocks the camera, so this goes by the target's saved position alone: up to the travel Z (if set), the claw over the target, straight down slowly to the release Z, open, back up. Teach targets with nothing on them, and set the release Z so the vial's bottom just reaches the target.

**Learning from use (lid steps):** every lid the arm centres on teaches it a little (`vision/lid_learning.py`, saved in `config/lid_learning.yaml` / `.npz`):
- *Colour:* per colour, a histogram of lid pixels and one of the pixels around lids, with old lids fading; after two lids of a colour, lids are judged by how much more they look like that colour's lids than like what lids sit on (log-likelihood ratio), which copes with the mat, the sheet's shadow band and changing exposure better than fixed colour ranges. Only lids it actually centred on are learned from.
- *Moves:* how far the lid really moves in the picture per mm moved, against the camera model; later moves are scaled by it, so the first move lands closer (wrong lid height or camera tilt get taken out).
- *Where vials stand:* for *Look for lid colour at*, where each target's vial usually is relative to the target's saved spot; the camera goes straight over it next time.
- Lid centres are now fitted to the lid's rim to a fraction of a pixel, so centring settles instead of hopping. The Targets tab shows what's been learned, with **Reset learning**.

**Sweeping (Jobs, Targets tab):** a *Sweep a path* step moves along one of your saved paths (Joint control → Paths), looking every 40 mm of travel, until the camera sees what it's after: a taught mark (which may have moved: its stored position is updated), a sheet target (it sweeps until the sheet is in view, then finds the target from there), or a lid of a colour (then as *Nearest vial*, optionally gripping it). The Targets tab has a Sweep button for taught marks and sheet targets. If the path ends without seeing it, the step says so.

**Nearest vial by lid colour (Jobs):** the camera centres on a reference target (a sheet target or a taught tape mark), finds the vial lids of the chosen colour (red, yellow, blue, white, grey) in view, picks the one nearest that target (within 80 mm; if none is in view, it looks again from higher up), centres on it, puts the claw over it and, with "grab", closes the claw at the grip Z you give. A lid is a round blob of the colour, or a circle whose inside is the colour and stands out from what's around it (that's how grey aluminium caps are found against the paper's grey shadows), sized like a vial cap: painter's tape is square and the sheet's printed rings are paper inside, so neither counts. White lids on white paper can't be told apart. A lid cut off by the picture's edge is skipped. Teach the colours on your real lids in the **Targets** tab (*Teach lid colours*: pick a colour, **Click a lid**, click the middle of a lid in the camera picture; **Test** circles what it now finds). Taught colours are kept in `config/lid_colors.yaml` (pixels in `config/lid_samples/`) and replace the first guesses in `config/robot.yaml` (`vial_lids`); the taught lid sizes also set the size a lid may be. A missed lid's camera view is saved in `data/finder_log`. Until the claw's camera offset is calibrated, the camera is taken to look exactly where the claw grips.

**Speed:** every move goes at the top speed of the chosen speed setting (header → **Speed**: Gentle 50 mm/s · 20°/s, Normal, Fast 120 mm/s · 50°/s (default), Maximum 150 mm/s · 60°/s with the firmware's own ramps); only Pick and Place feel their way down slowly. If the steppers skip, the status warns (encoders vs plan) and a gentler setting fixes it. Move-time fields fill in the shortest allowed time, and path legs left empty run as fast as allowed.

**Retest the limits:** header → **Limits** → *Measure them again*. Pick the sweeps (presets: low shoulder angles, where moves are refused now, ~5 min; or a full survey, ~15 min), start, watch the log, Stop any time. Each joint creeps until it physically stops, with the cup kept above the table by the model. Nothing changes until you review the result against the installed limits and press **Merge** (new rows added, rows at the same angle replaced) or **Replace** (after a full survey). The old file is backed up as `config/joint_limits_backup_<time>.yaml`. Same survey as `scripts/measure_limits.py`.

**Targets tab (custom targets):** mark spots with Sharpie on blue painter's tape (a cross or a circled dot) with a label beside them. To teach one: click the mark in the camera picture (the arm centres on the clicked point; click again to refine) or jog, then type the label and press **Teach**. The arm stores the mark's table position and its picture (`config/custom_targets.yaml`, pictures in `config/targets/`). **Camera** / **Cup** go back to it: over the stored point at the taught height, the picture is found in the live view (template matching) and the camera centres on it to a fraction of a millimetre, then optionally the cup moves over it. Jobs take taught labels in *Cup over target* steps and find them with the camera first. Needs the camera calibrated once (the sheet calibration or a Find).

**Jobs tab:**
- **Calibration:** home → saved position `test_centered` → map the sheet afresh → centre the camera exactly on every target A1–D5 it can reach and log its table position (and the cup heights that reach it). Saved in `config/target_calibration.yaml`, every run also as CSV in `data/calibrations/`; the positions go into the sheet map that jobs use.
- **Job builder:** steps such as *Cup over C4 at Z 60 → Pick up → Move to Z 140 → Cup over B1 (Z unchanged) → Place down → Go home*. Each step is checked against the limits from where the previous one ends; jobs are saved by name in `config/jobs.yaml`. A pick or place that touches nothing stops the job. **Camera over target** centres the camera (not the cup) on a sheet or taught target with the camera's fine centring; Any step can be edited: its ✎ loads it into the fields above the list (it can become a different kind of step), and **Update step n** puts it back in place; Esc or Cancel leaves it unchanged. **Camera over target** can take a cup Z: the whole search stays at or above it (the cup first goes straight up to it if lower) and the step ends there with the camera centred; left empty, it uses the usual search heights. **Camera over X, Y** puts the camera centre over any table point, with the cup at a height you choose. **Repeat n times** … **End of repeat** wraps steps in a loop (loops can be nested); the status shows which pass it's on, and planning checks two passes of every loop, since each later pass starts where the previous one ended. Every moving step can have its own speed (Gentle / Normal / Fast / Maximum), else it uses the Settings speed. Each job also has a **Move joints** toggle, saved with it: *All together* (the cup in a straight line; one joint at a time only where the line isn't allowed) or *One at a time* (every move, joint after joint). A **Wait for go** step holds the job (with an optional message) until you press **Space** or **Continue** on the page; a go given before the job reaches the step doesn't count. Later the driving software can give the go itself: `POST http://127.0.0.1:8765/api/job/continue` (answers `{"ok": true, "released": <step>}`, or 400 if nothing is waiting); `GET /api/state` shows `job_waiting`.

**Find a target:** type a calibration-sheet target (A1–D5) and press **Find and centre**.

1. **Map the sheet (first time only, about a minute):** the camera sees only about 3 × 3 targets at once, too little to tell which rows and columns they are. So the arm lifts the camera, measures how the image moves with small probe moves, and looks around until it has seen all 4 rows and 5 columns (or blank paper past one end). It then names them by the layout: A–D away from the arm, 1–5 counter-clockwise. It measures the image scale and the lens distortion from the printed rings as it goes. The map is saved, so later Finds skip this step.
2. **Go over it:** one move of the whole arm (base, shoulder and elbow together) to the pose that puts the camera straight over the target, at the focus height (tool z 80 mm) or, near the base, the nearest height the arm can reach it from (40–140 mm).
3. **Centre:** small corrections, each measuring the target exactly (circles fitted to the printed rings, from a picture taken once the arm has stopped swaying) and approaching from the same side so gear backlash cancels. It stops within 0.3 px of the crosshair, or 0.6 px if the arm can't repeat that finely, and says so if it couldn't get that close.

**Cup over a target:** under the camera, type a target and press **Cup over target** (at a cup height you choose; the nearest reachable one if not). The camera finds and centres on it, then the arm moves the suction cup to the table point the camera measured. That relies on knowing where the camera sits relative to the cup (46.5 mm out, 1.5 mm to the side, sapho-uarm's measurement). To check or calibrate it: Find and centre a target, put the cup tip exactly on its cross with the XYZ tab, and press **Save: the cup tip is on the target** (stored in `config/sheet_map.yaml`; the sheet map is shifted to match).

**Correct it if it's wrong:** naming the targets from the grid alone can be off by a row or column. Under **Find and centre**, press **Right target** if the camera is over the right one, or type the target it's really over and press **Correct** (it then goes on to the one you asked for). That teaches the sheet's position on the table (`config/sheet_map.yaml`): from then on every Find goes straight to the target in 2–3 moves, without naming anything, even after a restart. Each confirmation sharpens it; a correction that contradicts older ones replaces them. Press **Forget sheet position** if the sheet moves. Every survey view and correction is saved in `data/finder_log/` as real camera images for tuning the recognition.

A3 and A4 sit too close to the base for the camera at any height (the cup would have to fold in under it); the finder says so. Code: `vision/` (detector, grid labelling, a simulated camera for tests and `--fake`), `robot/target_finder.py`.

**Auto-disconnect** (header → **Settings**, shown in the status bar) parks the arm and stops the controller once the page has been closed for a set time: 30 minutes by default, 2 minutes to 24 hours, or switched off. It's saved in `config/web_settings.yaml`. **Disconnect** in the header does it at once. If something goes wrong, the app shows a macOS alert, and details are in `~/Library/Logs/ccit-uarm.log`.

Under the hood: `src/ccit_uarm/web/server.py` is a stdlib HTTP server on 127.0.0.1:8765 (not reachable from other machines), with a JSON API onto `web/controller.py`. The controller holds the arm, runs one action at a time, and uses exactly the same checks as everything else. The page is `web/static/index.html`, with the brand fonts (Aspekta, Roboto Mono; both SIL OFL/Apache, bundled) and logos. The app itself is a small shell launcher inside `CCIT Arm Control.app/Contents/MacOS/launch`, and finds this folder next to itself (`Arm Control/ccit-uarm`), so the two must stay in the same folder. If the folder has moved since the Python environment (`.venv`) was made, the launcher deletes the environment and uv rebuilds it on that first launch, which takes a minute.

## Joint control window (older Tkinter version)

`scripts/joint_ui.py` opens a small window: one field per joint (base, lower arm, upper arm, wrist). Next to each is the range that joint is allowed **given the other joints' typed targets**, from the measured limits if they exist, updating as you type. As you type, a preview shows where the tool would end up, or why it can't get there.

**Move time (s)** sets how long the move takes. The window works out the speed needed, and next to the field shows the fastest and slowest times this move allows from the arm's current pose. The time turns green when it's valid. Anything outside that range, or not a number, is refused before anything is sent. The fastest time comes from the 20 deg/s speed cap and the slowest from a 0.5 deg/s floor (`hardware.max_joint_speed`, `min_joint_speed`). The wrist servo moves after the other joints and isn't included in the time, because its speed can't be set.

**Saved positions:** type a name and press **Save arm's current position** to store where the arm is now (joint angles plus wrist) in `config/positions.yaml`. Pick a name and press **Go to** (or double-click it) to send the arm there, using the move time and the same checks as Move. **Load into fields** puts it in the fields to adjust, and **Delete** removes it. Saving under an existing name asks before replacing it.

**Move joints together** (ticked by default) moves all the changed joints at once: one firmware straight-line move, so the cup travels in a straight line. Its timing is approximate, and the window reports how long the move actually took. Unticked, or whenever that straight line would leave the limits, each changed joint moves on its own, one after another. That's the smoothest option, and its timing is exact.

**Path:** add saved positions as steps (pick one on the left, set **Leg time**, press **Add selected position**). Reorder them with **Up**/**Down**, or use **Set time**, **Remove** and **Clear**. Each leg shows how it will move and the time range it allows, starting from where the previous leg ends. Legs that can't run as set turn red. **Run path** checks every leg first and only then moves, running the legs back to back with no added pauses. **Stop after this leg** ends a run cleanly.

**Saved paths** (`config/paths.yaml`): type a name and press **Save path** to store the current path. Pick a saved path to **Load** it into the editor (or double-click it), **Run** it directly (same checks first), or **Delete** it. Steps refer to saved positions by name, so updating a position updates every path that uses it. A path whose position has been deleted is flagged, and won't run.

**Move** sends the arm, and the measured column then shows the encoder readings. **Read current** fills the fields from the arm, and **Home** / **Park** do what they say. Press **Home** first, since the arm drops when the port opens. Closing the window parks the arm.

## Safety

- Opening the serial port **resets the arm and it drops** to the table. Start with the arm low. Every script parks it low at the end, including after Ctrl-C or an error.
- Clear the workspace and keep a hand near the power switch. Bring-up speed is capped at 50 mm/s (`hardware.max_speed`).
- The arm needs its **12 V adapter** switched on. On USB power alone it answers commands but doesn't move.
- The arm shows up as `/dev/cu.usbmodem*` (USB ID 2341:0042) and is found automatically. Use a data cable: a charge-only cable was the first H1 failure.

## Running on its own: scripts for the linked software

The arm will end up driven by another program. What it does is written as a **script**, `config/script.yaml` (start from `config/script.example.yaml`; every step is described at the top of `src/ccit_uarm/script/engine.py`):

- **routines**: named sequences of the Jobs tab's steps (`lidat`, `place_at`, `sweep`, `home`, ...) with parameters (`{from}`, `{color}`), plus logic: `if` / `else`, `repeat`, `for_each`, `try` / `catch`, per-step `retry` and `on_error`, `call` another routine, run a saved `job`.
- **on**: what to do when the linked software reports an event (`test_done` on a station ...).
- **targets**: named lists of targets (`racks: [Rack 1, Rack 2, C3]`) to go through with `for_each: racks, as: t`. The `check: "{t}"` step looks for a vial there without grabbing it (camera over the target's spot, every lid colour or one), never fails when there's none, and sets `last.found` / `last.color`; `save_as: "stations.{t}"` writes the lid's colour or `empty`. In the Script tab: **Target lists** under the parts, and *Check a target for a vial* in the step list.
- **vars**: bookkeeping kept between runs in `config/script_state.yaml` (which vial is on which station, counts).
- `wait_for` a go signal from the software, `emit` events back to it, `log`, `fail`.
- **on_error**: what to do when a routine fails; the arm then parks by itself.

**Script tab:** builds and edits the script without touching the file: pick a routine, an event or *When a routine fails*, and add steps with a form (arm steps as on the Jobs tab, plus logic: if / then / else, run another routine or a saved job, set values, wait for a signal, tell the software, repeat, for each, try / if it fails, log, stop with an error). Nested steps go where you click **+ add a step here**; any step can retry and run other steps if it still fails. Problems show as you edit; **Save** writes `config/script.yaml` and loads it (**Edit as text** for the YAML itself, which keeps your comments). The Run card sends the same messages the linked software would: autonomy on / off, run a routine with its inputs, send an event or a signal, stop; it shows what's running and queued, the events sent back, the log and the remembered values.

The linked software sends JSON messages: `run` (a routine with params), `event`, `signal`, `query` (status, vars, events since an id, log, position, the script's routines), `enable` (autonomy is **off** at every launch), `stop`, `reload`. Over HTTP: `POST http://127.0.0.1:8765/api/link`; or start the app with `--link-folder DIR` and drop message files in `DIR/inbox` (replies in `DIR/outbox`). Other links (socket, serial) plug into the same `ScriptHost.handle`. One routine runs at a time, never alongside something started from the page; queued messages wait. While autonomy is on, the app doesn't auto-disconnect.

```bash
uv run python scripts/link.py check                 # what's wrong with config/script.yaml
uv run python scripts/link.py enable
uv run python scripts/link.py run swap from="Rack 1" to="Rack 2" color=grey
uv run python scripts/link.py event test_done station="Rack 1"
uv run python scripts/link.py events                # what the script reported back
```

