"""Jobs: named lists of steps the arm runs in order, built in the UI (config/jobs.yaml).

A step is a small dict with an "op" and its parameters:

    {"op": "target", "label": "C4", "z": 60}      cup over target C4 at Z 60 (z None: keep the current Z): a sheet
                                                  target (A1-D5) or a custom one taught in the UI (found with
                                                  the camera first, so it's exact even if the tape moved a little)
    {"op": "camera", "label": "C4", "z": 120}     camera (not the cup) centred on a target, sheet or taught, with the
                                                  camera's fine centring (sheet targets at camera.refine_z, taught
                                                  ones at the height they were taught from); z: the whole search
                                                  stays at or above cup Z 120 and ends there (z None: the usual
                                                  search heights)
    {"op": "camera_xy", "x": 250, "y": 0, "z": 80}  camera centre over table point x, y with the cup at height z
    {"op": "pick", "depth": 80}                   pump on, feel down until the tip switch trips, lift back
    {"op": "place", "depth": 80}                  feel down until contact, release, lift back
    {"op": "z", "z": 140}                         straight up / down to Z 140, X and Y unchanged
    {"op": "xyz", "x": 250, "y": 0, "z": 100}     cup to a point (base frame, mm)
    {"op": "position", "name": "test_centered"}   a saved joint position
    {"op": "home"} / {"op": "park"}
    {"op": "wait", "seconds": 2}
    {"op": "pump", "on": true}                    pump on / release, where the arm is
    {"op": "grip", "z": 20}                       claw: open, straight down to Z 20 (slowly), close, back up
    {"op": "release", "z": 25}                    claw: straight down to Z 25 (slowly), open, back up
    {"op": "claw", "closed": false}               claw open / close, where the arm is
    {"op": "wrist", "angle": 30}                  turn the wrist (the claw's fingers) to 30 deg (0: along the arm)
    {"op": "lift"}                                straight up, as high as the arm reaches there (leaving room to
                                                  centre the claw's wrist after)
    {"op": "sweep", "path": "bench", "label": "S1"}  move along saved path "bench", looking, until the camera sees
                                                  S1 (a taught mark, or a sheet target: then until it sees the sheet);
                                                  then centre the camera on it
    {"op": "sweep", "path": "bench", "color": "red", "grip_z": 30, "grab": true}
                                                  ...until it sees a red lid: then as "vial" from there
    {"op": "lidat", "at": "S1", "color": "red", "grip_z": 30, "grab": true, "wrist": 45}
                                                  the vial stands ON target S1, hiding it: camera over S1's saved
                                                  position, then onto the red lid there, claw over it (grab: pick);
                                                  wrist: turn the claw to 45 deg first, so its fingers go down
                                                  between crowded vials (None: leave the wrist as it is)
    {"op": "place_at", "at": "S1", "z": 35, "travel_z": 120}
                                                  put the held vial down on target S1 without the camera (the vial
                                                  blocks it): claw over S1's saved position at Z 120 (travel_z None:
                                                  the current height), down to Z 35, open, back up
    {"op": "vial", "near": "C3", "color": "red", "grip_z": 30, "grab": true}
                                                  camera over C3 (sheet or taught), then onto the red vial lid nearest
                                                  it, the claw over it, and (grab) a claw pick at Z 30
    {"op": "repeat", "times": 5} ... {"op": "end"}  run the steps between them 5 times (loops can be nested)
    {"op": "gate", "message": "vial ready?"}      wait for a go before going on: Space / Continue on the page,
                                                  or POST /api/job/continue (for the software that will drive it)

Any moving step may also carry "speed": a motion profile name (gentle / normal / fast / max, see
web/controller.py MOTION_PROFILES) for that step alone; without it the step uses the speed chosen in Settings.

Pick / place / pump need the suction cup fitted, grip / release / claw the claw (Settings: Tool); a job using
the other tool's steps doesn't run. Positions are the fitted tool's tip (the claw's fingertips).

A job is {"together": bool, "steps": [...]}: together moves all joints at once (the cup in a straight line; one
joint at a time only where the line isn't allowed), else every move goes one joint at a time. Older files
holding just the list of steps load as together.

Sheet target positions come from the sheet map (vision/sheet_map.py), measured exactly by the calibration
routine; the cup goes to the target's table point, using the camera offset calibrated in the UI.
"""

import yaml

from ccit_uarm import config
from ccit_uarm.vision.custom_targets import SHEET_LABEL_RE, check_name
from ccit_uarm.vision.sheet import label_of, parse_label

JOBS_FILE = config.CONFIG_DIR / "jobs.yaml"
OPS = ("target", "camera", "camera_xy", "pick", "place", "z", "xyz", "position", "home", "park", "wait", "pump", "gate",
       "repeat", "end", "grip", "release", "claw", "wrist", "lift", "vial", "sweep", "lidat", "place_at")
LID_COLORS = ("red", "yellow", "blue", "white", "grey")  # vision/vial_lids.COLORS
TOOL_OPS = {"suction": ("pick", "place", "pump"), "gripper": ("grip", "release", "claw", "place_at")}
TOOL_NAMES = {"suction": "the suction cup", "gripper": "the claw"}
MAX_RUN_STEPS = 100_000  # a job's steps with its loops unrolled
MOVING = ("target", "camera", "camera_xy", "pick", "place", "z", "xyz", "position", "home", "park", "grip", "release",
          "vial", "sweep", "lidat", "place_at")
SPEEDS = {"gentle": "Gentle", "normal": "Normal", "fast": "Fast", "max": "Maximum"}


def _num(d: dict, key: str, lo: float, hi: float, what: str) -> float:
    try:
        v = float(d[key])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{what}: a number is needed") from None
    if not lo <= v <= hi:
        raise ValueError(f"{what}: {v:g} is outside {lo:g} to {hi:g}")
    return v


def clean(step: dict) -> dict:
    """A validated copy of one step (ValueError with the reason if it isn't one)."""
    out = _clean(step)
    speed = step.get("speed")
    if speed not in (None, "", "default"):
        if out["op"] not in MOVING:
            raise ValueError(f"'{out['op']}' doesn't move, so it has no speed")
        if speed not in SPEEDS:
            raise ValueError(f"unknown speed '{speed}'")
        out["speed"] = speed
    return out


def _clean(step: dict) -> dict:
    op = step.get("op")
    if op not in OPS:
        raise ValueError(f"unknown step '{op}'")
    if op == "target":
        raw = str(step.get("label", "")).strip()
        label = label_of(*parse_label(raw)) if SHEET_LABEL_RE.match(raw) else check_name(raw)
        z = step.get("z")
        return {"op": op, "label": label, "z": None if z in (None, "") else _num(step, "z", -20, 400, "Z")}
    if op == "camera":
        raw = str(step.get("label", "")).strip()
        z = step.get("z")
        return {"op": op, "label": label_of(*parse_label(raw)) if SHEET_LABEL_RE.match(raw) else check_name(raw),
                "z": None if z in (None, "") else _num(step, "z", -20, 400, "Z")}
    if op == "camera_xy":
        return {"op": op, **{k: _num(step, k, -400, 400, k.upper()) for k in ("x", "y", "z")}}
    if op in ("pick", "place"):
        return {"op": op, "depth": _num(step, "depth", 1, 200, "how far down")}
    if op == "z":
        return {"op": op, "z": _num(step, "z", -20, 400, "Z")}
    if op == "xyz":
        return {"op": op, **{k: _num(step, k, -400, 400, k.upper()) for k in ("x", "y", "z")}}
    if op == "position":
        name = str(step.get("name", "")).strip()
        if not name:
            raise ValueError("which saved position?")
        return {"op": op, "name": name}
    if op == "wait":
        return {"op": op, "seconds": _num(step, "seconds", 0, 3600, "seconds")}
    if op == "pump":
        return {"op": op, "on": bool(step.get("on"))}
    if op == "repeat":
        return {"op": op, "times": int(_num(step, "times", 1, 10_000, "how many times"))}
    if op in ("grip", "release"):
        return {"op": op, "z": _num(step, "z", -20, 400, "Z")}
    if op == "sweep":
        path = str(step.get("path") or "").strip()
        if not path:
            raise ValueError("which saved path to sweep?")
        color = str(step.get("color") or "").strip().lower()
        raw = str(step.get("label") or "").strip()
        if color:
            color = "grey" if color == "gray" else color
            if color not in LID_COLORS:
                raise ValueError(f"lid colour: one of {', '.join(LID_COLORS)}")
            return {"op": op, "path": path, "label": None, "color": color,
                    "grip_z": _num(step, "grip_z", -20, 400, "grip Z"), "grab": bool(step.get("grab", True))}
        if not raw:
            raise ValueError("sweep for which target (or lid colour)?")
        return {"op": op, "path": path, "color": None,
                "label": label_of(*parse_label(raw)) if SHEET_LABEL_RE.match(raw) else check_name(raw)}
    if op == "place_at":
        raw = str(step.get("at") or "").strip()
        if not raw:
            raise ValueError("on which target to put the vial?")
        tz = step.get("travel_z")
        return {"op": op, "at": label_of(*parse_label(raw)) if SHEET_LABEL_RE.match(raw) else check_name(raw),
                "z": _num(step, "z", -20, 400, "release Z"),
                "travel_z": None if tz in (None, "") else _num(step, "travel_z", -20, 400, "travel Z")}
    if op == "lidat":
        raw = str(step.get("at") or "").strip()
        if not raw:
            raise ValueError("at which target is the vial?")
        color = str(step.get("color") or "").strip().lower()
        color = "grey" if color == "gray" else color
        if color not in LID_COLORS:
            raise ValueError(f"lid colour: one of {', '.join(LID_COLORS)}")
        wr = step.get("wrist")
        return {"op": op, "at": label_of(*parse_label(raw)) if SHEET_LABEL_RE.match(raw) else check_name(raw),
                "color": color, "grip_z": _num(step, "grip_z", -20, 400, "grip Z"),
                "grab": bool(step.get("grab", True)),
                "wrist": None if wr in (None, "") else _num(step, "wrist", -90, 90, "the wrist angle")}
    if op == "vial":
        raw = str(step.get("near") or "").strip()
        if not raw:
            raise ValueError("which target to look near?")
        color = str(step.get("color") or "").strip().lower()
        if color == "gray":
            color = "grey"
        if color not in LID_COLORS:
            raise ValueError(f"lid colour: one of {', '.join(LID_COLORS)}")
        return {"op": op, "near": label_of(*parse_label(raw)) if SHEET_LABEL_RE.match(raw) else check_name(raw),
                "color": color, "grip_z": _num(step, "grip_z", -20, 400, "grip Z"),
                "grab": bool(step.get("grab", True))}
    if op == "claw":
        return {"op": op, "closed": bool(step.get("closed"))}
    if op == "wrist":
        return {"op": op, "angle": _num(step, "angle", -90, 90, "the wrist angle")}
    if op == "gate":
        msg = str(step.get("message") or "").strip()
        if len(msg) > 120:
            raise ValueError("the message: at most 120 characters")
        return {"op": op, "message": msg}
    return {"op": op}


def describe(s: dict) -> str:
    d = _describe(s)
    return d + (f" · {SPEEDS[s['speed']]} speed" if s.get("speed") else "")


def _describe(s: dict) -> str:
    op = s["op"]
    if op == "target":
        return f"Tool over {s['label']}" + (" (Z unchanged)" if s["z"] is None else f" at Z {s['z']:g}")
    if op == "camera":
        return f"Camera over {s['label']}" + (f" (cup at Z {s['z']:g})" if s.get("z") is not None else "")
    if op == "camera_xy":
        return f"Camera over X {s['x']:g}, Y {s['y']:g} (cup at Z {s['z']:g})"
    if op == "pick":
        return f"Pick up (feel down at most {s['depth']:g} mm)"
    if op == "place":
        return f"Place down (feel down at most {s['depth']:g} mm)"
    if op == "z":
        return f"Straight to Z {s['z']:g} (X, Y unchanged)"
    if op == "xyz":
        return f"Tool to X {s['x']:g}, Y {s['y']:g}, Z {s['z']:g}"
    if op == "position":
        return f"Go to saved position '{s['name']}'"
    if op == "wait":
        return f"Wait {s['seconds']:g} s"
    if op == "pump":
        return "Pump on" if s["on"] else "Release (pump off)"
    if op == "gate":
        return "Wait for go" + (f": {s['message']}" if s["message"] else "")
    if op == "grip":
        return f"Claw pick: open, down to Z {s['z']:g}, close, back up"
    if op == "release":
        return f"Claw place: down to Z {s['z']:g}, open, back up"
    if op == "claw":
        return "Close claw" if s["closed"] else "Open claw"
    if op == "wrist":
        return f"Turn the claw to {s['angle']:g}°"
    if op == "lift":
        return "Straight up, as high as it reaches"
    if op == "place_at":
        return (f"Place the vial at {s['at']} (no camera): down to Z {s['z']:g}, open, back up"
                + (f", travelling at Z {s['travel_z']:g}" if s.get("travel_z") is not None else ""))
    if op == "lidat":
        return (f"Look for a {s['color']} lid at {s['at']}: claw over it"
                + (f", turned to {s['wrist']:g}°" if s.get("wrist") is not None else "")
                + (f", grip at Z {s['grip_z']:g}" if s["grab"] else ""))
    if op == "sweep":
        if s.get("color"):
            return (f"Sweep '{s['path']}' for a {s['color']} lid: claw over it"
                    + (f", grip at Z {s['grip_z']:g}" if s["grab"] else ""))
        return f"Sweep '{s['path']}' for {s['label']}: camera over it"
    if op == "vial":
        return (f"Nearest {s['color']} lid to {s['near']}: claw over it"
                + (f", grip at Z {s['grip_z']:g}" if s["grab"] else ""))
    if op == "repeat":
        return f"Repeat {s['times']} time{'s' if s['times'] != 1 else ''}:"
    if op == "end":
        return "End of repeat"
    return {"home": "Go home", "park": "Park"}[op]


def loop_pairs(steps: list) -> dict:
    """{index of a repeat: index of its end}; ValueError (with the step number) for an unmatched one."""
    pairs, stack = {}, []
    for i, st in enumerate(steps):
        if st["op"] == "repeat":
            stack.append(i)
        elif st["op"] == "end":
            if not stack:
                raise ValueError(f"step {i + 1}: an 'End of repeat' with no 'Repeat' before it")
            pairs[stack.pop()] = i
    if stack:
        raise ValueError(f"step {stack[-1] + 1}: a 'Repeat' with no 'End of repeat' after it")
    return pairs


def unroll(steps: list, max_times: int | None = None) -> list[tuple[int, dict, tuple]]:
    """The order the steps run in, loops unrolled: (index in `steps`, step, ((iteration, times), ...) for the
    loops it is in). `max_times` caps each loop's count (planning: two passes show everything a loop does,
    the second starting where the first ended)."""
    pairs = loop_pairs(steps)
    out: list = []

    def run(i0, i1, loops):
        i = i0
        while i < i1:
            st = steps[i]
            if st["op"] == "repeat":
                j = pairs[i]
                n = st["times"] if max_times is None else min(st["times"], max_times)
                for k in range(n):
                    run(i + 1, j, loops + ((k + 1, st["times"]),))
                i = j + 1
                continue
            out.append((i, st, loops))
            if len(out) > MAX_RUN_STEPS:
                raise ValueError(f"with its loops the job runs more than {MAX_RUN_STEPS:,} steps: fewer repeats")
            i += 1

    run(0, len(steps), ())
    return out


def load_jobs(path=JOBS_FILE) -> dict:
    try:
        d = yaml.safe_load(open(path)) or {}
    except FileNotFoundError:
        return {}
    out = {}
    for name, job in d.items():
        if isinstance(job, list):  # before 2026-12-10: just the steps
            job = {"together": True, "steps": job}
        try:
            out[str(name)] = {"together": bool(job.get("together", True)),
                              "steps": [clean(s) for s in job.get("steps") or []]}
        except (ValueError, AttributeError):
            continue  # a hand-edited job that no longer parses: skip it rather than fail the app
    return out


def save_jobs(jobs: dict, path=JOBS_FILE) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        f.write("# Named jobs: steps the arm runs in order (src/ccit_uarm/jobs.py), saved from the web UI.\n")
        yaml.safe_dump(jobs, f, sort_keys=False)
    tmp.replace(path)
