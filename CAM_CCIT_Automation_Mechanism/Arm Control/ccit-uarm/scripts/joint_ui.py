"""A minimal window for sending the uArm Swift Pro to typed-in joint angles.

    uv run python scripts/joint_ui.py           # real arm
    uv run python scripts/joint_ui.py --fake    # in-memory FakeSwift, no arm needed

Type an angle for each joint and press Move. The limits shown are the ones the firmware
enforces (config `hardware.firmware_geometry`); every target, and every step on the way to
it, is checked before anything is sent, so an out-of-range entry is refused, not attempted.
The live preview under the table shows where the tool would end up, or why it can't go there.

"Move joints together" (default on): all changed joints move at once, as one straight-line move of the
cup (`HardwareRobot.move_joints_together`, firmware G0; timing approximate, actual time reported).
Off, or when that line would leave the limits: each changed joint moves as one smooth firmware
joint move (`move_joints`), one after another, in an order that stays reachable. "Move time" is how
long the base and arm joints take in total; the allowed range for the typed move (from the
arm's current pose) is shown next to it and checked before sending. The wrist servo moves last
and is not part of the time (the servo's speed can't be set). Opening the port resets the arm and it drops: press Home first.
Saved positions (config/positions.yaml): type a name and save where the arm is now; pick one to Go
to it (same checks and move time as Move), load it into the fields to adjust, or delete it.

Path: queue saved positions as steps, each with its own leg time; the whole path is checked
(limits, reach, each leg's time, chained from the arm's current pose) before anything moves, then
the legs run back to back. "Stop after this leg" ends a run cleanly. Saved paths (config/paths.yaml):
name and save the current path; Load one into the editor, Run it, or Delete it.

Closing the window parks the arm low.
"""

import argparse
import logging
import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

from ccit_uarm import config, positions
from ccit_uarm.hw.swift_serial import SwiftError
from ccit_uarm.kinematics import Unreachable, fk, ik
from ccit_uarm.robot.hw_robot import HOME, HardwareRobot

log = logging.getLogger(__name__)


class JointUI:
    def __init__(self, root: tk.Tk, robot: HardwareRobot):
        self.root, self.r = root, robot
        g = robot.geo
        deg = lambda lim: tuple(float(np.rad2deg(v)) for v in lim)  # noqa: E731
        wc = config.robot()["hardware"]["wrist_center"]
        # name, label, (lo, hi) in deg
        self.joints = [
            ("yaw", "Base rotation (yaw)", deg(g.base_limits)),
            ("a", "Lower arm / shoulder (a)", deg(g.lower_limits)),
            ("b", "Upper arm / elbow (b)", deg(g.upper_limits)),
            ("wrist", "Wrist rotation", (0.0 - wc, 180.0 - wc)),
        ]
        self.interior = deg(g.interior_limits)
        self.current_q = robot.commanded_joints()  # where timed moves start from; refreshed after every action

        root.title(f"uArm joint control - {robot.info.get('name', '?')} fw {robot.info.get('fw', '?')}")
        f = ttk.Frame(root, padding=12)
        f.grid(sticky="nsew")
        for col, head in enumerate(("Joint", "Allowed now (deg)", "Target (deg)", "Measured (deg)")):
            ttk.Label(f, text=head, font=("TkDefaultFont", 10, "bold")).grid(row=0, column=col, padx=6, pady=(0, 6), sticky="w")

        self.entries: dict[str, ttk.Entry] = {}
        self.measured: dict[str, ttk.Label] = {}
        self.vars: list[tk.StringVar] = []
        self.limit_lbls: dict[str, ttk.Label] = {}
        self.progress: queue.Queue = queue.Queue()  # status lines from a worker while it runs (path legs)  # keep references: a collected StringVar drops its trace
        for i, (key, label, (lo, hi)) in enumerate(self.joints, start=1):
            ttk.Label(f, text=label).grid(row=i, column=0, padx=6, pady=3, sticky="w")
            self.limit_lbls[key] = ttk.Label(f, text=f"{lo:.0f}  to  {hi:.0f}", width=16)
            self.limit_lbls[key].grid(row=i, column=1, padx=6, sticky="w")
            var = tk.StringVar()
            var.trace_add("write", lambda *_: self.preview())
            self.vars.append(var)
            e = ttk.Entry(f, textvariable=var, width=10)
            e.grid(row=i, column=2, padx=6)
            e.bind("<Return>", lambda _e: self.move())
            self.entries[key] = e
            self.measured[key] = ttk.Label(f, text="-", width=10)
            self.measured[key].grid(row=i, column=3, padx=6, sticky="w")

        n = len(self.joints) + 1
        src = (f"measured envelope ({robot.envelope.meta.get('measured', '?')}, {robot.envelope.margin_deg:g} deg margin)"
               if robot.envelope is not None else "firmware constants only: run scripts/measure_limits.py")
        ttk.Label(f, text=f"Each joint's allowed range depends on the others' targets and updates as you type. "
                          f"Limits: {src}; tool above z = {robot.z_floor:g} mm, {g.min_radius:g}-{g.max_radius:g} mm from the base.",
                  foreground="#555", wraplength=560).grid(row=n, column=0, columnspan=4, padx=6, pady=(8, 2), sticky="w")
        self.preview_lbl = ttk.Label(f, text="", wraplength=520)
        self.preview_lbl.grid(row=n + 1, column=0, columnspan=4, padx=6, pady=2, sticky="w")

        sp = ttk.Frame(f)
        sp.grid(row=n + 2, column=0, columnspan=4, pady=(8, 4), sticky="w")
        ttk.Label(sp, text="Move time (s):").pack(side="left", padx=6)
        self.duration = tk.StringVar(value="3")
        self.duration.trace_add("write", lambda *_: self.preview())
        e = ttk.Entry(sp, textvariable=self.duration, width=8)
        e.pack(side="left")
        e.bind("<Return>", lambda _e: self.move())
        self.time_lbl = ttk.Label(sp, text="")
        self.time_lbl.pack(side="left", padx=8)
        self.together = tk.BooleanVar(value=True)
        ttk.Checkbutton(sp, text="Move joints together", variable=self.together,
                        command=lambda: (self.preview(), self._refresh_path())).pack(side="left", padx=(8, 0))

        bar = ttk.Frame(f)
        bar.grid(row=n + 3, column=0, columnspan=4, pady=6, sticky="w")
        self.buttons = []
        for text, cmd in (("Move", self.move), ("Read current", self.read_current), ("Home", self.home), ("Park", self.park),
                          ("Limits...", self.show_limits)):
            b = ttk.Button(bar, text=text, command=cmd)
            b.pack(side="left", padx=6)
            self.buttons.append(b)

        self.status = ttk.Label(f, text="Connected. Press Home before the first move (the arm dropped on connect).",
                                wraplength=520)
        self.status.grid(row=n + 4, column=0, columnspan=4, padx=6, pady=(6, 0), sticky="w")
        self.build_positions(f, row=n + 5)
        self.build_path(f, column=4, rowspan=n + 6)
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.read_current()

    # ------------------------------------------------------------- helpers
    def targets(self) -> dict[str, float]:
        """Parsed entries; raises ValueError naming the bad field."""
        out = {}
        for key, label, (lo, hi) in self.joints:
            text = self.entries[key].get().strip()
            try:
                v = float(text)
            except ValueError:
                raise ValueError(f"{label}: '{text}' is not a number") from None
            if key == "wrist" and not lo - 1e-9 <= v <= hi + 1e-9:  # arm joints: the full check in preview/move
                raise ValueError(f"{label}: {v:g} deg is outside {lo:.0f} to {hi:.0f}")
            out[key] = v
        return out

    def leg_limits(self, q0, q1) -> tuple[str, tuple[float, float], str | None]:
        """How a move from q0 to q1 will go and its allowed time: ("together", limits, None) for one straight-
        line move of all joints when that's ticked and the line is allowed; otherwise ("one at a time",
        limits, why-not-together or None)."""
        note = None
        if self.together.get():
            try:
                return "together", self.r.line_duration_limits(q0, q1), None
            except Unreachable as e:
                note = f"joints can't move together here ({e}), so one at a time"
        return "one at a time", self.r.duration_limits(q0, q1), note

    def duration_value(self, t: dict[str, float]) -> float:
        """The typed move time, checked against what this move allows from the arm's current pose."""
        text = self.duration.get().strip()
        try:
            d = float(text)
        except ValueError:
            raise ValueError(f"move time: '{text}' is not a number") from None
        _mode, (fastest, slowest), _note = self.leg_limits(self.current_q, (t["yaw"], t["a"], t["b"]))
        if slowest == 0.0:
            return d  # no arm joint moves (perhaps just the wrist): any time is fine
        if not fastest <= d <= slowest:
            raise ValueError(f"move time: {d:g} s is outside {fastest:.2f} to {slowest:.1f} s for this move")
        return d

    def update_limits(self) -> None:
        """Each arm joint's allowed range with the other joints at their typed targets (or current values)."""
        q = list(self.current_q)
        for k, key in enumerate(("yaw", "a", "b")):
            try:
                q[k] = float(self.entries[key].get())
            except ValueError:
                pass
        for k, key in enumerate(("yaw", "a", "b")):
            r = self.r.joint_range(k, q)
            text = "none here" if r is None else f"{r[0]:.1f}  to  {r[1]:.1f}"
            inside = r is not None and r[0] - 1e-9 <= q[k] <= r[1] + 1e-9
            self.limit_lbls[key].config(text=text, foreground="black" if inside else "#b42318")

    def preview(self) -> None:
        """Where the typed joints would put the tool, or why they can't; and whether the time fits."""
        self.update_limits()
        self.preview_time()
        try:
            t = self.targets()
            q = np.deg2rad([t["yaw"], t["a"], t["b"]])
            fw = fk(self.r.geo, q)
            self.r._check_joints((t["yaw"], t["a"], t["b"]))  # firmware limits, measured envelope, reach, floor
            p = self.r.from_firmware(fw)
            self.preview_lbl.config(text=f"OK: tool at x {p[0]:.1f}, y {p[1]:.1f}, z {p[2]:.1f} mm", foreground="#1a7f37")
        except (ValueError, Unreachable) as e:
            self.preview_lbl.config(text=f"Not reachable: {e}", foreground="#b42318")

    def preview_time(self) -> None:
        try:
            t = self.targets()
        except ValueError:
            self.time_lbl.config(text="", foreground="#555")
            return
        try:
            mode, (fastest, slowest), note = self.leg_limits(self.current_q, (t["yaw"], t["a"], t["b"]))
        except Unreachable:
            self.time_lbl.config(text="", foreground="#555")
            return
        if slowest == 0.0:
            self.time_lbl.config(text="(no arm joint changes)", foreground="#555")
            return
        how = "together" if mode == "together" else ("one at a time" + (": line not allowed" if note else ""))
        try:
            self.duration_value(t)
            self.time_lbl.config(text=f"OK, {how} (allowed {fastest:.2f} to {slowest:.1f} s)", foreground="#1a7f37")
        except ValueError:
            self.time_lbl.config(text=f"{how}: allowed {fastest:.2f} to {slowest:.1f} s", foreground="#b42318")

    def run(self, label: str, work, done=None) -> None:
        """Run serial work off the UI thread, with the buttons disabled until it finishes.

        Tk may only be touched from the main thread, so the worker hands its result back
        through a queue that the main thread polls.
        """
        for b in self.buttons:
            b.state(["disabled"])
        self.status.config(text=f"{label}...", foreground="black")
        results: queue.Queue = queue.Queue()

        def worker():
            try:
                results.put((None, work()))
            except Exception as e:  # report anything; the window must never stay disabled
                results.put((e, None))

        def poll():
            while not self.progress.empty():
                self.status.config(text=self.progress.get_nowait(), foreground="black")
            try:
                err, result = results.get_nowait()
            except queue.Empty:
                self.root.after(50, poll)
                return
            for b in self.buttons:
                b.state(["!disabled"])
            if hasattr(self, "stop_btn"):
                self.stop_btn.state(["disabled"])
            if err is not None:
                self.status.config(text=f"{label} failed: {err}", foreground="#b42318")
            else:
                self.status.config(text=f"{label}: done", foreground="#1a7f37")
                if done:
                    done(result)
            self.refresh_measured()

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(50, poll)


    def wrist_measured(self) -> float:
        try:
            return float(self.r.serial.command("P2206 N3")[0].lstrip("V")) - self.r._wrist_center
        except SwiftError:
            return self.r._wrist

    def refresh_measured(self) -> None:
        try:
            self.current_q = self.r.commanded_joints()
            q = self.r.get_joints()
            vals = {"yaw": q[0], "a": q[1], "b": q[2], "wrist": self.wrist_measured()}
        except SwiftError as e:
            self.status.config(text=f"Could not read joints: {e}", foreground="#b42318")
            return
        for k, v in vals.items():
            self.measured[k].config(text=f"{v:.2f}")
        self.preview_time()
        if hasattr(self, "path_tree"):
            self._refresh_path()

    # ------------------------------------------------------------- actions
    def move(self, label: str = "Move") -> None:
        try:
            t = self.targets()
            duration = self.duration_value(t)
        except ValueError as e:
            self.status.config(text=str(e), foreground="#b42318")
            return

        q1 = (t["yaw"], t["a"], t["b"])
        mode, _lim, note = self.leg_limits(self.current_q, q1)

        def work():
            try:
                took = self._go(mode, q1, duration)
            except Unreachable as e:
                raise Unreachable(f"{e}. If the arm has just connected, press Home first.") from None
            self.r.set_wrist(t["wrist"])
            self.r.wait(0.8)
            return took

        def done(took):
            if took:
                self.status.config(text=f"{label}: done, {mode}, took {took:.1f} s (asked {duration:g})"
                                        + (f". Note: {note}" if note else ""), foreground="#1a7f37")

        self.run(label, work, done)

    def _go(self, mode: str, q1, duration: float) -> float:
        """Worker side of a timed move; returns the seconds the arm took. The time is clamped into what the
        move allows from where the arm really is (it can differ from the plan by a hair)."""
        q0 = self.r.commanded_joints()
        t0 = time.monotonic()
        if mode == "together":
            lim = self.r.line_duration_limits(q0, q1)
            if lim[1] > 0:
                self.r.move_joints_together(q1, duration=float(np.clip(duration, *lim)))
        else:
            lim = self.r.duration_limits(q0, q1)
            if lim[1] > 0:
                self.r.move_joints(q1, duration=float(np.clip(duration, *lim)))
        return time.monotonic() - t0 if lim[1] > 0 else 0.0

    # ------------------------------------------------------------- measured limits
    def show_limits(self) -> None:
        """A window listing the measured joint envelope in use (config/joint_limits.yaml)."""
        env = self.r.envelope
        win = tk.Toplevel(self.root)
        win.title("Measured joint limits")
        text = tk.Text(win, width=78, height=30, font=("TkFixedFont", 10), wrap="word", padx=10, pady=8)
        text.pack(fill="both", expand=True)
        if env is None:
            text.insert("end", "No measured limits are installed (config/joint_limits.yaml is missing).\n\n"
                               "Only the firmware's limit constants are enforced. Run scripts/measure_limits.py --write.")
        else:
            m = env.margin_deg
            lines = [f"From config/joint_limits.yaml, measured {env.meta.get('measured', '?')}",
                     f"Arm: {env.meta.get('arm', {}).get('uid', '?')}",
                     f"{env.meta.get('source', '')}", "",
                     f"Moves must stay {m:g} deg inside these. Between two measured rows the stricter applies;",
                     "outside the measured rows nothing is allowed.",
                     "Why: stall = the joint physically stopped; table = sweep ended to keep the cup off the",
                     "table; firmware = the firmware's own limit.", ""]
            if env.base:
                lines += [f"Base: {env.base[0]:.1f} to {env.base[1]:.1f} deg", ""]
            for title, other, rows in (("Shoulder (a) range by elbow angle", "elbow", env.lower_at_upper),
                                       ("Elbow (b) range by shoulder angle", "shoulder", env.upper_at_lower)):
                lines += [title, f"  {other:>8s}    lowest              highest"]
                for r in sorted(rows, key=lambda r: r.at):
                    lines.append(f"  {r.at:7.1f}    {r.lo:6.1f} ({r.why_lo:8s})   {r.hi:6.1f} ({r.why_hi})")
                lines.append("")
            text.insert("end", "\n".join(lines))
        text.config(state="disabled")
        ttk.Button(win, text="Close", command=win.destroy).pack(pady=(0, 8))

    # ------------------------------------------------------------- path of saved positions
    def build_path(self, f: ttk.Frame, column: int, rowspan: int) -> None:
        box = ttk.LabelFrame(f, text="Path", padding=8)
        box.grid(row=0, column=column, rowspan=rowspan, padx=(12, 6), sticky="nsew")
        ttk.Label(box, text="Steps run in order from wherever the arm is. Each leg takes its own time.",
                  foreground="#555", wraplength=380).grid(row=0, column=0, columnspan=2, sticky="w")

        cols = ("pos", "how", "time", "allowed")
        self.path_tree = ttk.Treeview(box, columns=cols, show="tree headings", height=12, selectmode="browse")
        self.path_tree.heading("#0", text="#")
        self.path_tree.column("#0", width=36, stretch=False)
        for c, title, w in (("pos", "Position", 130), ("how", "Joints", 90), ("time", "Leg time (s)", 80),
                            ("allowed", "Allowed (s)", 90)):
            self.path_tree.heading(c, text=title)
            self.path_tree.column(c, width=w, anchor="w" if c in ("pos", "how") else "e")
        self.path_tree.tag_configure("bad", foreground="#b42318")
        self.path_tree.grid(row=1, column=0, pady=6, sticky="nsew")
        sb = ttk.Scrollbar(box, orient="vertical", command=self.path_tree.yview)
        sb.grid(row=1, column=1, pady=6, sticky="ns")
        self.path_tree.config(yscrollcommand=sb.set)
        self.path_tree.bind("<<TreeviewSelect>>", lambda _e: self._select_step())

        tf = ttk.Frame(box)
        tf.grid(row=2, column=0, columnspan=2, sticky="w")
        ttk.Label(tf, text="Leg time (s):").pack(side="left")
        self.leg_time = tk.StringVar(value="5")
        ttk.Entry(tf, textvariable=self.leg_time, width=7).pack(side="left", padx=6)
        b = ttk.Button(tf, text="Add selected position", command=self.add_step)
        b.pack(side="left")
        self.buttons.append(b)

        ef = ttk.Frame(box)
        ef.grid(row=3, column=0, columnspan=2, pady=(6, 0), sticky="w")
        for text, cmd in (("Set time", self.set_step_time), ("Up", lambda: self.move_step(-1)),
                          ("Down", lambda: self.move_step(1)), ("Remove", self.remove_step), ("Clear", self.clear_path)):
            b = ttk.Button(ef, text=text, command=cmd, width=8 if text != "Set time" else 9)
            b.pack(side="left", padx=(0, 4))
            self.buttons.append(b)

        rf = ttk.Frame(box)
        rf.grid(row=4, column=0, columnspan=2, pady=(10, 0), sticky="w")
        b = ttk.Button(rf, text="Run path", command=self.run_path)
        b.pack(side="left")
        self.buttons.append(b)
        self.stop_btn = ttk.Button(rf, text="Stop after this leg", command=self.request_stop)
        self.stop_btn.pack(side="left", padx=6)
        self.stop_btn.state(["disabled"])
        self.path_total = ttk.Label(box, text="", foreground="#555")
        self.path_total.grid(row=5, column=0, columnspan=2, pady=(6, 0), sticky="w")
        self.build_saved_paths(box, row=7)
        ttk.Label(box, text="Pick a saved position on the left, then Add. With \"Move joints together\" ticked, "
                            "a leg moves all joints at once (a straight line for the cup; timing approximate); "
                            "if that line would leave the limits, the leg goes one joint at a time instead "
                            "(smoothest, exact timing). The arm comes to rest briefly at each position.",
                  foreground="#555", wraplength=380
                  ).grid(row=6, column=0, columnspan=2, pady=(6, 0), sticky="w")

        self.steps: list[list] = []  # [position name, leg seconds]
        self._stop = threading.Event()
        self._refresh_path()

    def build_saved_paths(self, box: ttk.Frame, row: int) -> None:
        sp = ttk.LabelFrame(box, text="Saved paths", padding=6)
        sp.grid(row=row, column=0, columnspan=2, pady=(10, 0), sticky="we")
        top = ttk.Frame(sp)
        top.grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(top, text="Name:").pack(side="left")
        self.path_name = tk.StringVar()
        e = ttk.Entry(top, textvariable=self.path_name, width=22)
        e.pack(side="left", padx=6)
        e.bind("<Return>", lambda _e: self.save_path())
        b = ttk.Button(top, text="Save path", command=self.save_path)
        b.pack(side="left")
        self.buttons.append(b)
        self.paths_list = tk.Listbox(sp, height=4, width=52, exportselection=False, font=("TkFixedFont", 10))
        self.paths_list.grid(row=1, column=0, pady=6, sticky="we")
        self.paths_list.bind("<<ListboxSelect>>", lambda _e: self._select_saved_path())
        self.paths_list.bind("<Double-Button-1>", lambda _e: self.load_path())
        psb = ttk.Scrollbar(sp, orient="vertical", command=self.paths_list.yview)
        psb.grid(row=1, column=1, pady=6, sticky="ns")
        self.paths_list.config(yscrollcommand=psb.set)
        bar = ttk.Frame(sp)
        bar.grid(row=2, column=0, columnspan=2, sticky="w")
        for text, cmd in (("Load", self.load_path), ("Run", self.run_saved_path), ("Delete", self.delete_path)):
            b = ttk.Button(bar, text=text, command=cmd, width=8)
            b.pack(side="left", padx=(0, 4))
            self.buttons.append(b)
        ttk.Label(sp, text="Load puts it in the editor above; Run loads it and runs it (same checks).",
                  foreground="#555").grid(row=3, column=0, columnspan=2, sticky="w")
        self.paths = positions.load_paths()
        self._refresh_saved_paths()

    def _refresh_saved_paths(self, select: str | None = None) -> None:
        self.paths_list.delete(0, "end")
        for name, steps in self.paths.items():
            total = sum(s.seconds for s in steps)
            missing = [s.position for s in steps if s.position not in self.positions]
            note = f"  (missing: {', '.join(sorted(set(missing)))})" if missing else ""
            self.paths_list.insert("end", f"{name:<22.22s} {len(steps):2d} legs  {total:6.1f} s{note}")
        if select in self.paths:
            k = list(self.paths).index(select)
            self.paths_list.selection_set(k)
            self.paths_list.see(k)

    def _selected_saved_path(self) -> str | None:
        sel = self.paths_list.curselection()
        if not sel:
            self.status.config(text="Pick a saved path from the list first.", foreground="#b42318")
            return None
        return list(self.paths)[sel[0]]

    def _select_saved_path(self) -> None:
        sel = self.paths_list.curselection()
        if sel:
            self.path_name.set(list(self.paths)[sel[0]])  # so Save with the same name updates it

    def save_path(self) -> None:
        name = self.path_name.get().strip()
        if not name:
            self.status.config(text="Type a name for the path first.", foreground="#b42318")
            return
        if not self.steps:
            self.status.config(text="The path is empty: add steps before saving it.", foreground="#b42318")
            return
        if name in self.paths and not messagebox.askyesno(
                "Replace path?", f"A path named '{name}' already exists. Replace it with the current path?",
                parent=self.root):
            return
        self.paths[name] = [positions.Step(pos, secs) for pos, secs in self.steps]
        positions.save_paths(self.paths)
        self._refresh_saved_paths(select=name)
        self.status.config(text=f"Saved path '{name}' ({len(self.steps)} legs).", foreground="#1a7f37")

    def load_path(self) -> bool:
        """Replace the editor's steps with the picked saved path. False if nothing was picked."""
        name = self._selected_saved_path()
        if name is None:
            return False
        self.steps = [[s.position, s.seconds] for s in self.paths[name]]
        self._refresh_path(select=0 if self.steps else None)
        bad = [k + 1 for k, (*_x, err) in enumerate(self._leg_plan()) if err]
        self.status.config(text=f"Loaded path '{name}'." + (f" Legs {bad} can't run as set (red)." if bad else ""),
                           foreground="#b42318" if bad else "black")
        return True

    def run_saved_path(self) -> None:
        if self.load_path():
            self.run_path()

    def delete_path(self) -> None:
        name = self._selected_saved_path()
        if name is None or not messagebox.askyesno("Delete path?", f"Delete the saved path '{name}'?",
                                                   parent=self.root):
            return
        del self.paths[name]
        positions.save_paths(self.paths)
        self._refresh_saved_paths()
        self.status.config(text=f"Deleted path '{name}'.", foreground="black")

    def _leg_plan(self):
        """For each step: (mode, target joints or None, (fastest, slowest) s, error or None), chained from
        the arm's current pose. No serial traffic: safe on the UI thread."""
        out, q = [], np.array(self.current_q, float)
        for name, secs in self.steps:
            p = self.positions.get(name)
            if p is None:
                out.append(("", None, (0.0, 0.0), f"no saved position named '{name}'"))
                continue
            q1 = np.array(p.joints, float)
            err = None
            mode, lim, _note = self.leg_limits(q, q1)
            if mode != "together":
                try:
                    self.r.check_leg(q, q1)
                except Unreachable as e:
                    err = str(e)
            if err is None and lim[1] > 0 and not lim[0] <= secs <= lim[1]:
                err = f"{secs:g} s is outside {lim[0]:.2f} to {lim[1]:.1f} s for this leg"
            out.append((mode, q1, lim, err))
            q = q1
        return out

    def _refresh_path(self, select: int | None = None) -> None:
        self.path_tree.delete(*self.path_tree.get_children())
        total = 0.0
        plan = self._leg_plan()
        for k, ((name, secs), (mode, _q1, lim, err)) in enumerate(zip(self.steps, plan)):
            allowed = ("missing" if _q1 is None else "wrist only") if lim[1] == 0 else f"{lim[0]:.1f} - {lim[1]:.0f}"
            self.path_tree.insert("", "end", iid=str(k), text=str(k + 1), values=(name, mode, f"{secs:g}", allowed),
                                  tags=("bad",) if err else ())
            total += secs
        if select is not None and 0 <= select < len(self.steps):
            self.path_tree.selection_set(str(select))
            self.path_tree.see(str(select))
        n_bad = sum(1 for *_x, err in plan if err)
        self.path_total.config(text=f"{len(self.steps)} legs, {total:g} s of motion"
                                    + (f"; {n_bad} leg(s) can't run as set (red)" if n_bad else ""),
                               foreground="#b42318" if n_bad else "#555")

    def _selected_step(self) -> int | None:
        sel = self.path_tree.selection()
        if not sel:
            self.status.config(text="Pick a step in the path first.", foreground="#b42318")
            return None
        return int(sel[0])

    def _select_step(self) -> None:
        sel = self.path_tree.selection()
        if sel:
            k = int(sel[0])
            self.leg_time.set(f"{self.steps[k][1]:g}")
            name, _secs = self.steps[k]
            err = self._leg_plan()[k][3]
            if err:
                self.status.config(text=f"Leg {k + 1} to '{name}': {err}", foreground="#b42318")

    def _leg_seconds(self) -> float | None:
        text = self.leg_time.get().strip()
        try:
            secs = float(text)
        except ValueError:
            secs = float("nan")
        if not np.isfinite(secs) or secs <= 0:
            self.status.config(text=f"Leg time: '{text}' is not a positive number of seconds.", foreground="#b42318")
            return None
        return secs

    def add_step(self) -> None:
        picked = self._selected_position()
        secs = self._leg_seconds()
        if picked is None or secs is None:
            return
        name, _p = picked
        self.steps.append([name, secs])
        self._refresh_path(select=len(self.steps) - 1)
        err = self._leg_plan()[-1][3]
        self.status.config(text=f"Added '{name}' ({secs:g} s)." + (f" But: {err}" if err else ""),
                           foreground="#b42318" if err else "black")

    def set_step_time(self) -> None:
        k, secs = self._selected_step(), self._leg_seconds()
        if k is None or secs is None:
            return
        self.steps[k][1] = secs
        self._refresh_path(select=k)

    def move_step(self, d: int) -> None:
        k = self._selected_step()
        if k is None or not 0 <= k + d < len(self.steps):
            return
        self.steps[k], self.steps[k + d] = self.steps[k + d], self.steps[k]
        self._refresh_path(select=k + d)

    def remove_step(self) -> None:
        k = self._selected_step()
        if k is None:
            return
        del self.steps[k]
        self._refresh_path(select=min(k, len(self.steps) - 1))

    def clear_path(self) -> None:
        if self.steps and messagebox.askyesno("Clear path?", "Remove every step from the path?", parent=self.root):
            self.steps.clear()
            self._refresh_path()

    def request_stop(self) -> None:
        self._stop.set()
        self.stop_btn.state(["disabled"])
        self.status.config(text="Stopping after the current leg...", foreground="black")

    def run_path(self) -> None:
        """Check every leg first (limits, reach, leg times, from the arm's current pose), then run them
        back to back. Legs aren't joined by any extra pause: each starts as soon as the last has stopped."""
        if not self.steps:
            self.status.config(text="The path is empty: add saved positions first.", foreground="#b42318")
            return
        plan = self._leg_plan()
        for k, ((name, _s), (*_x, err)) in enumerate(zip(self.steps, plan)):
            if err:
                self._refresh_path(select=k)
                self.status.config(text=f"Not running: leg {k + 1} to '{name}': {err}", foreground="#b42318")
                return
        legs = [(name, secs, self.positions[name], mode) for (name, secs), (mode, *_x) in zip(self.steps, plan)]
        self._stop.clear()

        def work():
            took = []
            for k, (name, secs, p, mode) in enumerate(legs):
                if self._stop.is_set():
                    return f"stopped after leg {k} of {len(legs)}"
                self.progress.put(f"Leg {k + 1}/{len(legs)}: to '{name}' in {secs:g} s ({mode})...")
                t0 = time.monotonic()
                if abs(p.wrist - self.r._wrist) > 0.05:
                    self.r.set_wrist(p.wrist)  # the servo turns while the arm moves
                moved = self._go(mode, p.joints, secs)
                if not moved:
                    self.r.wait(max(secs - (time.monotonic() - t0), 0.8))  # only the wrist changed: hold the leg's time
                took.append(time.monotonic() - t0)
            self.r.wait(0.5)  # let a final wrist turn finish
            return f"finished all {len(legs)} legs; took " + ", ".join(f"{t:.1f}" for t in took) + " s"

        def done(msg):
            self.stop_btn.state(["disabled"])
            self.status.config(text=f"Path: {msg}.", foreground="#1a7f37")

        self.stop_btn.state(["!disabled"])
        self.run("Path", work, done)

    # ------------------------------------------------------------- saved positions
    def build_positions(self, f: ttk.Frame, row: int) -> None:
        box = ttk.LabelFrame(f, text="Saved positions", padding=8)
        box.grid(row=row, column=0, columnspan=4, padx=6, pady=(12, 0), sticky="we")
        top = ttk.Frame(box)
        top.grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(top, text="Name:").pack(side="left")
        self.pos_name = tk.StringVar()
        e = ttk.Entry(top, textvariable=self.pos_name, width=24)
        e.pack(side="left", padx=6)
        e.bind("<Return>", lambda _e: self.save_position())
        b = ttk.Button(top, text="Save arm's current position", command=self.save_position)
        b.pack(side="left")
        self.buttons.append(b)

        self.pos_list = tk.Listbox(box, height=6, width=62, exportselection=False, font=("TkFixedFont", 10))
        self.pos_list.grid(row=1, column=0, pady=6, sticky="we")
        self.pos_list.bind("<Double-Button-1>", lambda _e: self.go_to_position())
        self.pos_list.bind("<<ListboxSelect>>", lambda _e: self._select_position())
        sb = ttk.Scrollbar(box, orient="vertical", command=self.pos_list.yview)
        sb.grid(row=1, column=1, pady=6, sticky="ns")
        self.pos_list.config(yscrollcommand=sb.set)

        bar = ttk.Frame(box)
        bar.grid(row=2, column=0, columnspan=2, sticky="w")
        for text, cmd in (("Go to", self.go_to_position), ("Load into fields", self.load_position),
                          ("Delete", self.delete_position)):
            b = ttk.Button(bar, text=text, command=cmd)
            b.pack(side="left", padx=(0, 6))
            self.buttons.append(b)
        ttk.Label(box, text="Go to uses the move time above; double-click a name to go there.",
                  foreground="#555").grid(row=3, column=0, columnspan=2, pady=(6, 0), sticky="w")
        self.positions = positions.load()
        self._refresh_positions()

    def _refresh_positions(self, select: str | None = None) -> None:
        self.pos_list.delete(0, "end")
        for name, p in self.positions.items():
            self.pos_list.insert("end", f"{name:<22.22s} base {p.yaw:6.1f}  shoulder {p.a:6.1f}  "
                                        f"elbow {p.b:5.1f}  wrist {p.wrist:5.1f}")
        if select in self.positions:
            k = list(self.positions).index(select)
            self.pos_list.selection_set(k)
            self.pos_list.see(k)

    def _selected_position(self) -> tuple[str, "positions.Position"] | None:
        sel = self.pos_list.curselection()
        if not sel:
            self.status.config(text="Pick a saved position from the list first.", foreground="#b42318")
            return None
        name = list(self.positions)[sel[0]]
        return name, self.positions[name]

    def _select_position(self) -> None:
        sel = self.pos_list.curselection()
        if sel:
            self.pos_name.set(list(self.positions)[sel[0]])  # so Save with the same name updates it

    def save_position(self) -> None:
        """Save where the arm is now (its planned joints and the wrist), under the typed name."""
        name = self.pos_name.get().strip()
        if not name:
            self.status.config(text="Type a name for the position first.", foreground="#b42318")
            return
        if name in self.positions and not messagebox.askyesno(
                "Replace position?", f"A position named '{name}' already exists. Replace it with the arm's "
                                     f"current position?", parent=self.root):
            return

        def work():
            q = self.r.commanded_joints()
            return positions.Position(yaw=float(q[0]), a=float(q[1]), b=float(q[2]), wrist=float(self.r._wrist))

        def done(p):
            self.positions[name] = p
            positions.save(self.positions)
            self._refresh_positions(select=name)
            self._refresh_path()
            self._refresh_saved_paths()
            self.status.config(text=f"Saved '{name}'.", foreground="#1a7f37")

        self.run(f"Save '{name}'", work, done)

    def load_position(self) -> None:
        picked = self._selected_position()
        if picked is None:
            return
        name, p = picked
        for key, v in zip(("yaw", "a", "b", "wrist"), (p.yaw, p.a, p.b, p.wrist)):
            self.entries[key].delete(0, "end")
            self.entries[key].insert(0, f"{v:.1f}")
        self.status.config(text=f"Loaded '{name}' into the fields. Press Move to go there.", foreground="black")

    def go_to_position(self) -> None:
        """Load the picked position and Move: the same checks (limits, reach, move time) as typing it in."""
        picked = self._selected_position()
        if picked is None:
            return
        name, p = picked
        for key, v in zip(("yaw", "a", "b", "wrist"), (p.yaw, p.a, p.b, p.wrist)):
            self.entries[key].delete(0, "end")
            self.entries[key].insert(0, f"{v:.2f}")
        self.move(label=f"Go to '{name}'")

    def delete_position(self) -> None:
        picked = self._selected_position()
        if picked is None:
            return
        name, _p = picked
        if not messagebox.askyesno("Delete position?", f"Delete the saved position '{name}'?", parent=self.root):
            return
        del self.positions[name]
        positions.save(self.positions)
        self._refresh_positions()
        self._refresh_path()
        self._refresh_saved_paths()
        self.status.config(text=f"Deleted '{name}'.", foreground="black")

    def read_current(self) -> None:
        """Fill the target fields with the arm's current (planned) joints."""
        def work():
            return self.r.commanded_joints(), self.r._wrist

        def done(res):
            q, w = res
            for key, v in zip(("yaw", "a", "b", "wrist"), (*q, w)):
                self.entries[key].delete(0, "end")
                self.entries[key].insert(0, f"{v:.1f}")

        self.run("Read current", work, done)

    def home(self) -> None:
        def work():
            self.r.move_to(HOME)
            self.r.set_wrist(0)

        self.run("Home", work, lambda _r: self.read_current())

    def park(self) -> None:
        self.run("Park", self.r.park, lambda _r: self.read_current())

    def on_close(self) -> None:
        self.status.config(text="Parking before closing...", foreground="black")
        self.root.update()
        try:
            self.r.park()
        except (SwiftError, Unreachable) as e:
            log.warning("could not park: %s", e)
        self.r.close()
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial device; default: find by USB ID")
    ap.add_argument("--fake", action="store_true", help="run against the in-memory FakeSwift, no arm needed")
    ap.add_argument("-v", action="store_true", help="log every serial line")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.v else logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    transport = None
    if args.fake:
        from ccit_uarm.hw.fake_swift import FakeSwift

        transport = FakeSwift(moving_polls=2)
    print("connecting (the arm resets and drops when the port opens)...")
    robot = HardwareRobot(port=args.port, transport=transport)
    if not robot.powered:
        print("WARNING: 12 V power is not connected: the motors will not move")
    root = tk.Tk()
    JointUI(root, robot)
    root.mainloop()


if __name__ == "__main__":
    main()
