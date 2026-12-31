import json
import time
from pathlib import Path

import numpy as np

import pytest

from ccit_uarm import positions
from ccit_uarm.web.controller import Busy, Controller
from ccit_uarm.web.server import _jsonable


def wait_idle(ctl, timeout=20.0):
    end = time.monotonic() + timeout
    while ctl.busy_label is not None and time.monotonic() < end:
        time.sleep(0.05)
    assert ctl.busy_label is None


@pytest.fixture
def ctl(tmp_path, monkeypatch):
    monkeypatch.setattr(positions, "POSITIONS_FILE", tmp_path / "positions.yaml")
    monkeypatch.setattr(positions, "PATHS_FILE", tmp_path / "paths.yaml")
    from ccit_uarm.web import controller as controller_mod
    monkeypatch.setattr(controller_mod, "SETTINGS_FILE", tmp_path / "web_settings.yaml")
    c = Controller(fake=True)
    c.sheet_file, c.jobs_file, c.calibration_file = (tmp_path / n for n in ("sheet.yaml", "jobs.yaml", "cal.yaml"))
    c._sheet_base = c.sheet_file
    from ccit_uarm.vision import vial_lids
    monkeypatch.setattr(vial_lids, "LID_FILE", tmp_path / "lid_colors.yaml")
    monkeypatch.setattr(vial_lids, "SAMPLE_DIR", tmp_path / "lid_samples")
    from ccit_uarm.vision.lid_learning import LidLearner
    c.learner = LidLearner(tmp_path / "lid_learning.yaml")
    monkeypatch.setattr(vial_lids, "LEARNER", c.learner)
    c.jobs, c.calibration = {}, None
    c.limits_file = tmp_path / "joint_limits.yaml"
    c.limit_out_dir = tmp_path / "out"
    c.connect()
    wait_idle(c)
    assert c.r is not None, c.status
    return c


def test_preview_move_save_and_run_a_path(ctl):
    pv = ctl.preview((30.0, 85.0, 30.0), 20.0, 10.0, together=True)
    assert pv["ok"] and pv["mode"] == "together" and pv["time_ok"] and len(pv["tool"]) == 3
    assert pv["ranges"]["a"][0] < 85.0 < pv["ranges"]["a"][1]
    ctl.move((30.0, 85.0, 30.0), 20.0, 10.0, together=True)
    wait_idle(ctl)
    assert ctl.status_kind == "ok", ctl.status
    ctl.save_position("A")
    wait_idle(ctl)
    ctl.move((-30.0, 95.0, 20.0), 0.0, 10.0, together=False)
    wait_idle(ctl)
    ctl.save_position("B")
    wait_idle(ctl)
    assert set(positions.load()) == {"A", "B"}

    plan = ctl.plan_path([("A", 1.0), ("B", 8.0), ("nope", 3.0)], together=True)
    assert "outside" in plan[0]["error"] and plan[1]["error"] is None and plan[2]["missing"]
    with pytest.raises(ValueError, match="leg 1"):
        ctl.run_path([("A", 1.0)], together=True)
    ctl.run_path([("A", 8.0), ("B", 8.0)], together=True)
    wait_idle(ctl)
    assert "finished all 2 legs" in ctl.status
    ctl.save_path("swap", [("A", 8.0), ("B", 8.0)])
    assert [s.position for s in positions.load_paths()["swap"]] == ["A", "B"]


def test_refuses_bad_moves_and_concurrent_actions(ctl):
    with pytest.raises(ValueError, match="outside"):
        ctl.move((0.0, 70.0, 30.0), 0.0, 0.01, together=True)  # far too fast
    with pytest.raises(ValueError):
        ctl.move((0.0, 20.0, 30.0), 0.0, 10.0, together=False)  # outside the limits
    ctl.home()
    with pytest.raises(Busy):
        ctl.park()
    wait_idle(ctl)


def test_auto_disconnect_setting_is_validated_and_saved(tmp_path, monkeypatch):
    from ccit_uarm.web import controller as c

    monkeypatch.setattr(c, "SETTINGS_FILE", tmp_path / "web_settings.yaml")
    ctl = Controller(fake=True)
    assert ctl.settings == {"auto_disconnect": True, "idle_minutes": 30.0, "motion": "fast", "tool": "suction",
                            "claw_dz": None, "claw_grip": None}  # the default
    with pytest.raises(ValueError, match="2 to 1440 minutes"):
        ctl.update_settings(True, 0.5)
    ctl.update_settings(False, 90)
    ctl.set_motion("gentle")
    assert Controller(fake=True).settings == {"auto_disconnect": False, "idle_minutes": 90.0, "motion": "gentle",
                                              "tool": "suction", "claw_dz": None, "claw_grip": None}
    with pytest.raises(ValueError):
        ctl.set_motion("ludicrous")


def test_motion_profile_sets_the_arms_speeds_and_ramps(ctl, tmp_path, monkeypatch):
    from ccit_uarm.web import controller as c

    monkeypatch.setattr(c, "SETTINGS_FILE", tmp_path / "web_settings.yaml")
    sent = []
    cmd = ctl.r.serial.command
    ctl.r.serial.command = lambda line, **kw: (sent.append(line), cmd(line, **kw))[1]
    ctl.set_motion("max")
    assert ctl.r.max_speed == 150.0 and ctl.r.max_joint_speed == 60.0 and ctl.r.joint_accel == 200.0
    assert "M201 X200 Y200 Z200" in sent and "M205 X5 Z5" in sent
    assert not [l for l in sent if l.startswith("M204")]  # the EEPROM-saved command: only once, at connect
    q0, q1 = [0.0, 90.0, 20.0], [40.0, 90.0, 20.0]
    fast_lo = ctl.r.line_duration_limits(q0, q1)[0]
    ctl.set_motion("gentle")
    assert ctl.r.line_duration_limits(q0, q1)[0] > 1.5 * fast_lo  # the shortest move time follows the profile


def test_every_api_answer_is_plain_json(ctl):
    import json

    import numpy as np

    from ccit_uarm.web.server import _jsonable

    for together in (True, False):
        pv = ctl.preview((10.0, 90.0, 30.0), 0.0, 6.0, together)
        json.dumps(pv)  # no NumPy types left in what the page receives
        json.dumps(ctl.plan_path([("x", 3.0)], together))
    json.dumps(ctl.snapshot(), default=_jsonable)
    assert json.loads(json.dumps({"b": np.bool_(True), "f": np.float64(1.5)}, default=_jsonable)) == {"b": True, "f": 1.5}


def test_xyz_control_moves_the_cup_to_a_point_in_the_base_frame(ctl):
    pv = ctl.preview_xyz((220.0, 80.0, 60.0), None)
    assert pv["ok"] and pv["mode"] == "together" and pv["time_range"][0] > 0
    assert np.allclose(pv["arm"]["tool"], (220.0, 80.0, 60.0), atol=0.05)
    assert abs(pv["joints"][0] - np.degrees(np.arctan2(80, 220))) < 1.0  # base angle 0 = +X
    ctl.move_xyz((220.0, 80.0, 60.0), pv["time_range"][0])
    wait_idle(ctl)
    assert ctl.status_kind == "ok", ctl.status
    assert np.allclose(ctl.r.get_position(), (220.0, 80.0, 60.0), atol=0.5)
    assert not ctl.preview_xyz((20.0, 0.0, 60.0), None)["ok"]  # inside the base
    with pytest.raises(ValueError):
        ctl.move_xyz((200.0, 0.0, -50.0), 5.0)  # below the table
    json.dumps(ctl.snapshot(), default=_jsonable)


def test_suction_cup_pump_and_pick_place(ctl):
    ctl.r.serial.ser.trip_z = 14.0  # the switch trips when the cup reaches firmware z 14
    ctl.suction(True)
    wait_idle(ctl)
    assert ctl.r.serial.ser.pump and "Pump on" in ctl.status
    ctl.suction(False)
    wait_idle(ctl)
    assert not ctl.r.serial.ser.pump
    ctl.r.move_to((200.0, 0.0, 40.0))
    start = ctl.r.get_position()
    ctl.cup_touch("pick", 60.0)
    wait_idle(ctl)
    assert ctl.status.startswith("Pick: touched at z"), ctl.status
    assert ctl.r.serial.ser.pump and np.allclose(ctl.r.get_position(), start, atol=0.5)
    ctl.cup_touch("place", 60.0)
    wait_idle(ctl)
    assert ctl.status.startswith("Place: touched"), ctl.status
    assert not ctl.r.serial.ser.pump
    ctl.cup_touch("touch", 5.0)  # nothing within 5 mm
    wait_idle(ctl)
    assert "touched nothing" in ctl.status
    with pytest.raises(ValueError):
        ctl.cup_touch("pick", 0.0)


def test_workspace_marks_exactly_the_positions_moves_allow(ctl):
    ws = ctl.workspace(step=6.0)
    assert ws["rows"] and ws["yaw"][0] < 0 < ws["yaw"][1]
    assert ctl.workspace(step=6.0) is ws  # computed once per connection
    z, ivs = max(ws["rows"], key=lambda row: sum(b - a for a, b in row[1]))
    ra, rb = ivs[0]
    inside = ctl.preview_xyz(((ra + rb) / 2, 0.0, z), None)
    assert inside["ok"], inside["reason"]
    assert not ctl.preview_xyz((rb + 9.0, 0.0, z), None)["ok"] or len(ivs) > 1
    json.dumps(ws)



def test_job_runs_pick_carry_place_at_full_speed(ctl):
    from ccit_uarm.vision.sheet_map import SheetMap
    m = SheetMap(angle_deg=0.0)  # a mapped sheet: A1 at (200, -100), rows +x, columns +y, 50 mm apart
    m.confirm("A1", (200.0, -100.0))
    m.confirm("D5", (350.0, 100.0))
    m.save(ctl.sheet_file)
    ctl.r.serial.ser.trip_z = 35.0  # firmware z: the switch trips a little above the table everywhere
    job = [{"op": "target", "label": "B2", "z": 60}, {"op": "pick", "depth": 80}, {"op": "z", "z": 120},
           {"op": "target", "label": "B4", "z": None}, {"op": "place", "depth": 120}, {"op": "home"}]
    plan = ctl.plan_job(job)
    assert [p["error"] for p in plan] == [None] * 6, plan
    assert np.allclose(plan[3]["end"], (250.0, 50.0, 120.0))  # B4, Z unchanged from the lift
    ctl.save_job("swap", job)
    assert "swap" in ctl.jobs
    ctl.run_job(job, "swap")
    wait_idle(ctl)
    assert ctl.status.startswith("Job 'swap': all 6 steps done"), ctl.status
    assert not ctl.r.serial.ser.pump
    bad = ctl.plan_job([{"op": "target", "label": "B2", "z": 400}])
    assert bad[0]["error"]
    with pytest.raises(ValueError, match="step 1"):
        ctl.run_job([{"op": "target", "label": "B2", "z": 400}])
    ctl.delete_job("swap")
    assert "swap" not in ctl.jobs


def test_calibration_routine_measures_every_reachable_target(ctl):
    from ccit_uarm.positions import Position
    ctl.positions["test_centered"] = Position(0.0, 100.0, 5.0, 0.0)
    ctl.camera.connect()
    for _ in range(100):
        if ctl.camera.cam is not None:
            break
        time.sleep(0.05)
    ctl.calibrate_targets()
    for _ in range(3000):  # mapping + 20 finds on the simulated camera
        if ctl.busy_label is None:
            break
        time.sleep(0.1)
    assert ctl.status.startswith("Calibration done"), ctl.status
    cal = ctl.calibration
    assert cal["targets"] and sum(v["reachable"] for v in cal["targets"].values()) >= 12
    truth = ctl._sim.targets()
    for lab, v in cal["targets"].items():
        if v["reachable"]:
            assert np.linalg.norm(np.asarray(v["table_xy"]) - truth[lab]) < 0.6, lab
    assert ctl.calibration_file.exists()



def test_limit_retest_from_the_ui_then_merge_and_replace(ctl):
    from ccit_uarm.hw.limits import JointEnvelope, Row
    old = JointEnvelope(base=(-80.0, 80.0), lower_at_upper=[Row(15.0, 60.0, 120.0, "stall", "firmware"),
                                                          Row(60.0, 80.0, 110.0, "stall", "firmware")],
                        upper_at_lower=[Row(100.0, 1.0, 60.0, "firmware", "table")])
    old.save(ctl.limits_file)
    ctl.measure_limits(False, [60.0], [], speed=4.0)
    for _ in range(1200):
        if ctl.busy_label is None:
            break
        time.sleep(0.1)
    assert ctl.status.startswith("Limits measured"), ctl.status
    run = ctl.limit_run
    assert run["complete"] and len(run["result"]["shoulder_by_elbow"]) == 1 and run["log"]
    new_row = run["result"]["shoulder_by_elbow"][0]
    assert new_row["lo"] > 75.0  # the demo stop: shoulder >= 78 with the elbow past 50
    ctl.install_limits("merge")
    env = JointEnvelope.load(ctl.limits_file)
    ats = [r.at for r in env.lower_at_upper]
    assert len(ats) == 2 and 15.0 in ats  # the 15 deg row kept, the 60 deg row replaced
    assert env.base == (-80.0, 80.0) and len(env.upper_at_lower) == 1
    assert ctl.r.envelope is not None and list(ctl.limits_file.parent.glob("joint_limits_backup_*.yaml"))
    ctl.install_limits("replace")
    env = JointEnvelope.load(ctl.limits_file)
    assert len(env.lower_at_upper) == 1 and env.base is None and not env.upper_at_lower
    with pytest.raises(ValueError):
        ctl.measure_limits(False, [], [])


def test_searches_go_at_the_set_speed_until_near_then_gently(ctl, tmp_path, monkeypatch):
    from ccit_uarm.web import controller as c

    monkeypatch.setattr(c, "SETTINGS_FILE", tmp_path / "web_settings.yaml")
    ctl.set_motion("fast")
    sent = []
    cmd = ctl.r.serial.command
    ctl.r.serial.command = lambda line, **kw: (sent.append(line), cmd(line, **kw))[1]
    ctl._search_motion("coarse")
    assert ctl.r.max_speed == 120.0 and not sent  # already Fast: nothing re-sent
    ctl._search_motion("fine")
    assert ctl.r.joint_accel == 30.0 and ctl.r.max_speed == 50.0
    ctl._start("Find X", ctl._gently(lambda: "ok"))  # a search always ends back on the chosen speed
    wait_idle(ctl)
    assert ctl.r.joint_accel == 140.0 and ctl.r.max_speed == 120.0
    assert [l for l in sent if l.startswith("M201")] == ["M201 X30 Y30 Z30", "M201 X140 Y140 Z140"]
    assert not [l for l in sent if l.startswith("M204")]  # nothing written to the arm's EEPROM


def test_job_steps_can_have_their_own_speed(ctl, tmp_path, monkeypatch):
    from ccit_uarm.jobs import clean, describe
    from ccit_uarm.web import controller as c

    monkeypatch.setattr(c, "SETTINGS_FILE", tmp_path / "web_settings.yaml")
    ctl.set_motion("fast")
    st = clean({"op": "xyz", "x": 230, "y": 20, "z": 100, "speed": "gentle"})
    assert st["speed"] == "gentle" and describe(st).endswith("Gentle speed")
    with pytest.raises(ValueError):
        clean({"op": "wait", "seconds": 1, "speed": "fast"})
    with pytest.raises(ValueError):
        clean({"op": "home", "speed": "warp"})
    seen = []
    go = ctl.r.move_joints_together
    monkeypatch.setattr(ctl.r, "move_joints_together", lambda q, **kw: (seen.append(ctl.r.max_speed), go(q, **kw))[1])
    ctl.run_job([st, {"op": "xyz", "x": 220, "y": 0, "z": 110}])
    wait_idle(ctl)
    assert ctl.status.startswith("Job: all 2 steps done"), ctl.status
    assert seen == [50.0, 120.0]  # Gentle for the first step, the Settings speed (Fast) for the second
    assert ctl.r.max_speed == 120.0


def test_job_waits_for_a_go_then_continues(ctl):
    job = [{"op": "xyz", "x": 230, "y": 20, "z": 100}, {"op": "gate", "message": "vial ready?"},
           {"op": "xyz", "x": 220, "y": 0, "z": 110}]
    assert ctl.plan_job(job)[1] == {"desc": "Wait for go: vial ready?", "error": None, "end": pytest.approx(ctl.plan_job(job)[0]["end"])}
    with pytest.raises(ValueError, match="no job is waiting"):
        ctl.continue_job()
    ctl.run_job(job)
    for _ in range(200):
        if ctl.job_waiting:
            break
        time.sleep(0.02)
    assert ctl.job_waiting["step"] == 2 and ctl.job_waiting["message"] == "vial ready?"
    time.sleep(0.3)
    assert ctl.busy_label and ctl.job_waiting  # still holding
    assert ctl.continue_job() == {"released": 2}
    wait_idle(ctl)
    assert ctl.status.startswith("Job: all 3 steps done"), ctl.status
    assert np.allclose(ctl.r.get_position(), (220, 0, 110), atol=0.5)
    # Stop while waiting
    ctl.run_job(job)
    for _ in range(200):
        if ctl.job_waiting:
            break
        time.sleep(0.02)
    ctl.stop_job()
    wait_idle(ctl)
    assert "stopped while waiting for a go at step 2" in ctl.status and ctl.job_waiting is None


def test_jog_nudges_one_joint_or_the_cup_along_an_axis(ctl):
    ctl.r.move_to((220.0, 0.0, 100.0))
    q0 = ctl.r.commanded_joints()
    ctl.jog("joint", 0, 5.0)
    wait_idle(ctl)
    q1 = ctl.r.commanded_joints()
    assert ctl.status.startswith("Jog: base"), ctl.status
    assert q1[0] == pytest.approx(q0[0] + 5.0, abs=0.05) and np.allclose(q1[1:], q0[1:], atol=0.05)
    p0 = ctl.r.get_position()
    ctl.jog("xyz", 2, -10.0)
    wait_idle(ctl)
    assert np.allclose(ctl.r.get_position(), p0 + [0, 0, -10.0], atol=0.2), ctl.status
    ctl.jog("joint", 3, 10.0)
    wait_idle(ctl)
    assert ctl.r._wrist == pytest.approx(10.0)
    ctl.jog("xyz", 2, -50.0)  # far below what the limits allow here
    for _ in range(4):
        wait_idle(ctl)
        ctl.jog("xyz", 2, -50.0)
    wait_idle(ctl)
    assert ctl.status_kind == "error" and "can't jog Z" in ctl.status
    with pytest.raises(ValueError):
        ctl.jog("joint", 7, 1.0)


def test_a_lost_usb_connection_lets_go_and_offers_reconnect(ctl):
    import serial

    def gone(*a, **k):
        raise serial.SerialException("write failed: [Errno 6] Device not configured")

    ctl.r.serial.command = gone
    snap = ctl.snapshot()  # the poll that finds the port dead
    assert ctl.r is None and not snap.get("connected") and "USB connection dropped" in ctl.connect_error
    json.dumps(ctl.snapshot(), default=_jsonable)  # later polls are fine
    ctl.connect()
    wait_idle(ctl)
    assert ctl.r is not None and ctl.connect_error is None


def test_an_earlier_limit_test_can_be_reviewed_and_installed(ctl):
    from ccit_uarm.hw.limits import JointEnvelope, Row

    ctl.limit_out_dir.mkdir(exist_ok=True)
    env = JointEnvelope(base=None, lower_at_upper=[Row(20.0, 29.0, 128.0, "table", "firmware")], upper_at_lower=[],
                        meta={"complete": True})
    env.save(ctl.limit_out_dir / "joint_limits_20261210_1559.yaml")
    tests = ctl.saved_limit_tests()
    assert tests == [{"file": "joint_limits_20261210_1559.yaml", "complete": True, "rows": 1, "base": False}]
    ctl.review_limit_test(tests[0]["file"])
    assert ctl.limit_run["started"] == "2026-12-10 15:59" and ctl.limit_run["result"]["shoulder_by_elbow"]
    ctl.install_limits("merge")
    assert [r.at for r in JointEnvelope.load(ctl.limits_file).lower_at_upper] == [20.0]
    with pytest.raises(ValueError):
        ctl.review_limit_test("../config/robot.yaml")


def test_jobs_move_all_joints_together_or_one_at_a_time(ctl, tmp_path):
    from ccit_uarm.jobs import load_jobs, save_jobs

    job = [{"op": "xyz", "x": 230, "y": 40, "z": 100}, {"op": "home"}]
    counts = {}
    for together in (True, False):
        before = (len([l for l in ctl.r.serial.ser.sent if " G0 " in f" {l} "]),
                  len([l for l in ctl.r.serial.ser.sent if "G2202" in l]))
        ctl.run_job(job, together=together)
        wait_idle(ctl)
        assert ctl.status.startswith("Job: all 2 steps done"), ctl.status
        counts[together] = (len([l for l in ctl.r.serial.ser.sent if " G0 " in f" {l} "]) - before[0],
                            len([l for l in ctl.r.serial.ser.sent if "G2202" in l]) - before[1])
    assert counts[True][0] >= 2 and counts[True][1] <= 1   # one straight line per move (+ the wrist)
    assert counts[False][0] == 0 and counts[False][1] >= 4  # joint moves only
    ctl.save_job("slow", job, together=False)
    assert ctl.jobs["slow"] == {"together": False, "steps": job}
    # an older jobs file (just the steps) still loads, as together
    f = tmp_path / "old_jobs.yaml"
    f.write_text("old:\n- op: home\n")
    assert load_jobs(f) == {"old": {"together": True, "steps": [{"op": "home"}]}}
    save_jobs(ctl.jobs, f)
    assert load_jobs(f)["slow"]["together"] is False


def test_job_steps_accept_taught_target_names(ctl):
    from ccit_uarm.jobs import clean

    assert clean({"op": "target", "label": "c4", "z": 60})["label"] == "C4"
    assert clean({"op": "target", "label": "Rack in", "z": None})["label"] == "Rack in"
    with pytest.raises(ValueError):
        clean({"op": "target", "label": "no/slashes", "z": 1})
    from ccit_uarm.vision.custom_targets import CustomTarget
    ctl.book.targets["S1"] = CustomTarget("S1", [230.0, 20.0], 80.0, "S1.png")
    plan = ctl.plan_job([{"op": "target", "label": "S1", "z": 90}])
    assert plan[0]["end"] == pytest.approx([230.0, 20.0, 90.0]) or "camera" in (plan[0]["error"] or "")


def test_job_sends_the_camera_over_a_target_or_a_point(ctl):
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from test_target_finder import camera_centre

    ctl.camera.connect()
    for _ in range(100):
        if ctl.camera.cam is not None:
            break
        time.sleep(0.05)
    from ccit_uarm.vision.sim import SimView
    sv = SimView()  # what the fake camera shows
    c3 = sv.targets()["C3"]
    job = [{"op": "camera_xy", "x": float(c3[0]) + 8.0, "y": float(c3[1]) - 5.0, "z": 80.0},
           {"op": "camera", "label": "C3", "speed": "normal"}]
    plan = ctl.plan_job(job)
    assert [p["error"] for p in plan] == [None, None], plan
    ctl.run_job(job)
    for _ in range(3000):  # the camera step maps the sheet first (it hasn't been yet)
        if ctl.busy_label is None:
            break
        time.sleep(0.1)
    assert ctl.status.startswith("Job: all 2 steps done"), ctl.status
    assert np.linalg.norm(camera_centre(sv, ctl.r.get_position()) - c3) < 0.3

    # A set height: found at the search height, then the cup straight up to Z 120, camera still over C3.
    job = [{"op": "camera_xy", "x": float(c3[0]) - 6.0, "y": float(c3[1]) + 4.0, "z": 80.0},
           {"op": "camera", "label": "C3", "z": 120}]
    plan = ctl.plan_job(job)
    assert plan[1]["error"] is None and plan[1]["desc"] == "Camera over C3 (cup at Z 120)"
    assert plan[1]["end"][2] == pytest.approx(120.0)
    zs = []
    for name in ("move_to", "move_joints_together", "move_joints"):
        go = getattr(ctl.r, name)
        setattr(ctl.r, name, lambda *a, _go=go, **kw: (_go(*a, **kw), zs.append(float(ctl.r.get_position()[2])))[0])
    ctl.run_job(job)
    wait_idle(ctl)
    assert ctl.status.startswith("Job: all 2 steps done"), ctl.status
    assert min(zs[1:]) >= 120.0 - 0.6, zs  # after the first step (at Z 80): never below the set Z while searching
    pos = ctl.r.get_position()
    assert pos[2] == pytest.approx(120.0, abs=0.6)
    assert np.linalg.norm(camera_centre(sv, pos) - c3) < 0.5


def test_job_loops_repeat_steps_n_times(ctl):
    from ccit_uarm.jobs import clean, unroll

    a, b = {"op": "xyz", "x": 230, "y": 20, "z": 100}, {"op": "xyz", "x": 220, "y": -10, "z": 110}
    job = [{"op": "repeat", "times": 3}, a, {"op": "repeat", "times": 2}, b, {"op": "end"}, {"op": "end"},
           {"op": "home"}]
    order = unroll([clean(s) for s in job])
    assert [i for i, _s, _l in order] == [1, 3, 3, 1, 3, 3, 1, 3, 3, 6]
    assert order[4][2] == ((2, 3), (1, 2))  # 2nd outer pass, 1st inner
    plan = ctl.plan_job(job)
    assert [p["error"] for p in plan] == [None] * 7 and plan[0]["desc"] == "Repeat 3 times:"
    moves = []
    go = ctl.r.move_joints_together
    ctl.r.move_joints_together = lambda q, **kw: (moves.append(1), go(q, **kw))[1]
    ctl.run_job(job)
    wait_idle(ctl)
    assert ctl.status.startswith("Job: all 7 steps done (10 with the loops)"), ctl.status
    assert len(moves) >= 9  # 3 x a + 6 x b (+ home)
    bad = ctl.plan_job([{"op": "repeat", "times": 2}, a])
    assert "no 'End of repeat'" in bad[0]["error"]
    with pytest.raises(ValueError, match="End of repeat"):
        ctl.run_job([a, {"op": "end"}])


def test_claw_tool_shifts_positions_and_runs_claw_steps(ctl):
    from ccit_uarm.robot.hw_robot import HOME

    ctl.run_job([{"op": "home"}])
    wait_idle(ctl)
    cup = ctl.r.get_position()
    with pytest.raises(ValueError, match="needs the claw"):
        ctl.claw(True)
    ctl.set_tool("gripper")
    assert ctl.tool == "gripper" and ctl.sheet_file.name.endswith("_claw.yaml")
    dz = ctl.r.tool_dz
    assert dz == pytest.approx(-15.5)
    assert ctl.r.get_position()[2] == pytest.approx(cup[2] + dz, abs=0.05)  # the same pose: its tip is lower
    with pytest.raises(ValueError, match="needs the suction cup"):
        ctl.suction(True)

    job = [{"op": "xyz", "x": 220, "y": 10, "z": 80}, {"op": "wrist", "angle": 30},
           {"op": "grip", "z": 30}, {"op": "z", "z": 120}, {"op": "xyz", "x": 200, "y": -40, "z": 120},
           {"op": "release", "z": 35}, {"op": "claw", "closed": False}, {"op": "home"}]
    plan = ctl.plan_job(job)
    assert [p["error"] for p in plan] == [None] * len(job), plan
    assert plan[2]["desc"].startswith("Claw pick") and plan[2]["end"][2] == pytest.approx(80.0)
    bad = ctl.plan_job([{"op": "z", "z": 50}, {"op": "grip", "z": 60}, {"op": "pick", "depth": 20}])
    assert "isn't below" in bad[1]["error"] and "needs the suction cup" in bad[2]["error"]
    sent = ctl.r.serial.ser.sent
    n = len(sent)
    ctl.run_job(job)
    wait_idle(ctl, 60)
    assert ctl.status.startswith("Job: all 8 steps done"), ctl.status
    g = [ln.split(" ", 1)[1] for ln in sent[n:] if " M2232" in ln]
    assert g == ["M2232 V0", "M2232 V1", "M2232 V0", "M2232 V0"]  # open, close (grip); open (release); open
    assert ctl.r.get_position() == pytest.approx(np.array(HOME) + [0, 0, dz], abs=0.6)  # home: the same pose
    assert ctl.claw_state["closed"] is False

    ctl.r.move_to((200, 0, 0.8 + 1.0))  # the fingertips 1.8 mm up by the config's guess: say they touch the table
    ctl.claw_on_table()
    assert ctl.r.get_position()[2] == pytest.approx(0.0, abs=0.05)
    assert ctl.settings["claw_dz"] == pytest.approx(dz - 1.8, abs=0.05)
    ctl.set_tool("suction")
    assert ctl.r.tool_dz == 0.0 and ctl.r.get_position()[2] == pytest.approx(1.8 - dz, abs=0.1)


def test_home_goes_gently_and_recovers_lost_steps(ctl):
    ctl.set_tool("gripper")
    assert ctl.r.joint_accel == pytest.approx(140.0 * 0.6)  # the claw's softer ramps (Fast x 0.6)
    ser = ctl.r.serial.ser
    speeds, state = [], {"after": 0}
    go = ctl.r.move_to

    def move(p, **kw):
        speeds.append(ctl.r.default_speed)
        go(p, **kw)
        state["after"] += 1
    ctl.r.move_to = move
    real = ctl.r.get_joints

    def skipped():  # the check after the first move: the elbow 8 deg off, as if it lost steps
        q = real()
        if state["after"] == 1:
            state["after"] = 99
            q = q.copy()
            q[2] += 8.0
        return q
    ctl.r.get_joints = skipped
    ctl.home()
    wait_idle(ctl)
    assert ctl.status.startswith("Home: done (it was 8 deg off"), ctl.status
    assert speeds == [50.0, 50.0] and ctl.r.default_speed == 120.0  # gentle, then back to the setting
    assert any(" M17" in ln for ln in ser.sent)


def test_job_finds_the_nearest_lid_of_a_colour_and_grabs_it(ctl):
    """Camera over a reference target, onto the nearest lid of the colour, the claw over it, grip (user,
    2026-12-11: the camera now looks where the claw grips, so the fake camera sits on the claw's axis)."""
    from ccit_uarm.vision.sim import SimView

    ctl.set_tool("gripper")
    ctl.camera.connect()
    for _ in range(100):
        if ctl.camera.cam is not None:
            break
        time.sleep(0.05)
    sv = SimView(cam_radial=0.0, cam_tangential=0.0)
    t = sv.targets()
    red, far_red, blue = t["C3"] + [25.0, 25.0], t["C3"] + [-25.0, -75.0], t["C3"] + [-25.0, 25.0]
    sv.lids = [(*red, 20.0, 42.0, (40, 40, 200)), (*far_red, 20.0, 42.0, (40, 40, 200)),
               (*blue, 20.0, 42.0, (190, 90, 30))]
    ctl._sim = sv
    job = [{"op": "vial", "near": "C3", "color": "red", "grip_z": 37, "grab": True}]
    plan = ctl.plan_job(job)
    assert plan[0]["error"] is None and plan[0]["desc"] == "Nearest red lid to C3: claw over it, grip at Z 37"
    sent = ctl.r.serial.ser.sent
    n = len(sent)
    ctl.run_job(job)
    wait_idle(ctl, 120)
    assert ctl.status.startswith("Job: all 1 steps done"), ctl.status
    pos = ctl.r.get_position()
    assert np.linalg.norm(pos[:2] - red) < 1.0, (pos, red)  # the nearer red lid, not the far one or the blue
    assert [ln.split(" ", 1)[1] for ln in sent[n:] if " M2232" in ln] == ["M2232 V0", "M2232 V1"]
    assert ctl.claw_state["closed"] is True

    ctl.run_job([{"op": "vial", "near": "C3", "color": "yellow", "grip_z": 37, "grab": False}])
    wait_idle(ctl, 120)
    assert "no yellow lid within 80 mm of C3" in ctl.status, ctl.status
    bad = ctl.plan_job([{"op": "vial", "near": "C3", "color": "green", "grip_z": 37}])
    assert "lid colour" in bad[0]["error"]


def test_lid_finder_takes_discs_not_tape(monkeypatch):
    from ccit_uarm.vision import vial_lids as _vl
    monkeypatch.setattr(_vl, "LEARNER", None)
    import cv2

    from ccit_uarm.vision.vial_lids import find_lids

    img = np.full((240, 320, 3), 200, np.uint8)
    cv2.circle(img, (80, 120), 20, (190, 90, 30), -1)          # a blue lid, 20 mm at 2 px/mm
    cv2.rectangle(img, (180, 90), (240, 150), (190, 90, 30), -1)  # blue painter's tape
    cv2.circle(img, (290, 40), 4, (190, 90, 30), -1)            # a blue speck
    lids = find_lids(img, "blue", 2.0)
    assert len(lids) == 1 and abs(lids[0].u - 80) < 1 and abs(lids[0].v - 120) < 1
    assert find_lids(img, "red", 2.0) == []


def test_teaching_a_lid_colour_from_a_click(tmp_path, monkeypatch):
    from ccit_uarm.vision import vial_lids as _vl
    monkeypatch.setattr(_vl, "LEARNER", None)
    import cv2

    from ccit_uarm.vision import vial_lids

    f, d = tmp_path / "lids.yaml", tmp_path / "samples"
    img = np.full((240, 320, 3), (60, 140, 60), np.uint8)       # a green mat
    orange_red = (20, 110, 215)                                 # hue ~14: past the guessed red (0-10)
    for c in ((70, 80), (170, 150), (260, 70)):
        cv2.circle(img, c, 18, orange_red, -1)
    import ccit_uarm.vision.vial_lids as vl
    old = vl.LID_FILE
    vl.LID_FILE, vl.SAMPLE_DIR = f, d
    try:
        assert vial_lids.find_lids(img, "red", 1.8) == []
        info = vial_lids.train(img, 70.0, 80.0, "red", 1.8)
        assert info["clicks"] == 1 and abs(info["diameter_mm"] - 20.0) < 1.5
        lids = vial_lids.find_lids(img, "red", 1.8)
        assert len(lids) == 3
        assert vial_lids.find_lids(img, "yellow", 1.8) == []
        with pytest.raises(ValueError, match="background"):
            vial_lids.train(img, 110.0, 200.0, "grey", 1.8)     # the mat itself
        s = {c["color"]: c for c in vial_lids.summary()}
        assert s["red"]["taught"] and not s["blue"]["taught"]
        vial_lids.forget("red")
        assert vial_lids.find_lids(img, "red", 1.8) == []
    finally:
        vl.LID_FILE = old


def test_targets_tab_teaches_a_lid_colour_by_clicking_it(ctl):
    from ccit_uarm.vision.sim import SimView
    from ccit_uarm.vision import vial_lids

    ctl.camera.connect()
    for _ in range(100):
        if ctl.camera.cam is not None:
            break
        time.sleep(0.05)
    sv = SimView()
    t = sv.targets()
    teal = (110, 120, 20)  # a dark teal lid: none of the guessed colours
    lid = t["C3"] + [25.0, 25.0]
    sv.lids = [(*lid, 20.0, 42.0, teal)]
    ctl._sim = sv
    ctl.run_job([{"op": "camera_xy", "x": float(lid[0]), "y": float(lid[1]), "z": 100.0}])
    wait_idle(ctl)
    tool = ctl.r.frame.from_firmware(ctl.r.serial.ser.pos)  # the fake camera's pose
    u, v = sv.project(tool - [0, 0, 42.0], lid)  # the lid top is 42 mm nearer the camera than the table
    ctl.lid_test("blue", 42.0)
    wait_idle(ctl)
    assert ctl.status.startswith("No blue lids"), ctl.status
    ctl.lid_train("blue", float(u), float(v), 42.0)
    wait_idle(ctl)
    assert ctl.status.startswith("Taught blue from that lid"), ctl.status
    assert "Now 1 blue lid in view" in ctl.status
    ctl.lid_test("blue", 42.0)
    wait_idle(ctl)
    assert ctl.status.startswith("1 blue lid found (20 mm"), ctl.status
    assert ctl.vision["marks"] and "r" in ctl.vision["marks"][0]
    assert [c for c in ctl.snapshot()["lids"] if c["color"] == "blue"][0]["clicks"] == 1


def test_real_frame_grey_cap_is_found_and_taught(tmp_path, monkeypatch):
    """The user's frame (2026-12-14): an aluminium cap with a grey septum on the sheet, across the paper's grey
    shadow band. As a colour blob it ran into the band; as a circle it's found, and the sheet's rings aren't."""
    import cv2

    from ccit_uarm.vision import vial_lids

    monkeypatch.setattr(vial_lids, "LID_FILE", tmp_path / "lids.yaml")
    monkeypatch.setattr(vial_lids, "SAMPLE_DIR", tmp_path / "samples")
    monkeypatch.setattr(vial_lids, "LEARNER", None)
    img = cv2.imread(str(Path(__file__).parent / "data" / "real_grey_cap.jpg"))
    s = 2.6  # px / mm at the lid tops (camera ~96 mm above them)
    lids = vial_lids.find_lids(img, "grey", s)
    assert len(lids) == 1 and np.hypot(lids[0].u - 142, lids[0].v - 105) < 3 and 20 < lids[0].diam_px / s < 30
    for c in ("white", "blue"):
        assert vial_lids.find_lids(img, c, s) == []  # the printed rings aren't lids
    info = vial_lids.train(img, 140.0, 102.0, "grey", s)  # a click on the septum teaches the whole cap
    assert 22 < info["diameter_mm"] < 28
    lids = vial_lids.find_lids(img, "grey", s)
    assert len(lids) == 1 and np.hypot(lids[0].u - 142, lids[0].v - 103) < 4
    assert vial_lids.find_lids(img, "white", s) == []


def test_vial_step_keeps_the_lid_when_its_colour_and_place_change_on_the_way(ctl, monkeypatch):
    """User, 2026-12-14: the arm kept losing sight of lids while moving to them (auto exposure turned a grey cap
    white over the dark mat, and the first move landed well off). Here, once the lid is chosen, it turns white
    and shifts 10 mm: the step follows its picture and still ends with the claw over it."""
    from ccit_uarm.robot.target_finder import TargetFinder
    from ccit_uarm.vision.sim import SimView

    ctl.set_tool("gripper")
    ctl.camera.connect()
    for _ in range(100):
        if ctl.camera.cam is not None:
            break
        time.sleep(0.05)
    sv = SimView(cam_radial=0.0, cam_tangential=0.0)
    t = sv.targets()
    lid = t["C3"] + [25.0, 25.0]
    sv.lids = [(*lid, 20.0, 42.0, (40, 40, 200))]
    ctl._sim = sv
    moved = lid + [6.0, -8.0]
    first = {"done": False}
    patch = TargetFinder._lid_patch

    def chosen(bgr, px, diam):
        if not first["done"]:
            first["done"] = True
            sv.lids = [(*moved, 20.0, 42.0, (235, 235, 235))]  # white now, and not where it was
        return patch(bgr, px, diam)
    monkeypatch.setattr(TargetFinder, "_lid_patch", staticmethod(chosen))
    ctl.run_job([{"op": "vial", "near": "C3", "color": "red", "grip_z": 37, "grab": False}])
    wait_idle(ctl, 120)
    assert ctl.status.startswith("Job: all 1 steps done"), ctl.status
    assert np.linalg.norm(ctl.r.get_position()[:2] - moved) < 1.0


def _sweep_setup(ctl, sv, points, z=100.0, name="bench"):
    """Save positions over table points `points` (camera z) and a path through them."""
    from ccit_uarm import positions

    steps = []
    for i, (x, y) in enumerate(points):
        q = ctl.joints_for_xyz((x, y, z))
        ctl.positions[f"sw{i}"] = positions.Position(float(q[0]), float(q[1]), float(q[2]), 0.0)
        steps.append(positions.Step(f"sw{i}", 1.0))
    ctl.paths[name] = steps
    ctl.camera.connect()
    for _ in range(100):
        if ctl.camera.cam is not None:
            break
        time.sleep(0.05)
    ctl._sim = sv


def test_sweep_finds_a_moved_taught_mark_and_updates_it(ctl):
    """User, 2026-12-14: sweep a path set by the user, looking, to find targets that aren't where expected."""
    from ccit_uarm.vision.sim import SimView

    sv = SimView()
    t = sv.targets()
    mark = t["B4"] + [25.0, -25.0]
    sv.lids = [(*mark, 18.0, 1.0, (20, 20, 20))]  # a black dot on the table: the "tape mark" (unlike any ring)
    _sweep_setup(ctl, sv, [(t["D2"][0], t["D2"][1]), (t["B2"][0], t["B2"][1]), (t["B5"][0], t["B5"][1])])
    ctl.run_job([{"op": "camera", "label": "C3"}, {"op": "camera_xy", "x": float(mark[0]), "y": float(mark[1]), "z": 80}])
    wait_idle(ctl, 120)  # the camera calibrated (sheet mapped), and over the mark
    ctl.teach_custom("Dot")
    wait_idle(ctl)
    assert ctl.status.startswith("Taught Dot"), ctl.status
    ctl.book.relocate("Dot", ctl.book.get("Dot").xy + np.array([0.0, 70.0]))  # it "moved": the book is wrong now
    ctl.run_job([{"op": "camera", "label": "Dot"}])
    wait_idle(ctl, 60)
    assert "can't see Dot" in ctl.status
    job = [{"op": "sweep", "path": "bench", "label": "Dot"}]
    plan = ctl.plan_job(job)
    assert plan[0]["error"] is None and plan[0]["desc"] == "Sweep 'bench' for Dot: camera over it"
    ctl.run_job(job)
    wait_idle(ctl, 120)
    assert ctl.status.startswith("Job: all 1 steps done"), ctl.status
    tool = ctl.r.frame.from_firmware(ctl.r.serial.ser.pos)
    assert np.linalg.norm(np.array(sv.project(tool - [0, 0, 1.0], mark)) - [159.5, 119.5]) < 2.0  # centred
    assert np.linalg.norm(np.asarray(ctl.book.get("Dot").xy) - mark) < 4.0  # the book follows the mark
    ctl.run_job([{"op": "camera", "label": "Dot"}])  # found where it is now
    wait_idle(ctl, 60)
    assert ctl.status.startswith("Job: all 1 steps done"), ctl.status


def test_sweep_for_a_lid_and_for_an_unmapped_sheet(ctl):
    from ccit_uarm.vision.sim import SimView

    ctl.set_tool("gripper")
    sv = SimView(cam_radial=0.0, cam_tangential=0.0)
    t = sv.targets()
    _sweep_setup(ctl, sv, [(170.0, -120.0), (170.0, 140.0)], z=110.0, name="side")  # off the sheet's middle
    # The sheet isn't mapped yet: the sweep goes until it sees rings, then finds C3 from there.
    ctl.run_job([{"op": "sweep", "path": "side", "label": "C3"}])
    wait_idle(ctl, 240)
    assert ctl.status.startswith("Job: all 1 steps done"), ctl.status
    lid = t["A4"] + [25.0, 25.0]
    sv.lids = [(*lid, 20.0, 42.0, (40, 40, 200))]
    ctl.run_job([{"op": "sweep", "path": "side", "color": "red", "grip_z": 37, "grab": True}])
    wait_idle(ctl, 240)
    assert ctl.status.startswith("Job: all 1 steps done"), ctl.status
    assert np.linalg.norm(ctl.r.get_position()[:2] - lid) < 1.0 and ctl.claw_state["closed"] is True
    ctl.run_job([{"op": "sweep", "path": "side", "color": "yellow", "grip_z": 37, "grab": False}])
    wait_idle(ctl, 240)
    assert "didn't see a yellow lid anywhere along the path 'side'" in ctl.status, ctl.status


def test_look_for_a_lid_colour_at_a_target_the_vial_hides(ctl):
    """User, 2026-12-14: in the final design vials stand right on taught targets, so the target can't be seen:
    go to its saved spot and find the vial there by its lid's colour."""
    from ccit_uarm.vision.sim import SimView

    ctl.set_tool("gripper")
    sv = SimView(cam_radial=0.0, cam_tangential=0.0)
    t = sv.targets()
    _sweep_setup(ctl, sv, [(200.0, 0.0)], name="unused")
    ctl.run_job([{"op": "camera", "label": "C3"}])  # calibrates the camera; C3 stands in for a taught mark
    wait_idle(ctl, 120)
    ctl.teach_custom("Rack 1")
    wait_idle(ctl)
    spot = np.asarray(ctl.book.get("Rack 1").xy)
    on = spot + [4.0, -3.0]  # the vial stands on it, a little off centre, hiding the mark
    sv.lids = [(*on, 22.0, 42.0, (40, 40, 200)), (*(spot + [0.0, 45.0]), 22.0, 42.0, (40, 40, 200)),
               (*(spot + [-30.0, 0.0]), 22.0, 42.0, (190, 90, 30))]
    ctl.run_job([{"op": "home"}])
    wait_idle(ctl)
    job = [{"op": "lidat", "at": "Rack 1", "color": "red", "grip_z": 37, "grab": True}]
    plan = ctl.plan_job(job)
    assert plan[0]["error"] is None and plan[0]["desc"] == "Look for a red lid at Rack 1: claw over it, grip at Z 37"
    ctl.run_job(job)
    wait_idle(ctl, 120)
    assert ctl.status.startswith("Job: all 1 steps done"), ctl.status
    assert np.linalg.norm(ctl.r.get_position()[:2] - on) < 1.0  # this vial, not the red one 45 mm away
    assert ctl.claw_state["closed"] is True
    ctl.run_job([{"op": "lidat", "at": "Rack 1", "color": "yellow", "grip_z": 37, "grab": False}])
    wait_idle(ctl, 120)
    assert "no yellow lid within 30 mm of Rack 1" in ctl.status, ctl.status


def test_place_a_held_vial_at_a_saved_target_without_the_camera(ctl, monkeypatch):
    """User, 2026-12-14: the gripped vial blocks the camera, so placing goes by the target's saved position."""
    from ccit_uarm.vision.sim import SimView

    ctl.set_tool("gripper")
    sv = SimView(cam_radial=0.0, cam_tangential=0.0)
    _sweep_setup(ctl, sv, [(200.0, 0.0)], name="unused")
    ctl.run_job([{"op": "camera", "label": "B4"}])
    wait_idle(ctl, 120)
    ctl.teach_custom("Rack 2")
    wait_idle(ctl)
    spot = np.asarray(ctl.book.get("Rack 2").xy)
    ctl.run_job([{"op": "xyz", "x": 200, "y": -60, "z": 90}, {"op": "claw", "closed": True}])
    wait_idle(ctl)

    def blind(*_a, **_k):
        raise AssertionError("the camera was used")
    monkeypatch.setattr(ctl.camera, "fresh_gray", blind)
    monkeypatch.setattr(ctl.camera, "fresh_bgr", blind)
    job = [{"op": "place_at", "at": "Rack 2", "z": 40, "travel_z": 120}]
    plan = ctl.plan_job(job)
    assert plan[0]["error"] is None, plan
    assert plan[0]["desc"] == "Place the vial at Rack 2 (no camera): down to Z 40, open, back up, travelling at Z 120"
    assert plan[0]["end"] == pytest.approx([spot[0], spot[1], 120.0], abs=0.01)
    sent = ctl.r.serial.ser.sent
    n = len(sent)
    ctl.run_job(job)
    wait_idle(ctl, 60)
    assert ctl.status.startswith("Job: all 1 steps done"), ctl.status
    pos = ctl.r.get_position()
    assert np.linalg.norm(pos[:2] - spot) < 0.6 and pos[2] == pytest.approx(120.0, abs=0.6)
    assert [ln.split(" ", 1)[1] for ln in sent[n:] if " M2232" in ln] == ["M2232 V0"]
    assert ctl.claw_state["closed"] is False
    # a travel height under the release height (or out of reach) is raised to the nearest that works (2026-12-16)
    up = ctl.plan_job([{"op": "place_at", "at": "Rack 2", "z": 130, "travel_z": 120}])
    assert up[0]["error"] is None and up[0]["end"][2] > 130.5


def test_look_for_a_lid_at_a_target_then_grab_with_the_claw_turned(ctl):
    """User, 2026-12-14: vials too close together to grip without hitting the others: the second version turns
    the claw to a set wrist angle over the lid before going down."""
    from ccit_uarm.vision.sim import SimView

    ctl.set_tool("gripper")
    sv = SimView(cam_radial=0.0, cam_tangential=0.0)
    _sweep_setup(ctl, sv, [(200.0, 0.0)], name="unused")
    ctl.run_job([{"op": "camera", "label": "C3"}])
    wait_idle(ctl, 120)
    ctl.teach_custom("Rack 1")
    wait_idle(ctl)
    spot = np.asarray(ctl.book.get("Rack 1").xy)
    sv.lids = [(*spot, 22.0, 42.0, (40, 40, 200)), (*(spot + [0.0, 24.0]), 22.0, 42.0, (40, 40, 200))]
    job = [{"op": "lidat", "at": "Rack 1", "color": "red", "grip_z": 37, "grab": True, "wrist": 45}]
    assert ctl.plan_job(job)[0]["desc"] == "Look for a red lid at Rack 1: claw over it, turned to 45°, grip at Z 37"
    sent = ctl.r.serial.ser.sent
    n = len(sent)
    ctl.run_job(job)
    wait_idle(ctl, 120)
    assert ctl.status.startswith("Job: all 1 steps done"), ctl.status
    lines = [ln.split(" ", 1)[1] for ln in sent[n:]]
    w = [i for i, ln in enumerate(lines) if ln.startswith("G2202 N3")]
    close = [i for i, ln in enumerate(lines) if ln == "M2232 V1"]
    assert w and close and w[-1] < close[0]  # turned before going down and closing
    assert float(lines[w[-1]].split("V")[1]) == pytest.approx(45.0 + ctl.r._wrist_center)
    assert np.linalg.norm(ctl.r.get_position()[:2] - spot) < 1.0


def _true_grip(r, d, s, wrist):
    """Where a claw whose centre is `d` (radial, tangential at wrist 0) off the wrist axis has its centre."""
    axis = r.axis_position()
    a = np.arctan2(axis[1], axis[0]) + s * np.deg2rad(wrist)
    return axis[:2] + [d[0] * np.cos(a) - d[1] * np.sin(a), d[0] * np.sin(a) + d[1] * np.cos(a)]


def test_measuring_the_grip_centre_and_turning_the_claw_about_it(ctl):
    """User, 2026-12-14: when the wrist turns, the whole arm repositions so the grabber's centre stays put."""
    from ccit_uarm.web.controller import fit_grip_offset

    d, s = np.array([9.0, -4.0]), -1.0  # the claw's real centre: off the axis (unknown to the app at first)
    ctl.set_tool("gripper")
    ctl.run_job([{"op": "xyz", "x": 210, "y": 30, "z": 40}])
    wait_idle(ctl)
    mark = ctl.r.get_position()[:2] + [3.0, 2.0]
    ctl.grip_cal("start")
    wait_idle(ctl)
    for w in ctl.GRIP_CAL_ANGLES:  # the user jogs the claw's centre over the mark at each angle
        assert ctl.r._wrist == w
        for _ in range(8):
            err = mark - _true_grip(ctl.r, d, s, w)
            ctl.r.move_to(ctl.r.get_position() + [err[0], err[1], 0.0])
        ctl.grip_cal("mark")
        wait_idle(ctl)
    assert ctl.status.startswith("Grip centre measured: 9.8 mm off"), ctl.status
    g = ctl.settings["claw_grip"]
    assert g["sign"] == s and np.allclose(g["offset"], d, atol=0.2)
    assert ctl.r._wrist == 0.0 and np.allclose(ctl.r.grip_offset, d, atol=0.2)

    # Now positions are the grip centre's: turning the claw keeps it in place, with the arm moving.
    before = ctl.r.get_position()
    q0 = ctl.r.get_joints()
    ctl.turn_claw(70)
    wait_idle(ctl)
    assert ctl.status.startswith("Claw turned to 70°"), ctl.status
    assert np.linalg.norm(_true_grip(ctl.r, d, s, 70) - before[:2]) < 0.3
    assert np.max(np.abs(ctl.r.get_joints()[:3] - q0[:3])) > 0.5  # the other joints moved to make up for it
    off, sign, res = fit_grip_offset([((200.0, 0.0), 0.0), ((200.0, 0.0), 30.0)])
    assert res >= 0


def test_turned_claw_lid_grab_keeps_the_centre_over_the_lid(ctl):
    from ccit_uarm.vision.sim import SimView

    d, s = np.array([8.0, 5.0]), 1.0
    ctl.set_tool("gripper")
    ctl.settings = {**ctl.settings, "claw_grip": {"offset": d.tolist(), "sign": s}}
    ctl._apply_tool()
    sv = SimView(cam_radial=d[0], cam_tangential=d[1])  # the camera looks where the claw grips (at wrist 0)
    _sweep_setup(ctl, sv, [(200.0, 0.0)], name="unused")
    ctl.run_job([{"op": "camera", "label": "C3"}])
    wait_idle(ctl, 120)
    ctl.teach_custom("Rack 1")
    wait_idle(ctl)
    spot = np.asarray(ctl.book.get("Rack 1").xy)
    sv.lids = [(*spot, 22.0, 42.0, (40, 40, 200))]
    job = [{"op": "lidat", "at": "Rack 1", "color": "red", "grip_z": 37, "grab": True, "wrist": 50}]
    for _ in range(2):  # the second time starts with the wrist already at 50: the camera work must still hold
        ctl.run_job(job)
        wait_idle(ctl, 120)
        assert ctl.status.startswith("Job: all 1 steps done"), ctl.status
        assert ctl.r._wrist == 50
        assert np.linalg.norm(_true_grip(ctl.r, d, s, 50) - spot) < 1.0
        ctl.run_job([{"op": "claw", "closed": False}, {"op": "z", "z": 100}])
        wait_idle(ctl)


def test_grip_centre_can_be_typed_in_and_is_used(ctl):
    ctl.set_tool("gripper")
    ctl.run_job([{"op": "xyz", "x": 210, "y": 20, "z": 60}])
    wait_idle(ctl)
    ctl.set_grip_centre(6.5, -2.0, -1)
    assert ctl.settings["claw_grip"] == {"offset": [6.5, -2.0], "sign": -1.0}
    assert np.allclose(ctl.r.grip_offset, [6.5, -2.0]) and ctl.r.wrist_sign == -1.0
    before = ctl.r.get_position()
    ctl.turn_claw(40)
    wait_idle(ctl)
    assert np.linalg.norm(_true_grip(ctl.r, np.array([6.5, -2.0]), -1.0, 40) - before[:2]) < 0.3
    with pytest.raises(ValueError, match="-60 to 60"):
        ctl.set_grip_centre(80, 0, 1)
    ctl.set_grip_centre(0, 0, 1)
    assert not ctl.r.grip_offset.any()



def test_lid_learning_colour_model_from_real_frames(tmp_path, monkeypatch):
    """The learned model (lid vs around histograms) finds the real grey cap, and not the sheet's rings."""
    import cv2

    from ccit_uarm.vision import vial_lids
    from ccit_uarm.vision.lid_learning import LidLearner

    img = cv2.imread(str(Path(__file__).parent / "data" / "real_grey_cap.jpg"))
    lr = LidLearner(tmp_path / "learn.yaml")
    monkeypatch.setattr(vial_lids, "LEARNER", lr)
    monkeypatch.setattr(vial_lids, "LID_FILE", tmp_path / "lids.yaml")
    assert not lr.ready("grey")
    for shift in (0, 1):
        lr.learn_lid("grey", np.roll(img, shift, axis=1), (142 + shift, 105), 65)
    assert lr.ready("grey")
    llr = lr.llr(img, "grey")
    assert llr[105, 142] > 1.0 > llr[200, 60]  # the cap vs the paper (the mask takes llr > 1)
    lids = vial_lids.find_lids(img, "grey", 2.6)
    assert len(lids) == 1 and np.hypot(lids[0].u - 142, lids[0].v - 105) < 3
    lr.save()
    again = LidLearner(tmp_path / "learn.yaml")
    assert again.ready("grey") and np.allclose(again.fg["grey"], lr.fg["grey"])
    lr.learn_gain((40.0, 0.0), (52.0, 2.0))
    assert lr.gain == pytest.approx(1.3)
    lr.reset()
    assert not LidLearner(tmp_path / "learn.yaml").ready("grey")


def test_lid_steps_get_smoother_with_use(ctl, monkeypatch):
    """User, 2026-12-14: lid targeting should improve with use. The lids here are taller than the step assumes
    (top at 60, assumed 42), so the camera model over-steers; the learned gain and the vial's usual spot take
    that out, and later runs need fewer corrections."""
    from ccit_uarm.robot.target_finder import TargetFinder
    from ccit_uarm.vision.sim import SimView

    ctl.set_tool("gripper")
    sv = SimView(cam_radial=0.0, cam_tangential=0.0)
    _sweep_setup(ctl, sv, [(200.0, 0.0)], name="unused")
    ctl.run_job([{"op": "camera", "label": "C3"}])
    wait_idle(ctl, 120)
    ctl.teach_custom("Rack 1")
    wait_idle(ctl)
    spot = np.asarray(ctl.book.get("Rack 1").xy)
    lid = spot + [9.0, -7.0]
    sv.lids = [(*lid, 22.0, 60.0, (40, 40, 200))]
    looks = []
    track = TargetFinder._track_lid
    monkeypatch.setattr(TargetFinder, "_track_lid", staticmethod(lambda *a, **k: (looks.append(1), track(*a, **k))[1]))
    runs = []
    for _ in range(4):
        looks.clear()
        ctl.run_job([{"op": "home"}, {"op": "lidat", "at": "Rack 1", "color": "red", "grip_z": 37, "grab": False}])
        wait_idle(ctl, 120)
        assert ctl.status.startswith("Job: all 2 steps done"), ctl.status
        assert np.linalg.norm(ctl.r.get_position()[:2] - lid) < 1.0
        runs.append(len(looks))
    L = ctl.learner.summary()
    assert L["gain_n"] >= 1 and L["lids"]["red"] >= 4 and "Rack 1" in L["priors"]
    assert np.linalg.norm(ctl.learner.prior("Rack 1") - (lid - spot)) < 2.0
    assert runs[-1] < runs[0] and max(runs[1:]) <= 2, runs  # fewer centring corrections once it has learned


def test_check_encoders_resyncs_or_says_to_power_cycle(ctl):
    """User, 2026-12-14: after a bad disconnect the encoders disagreed with the arm's plan."""
    ctl.run_job([{"op": "home"}])
    wait_idle(ctl)
    ser = ctl.r.serial.ser
    q = ctl.r.commanded_joints()
    ser._actual = q + [0.0, -4.0, 7.0]  # where the arm really is: not where the firmware thinks
    ctl.check_encoders()
    wait_idle(ctl)
    assert ctl.status.startswith("Encoders re-read"), ctl.status
    assert "elbow 7.0°" in ctl.status
    assert np.allclose(ctl.r.get_joints(), ctl.r.commanded_joints(), atol=0.2)
    ser._actual = np.array([q[0], q[1], 119.95])  # the elbow pinned at the end of what the firmware reports
    ctl.check_encoders()
    wait_idle(ctl)
    assert ctl.status.startswith("The elbow encoder reads 119.9"), ctl.status


def test_home_and_park_keep_their_pose_with_a_big_grip_offset(ctl):
    """User, 2026-12-14: with the grip centre set ~50 mm off the wrist axis, Home failed ('lower arm angle 140.3
    outside [0, 130]'): it put the grip centre, not the arm, at the home point."""
    ctl.set_tool("gripper")
    ctl.run_job([{"op": "xyz", "x": 230, "y": 40, "z": 80}, {"op": "wrist", "angle": 35}])
    wait_idle(ctl)
    ctl.set_grip_centre(49.55, 2.04, -1)
    ctl.home()
    wait_idle(ctl)
    assert ctl.status.startswith("Home: done"), ctl.status
    assert ctl.r._wrist == 0
    from ccit_uarm.robot.hw_robot import HOME
    assert np.allclose(ctl.r.axis_position(), np.array(HOME) + [0, 0, ctl.r.tool_dz], atol=0.6)  # the usual pose
    plan = ctl.plan_job([{"op": "home"}, {"op": "park"}])
    assert [p["error"] for p in plan] == [None, None], plan


def test_real_grey_caps_with_the_users_taught_and_learned_colours(tmp_path, monkeypatch):
    """User, 2026-12-14 12:22: grey lids missed again. The learned model (12 lids, mostly septum) had replaced
    the taught colour ranges and missed the silver caps; the size range from one taught cap was too tight for
    the camera model's scale error. Taught ranges now always count, the model only adds, sizes are wider."""
    import shutil

    import cv2
    import yaml

    from ccit_uarm.vision import vial_lids
    from ccit_uarm.vision.lid_learning import LidLearner

    d = Path(__file__).parent / "data" / "grey_caps"
    (tmp_path / "lids.yaml").write_text(yaml.safe_dump({"grey": {
        "boxes": [[[0, 0, 76], [180, 70, 255]]], "clicks": 1, "diameters_mm": [32.9],
        "swatch_bgr": [163, 173, 159], "when": "2026-12-14 12:21"}}))
    for f in ("lid_learning.yaml", "lid_learning.npz"):
        shutil.copy(d / f, tmp_path / f)
    monkeypatch.setattr(vial_lids, "LID_FILE", tmp_path / "lids.yaml")
    lr = LidLearner(tmp_path / "lid_learning.yaml")
    assert lr.ready("grey")
    monkeypatch.setattr(vial_lids, "LEARNER", lr)
    two = cv2.imread(str(d / "two_caps_z140.png"))
    for s in (2.0, 2.4, 2.8, 3.2):  # the camera model's scale at the lids is uncertain: any of these
        got = vial_lids.find_lids(two, "grey", s)
        assert any(np.hypot(l.u - 159, l.v - 133) < 4 for l in got), (s, got)  # P1's cap
        assert not any(np.hypot(l.u - 207, l.v - 73) < 8 for l in got), (s, got)  # not the inked ring by P2
    close = cv2.imread(str(d / "close_z84.png"))
    for s in (2.4, 2.8, 3.2, 3.8):
        got = vial_lids.find_lids(close, "grey", s)
        assert any(np.hypot(l.u - 156, l.v - 129) < 4 for l in got), (s, got)


# ----------------------------------------------------------------- scripts for the linked software
def _host(ctl, tmp_path, text):
    from ccit_uarm.script.engine import ScriptHost

    p = tmp_path / "script.yaml"
    p.write_text(text)
    ctl.script = ScriptHost(ctl, p, tmp_path / "state.yaml")
    return ctl.script


def _drain(host, ctl, timeout=60):
    """Run everything queued (the server's pump thread does this in the app)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        if host.current is None and ctl.busy_label is None:
            if not host.inbox:
                return
            host.pump()
        time.sleep(0.05)
    raise AssertionError("script didn't finish")


def test_script_expressions_are_limited():
    from ccit_uarm.script.engine import ScriptError, evaluate, fill

    names = {"stations": {"S1": "grey"}, "n": 2, "event": {"station": "S1"}}
    assert evaluate("stations[event['station']] == 'grey' and n + 1 > 2", names) is True
    assert fill("{n * 10}", names) == 20 and fill("at {event['station']} ({n})", names) == "at S1 (2)"
    for bad in ("__import__('os').system('ls')", "open('x')", "n.__class__", "lambda: 1"):
        with pytest.raises(ScriptError):
            evaluate(bad, names)


def test_script_check_finds_mistakes(tmp_path):
    from ccit_uarm.script.engine import check

    problems = check({"routines": {"a": {"steps": [{"lidat": {"at": "S1", "color": "green", "grip_z": 30}},
                                                   {"call": "nope"}, {"teleport": {}}, {"if": "x >", "then": []}]}},
                      "on": {"e": [{"job": "no such job"}]}})
    text = "\n".join(problems)
    assert "lid colour" in text and "no routine named 'nope'" in text and "teleport" in text
    assert "can't read the expression" in text and "no saved job named 'no such job'" in text
    assert check({"routines": {"a": {"steps": ["home", {"xyz": {"x": 200, "y": 0, "z": 100}}]}}}) == []


def test_script_runs_routines_and_events_for_the_linked_software(ctl, tmp_path):
    """User, 2026-12-14: the arm will run autonomously from a script, driven by a linked software."""
    host = _host(ctl, tmp_path, """
name: test
vars: {stations: {A: full, B: empty}, moves: 0}
routines:
  move:
    params: [from, to]
    steps:
      - if: "stations[to] != 'empty'"
        then: [{fail: "{to} is full"}]
      - xyz: {x: 220, y: 30, z: 100}
      - xyz: {x: 99999, y: 0, z: 100}      # can't: retried, then on_error
        retry: 1
        on_error:
          - log: "recovered from: {error}"
          - home
      - set: {"stations.{to}": "{stations[from]}", "stations.{from}": empty, moves: "{moves + 1}"}
      - emit: moved
        data: {from: "{from}", to: "{to}", n: "{moves}", where: "{last.position}"}
  waits:
    steps:
      - wait_for: go
        timeout: 20
      - emit: went
on:
  done:
    - call: move
      with: {from: "{event.station}", to: B}
on_error:
  - emit: failed
    data: {error: "{error}"}
""")
    assert host.handle({"type": "query", "what": "script"})["routines"] == {"move": ["from", "to"], "waits": []}
    r = host.handle({"type": "event", "name": "done", "data": {"station": "A"}})
    assert r["queued"] == 1 and r["enabled"] is False
    assert not host.pump()  # autonomy is off at launch
    host.handle({"type": "enable", "on": True})
    _drain(host, ctl)
    assert host.vars["stations"] == {"A": "empty", "B": "full"} and host.vars["moves"] == 1
    ev = host.handle({"type": "query", "what": "events"})["events"]
    moved = [e for e in ev if e["event"] == "moved"][0]
    assert moved["data"]["from"] == "A" and moved["data"]["n"] == 1
    assert any("recovered from" in l["text"] for l in host.log)
    assert host.status()["done"][-1]["ok"] is True
    from ccit_uarm.script.engine import ScriptHost
    again = ScriptHost(ctl, tmp_path / "script.yaml", tmp_path / "state.yaml")
    assert again.vars["stations"]["B"] == "full"  # bookkeeping survives a restart

    # A routine that fails: on_error, an error event, the arm parked
    host.handle({"type": "run", "routine": "move", "params": {"from": "A", "to": "B"}})
    _drain(host, ctl)
    last = host.status()["last_error"]
    assert last["error"] == "B is full"
    names = [e["event"] for e in host.handle({"type": "query", "what": "events", "since": moved["id"]})["events"]]
    assert names == ["error", "failed"]  # the automatic error event, then the script's on_error
    assert np.allclose(ctl.r.get_position(), ctl.r.park_target, atol=1.0)
    with pytest.raises(ValueError, match="needs from, to"):
        host._call("move", {}, None)

    # Waiting for a signal from the software, while the queue holds more
    host.handle({"type": "run", "routine": "waits"})
    host.pump()
    for _ in range(100):
        if "waiting for 'go'" in host.step:
            break
        time.sleep(0.05)
    assert host.status()["running"]["name"] == "waits"
    host.handle({"type": "run", "routine": "waits"})
    assert [q["name"] for q in host.status()["queued"]] == ["waits"]
    host.handle({"type": "signal", "name": "go"})
    for _ in range(100):
        if host.current is None:
            break
        time.sleep(0.05)
    assert host.done[-1]["ok"]
    r = host.handle({"type": "stop"})
    assert r["dropped"] == 1 and not host.inbox
    with pytest.raises(ValueError, match="no routine"):
        host.handle({"type": "run", "routine": "fly"})


def test_folder_link_passes_messages_through(ctl, tmp_path):
    from ccit_uarm.script.link import FolderLink

    host = _host(ctl, tmp_path, "routines: {r: {steps: [home]}}\n")
    link = FolderLink(host, tmp_path / "link")
    (link.inbox / "001.json").write_text('{"type": "run", "routine": "r"}')
    (link.inbox / "002.json").write_text('{"type": "nonsense"}')
    assert link.once() == 2
    assert json.loads((link.outbox / "001.reply.json").read_text())["queued"] == 1
    assert json.loads((link.outbox / "002.reply.json").read_text())["ok"] is False
    assert (link.done / "001.json").exists() and not list(link.inbox.glob("*.json"))


def test_script_tab_loads_edits_and_saves_the_script(ctl, tmp_path):
    """User, 2026-12-15: create / edit the scripts in the UI. The tab works on the steps in one shape and
    saves tidy YAML (job steps in the short form); typed text is saved as typed."""
    from ccit_uarm.script import engine

    host = _host(ctl, tmp_path, "")
    host.path.unlink()
    doc = ctl.script_document()
    taught = ctl._known_targets
    ctl._known_targets = lambda: taught() + ["Load", "Rack 1", "Rack 2"]  # the example's
    assert not doc["exists"] and "swap" in doc["data"]["routines"] and all(
        "no target named" in p for p in doc["problems"])  # the example (its targets aren't taught here)
    data = doc["data"]
    lidat = data["routines"]["swap"]["steps"][2]
    assert lidat["op"] == "lidat" and lidat["retry"] == 1 and lidat["on_error"][0]["op"] == "sweep"
    data["routines"]["hop"] = {"params": ["z"], "steps": [{"op": "home"}, {"op": "xyz", "x": 220, "y": 20, "z": "{z}"},
                                                         {"if": "z > 100", "then": [{"emit": "high"}], "else": []}]}
    bad = dict(data, routines={**data["routines"], "oops": {"params": [], "steps": [{"op": "xyz", "x": 1}]}})
    assert ctl.script_check(bad)["problems"]
    with pytest.raises(ValueError, match="has problems"):
        ctl.script_save(bad)
    assert ctl.script_save(data)["problems"] == []
    text = host.path.read_text()
    assert "- home\n" in text and "lidat:" in text and "else: []" not in text
    assert "hop" in host.script["routines"]  # loaded into the running host
    again = ctl.script_document()
    assert again["exists"] and again["data"]["routines"]["hop"]["steps"][2]["then"] == [{"emit": "high"}]
    typed = text + "\n# a note of mine\n"
    ctl.script_save(text=typed)
    assert host.path.read_text() == typed  # text saved as typed: comments stay
    assert ctl.script_check(text="routines: [\n")["problems"][0].startswith("can't read it as YAML")
    host.vars["swaps"] = 9
    assert host.handle({"type": "reset_vars"})["vars"]["swaps"] == 0
    assert engine.normalized(engine.load_script(host.path)) == again["data"]


def test_script_target_lists_and_checking_each_target(ctl, tmp_path):
    """User, 2026-12-15: an array of targets to go through and check each one."""
    from ccit_uarm.script import engine
    from ccit_uarm.vision.sim import SimView

    ctl.set_tool("gripper")
    sv = SimView(cam_radial=0.0, cam_tangential=0.0)
    _sweep_setup(ctl, sv, [(200.0, 0.0)], name="unused")
    ctl.run_job([{"op": "camera", "label": "C3"}])
    wait_idle(ctl, 120)
    ctl.teach_custom("Rack 1")
    wait_idle(ctl)
    ctl.run_job([{"op": "camera", "label": "B3"}])
    wait_idle(ctl, 60)
    ctl.teach_custom("Rack 2")
    wait_idle(ctl)
    r1 = np.asarray(ctl.book.get("Rack 1").xy)
    sv.lids = [(*(r1 + [3.0, -2.0]), 22.0, 42.0, (40, 40, 200))]  # a red vial on Rack 1; Rack 2 bare
    host = _host(ctl, tmp_path, """
name: survey
targets:
  racks: [Rack 1, Rack 2]
vars: {stations: {}}
routines:
  survey:
    steps:
      - for_each: racks
        as: t
        steps:
          - check: "{t}"
            grip_z: 37
            save_as: "stations.{t}"
          - if: "last.found"
            then: [{emit: vial, data: {at: "{t}", color: "{last.color}"}}]
""")
    assert engine.check(host.script) == []
    host.handle({"type": "enable", "on": True})
    host.handle({"type": "run", "routine": "survey"})
    _drain(host, ctl, 120)
    assert host.done[-1]["ok"], host.status()
    assert host.vars["stations"] == {"Rack 1": "red", "Rack 2": "empty"}
    ev = [e for e in host.outbox if e["event"] == "vial"]
    assert [e["data"] for e in ev] == [{"at": "Rack 1", "color": "red"}]
    n = engine.normalized(host.script)
    assert n["targets"] == {"racks": ["Rack 1", "Rack 2"]}
    assert "targets:\n  racks:\n  - Rack 1\n  - Rack 2" in engine.to_yaml(n)
    assert engine.check({"targets": {"racks": "Rack 1"}, "routines": {}}) == [
        "target list 'racks': must be a list of target names"]


def test_script_with_problems_doesnt_move_or_park(ctl, tmp_path):
    """User, 2026-12-15: 'why does the arm keep going to park when I start a script' -- `check: t` (meant
    {t}) outside an empty for_each failed on the first look, and every failure parks. Now it's refused first."""
    from ccit_uarm.script import engine
    host = _host(ctl, tmp_path, """
targets: {racks: [A1, B2]}
routines:
  survey:
    steps:
      - for_each: racks
        as: t
        steps: []
      - check: t
        save_as: empty
  fine:
    steps: [{log: hello}]
""")
    known = ctl._known_targets()
    problems = engine.check(host.script, known)
    assert any("nothing inside" in p for p in problems)
    assert any("no target named 't'" in p for p in problems)
    assert any("save_as" in p for p in problems)
    inside = {"routines": {"r": {"steps": [{"for_each": "racks", "as": "t", "steps": [{"check": "t"}]}]}}}
    assert any("write {t}" in p for p in engine.check(inside, known))
    assert engine.check(host.script) == []  # loading isn't blocked: the other routines still run
    before = ctl.r.get_joints().copy()
    host.handle({"type": "enable", "on": True})
    host.handle({"type": "run", "routine": "survey"})
    host.handle({"type": "run", "routine": "fine"})
    _drain(host, ctl, 30)
    assert [d["ok"] for d in host.done] == [False, True]
    assert "no target named 't'" in host.done[0]["error"]
    assert not any("park" in str(line.get("text", "")).lower() for line in host.log)
    assert np.allclose(ctl.r.get_joints(), before, atol=0.5)


def test_test_vials_routine_feeds_the_chamber_waiting_for_space(ctl, tmp_path):
    """User, 2026-12-15: inputs pick height and number of vials; from each filled pickup slot in turn: find the
    grey lid, pick, place in CH1, go to test_centered, tell the software vial_in_chamber, wait for Space."""
    from ccit_uarm import positions
    from ccit_uarm.vision.sim import SimView

    ctl.set_tool("gripper")
    ctl.set_grip_centre(12.0, 4.0, 1.0)  # off the wrist axis, so turning the claw moves the arm
    sv = SimView(cam_radial=0.0, cam_tangential=0.0)
    _sweep_setup(ctl, sv, [(200.0, 0.0)], name="unused")
    for label, name in (("C3", "P1"), ("B3", "P2"), ("C2", "CH1")):
        ctl.run_job([{"op": "camera", "label": label}])
        wait_idle(ctl, 120)
        ctl.teach_custom(name)
        wait_idle(ctl)
    q = ctl.joints_for_xyz((180.0, 0.0, 120.0))
    ctl.positions["test_centered"] = positions.Position(float(q[0]), float(q[1]), float(q[2]), 0.0)
    slots = [np.asarray(ctl.book.get(n).xy) for n in ("P1", "P2")]
    sv.lids = [(*(s + [3.0, -2.0]), 22.0, 42.0, (40, 40, 200)) for s in slots]  # red here: the sim's easiest
    routine = open(Path(__file__).parent / "data" / "test_vials_routine.yaml").read().replace("grey", "red")
    host = _host(ctl, tmp_path, "targets:\n  pickup_slots: [P1, P2]\nvars: {stations: {}}\nroutines:\n" + routine)
    from ccit_uarm.script import engine
    assert engine.check(host.script, ctl._known_targets()) == []
    host.handle({"type": "enable", "on": True})
    host.handle({"type": "run", "routine": "test_vials", "params": {"pick_height": 37, "vials": 2}})
    for _ in range(1200):
        host.pump()
        if ctl.job_waiting:
            break
        time.sleep(0.1)
    assert ctl.job_waiting and "vial 1 of 2" in ctl.job_waiting["message"]
    assert [e["data"] for e in host.outbox if e["event"] == "vial_in_chamber"] == [
        {"from": "P1", "vial": 1, "of": 2}]
    assert np.allclose(ctl.r.get_joints()[:3], q, atol=1.0)  # waiting at test_centered
    assert abs(ctl.r._wrist) < 1e-6  # picked at -60 deg, centred again after the lift
    ctl.continue_job()
    _drain(host, ctl, 240)
    assert host.done[-1]["ok"], host.status()
    assert [e["data"]["from"] for e in host.outbox if e["event"] == "vial_in_chamber"] == ["P1", "P2"]
    assert host.vars["stations"] == {"P1": "empty", "P2": "empty", "CH1": "red"}
    host.handle({"type": "run", "routine": "test_vials", "params": {"pick_height": 37, "vials": 3}})
    _drain(host, ctl, 30)
    assert "pickup_slots has only 2 slots" in host.done[-1]["error"]


def test_silver_caps_on_white_paper_with_a_dark_rim(monkeypatch):
    """User, 2026-12-15 17:26: grey lids missed again. On white paper a silver cap is only a little darker than
    the paper, and its shadowed side wall draws a dark line round it, so it was taken for a drawn ring. A cap
    has a septum in it (a drawn ring doesn't), and a lid's inside has structure, so it may contrast less."""
    import cv2

    from ccit_uarm.vision import vial_lids
    from ccit_uarm.vision.lid_learning import LidLearner

    d = Path(__file__).parent / "data" / "grey_caps_1215"
    monkeypatch.setattr(vial_lids, "LID_FILE", d / "lid_colors.yaml")
    monkeypatch.setattr(vial_lids, "LEARNER", LidLearner(d / "lid_learning.yaml"))
    for f, (cu, cv_) in (("cap_a.png", (123, 146)), ("cap_b.png", (130, 157))):
        im = cv2.imread(str(d / f))
        for s in (1.2, 1.5, 1.8, 2.1, 2.5, 3.0):
            got = vial_lids.find_lids(im, "grey", s)
            assert any(np.hypot(l.u - cu, l.v - cv_) < 9 for l in got), (f, s, got)
            assert not any(np.hypot(l.u - 185, l.v - 72) < 15 for l in got), (f, s, got)  # P2's inked ring
            assert not any(np.hypot(l.u - 208, l.v - 121) < 10 for l in got), (f, s, got)  # by P2, half table


def test_lift_goes_straight_up_as_high_as_it_reaches(ctl):
    """User, 2026-12-16: after the pick, up along Z as high as possible, then the claw back to centre."""
    ctl.set_tool("gripper")
    ctl.set_grip_centre(12.0, 4.0, 1.0)
    ctl.run_job([{"op": "xyz", "x": 200, "y": 30, "z": 60}, {"op": "wrist", "angle": -60}, {"op": "lift"},
                 {"op": "wrist", "angle": 0}])
    wait_idle(ctl, 60)
    assert "all 4 steps done" in ctl.status, ctl.status
    x, y, z = ctl.r.get_position()
    assert np.hypot(x - 200, y - 30) < 0.5 and z > 120, (x, y, z)
    assert abs(ctl._highest_z((x, y), [-60.0, 0.0], margin=0.0) - (z + 3.0)) < 0.6  # the top less 3 mm
    plan = ctl.plan_job([{"op": "xyz", "x": 200, "y": 30, "z": 60}, {"op": "lift"}])
    assert plan[1]["error"] is None and plan[1]["end"][2] > 120


def test_script_that_doesnt_load_isnt_wiped_and_saves_keep_backups(ctl, tmp_path):
    """User, 2026-12-16: 'all the scripts are gone'. A file the editor can't load opens as text with its Save
    off (it used to show an empty script, and Save wrote that over the file); every save keeps the old one."""
    host = _host(ctl, tmp_path, "routines:\n  a:\n    steps: [home]\n")
    host.path.write_text("routines:\n  a:\n    steps: [{bogus_step: 1}\n")  # unclosed: not YAML
    doc = ctl.script_document()
    assert doc["broken"] and doc["data"] is None and "bogus_step" in doc["text"]
    with pytest.raises(ValueError, match="nothing to save"):
        ctl.script_save(data=None)
    assert "bogus_step" in host.path.read_text()
    ctl.script_save(text="routines:\n  a:\n    steps: [home]\n")
    ctl.script_save(text="routines:\n  b:\n    steps: [park]\n")
    backups = sorted((host.path.parent / "script_backups").glob("script_*.yaml"))
    assert [("bogus_step" in b.read_text(), "[home]" in b.read_text()) for b in backups] == [(True, False),
                                                                                           (False, True)]


def test_routes_round_the_limits_and_travel_heights_it_cant_hold(ctl):
    """User, 2026-12-16: 'auto-correct its path and avoid positions outside its bounds'. With the user's
    targets, grip centre and measured envelope, P2 (close in, on the left) can't be held above z ~96, so the
    old way (up to travel Z 120 over P2, then across to CH1) failed on the shoulder's limit."""
    from ccit_uarm import positions
    from ccit_uarm.vision.custom_targets import CustomTarget

    ctl.set_tool("gripper")
    ctl.set_grip_centre(56.0, 4.0, -1.0)
    ctl.home()
    wait_idle(ctl, 60)
    for n, xy in (("P1", (226.963, 94.043)), ("P2", (194.059, 107.544)), ("CH1", (296.804, 3.715))):
        ctl.book.targets[n] = CustomTarget(n, list(xy), 100.0, "x.png")
    ctl.positions["test_centered"] = positions.Position(0.0, 100.06, 5.05, 0.0)
    from ccit_uarm.hw.limits import JointEnvelope
    ctl.r.envelope = JointEnvelope.load(Path(__file__).parent / "data" / "user_joint_limits_1216.yaml")
    with pytest.raises(Exception):  # out of bounds over P2 at the travel height asked for
        ctl.joints_for_xyz((194.059, 107.544, 120.0))
    for z in (54.0, 30.0):
        ctl.run_job([{"op": "xyz", "x": 194.059, "y": 107.544, "z": z + 30}])
        wait_idle(ctl, 60)
        job = [{"op": "wrist", "angle": -60}, {"op": "z", "z": z}, {"op": "lift"}, {"op": "wrist", "angle": 0},
               {"op": "place_at", "at": "CH1", "z": z, "travel_z": 120}, {"op": "position", "name": "test_centered"}]
        assert all(p["error"] is None for p in ctl.plan_job(job)), ctl.plan_job(job)
        ctl.run_job(job)
        wait_idle(ctl, 120)
        assert "all 6 steps done" in ctl.status, ctl.status
    q0 = ctl.joints_for_xyz((194.059, 107.544, 60.0))
    q1 = ctl.joints_for_xyz((296.804, 3.715, 120.0))
    for q, _how in ctl._route(q0, q1):  # every leg of the route is inside the limits
        ctl.r._check_joints(q)


def test_test_vials_cycle_back_out_in_reverse_order(ctl, tmp_path):
    """User, 2026-12-17: test_vials, then after Space take the vial out of CH1 and set it in the drop-off slots
    in descending order (P1's vial into DOn, Pn's into DO1)."""
    from ccit_uarm import positions
    from ccit_uarm.script import engine
    from ccit_uarm.vision.sim import SimView

    ctl.set_tool("gripper")
    sv = SimView(cam_radial=0.0, cam_tangential=0.0)
    _sweep_setup(ctl, sv, [(200.0, 0.0)], name="unused")
    for label, name in (("C3", "P1"), ("B3", "P2"), ("C2", "CH1"), ("B2", "DO1"), ("C4", "DO2")):
        ctl.run_job([{"op": "camera", "label": label}])
        wait_idle(ctl, 120)
        ctl.teach_custom(name)
        wait_idle(ctl)
    q = ctl.joints_for_xyz((180.0, 0.0, 120.0))
    ctl.positions["test_centered"] = positions.Position(float(q[0]), float(q[1]), float(q[2]), 0.0)
    sv.lids = [(*(np.asarray(ctl.book.get(n).xy) + [3.0, -2.0]), 22.0, 42.0, (40, 40, 200))
               for n in ("P1", "P2", "CH1")]  # red here: the sim's easiest
    routine = open(Path(__file__).parent / "data" / "test_vials_cycle_routine.yaml").read().replace("grey", "red")
    host = _host(ctl, tmp_path, "targets:\n  pickup_slots: [P1, P2]\n  dropoff_slots: [DO1, DO2]\n"
                                "vars: {stations: {}}\nroutines:\n" + routine)
    assert engine.check(host.script, ctl._known_targets()) == []
    host.handle({"type": "enable", "on": True})
    host.handle({"type": "run", "routine": "test_vials_cycle", "params": {"pick_height": 37, "vials": 2}})
    for gate in (1, 2):
        for _ in range(1500):
            host.pump()
            if ctl.job_waiting:
                break
            time.sleep(0.1)
        assert ctl.job_waiting and f"vial {gate} of 2" in ctl.job_waiting["message"], host.status()
        ctl.continue_job()
        for _ in range(50):
            if not ctl.job_waiting:
                break
            time.sleep(0.1)
    _drain(host, ctl, 300)
    assert host.done[-1]["ok"], host.status()
    ev = [(e["event"], e["data"]) for e in host.outbox if e["event"] in ("vial_in_chamber", "vial_removed")]
    assert ev == [("vial_in_chamber", {"from": "P1", "vial": 1, "of": 2}),
                  ("vial_removed", {"from": "P1", "to": "DO2", "vial": 1, "of": 2}),
                  ("vial_in_chamber", {"from": "P2", "vial": 2, "of": 2}),
                  ("vial_removed", {"from": "P2", "to": "DO1", "vial": 2, "of": 2})]
    assert host.vars["stations"] == {"P1": "empty", "P2": "empty", "CH1": "empty", "DO1": "red", "DO2": "red"}


def test_grip_doesnt_lift_until_the_claw_reports_a_hold(ctl):
    """User, 2026-12-17: don't move until the vial has definitely been grasped. The arm stays at the grip height
    until P2232 reports holding, steadily; with no hold it tries once more, then opens and goes up empty."""
    ctl.set_tool("gripper")
    ctl.home()
    wait_idle(ctl, 60)
    fake = ctl.r.serial.ser
    here = ctl.r.get_position()
    zs, states = [], []
    real_state = ctl.r.gripper_state

    def watch():
        s = real_state()
        zs.append(float(ctl.r.get_position()[2]))
        states.append(s)
        return s

    ctl.r.gripper_state = watch
    fake.gripper_close_s = 0.8  # a slow close: holding only after 0.8 s
    ctl.run_job([{"op": "grip", "z": here[2] - 20}])
    wait_idle(ctl, 60)
    assert "all 1 steps done" in ctl.status, ctl.status
    low = [i for i, zz in enumerate(zs) if zz < here[2] - 19]  # read at the grip height
    assert low == list(range(len(low))) and states[0] == "moving"  # it waited through the close ...
    assert states[len(low) - 1] == "holding" and states[:len(low)].count("holding") >= 3  # ... to a steady hold
    assert abs(ctl.r.get_position()[2] - here[2]) < 0.1  # then lifted back

    fake.gripper_holds = False  # closes on nothing: never "holding"
    ctl.run_job([{"op": "grip", "z": here[2] - 20}])
    wait_idle(ctl, 60)
    assert "failed" in ctl.status and "never reported holding" in ctl.status, ctl.status
    assert ctl.claw_state["closed"] is False and not fake.gripper  # opened ...
    assert abs(ctl.r.get_position()[2] - here[2]) < 0.1  # ... and back up empty
