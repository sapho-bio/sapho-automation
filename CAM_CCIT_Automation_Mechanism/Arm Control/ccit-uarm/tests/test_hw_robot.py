"""HardwareRobot and the serial driver against FakeSwift, so CI never needs the arm."""

import numpy as np
import pytest

from ccit_uarm import config
from ccit_uarm.hw.fake_swift import FakeSwift
from ccit_uarm.hw.frame import FirmwareFrame
from ccit_uarm.hw.swift_serial import SwiftError, SwiftSerial, SwiftTimeout
from ccit_uarm.kinematics import Unreachable, fk, ik
from ccit_uarm.robot.hw_robot import HardwareRobot


@pytest.fixture(autouse=True)
def identity_frame(monkeypatch):
    """These tests speak firmware coordinates: pin the identity frame whatever calibration is in config."""
    hw = {**config.robot()["hardware"], "frame": {}, "z_floor": 5.0}
    cfg = {**config.robot(), "hardware": hw}
    monkeypatch.setattr(config, "robot", lambda: cfg)


def connect(**kw):
    fake = FakeSwift(**kw)
    return fake, HardwareRobot(transport=fake)


def sent(fake, code):
    return [line.split(" ", 1)[1] for line in fake.sent if line.split(" ", 1)[1].startswith(code)]


def test_command_framing_and_reply_parsing():
    fake = FakeSwift()
    s = SwiftSerial(transport=fake)
    assert s.command("P2220") == ["X200.00", "Y0.00", "Z150.00"]
    assert fake.sent[-1] == "#1 P2220"
    assert s.values("P2220") == {"X": 200.0, "Y": 0.0, "Z": 150.0}
    assert fake.sent[-1] == "#2 P2220"


def test_error_replies_raise():
    s = SwiftSerial(transport=FakeSwift())
    with pytest.raises(SwiftError, match="E20"):
        s.command("P9999")
    with pytest.raises(SwiftError, match="E22"):  # the firmware says `ok E22 unreachable`
        s.command("G0 X900 Y0 Z100 F1000")


def test_reports_never_satisfy_a_command():
    fake = FakeSwift()
    s = SwiftSerial(transport=fake)
    fake.push("@6 N0 V1")
    fake.push("@9 V0")
    assert s.command("P2233") == ["V0"]
    assert s.reports.get(timeout=1) == "@6 N0 V1"
    assert s.reports.get(timeout=1) == "@9 V0"


def test_timeout():
    fake = FakeSwift()
    fake.mute = True
    with pytest.raises(SwiftTimeout):
        SwiftSerial(transport=fake).command("P2220", timeout=0.2)


def test_connect_logs_info_and_pins_normal_mode():
    fake, r = connect()
    assert r.info == {"name": "SwiftPro", "hw": "3.3.2", "fw": "3.2.0", "api": "3.2.0", "uid": "0123456789AB"}
    assert r.powered and fake.mode == 0
    assert sent(fake, "M2400") == ["M2400 S0"]


def test_move_to_sends_g0_then_polls_until_stationary():
    fake, r = connect(moving_polls=3)
    r.move_to((230, 40, 90), speed=30)
    assert sent(fake, "G0")[-1] == "G0 X230.00 Y40.00 Z90.00 F1800"
    after = max(i for i, line in enumerate(fake.sent) if " G0 " in line)
    assert [line.split(" ", 1)[1] for line in fake.sent[after + 1:]].count("M2200") == 4
    np.testing.assert_allclose(r.get_position(), (230, 40, 90), atol=0.01)


def test_move_to_refuses_bad_targets_before_sending():
    fake, r = connect()
    n = len(fake.sent)
    with pytest.raises(Unreachable):
        r.move_to((400, 0, 100))  # beyond max_radius
    with pytest.raises(Unreachable):
        r.move_to((200, 0, 2))  # below z_floor
    with pytest.raises(Unreachable):
        r.move_to((200, 0, 200))  # our config allows it; the firmware's upper arm can't rise above horizontal
    assert not sent(fake, "G0") and len(fake.sent) == n


def test_speed_is_capped():
    fake, r = connect()
    r.move_to((200, 0, 150), speed=500)
    assert sent(fake, "G0")[-1].endswith("F3000")


def test_frame_mapping(monkeypatch):
    frame = {"d_lower_deg": -7.9, "d_upper_deg": 1.9, "d_front": 0.3, "z_offset": -0.9}
    cfg = {**config.robot(), "hardware": {**config.robot()["hardware"], "frame": frame}}
    monkeypatch.setattr(config, "robot", lambda: cfg)
    fake, r = connect()
    target = np.array([200.0, 30.0, 60.0])
    r.move_to(target, speed=50)
    fw = FirmwareFrame.from_config(frame).to_firmware(target)
    assert sent(fake, "G0")[-1] == "G0 X{:.2f} Y{:.2f} Z{:.2f} F3000".format(*fw)
    assert np.abs(fw - target).max() > 1.0  # the map is not the identity
    np.testing.assert_allclose(r.get_position(), target, atol=0.02)


def test_wrist_pump_and_switch():
    fake, r = connect()
    r.set_wrist(30)
    assert sent(fake, "G2202")[-1] == "G2202 N3 V120.0" and fake.wrist == 120
    r.set_suction(True)
    assert fake.pump and sent(fake, "M2231")[-1] == "M2231 V1"
    r.set_gripper(True)
    assert fake.gripper
    assert not r.suction_limit_switch()
    fake.tip = True
    assert r.suction_limit_switch()


def test_descend_until_contact_uses_the_switch():
    fake, r = connect()
    fake.trip_z = 60.0
    r.move_to((230, 40, 100))
    assert r.descend_until_contact(30, step=1.0) == pytest.approx(60.0)
    fake.tip, fake.trip_z = False, None
    r.move_to((230, 40, 100))
    assert r.descend_until_contact(30, step=10.0) is None


def test_connect_softens_the_firmware_ramps():
    fake, r = connect()
    hw = config.robot()["hardware"]
    # M204 (saved to EEPROM by the firmware) once at a fixed ceiling; the ramp itself via M201 caps (RAM only)
    assert sent(fake, "M204") == ["M204 T200"] and fake.max_accel == hw["joint_accel"] and fake.jerk == hw["joint_jerk"]
    assert sent(fake, "M205") == [f"M205 X{hw['joint_jerk']:g} Z{hw['joint_jerk']:g}"]
    r.set_ramps(140, 3)
    assert sent(fake, "M204") == ["M204 T200"] and fake.max_accel == 140 and fake.jerk == 3


def test_move_joints_one_joint_is_a_single_firmware_joint_move():
    fake, r = connect()
    r.move_to((200, 0, 120))
    start = r.commanded_joints()
    n_g0 = len(sent(fake, "G0"))
    target = start + (25.0, 0, 0)
    r.move_joints(target, joint_speed=12)
    assert len(sent(fake, "G0")) == n_g0  # no Cartesian segments
    assert sent(fake, "G2202") == [f"G2202 N0 V{target[0] + 90:.2f} F720.0"]
    np.testing.assert_allclose(r.commanded_joints(), target, atol=0.01)
    np.testing.assert_allclose(r.get_joints(), target, atol=0.01)
    np.testing.assert_allclose(np.hypot(*fake.pos[:2]), 200, atol=0.01)  # pure yaw: radius and height kept
    np.testing.assert_allclose(fake.pos[2], 120, atol=0.01)


def test_move_joints_several_joints_go_one_after_another_in_a_safe_order():
    fake, r = connect()
    r.move_joints((0.0, 100.0, 30.0))
    r.move_joints((10.0, 65.0, 75.0))  # b to 75 while a is still 100 would close the elbow to 5 deg
    moves = [c.split()[1] for c in sent(fake, "G2202")[-3:]]
    assert sorted(moves) == ["N0", "N1", "N2"] and moves.index("N1") < moves.index("N2")
    np.testing.assert_allclose(r.commanded_joints(), (10, 65, 75), atol=0.01)


def test_move_joints_checks_the_target_before_sending():
    fake, r = connect()
    r.move_to((200, 0, 120))
    n = len(fake.sent)
    q = r.commanded_joints()
    with pytest.raises(Unreachable, match="upper arm"):
        r.move_joints((q[0], q[1], -5.0))  # the firmware won't raise the upper arm above horizontal
    with pytest.raises(Unreachable, match="base"):
        r.move_joints((120.0, q[1], q[2]))
    with pytest.raises(Unreachable, match="elbow"):
        r.move_joints((q[0], 120.0, 75.0))
    assert not [line for line in fake.sent[n:] if " G0 " in line or " G2202 " in line]


def test_dof_demo_neutral_pose_and_sweeps_are_reachable():
    from ccit_uarm.hw.frame import firmware_geometry
    from ccit_uarm.kinematics import check_joint_limits

    geo = firmware_geometry()
    for yaw, a, b in [(0, 70, 30), (30, 70, 30), (-30, 70, 30), (0, 85, 30), (0, 55, 30), (0, 70, 15), (0, 70, 45)]:
        q = np.deg2rad([yaw, a, b])
        check_joint_limits(geo, q)
        ik(geo, fk(geo, q))


def test_timed_move_picks_the_speed_that_takes_the_requested_time():
    fake, r = connect()
    r.move_joints((0.0, 70.0, 30.0))
    q1 = (30.0, 70.0, 30.0)
    fastest, slowest = r.duration_limits(r.commanded_joints(), q1)
    assert 0 < fastest < 4.0 < slowest
    r.move_joints(q1, duration=4.0)
    f = float(sent(fake, "G2202")[-1].split("F")[1]) / 60  # deg/s sent to the firmware
    assert r.move_duration([30.0], f) == pytest.approx(4.0, abs=0.01)
    np.testing.assert_allclose(r.commanded_joints(), q1, atol=0.01)


def test_timed_move_splits_the_time_over_joints_moved_one_after_another():
    fake, r = connect()
    r.move_joints((0.0, 70.0, 30.0))
    r.move_joints((20.0, 60.0, 40.0), duration=6.0)
    speeds = {float(c.split("F")[1]) / 60 for c in sent(fake, "G2202")[-3:]}
    assert len(speeds) == 1  # one cruise speed for the three joints
    assert r.move_duration([20.0, 10.0, 10.0], speeds.pop()) == pytest.approx(6.0, abs=0.01)


def test_timed_move_refuses_times_it_cannot_honour():
    fake, r = connect()
    r.move_joints((0.0, 70.0, 30.0))
    n = len(sent(fake, "G2202"))
    fastest, slowest = r.duration_limits(r.commanded_joints(), (30.0, 70.0, 30.0))
    for bad in (fastest * 0.9, slowest * 1.1, 0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="outside"):
            r.move_joints((30.0, 70.0, 30.0), duration=bad)
    assert len(sent(fake, "G2202")) == n
    # The limits follow the physics: the fastest is a 20 deg/s cruise with 30 deg/s^2 ramps.
    assert fastest == pytest.approx(30 / 20 + 20 / 30)


def test_move_joints_together_is_one_straight_line_move():
    fake, r = connect()
    r.move_joints((0.0, 80.0, 30.0))
    n_g0, n_j = len(sent(fake, "G0")), len(sent(fake, "G2202"))
    took = r.move_joints_together((20.0, 95.0, 20.0), duration=6.0)
    assert len(sent(fake, "G0")) == n_g0 + 1 and len(sent(fake, "G2202")) == n_j  # one G0, no joint moves
    np.testing.assert_allclose(r.commanded_joints(), (20, 95, 20), atol=0.01)
    assert took >= 0
    fastest, slowest = r.line_duration_limits((20, 95, 20), (0, 80, 30))
    with pytest.raises(ValueError, match="outside"):
        r.move_joints_together((0.0, 80.0, 30.0), duration=fastest / 2)
    with pytest.raises(ValueError, match="outside"):
        r.move_joints_together((0.0, 80.0, 30.0), duration=slowest * 2)


def test_move_joints_together_refuses_a_line_that_leaves_the_limits():
    fake, r = connect()
    r.move_joints((-80.0, 70.0, 30.0))
    n = len(sent(fake, "G0"))
    with pytest.raises(Unreachable, match="straight line"):
        r.move_joints_together((80.0, 70.0, 30.0), duration=10.0)  # the chord passes over the base
    assert len(sent(fake, "G0")) == n
    r.move_joints((80.0, 70.0, 30.0))  # one joint at a time still gets there


def test_creep_treats_a_dragged_joint_as_a_stop(monkeypatch):
    fake, r = connect()
    r.move_joints([0.0, 80.0, 1.0])
    real = r.get_joints
    calls = {"n": 0}

    def enc():  # the shoulder creeps down; from the 2nd read on, the elbow has been pushed 3 deg (the linkage limit)
        calls["n"] += 1
        q = real()
        if calls["n"] >= 2:
            q = q + np.array([0.0, 0.0, 3.0])
        return q

    monkeypatch.setattr(r, "get_joints", enc)
    q, stalled = r.creep_joint(1, 40.0, speed=8.0, window=0.05, startup=0.0)
    assert stalled and sent(fake, "M410") and sent(fake, "M17")  # aborted, then re-read the encoders
