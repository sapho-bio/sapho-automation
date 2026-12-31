import numpy as np
import pytest

from ccit_uarm import config
from ccit_uarm.hw.fake_swift import FakeSwift
from ccit_uarm.hw.limits import JointEnvelope, Row
from ccit_uarm.kinematics import Unreachable
from ccit_uarm.robot.hw_robot import HardwareRobot
from ccit_uarm.robot.limit_finder import LimitFinder


def sent(fake, code):
    return [line.split(" ", 1)[1] for line in fake.sent if line.split(" ", 1)[-1].startswith(code + " ")]


def stops(q) -> bool:
    """Mechanical stops like the real arm's on 2026-12-08: no shoulder below 78 deg past elbow 50 deg."""
    yaw, a, b = q
    if not -95 <= yaw <= 95 or not 2 <= a <= 128 or not -8 <= b <= 100:
        return False
    if not 12 <= 180 - a - b <= 150:
        return False
    return not (b > 50 and a < 78)


@pytest.fixture(autouse=True)
def identity_frame(monkeypatch):
    real = config.load("robot")
    hw = {**real["hardware"], "z_floor": 5.0,
          "frame": {k: 0.0 for k in ("d_lower_deg", "d_upper_deg", "d_lower_arm", "d_upper_arm", "d_front",
                                     "z_offset", "yaw_deg")}}
    monkeypatch.setattr(config, "robot", lambda: {**real, "hardware": hw})


def connect(free=stops, envelope=None):
    fake = FakeSwift(boot_lines=False)
    fake.free = free
    r = HardwareRobot(transport=fake)
    r.envelope = envelope
    return fake, r


def env() -> JointEnvelope:
    return JointEnvelope(base=(-95, 95), margin_deg=3.0,
                         lower_at_upper=[Row(0, 30, 128), Row(45, 47.5, 123), Row(60, 78, 108)],
                         upper_at_lower=[Row(40, -8, 37), Row(80, -8, 88), Row(90, -8, 78), Row(120, -8, 48)])


def test_envelope_takes_the_stricter_row_between_measurements():
    e = env()
    e.check((0, 90, 30))
    with pytest.raises(Unreachable, match="shoulder"):
        e.check((0, 70, 55))  # elbow 55: between rows 45 and 60, so the 78 deg stop applies
    e.check((0, 81, 55))
    with pytest.raises(Unreachable, match="outside the measured"):
        e.check((0, 90, 70))  # beyond the last measured elbow row: unexplored
    with pytest.raises(Unreachable, match="base"):
        e.check((93, 90, 30))  # inside the firmware's +-90? no: 95 - 3 deg margin = 92


def test_envelope_round_trips_through_yaml(tmp_path):
    e = env()
    e.save(tmp_path / "limits.yaml")
    back = JointEnvelope.load(tmp_path / "limits.yaml")
    assert back.base == (-95, 95) and back.margin_deg == 3.0
    assert [(r.at, r.lo, r.hi) for r in back.lower_at_upper] == [(0, 30, 128), (45, 47.5, 123), (60, 78, 108)]


def test_creep_stops_at_a_stall_and_resyncs_the_firmware():
    fake, r = connect()
    r.move_joints((0.0, 90.0, 60.0))
    end, stalled = r.creep_joint(1, 40.0, window=0.1, startup=0.05)
    assert stalled and end == pytest.approx(78.0, abs=0.2)
    assert "M410" in " ".join(fake.sent[-6:]) and "M17" in " ".join(fake.sent[-6:])
    np.testing.assert_allclose(r.commanded_joints(), r.get_joints(), atol=0.01)  # plan matches reality again
    end, stalled = r.creep_joint(1, 95.0, window=0.1, startup=0.05)
    assert not stalled and end == pytest.approx(95.0, abs=0.01)


def test_limit_finder_maps_the_coupled_shoulder_stop():
    fake, r = connect()
    r.move_joints((0.0, 90.0, 30.0))
    f = LimitFinder(r, report=lambda _m: None, table_margin=15.0, window=0.1, startup=0.05)
    e = f.measure(upper_grid=[0, 30, 60], lower_grid=[60, 100], base=True)
    assert not fake.corrupted  # never sent G2202 from outside the firmware's IK limits
    assert e.base == pytest.approx((-89.5, 89.5), abs=0.01)  # the stops at +-95 are past the firmware's +-90
    rows = {round(x.at): x for x in e.lower_at_upper}
    assert rows[60].lo == pytest.approx(78, abs=0.2) and rows[60].why_lo == "stall"
    assert rows[0].lo == pytest.approx(29.5, abs=0.2)  # elbow at 0.5 (just inside the firmware): interior 150
    assert rows[0].hi == pytest.approx(128, abs=0.2) and rows[0].why_hi == "stall"
    cols = {round(x.at): x for x in e.upper_at_lower}
    assert cols[100].lo == pytest.approx(0.5) and cols[100].why_lo == "firmware"  # b >= 0, firmware
    # the firmware's height-dependent minimum reach (2 mm margin) comes before the fake's stop at 68
    assert cols[100].hi == pytest.approx(67.0, abs=0.3) and cols[100].why_hi == "firmware"


def test_survey_stops_at_the_firmware_reach_where_the_real_one_broke():
    """2026-12-08: elbow swept up to 89.3 deg at shoulder 80 put the arm inside the firmware's minimum
    reach; the next G2202 came from a failed IK. With no mechanical stops at all the survey must stop
    short of that on its own, and never confuse the firmware."""
    fake, r = connect(free=None)
    r.move_joints((0.0, 90.0, 30.0))
    # table guard out of the way (the fake has no table), so only the firmware reach can end the sweep
    f = LimitFinder(r, report=lambda _m: None, table_margin=-200.0, window=0.1, startup=0.05)
    e = f.measure(upper_grid=[60], lower_grid=[80], base=False)
    assert not fake.corrupted
    col = e.upper_at_lower[0]
    assert col.why_hi == "firmware" and col.hi < 86.0  # well short of 89.3
    from ccit_uarm.hw.frame import firmware_reach_slack
    from ccit_uarm.kinematics import fk
    assert firmware_reach_slack(fk(r.geo, np.deg2rad((0.0, col.at, col.hi))), r.geo) >= 1.5


def test_creep_refuses_to_start_or_end_outside_the_firmware_limits():
    fake, r = connect(free=None)
    r.move_joints((0.0, 90.0, 30.0))
    for i, target in ((0, -95.0), (1, 131.0), (2, -2.0), (2, 89.0)):  # the last: inside the minimum reach
        with pytest.raises(Unreachable, match="firmware"):
            r.creep_joint(i, target, window=0.1, startup=0.05)
    assert not sent(fake, "G2202") or all("N0 V-5" not in c for c in sent(fake, "G2202"))
    assert not fake.corrupted


def test_fake_reproduces_the_clamped_encoders_that_fooled_the_first_survey():
    fake, r = connect(free=None)
    r.move_joints((0.0, 90.0, 30.0))
    fake.pos = fake.pos  # plan unchanged; push the real joint past the firmware's +-90 by hand
    fake._actual = np.array([-93.0, 90.0, 30.0])
    assert r.get_joints()[0] == pytest.approx(-90.0)  # reads as if stopped at the limit


def test_moves_respect_the_measured_envelope():
    fake, r = connect(envelope=env())
    r.move_joints((0.0, 90.0, 30.0))
    n = len(fake.sent)
    with pytest.raises(Unreachable, match="shoulder"):
        r.move_joints((0.0, 70.0, 55.0))
    with pytest.raises(Unreachable, match="outside the measured"):  # the elbow leg leaves the measured rows
        r.move_joints((0.0, 90.0, 75.0))
    assert not [x for x in fake.sent[n:] if "G2202" in x]
    lo, hi = r.joint_range(1, (0.0, 90.0, 55.0))
    assert lo == pytest.approx(81.25)  # the 78 deg stop + 3 deg margin + 0.25 cushion
    assert hi == pytest.approx(89.75)  # past shoulder 90 the stricter elbow column (48 deg at 120) applies


def test_joint_range_without_measurements_is_the_firmware_box_and_reach():
    fake, r = connect(free=None)
    lo, hi = r.joint_range(1, (0.0, 90.0, 4.4))
    assert lo == pytest.approx(44.75)  # 330 mm reach (0.5 deg grid) + 0.25 cushion
    assert hi == pytest.approx(127.75)  # the firmware's minimum reach (+3 mm margin), before its 130 deg
