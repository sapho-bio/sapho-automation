"""The target finder end to end: fake arm + a rendered view of the calibration sheet (vision/sim.py)."""

import numpy as np
import pytest

from ccit_uarm.hw.fake_swift import FakeSwift
from ccit_uarm.robot.hw_robot import HardwareRobot
from ccit_uarm.robot.target_finder import TargetFinder, radial_basis
from ccit_uarm.vision import crosshair
from ccit_uarm.vision.sheet import label_marks, parse_label
from ccit_uarm.vision.sim import SimView


def camera_centre(sv: SimView, tool) -> np.ndarray:
    x, y, _z = tool
    ur, ut = radial_basis((x, y))
    return np.array([x, y]) + sv.cam_radial * ur + sv.cam_tangential * ut


def setup(sv: SimView, start):
    r = HardwareRobot(transport=FakeSwift(boot_lines=False))
    r.move_to(start)
    return r, TargetFinder(r, grab=lambda: sv.render(r.get_position()))


@pytest.mark.parametrize("sv,start,labels", [
    (SimView(), (190, 10, 110), ["C3", "D5"]),
    (SimView(sheet_xy=(225.0, -70.0), sheet_deg=-20.0), (175, -55, 110), ["B2", "D3"]),  # ~35 deg off the axes
    (SimView(mirror=True), (190, 10, 110), ["B2"]),  # nothing may assume the camera's handedness
])
def test_centres_the_camera_over_the_named_target(sv, start, labels):
    r, f = setup(sv, start)
    truth = sv.targets()
    for lab in labels:
        res = f.find(lab)
        assert np.linalg.norm(camera_centre(sv, res.tool) - truth[lab]) < 1.0, lab  # not a neighbour: 50 mm apart
        assert res.error_mm < 0.5


def test_targets_near_the_base_are_reached_lower_down_with_few_moves():
    sv = SimView()
    r, f = setup(sv, (190, 10, 110))
    res = f.find("A2")  # the cup can't reach under the camera at refine_z here, but can lower down
    assert np.linalg.norm(camera_centre(sv, res.tool) - sv.targets()["A2"]) < 1.0
    assert res.tool[2] < f.refine_z
    res = f.find("D4")  # far side: one move of the whole arm over it, then a couple of corrections
    assert np.linalg.norm(camera_centre(sv, res.tool) - sv.targets()["D4"]) < 1.0
    assert res.moves <= 6


def test_out_of_reach_targets_are_refused_clearly():
    sv = SimView(sheet_xy=(190.0, 10.0))  # row A ~115 mm from the base: the camera can't get over it
    r, f = setup(sv, (200, 10, 110))
    with pytest.raises(ValueError, match="out of the arm's reach at every height"):
        f.find("A3")  # under the arm's own reach at every height


def test_detector_ignores_the_label_blocks_and_finds_every_visible_ring():
    sv = SimView()
    g = sv.render((190.0, 10.0, 110.0))
    marks = crosshair.find_multi(g, np.arange(0.8, 1.26, 0.05) * sv.f_px / 165)
    assert len(marks) >= 2  # the real camera's view holds only a few targets
    for m in marks:  # each one is on a ring centre, not on a label block 6-11 mm up and right of it
        assert crosshair.ring_contrast(crosshair.ink(g), m.u, m.v, m.px_per_mm) > 0.04


def test_labels_and_parsing():
    assert parse_label(" c3 ") == (2, 2)
    with pytest.raises(ValueError):
        parse_label("E1")
    J = np.array([[-1.4, 0.0], [0.0, 1.4]])  # one step of each axis
    pts = np.array([[160 + 70 * c, 120 - 70 * r] for r in range(-1, 2) for c in range(-1, 2)], float)
    lab = label_marks(pts, J, (160, 120), (320, 240))
    assert lab is not None and lab.n_detected == 9


def test_a_correction_teaches_the_sheet_position_and_later_finds_go_straight_there(tmp_path):
    sv = SimView(sheet_xy=(225.0, -70.0), sheet_deg=-20.0)
    r = HardwareRobot(transport=FakeSwift(boot_lines=False))
    r.move_to((175, -55, 110))
    mapfile = tmp_path / "sheet_map.yaml"
    f = TargetFinder(r, grab=lambda: sv.render(r.get_position()), sheet_file=mapfile, log_dir=tmp_path / "log")
    truth = sv.targets()
    f.find("C3")
    # Pretend the recognition was one column off: the user says the camera is really over C3 (true), but
    # first teach a wrong name to check that a later correction of the same spot replaces it.
    actual, believed, _xy = f.teach("C4")
    assert (actual, believed) == ("C4", "C3")
    actual, believed, _xy = f.teach("C3")
    assert believed == "C4"  # and every name shifted back by the column
    assert all(np.linalg.norm(f.sheet.xy_of(k) - v) < 4.0 for k, v in truth.items())
    # A new session: the taught position and the camera's image motion come from the file; no survey.
    f2 = TargetFinder(r, grab=lambda: sv.render(r.get_position()), sheet_file=mapfile)
    for lab in ["D5", "B2"]:
        res = f2.find(lab)
        assert np.linalg.norm(camera_centre(sv, res.tool) - truth[lab]) < 1.0, lab
        assert res.moves <= 5
        f2.teach(lab)  # confirming more targets fits the sheet's direction too
    assert f2.sheet.residual() < 2.5
    assert list((tmp_path / "log").glob("*_map.png")) and list((tmp_path / "log").glob("*_correction.json"))
    f2.forget_sheet()
    assert f2.sheet.xy_of("C3") is None and f2.sheet.camera_J is not None


def test_sheet_map_fits_direction_and_handedness():
    from ccit_uarm.vision.sheet_map import SheetMap
    th = np.deg2rad(25)
    s = 50 * np.array([np.cos(th), np.sin(th)])
    for sgn in (1, -1):
        cols = sgn * np.array([-s[1], s[0]])
        truth = {f"{'ABCD'[r]}{c + 1}": np.array([200.0, -30.0]) + r * s + c * cols for r in range(4) for c in range(5)}
        m = SheetMap()
        for lab in ["A1", "B4", "D2"]:
            m.confirm(lab, truth[lab])
        assert all(np.linalg.norm(m.xy_of(k) - v) < 1e-6 for k, v in truth.items())


def test_a_later_correction_renames_or_drops_what_contradicts_it():
    from ccit_uarm.vision.sheet_map import SheetMap
    m = SheetMap(angle_deg=0.0)
    truth = lambda r, c: np.array([150.0 + 50 * r, -100.0 + 50 * c])
    m.confirm("C4", truth(2, 2))  # wrong: that spot is C3
    m.confirm("C2", truth(2, 1))  # right: the map called this spot C3, so every name shifts by one column
    assert sorted(m.points) == ["C2", "C3"]
    assert np.linalg.norm(m.xy_of("C3") - truth(2, 2)) < 1e-6
    m.confirm("B2", truth(2, 1) + [-80.0, 0.0])  # fits nowhere near the grid: it is kept, the others dropped
    assert list(m.points) == ["B2"]


def test_ring_fit_centre_is_more_exact_than_template_matching():
    sv = SimView()
    t = sv.targets()["C3"] + np.array([1.3, -0.7])
    ur, _ut = radial_basis(t)
    tool = (np.hypot(*t) - sv.cam_radial) * ur
    for z in (80.0, 110.0):
        g = sv.render((tool[0], tool[1], z))
        truth = sv.project((tool[0], tool[1], z), sv.targets()["C3"])
        s = sv.f_px / (z + sv.cam_above_tool)
        m = min(crosshair.find_multi(g, np.arange(0.8, 1.26, 0.05) * s), key=lambda m: np.hypot(m.u - 160, m.v - 120))
        r = crosshair.refine(g, m)
        assert r is not None and np.hypot(r.u - truth[0], r.v - truth[1]) < 0.2


def test_centres_despite_backlash_and_a_slightly_wrong_camera_model():
    # The real arm stops a little short (backlash) and the configured camera height / offset are approximate.
    sv = SimView(cam_above_tool=62, cam_radial=49.0)
    r = HardwareRobot(transport=FakeSwift(boot_lines=False))
    r.move_to((190, 10, 110))
    off = np.zeros(3)
    g0 = r._g0

    def g0_with_backlash(fw, speed, dist):  # every move stops 0.3 mm short along x and y, the way it went
        before = r.get_position()
        g0(fw, speed, dist)
        d = r.get_position() - before
        off[:2] = np.where(np.abs(d[:2]) > 0.01, -0.3 * np.sign(d[:2]), off[:2])

    r._g0 = g0_with_backlash

    def actual():
        return r.get_position() + off

    f = TargetFinder(r, grab=lambda: sv.render(actual()))
    for lab in ["C3", "D2"]:
        res = f.find(lab)
        assert np.linalg.norm(camera_centre(sv, actual()) - sv.targets()[lab]) < 0.3, lab
        assert res.converged


@pytest.mark.parametrize("name,z,n_min", [("real_z140", 140, 6), ("real_z110", 110, 7), ("real_z80", 80, 2)])
def test_real_camera_frames_scale_and_detections(name, z, n_min):
    """Frames from the real wrist camera (2026-12-08: glare bands, barrel distortion, blur)."""
    import cv2
    from pathlib import Path
    g = cv2.imread(str(Path(__file__).parent / "data" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    s0 = crosshair.best_scale(g)
    expect = 257.0 / (z + 12.0)  # the camera model fitted to these frames
    assert 0.85 * expect < s0 < 1.2 * expect
    marks = crosshair.find_multi(g, np.arange(0.85, 1.2, 0.05) * s0)
    assert len(marks) >= n_min
    for i, m in enumerate(marks):  # one detection per target
        assert all(np.hypot(m.u - k.u, m.v - k.v) > 8 * s0 for k in marks[i + 1:])


def test_cup_offset_calibration_puts_the_cup_on_the_target():
    sv = SimView(cam_radial=50.0, cam_tangential=-1.0)  # the real mount differs from the configured 46.5 / 1.5
    r, f = setup(sv, (190, 10, 110))
    truth = sv.targets()
    f.find("C3")
    assert np.linalg.norm(f.last_txy - truth["C3"]) > 2.0  # the configured offset puts the cup ~3.5 mm off
    f.calibrate_offset(truth["C3"])  # the user put the cup tip on C3's cross
    assert np.allclose(f.offset, (50.0, -1.0), atol=0.3)
    for lab in ["D4", "B2"]:
        f.find(lab)
        assert np.linalg.norm(f.last_txy - truth[lab]) < 0.6, lab  # where the cup goes
    with pytest.raises(ValueError, match="really on the target"):
        f.calibrate_offset(truth["B2"] + 40.0)



def test_search_moves_coarse_until_near_then_fine():
    sv = SimView()
    r = HardwareRobot(transport=FakeSwift(boot_lines=False))
    r.move_to((190, 10, 110))
    kinds = []
    moves = []
    f = TargetFinder(r, grab=lambda: sv.render(r.get_position()), motion=kinds.append)
    g0 = r._g0
    r._g0 = lambda fw, speed, dist: (moves.append((kinds[-1] if kinds else None, dist)), g0(fw, speed, dist))[1]
    res = f.find("C3")
    assert np.linalg.norm(camera_centre(sv, res.tool) - sv.targets()["C3"]) < 0.5
    assert kinds[0] == "coarse" and kinds[-1] == "fine"
    coarse = [d for k, d in moves if k == "coarse"]
    fine = [d for k, d in moves if k == "fine"]
    assert max(coarse) > 40.0 and fine  # the long moves at the set speed ...
    i = max(j for j, (k, _d) in enumerate(moves) if k == "coarse")
    assert all(k == "fine" and d < 15.0 for k, d in moves[i + 1:])  # ... and only small, gentle ones at the end


def test_custom_target_taught_from_the_camera_is_found_again(tmp_path):
    from ccit_uarm.vision.custom_targets import TargetBook

    sv = SimView()
    r, f = setup(sv, (190, 10, 110))
    truth = sv.targets()
    f.find("C3")  # calibrates the camera and centres it on a mark (stands in for a tape mark)
    book = TargetBook(tmp_path / "custom_targets.yaml")
    z = float(r.get_position()[2])
    gray = sv.render(r.get_position())
    h, w = gray.shape
    xy = r.get_position()[:2] + f.cam_offset_at(r.get_position()[:2])
    t = book.teach("Station 1", gray, ((w - 1) / 2, (h - 1) / 2), xy, z, f.scale_at(z))
    assert TargetBook(tmp_path / "custom_targets.yaml").get("station 1").z == pytest.approx(z, abs=0.01)
    r.move_to(r.get_position() + [9.0, -7.0, 0.0])  # somewhere else
    txy, err_px, err_mm = f.find_custom(t, book.patch(t))
    assert np.linalg.norm(camera_centre(sv, r.get_position()) - truth["C3"]) < 0.3
    assert np.linalg.norm(txy - truth["C3"]) < 0.5 and err_px <= 1.0
    # a mark that isn't there (another picture): says so instead of centring on something else
    other = np.random.default_rng(0).integers(0, 255, book.patch(t).shape).astype(np.uint8)
    with pytest.raises(ValueError, match="can't see Station 1"):
        f.find_custom(t, other)
    with pytest.raises(ValueError, match="calibration-sheet"):
        book.teach("C3", gray, ((w - 1) / 2, (h - 1) / 2), xy, z, 3.0)


def test_click_to_centre_moves_the_camera_over_the_clicked_point():
    sv = SimView()
    r, f = setup(sv, (190, 10, 110))
    f.find("C3")
    pos = r.get_position()
    u, v = sv.project(pos, sv.targets()["D3"])
    f.centre_on_pixel(u, v)  # a mark 50 mm away, near the picture's edge: one move gets within a couple of mm
    assert np.linalg.norm(camera_centre(sv, r.get_position()) - sv.targets()["D3"]) < 2.5
    f.centre_on_pixel(*sv.project(r.get_position(), sv.targets()["D3"]))  # a second click, near the centre
    assert np.linalg.norm(camera_centre(sv, r.get_position()) - sv.targets()["D3"]) < 0.5


def test_a_set_floor_keeps_every_search_move_at_or_above_it(tmp_path):
    """A job's camera step with a Z: the search may not take the camera lower (user, 2026-12-11)."""
    from ccit_uarm.vision.custom_targets import TargetBook

    sv = SimView()
    r, f = setup(sv, (190, 10, 120))
    ends, one_at_a_time = [], []
    for name in ("move_to", "move_joints_together"):
        go = getattr(r, name)
        setattr(r, name, lambda *a, _go=go, **kw: (_go(*a, **kw), ends.append(float(r.get_position()[2])))[0])
    mj = r.move_joints
    r.move_joints = lambda *a, **kw: (one_at_a_time.append(1), mj(*a, **kw))[1]
    f.min_z = 115.0  # well above refine_z (80), where it would normally centre
    res = f.find("C3")  # first search: survey, probe moves, mapping, centring
    assert min(ends) >= 115.0 - 0.6 and not one_at_a_time
    assert np.linalg.norm(camera_centre(sv, res.tool) - sv.targets()["C3"]) < 1.0
    res = f.find("D4")
    assert min(ends) >= 115.0 - 0.6 and not one_at_a_time
    assert np.linalg.norm(camera_centre(sv, res.tool) - sv.targets()["D4"]) < 1.0

    # A taught mark (taught at refine_z) found from higher up: its picture is scaled to that height.
    f.min_z = None
    f.find("C3")
    pos = r.get_position()
    gray = sv.render(pos)
    h, w = gray.shape
    book = TargetBook(tmp_path / "custom_targets.yaml")
    t = book.teach("S1", gray, ((w - 1) / 2, (h - 1) / 2), pos[:2] + f.cam_offset_at(pos[:2]), float(pos[2]),
                   f.scale_at(float(pos[2])))
    r.move_to(r.get_position() + [8.0, 6.0, 45.0])
    ends.clear()
    f.min_z = float(t.z) + 40.0
    f.find_custom(t, book.patch(t))
    assert min(ends) >= f.min_z - 0.6
    assert np.linalg.norm(camera_centre(sv, r.get_position()) - sv.targets()["C3"]) < 0.5
