import numpy as np
import pytest

from ccit_uarm.kinematics import ArmGeometry, Unreachable, fk, ik, reachable


@pytest.fixture
def geo():
    return ArmGeometry.from_config("suction")


def test_ik_fk_round_trip(geo):
    rng = np.random.default_rng(0)
    n_ok = 0
    for _ in range(500):
        r, th, z = rng.uniform(100, 320), rng.uniform(-np.pi / 2, np.pi / 2), rng.uniform(0, 200)
        p = np.array([r * np.cos(th), r * np.sin(th), z])
        try:
            q = ik(geo, p)
        except Unreachable:
            continue
        n_ok += 1
        np.testing.assert_allclose(fk(geo, q), p, atol=1e-9)
    assert n_ok > 250


def test_task_workspace_reachable(geo):
    # A broad band of radii, yaws and heights must be reachable with the config geometry.
    for r in (150, 200, 250, 285):
        for th in np.deg2rad([-60, 0, 45, 88]):
            for z in (35, 48, 130, 150):
                assert reachable(geo, (r * np.cos(th), r * np.sin(th), z)), (r, th, z)


def test_limits(geo):
    with pytest.raises(Unreachable):
        ik(geo, (-100, 0, 100))  # behind the base: yaw limit
    with pytest.raises(Unreachable):
        ik(geo, (400, 0, 100))  # too far
