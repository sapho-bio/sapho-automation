import pytest

from ccit_uarm.hw import limits


@pytest.fixture(autouse=True)
def no_installed_envelope(monkeypatch):
    """Tests must not depend on the arm's measured config/joint_limits.yaml; those that want an
    envelope set robot.envelope (or pass a path) themselves."""
    real = limits.JointEnvelope.load.__func__
    monkeypatch.setattr(limits.JointEnvelope, "load",
                        classmethod(lambda cls, path=None: None if path is None else real(cls, path)))
