"""OpenMVCamera against a simulated camera speaking the IDE debug protocol (`<BBI` packets)."""

import struct

import pytest

from ccit_uarm.hw import openmv

JPEG = b"\xff\xd8" + b"frame-one" + b"\xff\xd9"
JPEG2 = b"\xff\xd8" + b"frame-two" + b"\xff\xd9"


class FakeOpenMVPort:
    def __init__(self, *_a, **_k):
        self.out = bytearray()
        self.script = b""
        self.pending_script = 0
        self.stdout = b""
        self.frames = [JPEG, JPEG, JPEG2]

    def reset_input_buffer(self):
        self.out.clear()

    def write(self, data: bytes):
        if self.pending_script:  # the script text that follows SCRIPT_EXEC
            self.script += data
            self.pending_script -= len(data)
            if self.pending_script <= 0:
                self.stdout += b"ready 119\n"  # sensor.get_id(): 0x77 = OV7725
            return
        _cmd, op, n = struct.unpack("<BBI", data)
        if op == openmv.SCRIPT_EXEC:
            self.pending_script = n
        elif op == openmv.TX_LEN:
            self.out += struct.pack("<I", len(self.stdout))
        elif op == openmv.TX_BUF:
            self.out += self.stdout[:n]
            self.stdout = self.stdout[n:]
        elif op == openmv.FB_SIZE:
            self.out += struct.pack("<III", 320, 240, len(self.frames[0]))
        elif op == openmv.FB_DUMP:
            frame = self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]
            self.out += frame[:n]

    def read(self, n: int) -> bytes:
        data, self.out = bytes(self.out[:n]), self.out[n:]
        return data

    def close(self):
        pass


@pytest.fixture
def cam(monkeypatch):
    monkeypatch.setattr(openmv.serial, "Serial", FakeOpenMVPort)
    monkeypatch.setattr(openmv.time, "sleep", lambda _s: None)
    return openmv.OpenMVCamera(port="/dev/fake")


def test_starts_the_script_and_names_the_sensor(cam):
    assert cam.sensor == "OV7725"
    assert b"sensor.snapshot()" in cam.serial.script and b"set_jb_quality(90)" in cam.serial.script


def test_grab_returns_new_jpeg_frames_only(cam):
    assert cam.grab_jpeg() == JPEG and cam.size == (320, 240)
    assert cam.grab_jpeg() == JPEG2  # the repeated frame is skipped
    with pytest.raises(TimeoutError):
        cam.grab_jpeg(timeout=0.05)  # nothing new after that
