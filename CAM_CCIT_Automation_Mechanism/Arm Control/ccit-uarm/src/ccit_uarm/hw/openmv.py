"""The wrist camera, an OpenMV Cam M7 (OV7725), as a JPEG frame source through the OpenMV IDE's debug protocol.

Ported from sapho-uarm (hw/openmv.py, verified on this camera 2026-10-07; firmware 2.3.0), without OpenCV:
the camera's frame buffer is already JPEG, so frames are passed on as JPEG bytes (the web page shows them
as they are). Nothing has to be installed on the camera: opening its USB serial port at the magic 12 Mbaud
puts the firmware in IDE-debug mode, where we run a script (`SCRIPT`: a snapshot loop) and read the frame
buffer back. Packets are `<BBI` = (0x30, opcode, length), as in openmv/tools/pyopenmv.py. The OpenMV IDE and
this class can't hold the port at the same time.
"""

import struct
import time

import serial
from serial.tools import list_ports

USB_ID = (0x1209, 0xABD1)  # "OpenMV Virtual Comm Port in FS Mode"; the arm is 2341:0042
IDE_BAUD = 12_000_000
CMD, FB_SIZE, FB_DUMP, SCRIPT_EXEC, SCRIPT_STOP, TX_LEN, TX_BUF = 0x30, 0x81, 0x82, 0x05, 0x06, 0x8E, 0x8F
SENSORS = {0x77: "OV7725", 0x26: "OV2640", 0x56: "OV5640", 0x60: "MT9V034"}

# Automatic exposure and gain stay on: sapho-uarm locked them after the warm-up for repeatable frames, but
# then the lock depends on what the camera saw while warming up; on 2026-12-08 it locked dark and the white
# page came out saturated, hiding the targets. White balance is still locked (colour doesn't matter here).
# `set_jb_quality` raises the frame buffer's JPEG quality from the IDE's default (~3 KB QVGA, blocky).
SCRIPT = """
import sensor
sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QVGA)
sensor.skip_frames({warmup})
try:
    sensor.set_jb_quality({quality})
except Exception as e:
    print("jb_quality:", e)
sensor.set_auto_whitebal(False)
print("ready", sensor.get_id())
while True:
    sensor.snapshot()
"""


def find_port() -> str:
    for p in list_ports.comports():
        if (p.vid, p.pid) == USB_ID:
            return p.device
    raise RuntimeError("no OpenMV camera found on USB (1209:abd1): check its cable, and that the OpenMV IDE "
                       "isn't connected to it")


class OpenMVCamera:
    def __init__(self, port: str | None = None, quality: int = 90, warmup: int = 30):
        self.port = port or find_port()
        self.serial = serial.Serial(self.port, IDE_BAUD, timeout=1.0)
        time.sleep(0.3)  # commands sent the instant the port opens can go unanswered (2026-10-07)
        self.serial.reset_input_buffer()
        self._send(SCRIPT_STOP, 0)
        time.sleep(0.5)
        script = SCRIPT.format(quality=quality, warmup=warmup).encode()
        self._send(SCRIPT_EXEC, len(script))
        self.serial.write(script)
        self._last = None
        self.size = (0, 0)
        self.sensor = self.wait_ready()

    def _send(self, op: int, length: int) -> None:
        self.serial.write(struct.pack("<BBI", CMD, op, length))

    def stdout(self) -> str:
        """Whatever the camera script printed since the last call."""
        self.serial.reset_input_buffer()
        self._send(TX_LEN, 4)
        reply = self.serial.read(4)
        if len(reply) < 4:
            return ""  # no answer this time: callers poll
        n = struct.unpack("<I", reply)[0]
        if not n or n > 1 << 16:
            return ""
        self._send(TX_BUF, n)
        return self.serial.read(n).decode(errors="replace")

    def wait_ready(self, timeout: float = 10.0) -> str:
        """Wait for the script's "ready <sensor id>" line; returns the sensor's name."""
        out, end = "", time.monotonic() + timeout
        while time.monotonic() < end:
            out += self.stdout()
            if "ready" in out:
                try:
                    sid = int(out.split("ready", 1)[1].split()[0])
                    return SENSORS.get(sid, f"sensor 0x{sid:02x}")
                except (IndexError, ValueError):
                    return "unknown sensor"
            if "Error" in out and "IDE interrupt" not in out.split("Error")[-1]:
                raise RuntimeError(f"camera script failed:\n{out}")
            time.sleep(0.3)
        raise RuntimeError(f"camera script never reported ready:\n{out}")

    def grab_jpeg(self, timeout: float = 3.0) -> bytes:
        """The newest frame as JPEG bytes. Waits for a frame different from the previous one."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.serial.reset_input_buffer()
            self._send(FB_SIZE, 12)
            hdr = self.serial.read(12)
            if len(hdr) < 12:
                continue
            w, h, size = struct.unpack("<III", hdr)
            if not w or w > 4096 or h > 4096:  # no frame yet, or console text still draining
                time.sleep(0.02)
                continue
            if size <= 2:
                raise RuntimeError(f"the camera sent an uncompressed {w}x{h} frame; expected JPEG")
            self._send(FB_DUMP, size)
            buf = self.serial.read(size)
            if len(buf) < size or buf == self._last or buf[:2] != b"\xff\xd8":
                time.sleep(0.01)
                continue
            self._last = buf
            self.size = (w, h)
            return buf
        raise TimeoutError("no new frame from the camera")

    def close(self) -> None:
        try:
            self._send(SCRIPT_STOP, 0)
        finally:
            self.serial.close()


class FakeCamera:
    """Stands in for the camera with `--fake`: `render()` (a grayscale frame, e.g. vision.sim's view of the
    sheet from the fake arm's pose) or a still test card, at ~15 fps."""

    def __init__(self, jpeg: bytes, render=None):
        self.port, self.sensor, self.size, self._jpeg, self.render = "fake", "simulated", (320, 240), jpeg, render

    def grab_jpeg(self, timeout: float = 3.0) -> bytes:
        time.sleep(1 / 15)
        if self.render is not None:
            import cv2

            img = self.render()
            if img is not None:
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    return buf.tobytes()
        return self._jpeg

    def close(self) -> None:
        pass
