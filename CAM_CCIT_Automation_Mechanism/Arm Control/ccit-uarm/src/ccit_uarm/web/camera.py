"""The wrist camera behind the web UI: its own serial port, its own thread, independent of the arm.

Frames are grabbed only while a page is watching (`touch()` within the last few seconds), so the
camera's USB link isn't kept busy for nothing; the newest JPEG is kept for the MJPEG stream.
"""

import logging
import threading
import time
from pathlib import Path

from ccit_uarm.hw.openmv import FakeCamera, OpenMVCamera

log = logging.getLogger(__name__)
FAKE_FRAME = Path(__file__).parent / "static" / "img" / "fake_camera.jpg"


class CameraFeed:
    def __init__(self, port: str | None = None, fake: bool = False, idle_after: float = 5.0, render=None):
        self.port, self.fake, self.idle_after, self.render = port, fake, idle_after, render
        self.cam = None
        self.error: str | None = None
        self.connecting = False
        self.frame: bytes | None = None
        self.frame_no = 0
        self.fps = 0.0
        self.last_viewer = 0.0
        self.cond = threading.Condition()
        self._stop = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    # ------------------------------------------------------------- connection
    def connect(self) -> None:
        """Open the camera in the background (it takes a few seconds: the script warms the sensor up)."""
        if self.connecting:
            return
        self.connecting, self.error = True, None

        def work():
            try:
                self._close()
                self.cam = FakeCamera(FAKE_FRAME.read_bytes(), self.render) if self.fake else OpenMVCamera(self.port)
                log.info("camera %s on %s", self.cam.sensor, self.cam.port)
            except Exception as e:  # noqa: BLE001: any failure is shown on the page
                self.cam, self.error = None, str(e)
                log.warning("camera: %s", e)
            finally:
                self.connecting = False

        threading.Thread(target=work, daemon=True).start()

    def _close(self) -> None:
        cam, self.cam = self.cam, None
        if cam is not None:
            try:
                cam.close()
            except Exception as e:  # noqa: BLE001
                log.debug("camera close: %s", e)

    def close(self) -> None:
        self._stop.set()
        self._close()

    # ------------------------------------------------------------- frames
    def touch(self) -> None:
        self.last_viewer = time.monotonic()

    def _loop(self) -> None:
        times: list[float] = []
        while not self._stop.is_set():
            cam = self.cam
            if cam is None or time.monotonic() - self.last_viewer > self.idle_after:
                time.sleep(0.1)
                continue
            try:
                jpeg = cam.grab_jpeg()
            except Exception as e:  # noqa: BLE001: a dropped cable etc.
                log.warning("camera lost: %s", e)
                self.error = f"lost the camera ({e}): reconnect it"
                self._close()
                continue
            now = time.monotonic()
            times = [t for t in times if now - t < 2.0] + [now]
            with self.cond:
                self.frame, self.frame_no = jpeg, self.frame_no + 1
                self.fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0
                self.cond.notify_all()

    def next_frame(self, after: int, timeout: float = 2.0) -> tuple[int, bytes | None]:
        """The first frame newer than `after` (blocks up to `timeout`)."""
        self.touch()
        with self.cond:
            self.cond.wait_for(lambda: self.frame_no > after or self._stop.is_set(), timeout=timeout)
            return self.frame_no, self.frame

    def fresh_gray(self, skip: int = 2, timeout: float = 4.0):
        """A grayscale frame captured after this call (the first `skip` new frames are dropped: they may
        have been exposed while the arm was still settling)."""
        return self._fresh(skip, timeout, color=False)

    def fresh_bgr(self, skip: int = 2, timeout: float = 4.0):
        """As fresh_gray, in colour (BGR): for finding vial lids by colour."""
        return self._fresh(skip, timeout, color=True)

    def _fresh(self, skip: int, timeout: float, color: bool):
        import cv2
        import numpy as np

        if self.cam is None:
            raise ValueError(f"the camera isn't connected{': ' + self.error if self.error else ''}")
        n, jpeg = self.frame_no, None
        for _ in range(skip + 1):
            n2, jpeg = self.next_frame(n, timeout=timeout)
            if n2 == n:
                raise ValueError("no new frames from the camera")
            n = n2
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("couldn't decode a camera frame")
        return img

    def status(self) -> dict:
        cam = self.cam
        live = cam is not None and time.monotonic() - self.last_viewer < self.idle_after
        return {"connected": cam is not None, "connecting": self.connecting, "error": self.error,
                "sensor": getattr(cam, "sensor", None), "port": getattr(cam, "port", None),
                "size": list(getattr(cam, "size", (0, 0))), "fps": round(self.fps, 1) if live else 0.0}
