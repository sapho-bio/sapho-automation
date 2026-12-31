"""Line protocol for the uArm Swift Pro over USB serial (115200 baud, USB CDC).

Verified against the uArm Swift Pro Developer Manual v1.0.6 and the v3.2.0
firmware source (2026-09-24):

    we send      #<n> <gcode>\\n
    it answers   $<n> ok [payload]      or      $<n> E<code> [text]
    it pushes    @<k> ...               unsolicited reports, at any time

A reader thread sorts replies from reports, so a report can never be taken for
the answer to a pending command. One command is in flight at a time; the SDK
allows two, but the arm is never the bottleneck and one keeps the code simple.
Opening the port asserts DTR, which resets the Arduino Mega inside the arm, so
`wait_ready` polls until the firmware answers again.
"""

import logging
import queue
import threading
import time

log = logging.getLogger(__name__)

SWIFT_USB_IDS = {(0x2341, 0x0042), (0x1A86, 0x7523)}  # Arduino Mega 2560; CH340 clones
ERRORS = {
    20: "command not exist",
    21: "parameter error",
    22: "address out of range",
    23: "command buffer full",
    24: "power unconnected",
    25: "fail",
    26: "routine unavailable",
}


class SwiftError(RuntimeError):
    pass


class SwiftTimeout(SwiftError):
    pass


def find_port() -> str:
    """The Swift Pro's serial device, found by USB vendor/product ID."""
    from serial.tools import list_ports

    for p in list_ports.comports():
        if (p.vid, p.pid) in SWIFT_USB_IDS:
            return p.device
    raise SwiftError("no uArm Swift Pro on USB (expected VID:PID 2341:0042). "
                     "Is it switched on and on a data cable?")


def _error_code(tok: str) -> int | None:
    return int(tok[1:]) if len(tok) > 1 and tok[0] in "Ee" and tok[1:].isdigit() else None


class SwiftSerial:
    def __init__(self, port: str | None = None, baud: int = 115200, timeout: float = 2.0, transport=None,
                 boot_delay: float = 3.0):
        """`transport` is anything with read/in_waiting/write/close (pyserial or FakeSwift).

        Nothing is sent for `boot_delay` after opening a real port: the DTR reset puts the
        Mega into its bootloader for about a second, and bytes arriving then are eaten by
        the bootloader, after which the firmware never answered (seen 2026-09-25).
        """
        if transport is None:
            import serial

            transport = serial.Serial(port or find_port(), baud, timeout=0.05)
        else:
            boot_delay = 0.0
        self.ser = transport
        self._quiet_until = time.monotonic() + boot_delay
        self.timeout = timeout
        self._lock = threading.Lock()
        self._cnt = 0
        self._pending: dict[int, queue.Queue] = {}
        self.reports: queue.Queue[str] = queue.Queue()
        self.on_report = None
        self._closed = False
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    # --------------------------------------------------------------- reading
    def _reader(self) -> None:
        buf = b""
        while not self._closed:
            try:
                chunk = self.ser.read(max(1, self.ser.in_waiting))
            except Exception:
                if self._closed:
                    return
                raise
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                self._dispatch(raw.decode(errors="replace").strip())

    def _dispatch(self, line: str) -> None:
        if not line:
            return
        log.debug("<- %s", line)
        if line.startswith("$"):
            head, _, rest = line[1:].partition(" ")
            q = self._pending.get(int(head)) if head.isdigit() else None
            if q is None:
                log.warning("uarm: unexpected reply %r", line)
            else:
                q.put(rest)
        elif line.startswith("@"):
            self.reports.put(line)
            if self.on_report:
                self.on_report(line)
        else:
            log.info("uarm: %s", line)  # boot banner, Marlin echo lines

    # --------------------------------------------------------------- writing
    def command(self, cmd: str, timeout: float | None = None) -> list[str]:
        """Send one G-code and return the reply tokens after `ok`. Raises SwiftError / SwiftTimeout."""
        timeout = timeout or self.timeout
        with self._lock:
            self._cnt = self._cnt % 9999 + 1
            n = self._cnt
            q: queue.Queue = queue.Queue()
            self._pending[n] = q
            try:
                line = f"#{n} {cmd}\n"
                log.debug("-> %s", line.strip())
                self.ser.write(line.encode())
                self.ser.flush()
                try:
                    rest = q.get(timeout=timeout)
                except queue.Empty:
                    raise SwiftTimeout(f"no reply to {cmd!r} within {timeout} s") from None
            finally:
                self._pending.pop(n, None)
        toks = rest.split()
        if not toks:
            raise SwiftError(f"empty reply to {cmd!r}")
        code = _error_code(toks[0])
        if code is not None:
            raise SwiftError(f"{cmd!r} -> E{code} ({ERRORS.get(code, 'unknown')}) {' '.join(toks[1:])}")
        if toks[0].lower() != "ok":
            raise SwiftError(f"unexpected reply {rest!r} to {cmd!r}")
        # The v3.2 firmware answers an unreachable G0 with `ok E22 unreachable`.
        code = _error_code(toks[1]) if len(toks) > 1 else None
        if code is not None:
            raise SwiftError(f"{cmd!r} -> ok E{code} ({ERRORS.get(code, 'unknown')}) {' '.join(toks[2:])}")
        return toks[1:]

    def values(self, cmd: str) -> dict[str, float]:
        """Reply tokens like `X100.00 Y0.00` as {'X': 100.0, 'Y': 0.0}."""
        return {t[0]: float(t[1:]) for t in self.command(cmd)}

    def wait_ready(self, timeout: float = 10.0) -> bool:
        """Wait for the firmware to answer after the DTR reset. Returns the 12 V power state."""
        time.sleep(max(0.0, self._quiet_until - time.monotonic()))
        end = time.monotonic() + timeout
        while True:
            try:
                return self.command("P2234", timeout=0.5)[0] == "V1"
            except SwiftTimeout:
                if time.monotonic() > end:
                    raise SwiftTimeout(f"the arm did not answer within {timeout} s of opening the port") from None

    def close(self) -> None:
        self._closed = True
        try:
            self.ser.close()
        except Exception:
            pass
