"""Local web UI for the arm: `uv run python -m ccit_uarm.web [--open] [--fake]`.

A small stdlib HTTP server on 127.0.0.1 (nothing outside this computer can reach it) serving the page
in static/ and a JSON API onto `Controller`. One instance at a time: if the port is already serving
the UI, `--open` just opens the browser on it and exits, so the launcher app can be double-clicked
again safely. Auto-disconnect (set on the page, saved in config/web_settings.yaml): when no page has
polled for the set time (the tab was closed), it parks the arm, lets go of it and exits, so the serial
port is never left held by a forgotten background process.
"""

import argparse
import json
import logging
import mimetypes
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from ccit_uarm import config
from ccit_uarm.kinematics import Unreachable
from ccit_uarm.script.link import FolderLink
from ccit_uarm.web.controller import Busy, Controller

log = logging.getLogger("ccit_uarm.web")
STATIC = Path(__file__).parent / "static"
mimetypes.add_type("font/woff2", ".woff2")


def _jsonable(o):
    """NumPy scalars and arrays (bool_, float64, int64, ndarray) as plain JSON values."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def make_handler(ctl: Controller, shutdown):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet: the page polls several times a second
            log.debug(fmt, *args)

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj, default=_jsonable).encode(), "application/json")

        def do_GET(self):
            if self.path.startswith("/api/camera/stream"):
                return self.stream()
            if self.path.startswith("/api/camera/frame.jpg"):
                _n, jpeg = ctl.camera.next_frame(0, timeout=3.0)
                if jpeg is None:
                    return self._send(503, b"no camera frame", "text/plain")
                return self._send(200, jpeg, "image/jpeg")
            if self.path.startswith("/api/custom/img/"):
                name = self.path.rsplit("/", 1)[1].split("?")[0]
                f = ctl.book.dir / name
                if "/" in name or ".." in name or not name.endswith(".png") or not f.is_file():
                    return self._send(404, b"no such picture", "text/plain")
                return self._send(200, f.read_bytes(), "image/png")
            if self.path == "/api/state":
                return self._json(200, ctl.snapshot())
            if self.path == "/api/workspace":
                try:
                    return self._json(200, ctl.workspace())
                except ValueError as e:
                    return self._json(409, {"error": str(e)})
            if self.path == "/api/ping":
                return self._json(200, {"app": "ccit-uarm"})
            rel = "index.html" if self.path in ("/", "/index.html") else self.path.lstrip("/").split("?")[0]
            f = (STATIC / rel).resolve()
            if STATIC.resolve() not in f.parents or not f.is_file():
                return self._send(404, b"not found", "text/plain")
            self._send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")

        def stream(self):
            """MJPEG (multipart/x-mixed-replace): an <img> shows it as live video. Ends when the page goes."""
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            n = 0
            try:
                while not ctl.closed:
                    n, jpeg = ctl.camera.next_frame(n)
                    if jpeg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                result = self.route(self.path, body)
                self._json(200, {"ok": True, **(result or {})})
            except Busy as e:
                self._json(409, {"ok": False, "error": str(e)})
            except (ValueError, Unreachable, KeyError, TypeError) as e:
                self._json(400, {"ok": False, "error": str(e)})
            except Exception as e:
                log.exception("request %s failed", self.path)
                self._json(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})

        def route(self, path: str, b: dict):
            need_arm = path not in ("/api/connect", "/api/quit", "/api/settings", "/api/camera/connect", "/api/tool",
                                    "/api/link", "/api/script/get", "/api/script/check", "/api/script/save")
            if need_arm and ctl.r is None:
                raise Busy("the arm is not connected")
            q = lambda: [float(b["q"][k]) for k in ("yaw", "a", "b")]  # noqa: E731
            steps = lambda: [(str(s["position"]), float(s["seconds"])) for s in b.get("steps", [])]  # noqa: E731
            match path:
                case "/api/connect":
                    ctl.connect()
                case "/api/preview":
                    dur = b.get("duration")
                    return {"preview": ctl.preview(q(), float(b.get("wrist", 0)),
                                                   None if dur in (None, "") else float(dur), bool(b.get("together")))}
                case "/api/move":
                    ctl.move(q(), float(b["wrist"]), float(b["duration"]), bool(b.get("together")),
                             label=str(b.get("label") or "Move"))
                case "/api/xyz/preview":
                    dur = b.get("duration")
                    return {"preview": ctl.preview_xyz([float(v) for v in b["xyz"]],
                                                       None if dur in (None, "") else float(dur))}
                case "/api/xyz/move":
                    ctl.move_xyz([float(v) for v in b["xyz"]], float(b["duration"]))
                case "/api/suction":
                    ctl.suction(bool(b["on"]))
                case "/api/suction/touch":
                    ctl.cup_touch(str(b["action"]), float(b.get("depth", 60)))
                case "/api/suction/stop":
                    ctl.stop_suction()
                case "/api/calibrate":
                    ctl.calibrate_targets()
                case "/api/job/plan":
                    return {"plan": ctl.plan_job(b.get("steps", []))}
                case "/api/job/run":
                    ctl.run_job(b.get("steps", []), str(b.get("name") or "Job"), bool(b.get("together", True)))
                case "/api/jog":
                    ctl.jog(str(b["kind"]), int(b["axis"]), float(b["delta"]))
                case "/api/custom/teach":
                    ctl.teach_custom(str(b["name"]))
                case "/api/custom/delete":
                    ctl.delete_custom(str(b["name"]))
                case "/api/lids/train":
                    ctl.lid_train(str(b["color"]), float(b["u"]), float(b["v"]), float(b.get("lid_z", 42)))
                case "/api/lids/test":
                    ctl.lid_test(str(b["color"]), float(b.get("lid_z", 42)))
                case "/api/sweep":
                    ctl.sweep(str(b["path"]), str(b["label"]))
                case "/api/lids/learning_reset":
                    ctl.lid_learning_reset()
                case "/api/lids/forget":
                    ctl.lid_forget(str(b["color"]))
                case "/api/custom/go":
                    ctl.go_custom(str(b["name"]), str(b.get("mode", "camera")), float(b.get("z", 60)))
                case "/api/camera/click":
                    ctl.click_centre(float(b["u"]), float(b["v"]))
                case "/api/link":  # the linked software (script/link.py): answered at once, busy or not
                    ctl.last_seen = time.monotonic()
                    return ctl.script.handle(b)
                case "/api/script/get":
                    return ctl.script_document()
                case "/api/script/check":
                    return ctl.script_check(b.get("data"), b.get("text"))
                case "/api/script/save":
                    return ctl.script_save(b.get("data"), b.get("text"), bool(b.get("force")))
                case "/api/job/continue":
                    return ctl.continue_job()
                case "/api/job/stop":
                    ctl.stop_job()
                case "/api/jobs/save":
                    ctl.save_job(str(b["name"]), b.get("steps", []), bool(b.get("together", True)))
                case "/api/jobs/delete":
                    ctl.delete_job(str(b["name"]))
                case "/api/limits/measure":
                    ctl.measure_limits(bool(b.get("base")), b.get("shoulder_at", []), b.get("elbow_at", []),
                                       float(b.get("speed", 4.0)), float(b.get("table_margin", 30.0)))
                case "/api/limits/install":
                    ctl.install_limits(str(b["mode"]))
                case "/api/limits/review":
                    ctl.review_limit_test(str(b["file"]))
                case "/api/limits/discard":
                    ctl.discard_limit_test()
                case "/api/motion":
                    ctl.set_motion(str(b["name"]))
                case "/api/tool":
                    ctl.set_tool(str(b["tool"]))
                case "/api/claw":
                    ctl.claw(bool(b["closed"]))
                case "/api/encoders/check":
                    ctl.check_encoders()
                case "/api/claw/turn":
                    ctl.turn_claw(float(b["angle"]))
                case "/api/claw/gripset":
                    ctl.set_grip_centre(float(b["out"]), float(b["side"]), float(b["sign"]))
                case "/api/claw/gripcal":
                    ctl.grip_cal(str(b["action"]))
                case "/api/claw/table":
                    ctl.claw_on_table()
                case "/api/claw/down":
                    ctl.claw_down(str(b["action"]), float(b["z"]))
                case "/api/home":
                    ctl.home()
                case "/api/park":
                    ctl.park()
                case "/api/positions/save":
                    ctl.save_position(str(b["name"]))
                case "/api/positions/delete":
                    ctl.delete_position(str(b["name"]))
                case "/api/path/plan":
                    return {"plan": ctl.plan_path(steps(), bool(b.get("together")))}
                case "/api/path/run":
                    ctl.run_path(steps(), bool(b.get("together")), label=str(b.get("label") or "Path"))
                case "/api/path/stop":
                    ctl.stop_after_leg()
                case "/api/paths/save":
                    ctl.save_path(str(b["name"]), steps())
                case "/api/paths/delete":
                    ctl.delete_path(str(b["name"]))
                case "/api/target/find":
                    ctl.find_target(str(b["label"]))
                case "/api/target/stop":
                    ctl.stop_find()
                case "/api/target/cup":
                    ctl.cup_to_target(str(b["label"]), float(b.get("z", 60)))
                case "/api/target/cup_offset":
                    ctl.calibrate_cup_offset()
                case "/api/target/correct":
                    ctl.correct_target(str(b["label"]))
                case "/api/target/forget":
                    ctl.forget_sheet()
                case "/api/camera/connect":
                    ctl.camera.connect()
                case "/api/settings":
                    ctl.update_settings(bool(b["auto_disconnect"]), float(b["idle_minutes"]))
                case "/api/quit":
                    ctl.disconnect() if ctl.r is not None else setattr(ctl, "closed", True)
                    threading.Thread(target=shutdown, args=(3.0,), daemon=True).start()
                case _:
                    raise KeyError(f"unknown request {path}")

    return Handler


def already_running(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ping", timeout=1) as r:
            return json.load(r).get("app") == "ccit-uarm"
    except (OSError, ValueError):
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765, help="local port for the page (default 8765)")
    ap.add_argument("--serial", help="the arm's serial device; default: find it by USB ID")
    ap.add_argument("--camera", help="the wrist camera's serial device; default: find it by USB ID")
    ap.add_argument("--fake", action="store_true", help="drive the in-memory FakeSwift (and a test-card camera)")
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    ap.add_argument("--idle-timeout", type=float, default=None,
                    help="seconds without a page before parking and exiting; overrides the page's Settings "
                         "(config/web_settings.yaml, default 30 min) for this run, e.g. for testing")
    ap.add_argument("--link-folder", help="also take linked-software messages as JSON files dropped in "
                                          "FOLDER/inbox (replies in FOLDER/outbox); see script/link.py")
    ap.add_argument("-v", action="store_true", help="debug logging")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.v else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    url = f"http://127.0.0.1:{args.port}/"
    if already_running(args.port):
        log.info("already running at %s", url)
        if args.open:
            webbrowser.open(url)
        return

    ctl = Controller(port=args.serial, fake=args.fake, camera_port=args.camera)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), None)

    def shutdown(delay: float = 0.0):
        time.sleep(delay)
        while ctl.busy_label is not None:  # let a park / disconnect finish
            time.sleep(0.2)
        server.shutdown()

    server.RequestHandlerClass = make_handler(ctl, shutdown)
    ctl.connect()
    ctl.camera.connect()

    def watchdog():
        """Auto-disconnect (the page's Settings): park, let go and exit once no page has polled for the
        set time, so a closed tab doesn't leave the serial port held. Re-reads the setting every second."""
        start = time.monotonic()
        while not ctl.closed:
            time.sleep(1.0)
            if args.idle_timeout is not None:
                limit = args.idle_timeout
            elif ctl.settings.get("auto_disconnect", True):
                limit = 60.0 * float(ctl.settings.get("idle_minutes", 30.0))
            else:
                continue
            grace = max(2 * limit, 10.0) if args.idle_timeout is not None else max(limit, 60.0)
            idle = time.monotonic() - ctl.last_seen
            if ctl.script.enabled:  # running on its own for the linked software: no page needed
                continue
            if time.monotonic() - start > grace and idle > limit and ctl.busy_label is None:
                log.info("no page for %.0f s: parking and exiting", idle)
                try:
                    ctl.disconnect()
                except Exception as e:  # noqa: BLE001
                    log.warning("could not start disconnect: %s", e)
                shutdown(1.0)
                return

    threading.Thread(target=watchdog, daemon=True).start()
    ctl.script.start()  # the script's pump: runs what the linked software queues, when autonomy is on
    if args.link_folder:
        FolderLink(ctl.script, Path(args.link_folder)).start()
    log.info("serving %s (config in %s)", url, config.CONFIG_DIR)
    if args.open:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ctl.camera.close()
        if ctl.r is not None:  # Ctrl-C or an unexpected exit: still leave the arm parked
            try:
                ctl.r.park()
                ctl.r.close()
            except Exception as e:  # noqa: BLE001
                log.warning("could not park on exit: %s", e)
        log.info("stopped")


if __name__ == "__main__":
    main()
