"""Talk to the arm app as the linked software would, and check a script.

    uv run python scripts/link.py check [config/script.yaml]       # what's wrong with a script, before running it
    uv run python scripts/link.py send '{"type": "query", "what": "status"}'
    uv run python scripts/link.py enable                           # autonomy on (off at every launch)
    uv run python scripts/link.py run swap from="Rack 1" to="Rack 2" color=grey
    uv run python scripts/link.py event test_done station="Rack 1"
    uv run python scripts/link.py signal vial_loaded
    uv run python scripts/link.py events [since]                   # events the script emitted
    uv run python scripts/link.py reload                           # after editing config/script.yaml

The app must be running (CCIT Arm Control, or `uv run python -m ccit_uarm.web`).
"""

import json
import sys
import urllib.error
import urllib.request

from ccit_uarm.script.engine import SCRIPT_FILE, check, load_script

URL = "http://127.0.0.1:8765/api/link"


def send(msg: dict) -> dict:
    req = urllib.request.Request(URL, json.dumps(msg).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read() or b"{}") or {"ok": False, "error": str(e)}


def kv(args) -> dict:
    out = {}
    for a in args:
        k, _, v = a.partition("=")
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def main(argv) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "check":
        path = rest[0] if rest else SCRIPT_FILE
        problems = check(load_script(path))
        print("\n".join(problems) if problems else f"{path}: no problems found")
        return 1 if problems else 0
    msg = {"send": lambda: json.loads(rest[0]),
           "enable": lambda: {"type": "enable", "on": True},
           "disable": lambda: {"type": "enable", "on": False},
           "run": lambda: {"type": "run", "routine": rest[0], "params": kv(rest[1:])},
           "event": lambda: {"type": "event", "name": rest[0], "data": kv(rest[1:])},
           "signal": lambda: {"type": "signal", "name": rest[0]},
           "events": lambda: {"type": "query", "what": "events", "since": int(rest[0]) if rest else 0},
           "status": lambda: {"type": "query", "what": "status"},
           "stop": lambda: {"type": "stop"},
           "reload": lambda: {"type": "reload"}}.get(cmd)
    if msg is None:
        print(f"unknown command {cmd}\n{__doc__}")
        return 2
    print(json.dumps(send(msg()), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
