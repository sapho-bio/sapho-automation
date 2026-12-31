"""How the linked software's messages reach the ScriptHost. Which link the final software uses isn't decided
(2026-12-14), so every transport is a thin adapter around ScriptHost.handle(message) -> reply:

- HTTP (always on): POST a JSON message to http://127.0.0.1:8765/api/link; the reply is JSON
  (web/server.py). Answered at once, even while the arm is busy.
- Folder: drop `<anything>.json` (one message) into an inbox folder; the reply appears in the outbox folder
  as `<same name>.reply.json`, and the message file moves to `done/`. `FolderLink(host, folder).start()`.

A socket or serial link would be another ~20 lines of the same shape.
"""

import json
import threading
import time
from pathlib import Path


class FolderLink:
    def __init__(self, host, folder: Path, poll: float = 0.5):
        self.host = host
        self.inbox = Path(folder) / "inbox"
        self.outbox = Path(folder) / "outbox"
        self.done = Path(folder) / "done"
        for d in (self.inbox, self.outbox, self.done):
            d.mkdir(parents=True, exist_ok=True)
        self.poll = poll
        self._thread = None

    def once(self) -> int:
        """Handle every message waiting in the inbox (oldest first). Returns how many."""
        n = 0
        for f in sorted(self.inbox.glob("*.json"), key=lambda p: p.stat().st_mtime):
            try:
                msg = json.loads(f.read_text())
                reply = self.host.handle(msg)
            except Exception as e:  # noqa: BLE001 (a bad message gets an error reply, not a dead link)
                reply = {"ok": False, "error": str(e)}
            (self.outbox / f"{f.stem}.reply.json").write_text(json.dumps(reply, indent=1, default=str))
            f.replace(self.done / f.name)
            n += 1
        return n

    def start(self) -> None:
        def loop():
            while True:
                self.once()
                time.sleep(self.poll)
        if self._thread is None:
            self._thread = threading.Thread(target=loop, name="folder-link", daemon=True)
            self._thread.start()
