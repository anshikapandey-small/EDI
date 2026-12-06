"""Durable event delivery for the two bus cameras."""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "bus_state"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class EventQueue:
    def __init__(self, role, trip):
        self.role, self.trip = role, trip
        self.url = os.getenv("BUS_API_URL", "http://127.0.0.1:8765/events")
        parsed = urlparse(self.url)
        if parsed.scheme != "https" and not (
            parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "::1", "localhost"}
        ):
            raise ValueError("Use HTTPS for a remote BUS_API_URL.")
        self.token = os.getenv("BUS_CAMERA_TOKEN")
        if not self.token:
            raise ValueError("Set BUS_CAMERA_TOKEN using the camera credential from bus_server.py init.")
        STATE.mkdir(mode=0o700, exist_ok=True)
        self.path = STATE / f"{role}-queue.sqlite"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS events (trip, name, body, sent INTEGER DEFAULT 0, PRIMARY KEY(trip,name))")
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.worker = threading.Thread(target=self.deliver, daemon=True)
        self.worker.start()

    def record(self, name):
        body = json.dumps(dict(trip_id=self.trip, name=name, event=self.role,
                               observed_at=datetime.now(timezone.utc).isoformat()))
        with closing(sqlite3.connect(self.path)) as db, db:
            added = db.execute("INSERT OR IGNORE INTO events(trip,name,body) VALUES(?,?,?)",
                               (self.trip, name, body)).rowcount
        if added:
            print(f"Queued {self.role} for {name}", flush=True)
            self.wake.set()

    def deliver(self):
        opener = build_opener(NoRedirect())
        while True:
            self.wake.clear()
            with closing(sqlite3.connect(self.path)) as db:
                for trip, name, body in db.execute("SELECT trip,name,body FROM events WHERE sent=0 ORDER BY rowid").fetchall():
                    request = Request(self.url, data=body.encode(), headers={
                        "Content-Type": "application/json", "Authorization": "Bearer " + self.token})
                    try:
                        with opener.open(request, timeout=4) as response:
                            if not 200 <= response.status < 300:
                                raise OSError("API did not acknowledge event")
                        with db:
                            db.execute("UPDATE events SET sent=1 WHERE trip=? AND name=?", (trip, name))
                        print(f"API acknowledged {self.role} for {name}", flush=True)
                    except OSError as exc:
                        print(f"API delivery pending ({exc}); retained for retry.", flush=True)
                        break
            if self.stop.is_set():
                return
            self.wake.wait(3)

    def close(self):
        self.stop.set()
        self.wake.set()
        self.worker.join(timeout=5)


def beep():
    """Use a native audio player where available; always print a visible alert."""
    print("ALERT: Face unverified. Please check manually.", flush=True)
    sound = str(ROOT / "alert.wav")
    try:
        if sys.platform == "win32":
            import winsound
            winsound.PlaySound(sound, winsound.SND_FILENAME | winsound.SND_ASYNC)
            return
        for player in ("paplay", "aplay", "afplay"):
            executable = shutil.which(player)
            if executable:
                subprocess.Popen([executable, sound], stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
                return
    except (OSError, RuntimeError):
        pass
    print("\a", end="", flush=True)
