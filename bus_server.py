"""Loopback demo API and private parent trip viewer."""
import argparse
import hashlib
import json
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from bus_events import STATE

PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>Bus trip updates</title><h1>Bus trip updates</h1><form>
<label>Parent access code <input id="code" type="password" required></label>
<button>View trips</button></form><p id="msg"></p><div id="trips"></div>
<script>
let timer;
async function refresh(){
 try{
 const r=await fetch('/trips',{headers:{Authorization:'Bearer '+code.value}});
 if(!r.ok) throw Error(r.status===403?'Invalid parent code':'Updates unavailable');
 const trips=await r.json(); document.querySelector('#trips').replaceChildren();
 for (const t of trips){
 const p=document.createElement('p');
 const local=s=>s?new Date(s).toLocaleString():'No scan recorded';
 p.textContent=t.name+' | '+t.trip_id+' | Boarded: '+local(t.boarding_at)+' | Left: '+local(t.leaving_at);
 document.querySelector('#trips').append(p);
 }
 msg.textContent=trips.length?'Updated '+new Date().toLocaleTimeString():'No scans recorded yet.';
 }catch(e){document.querySelector('#trips').replaceChildren();msg.textContent=e.message;}
}
document.querySelector('form').onsubmit=e=>{e.preventDefault();clearInterval(timer);refresh();timer=setInterval(refresh,5000)};
</script>"""


def db_open():
    STATE.mkdir(exist_ok=True, mode=0o700)
    return sqlite3.connect(STATE / "server.sqlite")


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def setup():
    with closing(db_open()) as db, db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS credentials (hash TEXT PRIMARY KEY, role TEXT, name TEXT);
        CREATE TABLE IF NOT EXISTS scans (trip TEXT,name TEXT,kind TEXT,stamp TEXT,
            PRIMARY KEY(trip,name,kind));
        """)


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, obj, html=False):
        data = (obj if html else json.dumps(obj)).encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8" if html else "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def identity(self, db):
        header = self.headers.get("Authorization", "")
        if header.startswith("Bearer "):
            return db.execute("SELECT role,name FROM credentials WHERE hash=?",
                              (digest(header[7:]),)).fetchone()
        return None

    def do_GET(self):
        if self.path == "/":
            return self.reply(200, PAGE, True)
        if self.path != "/trips":
            return self.reply(404, {})
        with closing(db_open()) as db:
            who = self.identity(db)
            if not who or who[0] != "parent":
                return self.reply(403, {})
            rows = db.execute("""SELECT trip,name,
               min(case when kind='boarding' then stamp end),
               min(case when kind='leaving' then stamp end)
               FROM scans WHERE name=? GROUP BY trip,name ORDER BY max(stamp) DESC""", (who[1],))
            self.reply(200, [dict(zip(("trip_id","name","boarding_at","leaving_at"), r)) for r in rows])

    def do_POST(self):
        if self.path != "/events":
            return self.reply(404, {})
        with closing(db_open()) as db, db:
            who = self.identity(db)
            if not who or who[0] != "camera":
                return self.reply(403, {})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError
                obj = json.loads(self.rfile.read(size))
                trip, name, kind, stamp = (obj[k] for k in ("trip_id","name","event","observed_at"))
                if not all(isinstance(v,str) and 0 < len(v.strip()) <= 160 for v in (trip,name,kind,stamp)):
                    raise ValueError
                if kind not in {"boarding","leaving"}:
                    raise ValueError
                parsed = datetime.fromisoformat(stamp)
                if parsed.tzinfo is None:
                    raise ValueError
                stamp = parsed.astimezone(timezone.utc).isoformat()
            except (KeyError, ValueError, TypeError):
                return self.reply(400, {"error":"Invalid event"})
            db.execute("""INSERT INTO scans VALUES(?,?,?,?) ON CONFLICT(trip,name,kind)
                       DO UPDATE SET stamp=min(stamp,excluded.stamp)""", (trip,name,kind,stamp))
            db.commit()
        self.reply(200, {"received":True})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["init","parent","serve"])
    p.add_argument("name", nargs="?")
    args = p.parse_args()
    setup()
    if args.command == "serve":
        print("Parent viewer at http://127.0.0.1:8765", flush=True)
        with ThreadingHTTPServer(("127.0.0.1",8765), Handler) as server:
            server.serve_forever()
        return
    if args.command == "parent" and not args.name:
        p.error("Supply the child's exact enrollment folder name")
    role = "camera" if args.command == "init" else "parent"
    token = secrets.token_urlsafe(32)
    with closing(db_open()) as db, db:
        db.execute("INSERT INTO credentials VALUES(?,?,?)",(digest(token),role,args.name))
    print(f"New {role} access code (copy now): {token}")


if __name__ == "__main__":
    main()
