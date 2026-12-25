"""
view.py - shows live what the autopilot sees, in a page in your own browser.

Nothing leaves the Mac: the page comes from this program (http://127.0.0.1:8765). The same
pictures are saved as a film next to the flight log.
"""

import http.server
import json
import math
import subprocess
import threading
import time

import cv2
import numpy as np

import gates as gt
from obstacles import CELL

PORT = 8765
LIME, PINK, CYAN, WHITE = (90, 255, 140), (240, 130, 240), (255, 220, 60), (255, 255, 255)

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>What the autopilot sees</title>
<meta name="viewport" content="width=device-width">
<style>
:root{--bg:#101412;--panel:#181e1b;--edge:#2a332e;--text:#e8efe9;--dim:#93a399;--lime:#8cff5a;--pink:#f082f0;--cyan:#3cdcff;--warn:#ffb84d}
*{box-sizing:border-box;margin:0}
body{background:var(--bg);color:var(--text);font:15px/1.45 -apple-system,"SF Pro Text",system-ui,sans-serif;padding:14px;min-height:100vh}
header{display:flex;align-items:baseline;gap:20px;flex-wrap:wrap;margin-bottom:12px}
h1{font-size:22px;font-weight:650;letter-spacing:-.01em}
.num{font-variant-numeric:tabular-nums;color:var(--dim)} .num b{color:var(--text);font-weight:600}
main{display:grid;grid-template-columns:minmax(0,3fr) minmax(260px,2fr);gap:12px}
@media(max-width:820px){main{grid-template-columns:1fr}}
.box{background:var(--panel);border:1px solid var(--edge);border-radius:6px;overflow:hidden}
#feed{display:block;width:100%;aspect-ratio:3/2;background:#000}
canvas{display:block;width:100%;height:100%;min-height:280px}
.key{display:flex;gap:16px;flex-wrap:wrap;padding:8px 12px;color:var(--dim);font-size:13px;border-top:1px solid var(--edge)}
.key i{display:inline-block;width:14px;height:0;border-top:3px solid;margin-right:6px;vertical-align:middle}
#gates{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0}
#gates span{border:1px solid var(--edge);border-radius:4px;padding:4px 9px;font-variant-numeric:tabular-nums;font-size:14px;color:var(--dim)}
#gates .done{background:#1f3a1d;border-color:#38692f;color:#c9f5bb} #gates .next{border-color:var(--lime);color:var(--lime)}
#log{padding:10px 12px;font-size:14px;color:var(--dim);min-height:120px} #log p{margin:1px 0} #log .bad{color:var(--warn)}
</style>
<header><h1 id="now">Waiting for the first picture</h1>
<span class="num"><b id="speed">0</b> km/h</span><span class="num"><b id="clock">0.0</b> s</span><span class="num"><b id="fps">0</b> pictures/s</span></header>
<main><div class="box"><img id="feed" alt="Camera picture with the detected gates drawn on it">
<div class="key"><span><i style="color:var(--lime)"></i>next checkpoint</span><span><i style="color:var(--pink)"></i>other checkpoints</span><span><i style="color:var(--cyan)"></i>guide line</span><span><i style="color:#fff"></i>planned way</span><span><i style="color:#b0683a"></i>trees and walls</span><span id="near" hidden>small picture: distance, red = near</span></div></div>
<div class="box"><canvas id="map"></canvas></div></main>
<div id="gates"></div><div class="box" id="log"></div>
<script>
const $=i=>document.getElementById(i),c=$("map"),g=c.getContext("2d");let last=null;
function draw(s){const r=c.getBoundingClientRect(),d=devicePixelRatio||1;if(c.width!=Math.round(r.width*d)){c.width=Math.round(r.width*d);c.height=Math.round(r.height*d)}
 const W=c.width,H=c.height,k=Math.min(W,H)/s.view,X=e=>W/2+(e-s.at[0])*k,Y=n=>H/2-(n-s.at[1])*k;g.fillStyle="#181e1b";g.fillRect(0,0,W,H);g.lineJoin="round";
 g.strokeStyle="#232c27";g.lineWidth=1;const st=10;for(let a=Math.floor((s.at[0]-s.view)/st)*st;a<s.at[0]+s.view;a+=st){g.beginPath();g.moveTo(X(a),0);g.lineTo(X(a),H);g.stroke()}for(let a=Math.floor((s.at[1]-s.view)/st)*st;a<s.at[1]+s.view;a+=st){g.beginPath();g.moveTo(0,Y(a));g.lineTo(W,Y(a));g.stroke()}
 g.fillStyle="#b0683a";for(const p of s.solid||[]){g.fillRect(X(p[0])-.2*k,Y(p[1])-.2*k,.42*k,.42*k)}
 g.fillStyle="#2a93aa";for(const p of s.line){g.fillRect(X(p[0])-1.5*d,Y(p[1])-1.5*d,3*d,3*d)}
 const path=(q,col,w)=>{if(q.length<2)return;g.strokeStyle=col;g.lineWidth=w*d;g.beginPath();q.forEach((p,i)=>i?g.lineTo(X(p[0]),Y(p[1])):g.moveTo(X(p[0]),Y(p[1])));g.stroke()};
 path(s.trail,"#5d6f64",2);path(s.route,"#ffffff",2);
 const gate=(q,col,n)=>{const a=q[2],h=q[3],x=X(q[0]),y=Y(q[1]),u=Math.cos(a)*h*k,v=Math.sin(a)*h*k;g.strokeStyle=col;g.lineWidth=5*d;g.beginPath();g.moveTo(x-u,y-v);g.lineTo(x+u,y+v);g.stroke();g.fillStyle=col;g.font=`600 ${13*d}px system-ui`;g.textAlign="center";g.textBaseline="middle";g.fillText(n,x-Math.sin(a)*15*d,y+Math.cos(a)*15*d)};
 s.done.forEach((q,i)=>gate(q,"#5fae4e",i+1));if(s.next)gate(s.next,"#8cff5a",s.done.length+1);
 g.save();g.translate(X(s.at[0]),Y(s.at[1]));g.rotate(s.heading);g.fillStyle="#fff";g.beginPath();g.moveTo(0,-11*d);g.lineTo(7*d,8*d);g.lineTo(0,4*d);g.lineTo(-7*d,8*d);g.fill();g.restore()}
async function tick(){try{const s=await(await fetch("/state")).json();if(s.at){last=s;$("now").textContent=s.now;$("speed").textContent=s.speed;$("clock").textContent=s.clock.toFixed(1);$("fps").textContent=s.fps;$("near").hidden=!s.solid;draw(s);
 $("gates").innerHTML=s.times.map((t,i)=>`<span class="done">${i+1} ✓ ${t.toFixed(1)} s</span>`).join("")+(s.over?"":`<span class="next">${s.times.length+1} next</span>`);
 $("log").innerHTML=s.log.map(e=>`<p class="${/not done|in the way|let go|lost|cannot/.test(e)?"bad":""}">${e.replace(/</g,"&lt;")}</p>`).join("")}}catch(e){}setTimeout(tick,220)}
function shot(){const i=new Image();i.onload=()=>{$("feed").src=i.src;setTimeout(shot,110)};i.onerror=()=>{if(last)$("now").textContent="The script is not running (start explore or watch)";setTimeout(shot,700)};i.src="/shot?"+Date.now()}
tick();shot();
</script></html>"""


def paint(small, sight, x=None, R=None, target=None, route=None):
    """The camera picture, twice as big, with everything the network found."""
    im = cv2.resize(small, (768, 512), interpolation=cv2.INTER_LINEAR)
    line = cv2.resize((sight["line"] > .5).astype(np.uint8), (768, 512), interpolation=cv2.INTER_NEAREST) > 0
    im[line] = (im[line] * .25 + np.array(CYAN) * .75).astype(np.uint8)
    put = lambda k: ((np.asarray(k) + .5) * 2 * 8).astype(int)
    if route is not None and x is not None and len(route) > 2:
        p = np.asarray(route)[::3]
        uv, z = gt.project(p, x, R)
        for a in range(len(p) - 1):
            if z[a] > .6 and z[a + 1] > .6 and abs(uv[a]).max() < 3000 and abs(uv[a + 1]).max() < 3000:
                cv2.line(im, tuple(int(v) for v in put(uv[a])), tuple(int(v) for v in put(uv[a + 1])), WHITE, 2, cv2.LINE_AA, 3)
    if sight.get("shown") is not None:                 # how near everything is: red one metre, blue far away
        n = np.clip(1 + np.log(np.maximum(sight["shown"], 1.) / 200) / math.log(40), 0, 1)
        im[8:136, 480:672] = cv2.applyColorMap((255 * n).astype(np.uint8), cv2.COLORMAP_TURBO)
        cv2.rectangle(im, (479, 7), (672, 136), WHITE, 1)
    for g in sight["pink"]:
        cv2.polylines(im, [put(np.clip(g["corners"], -900, 1300))], True, PINK, 2, cv2.LINE_AA, 3)
    g = sight["green"]
    if g is not None:
        k = np.clip(g["corners"], -900, 1300)
        cv2.polylines(im, [put(k)], True, (0, 0, 0), 6, cv2.LINE_AA, 3)
        cv2.polylines(im, [put(k)], True, LIME, 3, cv2.LINE_AA, 3)
        for c, sharp in zip(k, g["sharp"]):
            cv2.circle(im, tuple(int(v) for v in put(c)), 40, LIME if sharp else (60, 160, 90), -1, cv2.LINE_AA, 3)
        if target is not None and x is not None:
            text = f"{np.linalg.norm(target.spot - x):.1f} m"
            at = (int(np.clip(k[:, 0].mean() * 2 - 34, 6, 660)), int(np.clip(k[:, 1].min() * 2 - 12, 26, 500)))
            cv2.putText(im, text, at, cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(im, text, at, cv2.FONT_HERSHEY_SIMPLEX, .8, LIME, 2, cv2.LINE_AA)
    return im


class LiveView:
    RATE = 8                                               # pictures a second in the page and in the film

    def __init__(self, port=PORT, film=None, open_page=True):
        self.cond = threading.Condition()
        self.jpeg, self.state, self.n = None, {}, 0
        self.film, self.writer, self.shots = film, None, []
        self.films = threading.Lock()
        self.jobs, self.job, self.given, self.error, self.looks = threading.Condition(), None, -9., None, 0.
        view = self

        class Page(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                try:
                    if self.path.startswith("/state"):
                        self.answer("application/json", json.dumps(view.state).encode())
                    elif self.path.startswith("/shot"):    # one picture at a time: works in every browser
                        with view.cond:
                            jpeg = view.jpeg
                        if jpeg:
                            self.answer("image/jpeg", jpeg)
                        else:
                            self.send_error(503)
                    elif self.path.startswith("/feed"):
                        self.send_response(200)
                        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=picture")
                        self.end_headers()
                        n = -1
                        while True:
                            with view.cond:
                                view.cond.wait_for(lambda: view.n != n, 2)
                                n, jpeg = view.n, view.jpeg
                            if jpeg:
                                self.wfile.write(b"--picture\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                                 + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    else:
                        self.answer("text/html; charset=utf-8", PAGE.encode())
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def answer(self, kind, body):
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
        for p in range(port, port + 10):
            try:
                self.server = http.server.ThreadingHTTPServer(("127.0.0.1", p), Page)
                break
            except OSError:
                continue
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        threading.Thread(target=self.work, daemon=True).start()
        if open_page:
            subprocess.run(["open", self.url], check=False)

    def record(self, path):
        """Starts a new film (None: stop)."""
        with self.films:
            if self.writer is not None:
                self.writer.release()
            self.writer, self.film, self.next_shot = None, path, 0.

    def give(self, t, *args, **more):
        """Hands a look over to the painter's own thread. Most looks are left out: the game needs the computer."""
        if t - self.given < .9 / self.RATE:
            return
        self.given = t
        with self.jobs:
            self.job = (t, args, more)
            self.jobs.notify()

    def work(self):
        from sight import hurry
        hurry("utility")
        while True:
            with self.jobs:
                self.jobs.wait_for(lambda: self.job is not None)
                (t, args, more), self.job = self.job, None
            try:
                self.show(t, *args, **more)
            except Exception as e:                         # the page must never end a flight
                self.error = e

    def show(self, t, small, sight, x=None, R=None, heading=0., speed=0., world=None, pilot=None, now=None, over=False):
        target = world.target if world else None
        route = pilot.route.line if pilot and pilot.route is not None and pilot.mode == "go" and pilot.crossed is None else None
        im = paint(small, sight, x, R, target if target is not None and target.g is not None else None, route)
        ok, jpeg = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80])
        self.shots = [s for s in self.shots if t - s < 1.0] + [t]
        state = dict(now=now or "Watching", speed=round(3.6 * speed), fps=round(self.looks), clock=0., at=[0, 0], view=60, heading=math.radians(heading),
                     line=[], trail=[], route=[], done=[], next=None, times=[], log=[], over=over)
        if x is not None and world is not None:
            place = lambda g: [round(float(g.g[0]), 2), round(float(g.g[1]), 2), float(g.g[3]), g.half]
            p, _ = world.line.points(np.asarray(x)[:2] - 32, np.asarray(x)[:2] + 32)
            state.update(at=[round(float(x[0]), 2), round(float(x[1]), 2)], line=np.round(p[::max(1, len(p) // 400)], 1).tolist(),
                         done=[place(g) for g in world.done], next=place(target) if target is not None and target.g is not None else None)
            things = world.things
            if things is not None and things.cost is not None:     # what is solid at the drone's height
                cost, a = things.cost, things.origin
                h = int(np.clip(round((x[2] - .2) / CELL) - a[2], 1, cost.shape[2] - 2))
                i, j = np.nonzero(cost[:, :, h - 1:h + 2].max(2) >= 10)
                q = np.stack([i, j], 1)[::max(1, len(i) // 700)]
                state["solid"] = np.round((q + a[:2] + .5) * CELL, 1).tolist()
        if pilot is not None and pilot.t0 is not None:
            state.update(clock=float(pilot.wall - pilot.wall0), times=[round(float(v), 2) for v in pilot.times], trail=[[round(float(v), 1) for v in q[:2]] for q in pilot.trail[-240:]],
                         route=np.round(route[::4, :2], 1).tolist() if route is not None else [], log=[f"{a:6.1f} s  {b}" for a, b in pilot.events[-6:]])
            if now is None:
                n, far = len(pilot.times) + 1, None if target is None or target.g is None or x is None else np.linalg.norm(target.spot - x)
                state["now"] = (f"Checkpoint {n}: flown through, waiting for the game" if pilot.crossed else
                                f"Going back for checkpoint {n}" if pilot.mode == "back" else
                                f"Looking for checkpoint {n}" if far is None else f"Flying to checkpoint {n}, {far:.0f} m")
        with self.cond:
            self.jpeg, self.state, self.n = jpeg.tobytes(), state, self.n + 1
            self.cond.notify_all()
        with self.films:
            if self.film is not None:                          # always the same number of pictures a second
                if self.writer is None:
                    self.writer = cv2.VideoWriter(str(self.film), cv2.VideoWriter_fourcc(*"mp4v"), self.RATE, (768, 512))
                    self.next_shot = t
                while self.next_shot <= t and self.next_shot > t - 2:
                    self.writer.write(im)
                    self.next_shot += 1 / self.RATE
                self.next_shot = max(self.next_shot, t - 2)

    def close(self):
        self.record(None)
        self.server.shutdown()
