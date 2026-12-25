"""
course.py - makes a complete map of a race from one flight of yours (watch).

The game shows a split time about 0.05 s after every checkpoint, and the panel tells where the drone was at that moment.
So the flight itself says where every checkpoint is and in which order they come. The place and the direction of most
of them were also measured by the eyes; those are more exact and are used where they fit. After this, explore knows
the whole race from the start and flies it like one that it has flown before.

    env/bin/python course.py                  (shows what is known about every race that you flew)
"""
import csv
import json
import math
import pathlib
import threading

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
LATE = .05                                             # seconds from a checkpoint to its split time
BOX = 1.2                                              # seconds that the split time stays in the picture


def wrap(a):
    return (a + 180) % 360 - 180


class Way:
    """The flight: time, place, direction."""

    def __init__(self, folder):
        rows = [r for r in csv.DictReader((folder / "flight.csv").open()) if None not in r.values()]
        n = lambda *k: np.array([[float(r[q]) for q in k] for r in rows])
        self.first = rows[0]
        self.t, self.x, self.counted = n("t")[:, 0], n("east", "north", "up"), n("counted")[:, 0].astype(int)

    def at(self, t):
        return np.array([np.interp(t, self.t, self.x[:, k]) for k in range(3)])

    def going(self, t):
        d = self.at(t + .08) - self.at(t - .12)
        return d / max(np.linalg.norm(d), 1e-6)

    def through(self, g, a, b):
        """When was gate g flown through between the times a and b? Returns (time, metres from its middle) or None."""
        i = np.flatnonzero((self.t >= a) & (self.t <= b))
        if len(i) < 2:
            return None
        h = math.radians(g[3])
        face, best = np.array([math.sin(h), math.cos(h), 0]), None
        d = (self.x[i] - g[:3]) @ face
        for k in np.flatnonzero(d[:-1] * d[1:] <= 0):
            s = d[k] / (d[k] - d[k + 1]) if d[k] != d[k + 1] else 0.
            p = self.x[i[k]] + s * (self.x[i[k + 1]] - self.x[i[k]])
            off = float(np.linalg.norm(p - g[:3]))
            if off < 1.25 * g[4] and (best is None or off < best[1]):
                best = (float(self.t[i[k]] + s * (self.t[i[k + 1]] - self.t[i[k]])), off)
        return best


def boxes(folder, counted):
    """(The moment of the START gate, the moments when a split time appeared), counted again in the saved pictures: a box is there for 1.2 seconds, so a
    longer one was two. counted: when the live counter said so; those times are more exact, but sometimes one too many."""
    import cv2
    from screen import title_bar
    from splits import Counter
    see, runs, corner, times = Counter(HERE / "box.onnx"), [], [], []
    files = sorted((folder / "frames").glob("*.jpg"))
    bars = [title_bar(cv2.resize(im[:34], None, fx=2, fy=2)) for f in files[::max(1, len(files) // 30)] if (im := cv2.imread(str(f))) is not None]
    bars = sorted(b for b in bars if b is not None)
    top = round(bars[len(bars) // 2] / 2) if bars else 0      # height of the window's title bar in the saved pictures
    for f in files:
        im = cv2.imread(str(f))
        if im is None:
            continue
        t, on = int(f.stem) / 1000, see.shown(see.part(im, top))
        im = im[top:]
        h, w = im.shape[:2]                            # the corner with "Time" and "Laps"
        c = cv2.resize(im[int(.09 * h):int(.21 * h), int(.02 * w):int(.10 * w)], (54, 49)).min(2).astype(np.float32)
        c = np.clip(c - cv2.blur(c, (9, 9)), 0, 50)
        c[13:31] = 0                                   # but not the running digits
        corner.append((c - c.mean()) / (c.std() + 1e-3))
        times.append(t)
        if on and runs and t - runs[-1][1] < .28:
            runs[-1][1] = t
        elif on:
            runs.append([t, t])
    out = []
    for a, b in runs:
        if b - a < .35:                                # leaves or a wall that look like a box for a moment
            continue
        starts = [a - .05]
        if b - a > BOX + .25:                          # the next checkpoint came before the box was gone
            starts += [b - BOX - i * BOX for i in range(int((b - a - .25) / BOX))][::-1]
        for s in starts:
            near = [c for c in counted if abs(c - s) < .22]
            out.append(min(near, key=lambda c: abs(c - s)) if near else s)
    # "Time" and "Laps" appear when the START gate is flown through. What they look like is learned from the rest of the race
    start, times, corner = None, np.array(times), np.array(corner)
    if out and (times > out[0]).sum() > 20:
        word = np.median(corner[times > out[0]][::3], 0)
        fits = (corner * word).mean((1, 2)) / (word.std() + 1e-3) > .4
        if fits[:8].mean() > .7:
            start = -1.                                # they were there from the first moment: this race has no START gate
        elif fits[times > out[0]].mean() > .7:
            k = np.flatnonzero(fits[:-3].astype(int) + fits[1:-2] + fits[2:-1] + fits[3:] >= 3)
            k = k[fits[k]]
            start = float(times[k[0]]) - .05 if len(k) and k[0] > 0 else None
    return start, out


def course(folder):
    """The race as dict(start_digits, start_heading, gates [east, north, up, heading, half size], sure, complete), or None."""
    r = json.loads((folder / "result.json").read_text())
    way, seen = Way(folder), [np.array(g, float) for g in r.get("map", [])]
    if len(way.t) < 100:
        return None
    done = []                                          # (time, gate, measured by the eyes?)

    def best(a, b):
        found = [(q[1], q[0], k) for k, g in enumerate(seen) if (q := way.through(g, a, b))]
        return min(found, default=None)

    def add(t, k):
        g, v = seen[k].copy() if k is not None else None, way.going(t)
        if g is None:                                  # the eyes did not measure it: it is where the drone was
            g = np.array([*way.at(t), math.degrees(math.atan2(v[0], v[1])) if math.hypot(v[0], v[1]) > .3 else 0., 1.3])
        elif abs(wrap(math.degrees(math.atan2(v[0], v[1])) - g[3])) > 90:
            g[3] = (g[3] + 180) % 360                  # flown through from the other side
        done.append((t, g, k))
    start, times = boxes(folder, way.t[np.flatnonzero(np.diff(way.counted) > 0) + 1])
    if start is None:
        return None                                    # a map without its first gate would only confuse
    if start > 0:
        q = best(start - .3, start + .15)
        add(q[1] if q is not None else start, q[2] if q is not None else None)
    for t in times:
        q = best(t - .4, t + .06)
        if not done or q is None or q[2] != done[-1][2] or t - done[-1][0] > 2:
            add(q[1] if q is not None else t - LATE, q[2] if q is not None else None)
    if len(done) < 3:
        return None
    # at the last one the results appear instead of a split time, so the recording ends there, in full flight
    end, last = best(way.t[-1] - .8, way.t[-1]), float(way.t[-1])
    over = r.get("message") == "The race was over." and last > done[-1][0] + .5 and np.linalg.norm(way.at(last) - way.at(last - .3)) > .5
    if over:
        add(end[1] if end is not None else last, end[2] if end is not None else None)
    gates, sure = [g for _, g, _ in done], [k is not None for _, _, k in done]
    lap = laps(gates)
    for a in range(len(gates) - lap if lap else 0):    # every lap goes through the same gates: use what is known best for all of them
        same = [b for b in range(a, len(gates), lap) if np.linalg.norm(gates[b][:3] - gates[a][:3]) < 5]
        good = [b for b in same if sure[b]]
        if good:
            g = gates[good[0]].copy()
        else:                                          # nobody measured it: the middle of all the ways through
            g, h = np.mean([gates[b] for b in same], 0), np.radians([gates[b][3] for b in same])
            g[3] = math.degrees(math.atan2(np.sin(h).mean(), np.cos(h).mean()))
        for b in same:
            gates[b], sure[b] = g, bool(good)
    f, line, trail = way.first, r.get("line") or [], way.x[np.r_[True, np.linalg.norm(np.diff(way.x, axis=0), axis=1) > 1e-6]]
    trail = trail[np.unique(np.r_[0, np.cumsum(np.linalg.norm(np.diff(trail, axis=0), axis=1))] // .4, return_index=True)[1]]      # every 40 cm
    if len(line) < 60:                                 # no guide line was recorded: where you flew is a good way as well
        line = np.round(np.c_[trail[:, :2], np.full(len(trail), .3)], 2).tolist()
    return dict(line=line, trail=np.round(trail, 2).tolist(), start_digits=[float(f[k]) for k in ("digits_x", "digits_y", "digits_z")], start_heading=float(f["angle_z"]),
                gates=[[*np.round(g[:3], 3).tolist(), round(float(g[3]) % 360, 2), round(float(g[4]), 3)] for g in gates],
                sure=sure, complete=bool(over), lap=lap, seconds=round(float(done[-1][0] - done[0][0]), 2))


def laps(gates):
    """After how many checkpoints do the same ones come again? 0: never."""
    x = np.array([g[:3] for g in gates])
    for n in range(3, len(x) - 2):
        d = np.linalg.norm(x[n:] - x[:-n], axis=1)
        for lead in (0, 1, 2, 3):                      # the first ones may only lead to the lap
            if len(d) - lead >= (3 if lead < 2 else 5) and (d[lead:] < 5).mean() > .85:
                return n
    return 0


def same_start(numbers, digits, heading):
    """Is this the start of that race? Two of the three positions are enough, in case one digit was misread."""
    fits = sum(abs((a - b + 500) % 1000 - 500) < 6 for a, b in zip(numbers[6:9], digits))
    return fits >= 2 and abs(wrap(numbers[2] - heading)) < 2


busy = threading.Lock()


def add_lines(flights, maps, say=print):
    """Gives every map the best line that you flew there: the drone follows it (way.py)."""
    yours = []                                         # (start digits, heading, seconds, flown to the end, places, name)
    for f in sorted(flights.glob("watch_*/course.json")):
        c = json.loads(f.read_text())
        if c and c.get("trail"):
            yours.append((c["start_digits"], c["start_heading"], c["seconds"], c["complete"], len(c["gates"]), c["trail"], f.parent.name))
    for f in sorted(flights.glob("mission_*/track.json")):
        t = json.loads(f.read_text())
        yours.append((t["start_digits"], t["start_heading"], t.get("human_time") or 999., True, len(t["gates"]), t["path"], f.parent.name))
    for file in sorted(maps.glob("*.json")):
        m = json.loads(file.read_text())
        for f in sorted(flights.glob("mission_*/track.json")) if not m["complete"] else ():      # the race that was recorded first knows every checkpoint
            t = json.loads(f.read_text())
            n = len(m["gates"])
            if n < len(t["gates"]) and same_start([0, 0, m["start_heading"], 0, 0, 0, *m["start_digits"]], t["start_digits"], t["start_heading"]):
                more = [[*g[:4], g[6]] for g in t["gates"][n:]]
                m["sure"] = (m.get("sure") or [True] * n)[:n] + [False] * len(more)
                m["certain"] = (m.get("certain") or [False] * n)[:n] + [True] * len(more)
                m["gates"] += more
                m.pop("yours_from", None)
        fit = [y for y in yours if same_start([0, 0, m["start_heading"], 0, 0, 0, *m["start_digits"]], y[0], y[1])]
        if not fit:
            continue
        best = min(fit, key=lambda y: (not y[3], -y[4] if not y[3] else 0, y[2]))      # flown to the end, then the fastest
        if m.get("yours_from") == best[6]:
            continue
        m.update(yours=np.round(best[5], 2).tolist(), yours_from=best[6], yours_seconds=best[2])
        file.write_text(json.dumps(m))
        say(f"{file.stem}: the drone follows your line from {best[6]} now ({best[2]:.0f} s)")


def learn_courses(flights, maps, say=print):
    """Makes a map from every race that you flew, if there is none yet. What the drone has mapped itself stays as it is."""
    with busy:
        new_maps(flights, maps, say)
        add_lines(flights, maps, say)


def new_maps(flights, maps, say):
    for f in sorted(flights.glob("watch_*")):
        note = f / "course.json"
        if note.exists() or not (f / "result.json").exists():
            continue
        try:
            c = course(f)
        except Exception as e:                     # one damaged recording must not stop anything
            say(f"{f.name}: I could not make a map ({type(e).__name__}: {str(e)[:100]})")
            c = None
        note.write_text(json.dumps(c))
        if c is None:
            continue
        lap = f", {c['lap']} in a lap" if c["lap"] else ""
        say(f"Map from {f.name}: {len(c['gates'])} checkpoints{lap}, {sum(c['sure'])} measured by the eyes"
            + ("" if c["complete"] else " (not flown to the end)"))
        maps.mkdir(exist_ok=True)
        file, old = maps / f"map_{f.name.split('_', 1)[1]}.json", None
        for g in sorted(maps.glob("*.json")):
            m = json.loads(g.read_text())
            if same_start([0, 0, c["start_heading"], 0, 0, 0, *c["start_digits"]], m["start_digits"], m["start_heading"]):
                file, old = g, m
                break
        worth = lambda m: (bool(m["complete"]), len(m["gates"]), sum(m.get("sure") or [1] * len(m["gates"])))
        if old and (not old.get("from") or worth(old) >= worth(c)):
            say("  There is a map of this race already, and it is at least as good.")
            continue
        n = len(c["gates"])
        file.write_text(json.dumps(dict(version=2, legs={}, start_digits=c["start_digits"], start_heading=c["start_heading"], gates=c["gates"], sure=c["sure"],
                                        certain=[True] * n, complete=c["complete"], bumps=[], line=c["line"], trail=c["trail"], times=[], **{"from": f.name})))


if __name__ == "__main__":
    for f in sorted((HERE / "flights").glob("watch_*")):
        try:
            c = course(f)
        except (OSError, ValueError, KeyError, StopIteration, IndexError) as e:
            print(f"{f.name}: not usable ({type(e).__name__})")
            continue
        if c:
            print(f"{f.name}: {len(c['gates'])} checkpoints, {sum(c['sure'])} of them measured by the eyes, {'to the end' if c['complete'] else 'not to the end'}, {c['seconds']:.0f} s")
