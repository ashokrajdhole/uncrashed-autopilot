"""
explore.py - flies a race it has never seen, from the picture alone.

Every picture goes through a small network (sight.py) that finds the green gate, the
other gates and the green guide line. This file turns that into a flight:

    gates      many sightings together give the place of the green gate (gates.py)
    line       the guide line is laid on the ground, seen from above: that is the way there
    route      along the guide line, then straight through the middle of the gate
    count      a gate is done when the game shows its split time, or when the green colour
               has moved on to another gate. If it is still green, the drone goes back.

What was learned is saved as a map, so that the next lap can be flown fast.
"""

import heapq
import math

import numpy as np

import gates as gt
from obstacles import Obstacles
from gates import Gate

GROUND = 1.27                      # the drone hangs this high above the ground at the start
CELL = 0.5                         # metres, squares of the map of the guide line
HALF = 1200                        # squares each way


class LineMap:
    """The guide line seen from above. For each square: how well it was seen, and where in the square."""

    def __init__(self):
        n = 2 * HALF
        self.q = np.zeros((n, n), np.float32)          # best view so far, 1 / distance
        self.sum = np.zeros((n, n, 3), np.float32)     # weight, weight * east, weight * north
        self.miss = np.zeros((n, n), np.float32)
        self.flown = np.full((n, n), -1e9, np.float32) # when the drone was here: this part of the line lies behind it
        self.now = 0.

    @staticmethod
    def cell(p):
        return np.clip(np.floor(np.asarray(p)[..., :2] / CELL).astype(int) + HALF, 0, 2 * HALF - 1)

    def add(self, p, dist):
        """Points (n, 2) of the line, seen from these distances."""
        if not len(p):
            return
        c = self.cell(p)
        w = (1 / np.maximum(dist, 1.) ** 2).astype(np.float32)
        far = self.q[c[:, 0], c[:, 1]] * 2.2 < 1 / np.maximum(dist, 1.)          # a much better view: forget the old one
        self.sum[c[far, 0], c[far, 1]] = 0
        for k, v in enumerate((w, w * p[:, 0], w * p[:, 1])):
            np.add.at(self.sum[..., k], (c[:, 0], c[:, 1]), v)
        np.maximum.at(self.q, (c[:, 0], c[:, 1]), (1 / np.maximum(dist, 1.)).astype(np.float32))

    PAST = 15.0                                        # seconds; in the next lap the same line is ahead again

    def been(self, x, t):
        """The drone is here now."""
        c, r = self.cell(x), int(1.2 / CELL)
        self.now = t
        self.flown[max(c[0] - r, 0):c[0] + r + 1, max(c[1] - r, 0):c[1] + r + 1] = t

    def behind(self, p, x):
        """Which of these places of the line has the drone just passed? The part right below it still counts as ahead."""
        c = self.cell(p)
        return (self.now - self.flown[c[:, 0], c[:, 1]] < self.PAST) & (np.linalg.norm(np.asarray(p)[:, :2] - np.asarray(x)[:2], axis=1) > 2.5)

    def fade(self, x, R, ground, seen_uv_mask):
        """Squares close to the drone where no line is seen now, although they are in view: they were wrong."""
        c = self.cell(x)
        r = int(5 / CELL)
        i, j = np.mgrid[c[0] - r:c[0] + r + 1, c[1] - r:c[1] + r + 1]
        i, j = np.clip(i.ravel(), 0, 2 * HALF - 1), np.clip(j.ravel(), 0, 2 * HALF - 1)
        on = self.q[i, j] > 0
        if not on.any():
            return
        i, j = i[on], j[on]
        m = self.sum[i, j]
        p = np.c_[m[:, 1:] / np.maximum(m[:, :1], 1e-9), np.zeros(len(m))]
        p[:, 2] = ground(p)
        uv, z = gt.project(p, x, R)
        d = np.linalg.norm(p - x, axis=1)
        inside = (z > .5) & (uv[:, 0] > 40) & (uv[:, 0] < gt.WIDE - 20) & (uv[:, 1] > 30) & (uv[:, 1] < 205) & (d < 5)
        u, v = np.clip(uv[:, 0], 0, gt.WIDE - 1).astype(int) // 2, np.clip(uv[:, 1], 0, gt.HIGH - 1).astype(int) // 2
        gone = inside & ~seen_uv_mask[v, u]
        self.miss[i[gone], j[gone]] += 1
        kill = self.miss[i, j] > 4
        self.q[i[kill], j[kill]] = 0
        self.sum[i[kill], j[kill]] = 0
        self.miss[i[kill], j[kill]] = 0

    def points(self, lo, hi):
        a, b = self.cell(lo), self.cell(hi)
        q = self.q[a[0]:b[0] + 1, a[1]:b[1] + 1].copy()       # the eyes may be writing into it at the same moment
        i, j = np.nonzero(q)
        m = self.sum[i + a[0], j + a[1]]
        return m[:, 1:] / np.maximum(m[:, :1], 1e-9), q[i, j]


def find_way(linemap, start, goal, room=9.0, step=1):
    """Cheapest way from start to goal over the ground: following the guide line costs little,
    leaving it costs a lot. Returns points (n, 2)."""
    lo, hi = np.minimum(start[:2], goal[:2]) - room, np.maximum(start[:2], goal[:2]) + room
    a, b = LineMap.cell(lo), LineMap.cell(hi)
    q = linemap.q[a[0]:b[0] + 1, a[1]:b[1] + 1]
    n, m = q.shape
    cost = np.where(q > .25, .10, np.where(q > .12, .16, np.where(q > 0, .3, 1.)))
    past = linemap.now - linemap.flown[a[0]:b[0] + 1, a[1]:b[1] + 1] < LineMap.PAST
    if past.any():                                     # the line behind the drone does not lead anywhere new
        i, j = np.nonzero(past & (q > 0))
        away = np.hypot((i + a[0] - HALF + .5) * CELL - start[0], (j + a[1] - HALF + .5) * CELL - start[1]) > 2.5
        cost[i[away], j[away]] = .7
    near = q > 0                                       # squares beside the line are a little cheaper too
    beside = np.zeros_like(near)
    beside[1:] |= near[:-1]; beside[:-1] |= near[1:]; beside[:, 1:] |= near[:, :-1]; beside[:, :-1] |= near[:, 1:]
    cost = np.where(beside & ~near, .45, cost).tolist()
    s, g = LineMap.cell(start) - a, LineMap.cell(goal) - a
    s, g = (int(s[0]), int(s[1])), (int(g[0]), int(g[1]))
    best, came, heap, done = {s: 0.}, {}, [(0., s)], set()
    moves = [(i, j, math.hypot(i, j)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
    while heap:
        _, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        if u == g:
            break
        d = best[u]
        for i, j, l in moves:
            v = (u[0] + i, u[1] + j)
            if 0 <= v[0] < n and 0 <= v[1] < m and v not in done:
                e = d + l * .5 * (cost[u[0]][u[1]] + cost[v[0]][v[1]])
                if e < best.get(v, 1e9):
                    best[v], came[v] = e, u
                    heapq.heappush(heap, (e + .10 * math.hypot(v[0] - g[0], v[1] - g[1]), v))
    way = [g]
    while way[-1] in came:
        way.append(came[way[-1]])
    way = np.array(way[::-1]) + a
    p = (way - HALF + .5) * CELL
    w = linemap.sum[way[:, 0], way[:, 1]]                 # where in the square the line really is
    on = w[:, 0] > 0
    p[on] = w[on, 1:] / w[on, :1]
    return p, on


def even(p, step=.25):
    """The same curve with a point every `step` metres."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    keep = np.r_[True, np.diff(d) > 1e-6]
    p, d = p[keep], d[keep]
    if len(p) < 2:
        return p
    s = np.arange(0, d[-1] + step / 2, step)
    return np.stack([np.interp(s, d, p[:, k]) for k in range(p.shape[1])], 1)


def smooth(p, metres, step=.25):
    """Rounds the corners. The ends stay where they are."""
    n = max(1, int(3 * metres / step))
    k = np.exp(-.5 * (np.arange(-n, n + 1) * step / metres) ** 2)
    k /= k.sum()
    q = np.concatenate([2 * p[0] - p[n:0:-1] if len(p) > n else np.repeat(p[:1], n, 0), p,
                        2 * p[-1] - p[-2:-n - 2:-1] if len(p) > n + 1 else np.repeat(p[-1:], n, 0)])
    out = np.stack([np.convolve(q[:, i], k, "valid") for i in range(p.shape[1])], 1)
    return out[:len(p)]


class World:
    """What is known about the course. Fed by the pictures, read by the pilot."""

    def __init__(self):
        self.done = []                                 # finished gates, in order
        self.target = None                             # the green gate
        self.new = None                                # a green gate somewhere else, not believed yet
        self.line = LineMap()
        self.moved = None                              # when the green colour was first seen at another place
        self.green_at = -99.                           # when a green gate was last seen
        self.pink = []                                 # latest other gates: directions only
        self.line_seen = -99.
        self.undone, self.finished = False, -99.
        self.ways = None                               # the line that somebody flew through this race (way.py)
        self.free = None                               # where somebody flew in an earlier flight
        self.things = None                             # what is solid around the drone (obstacles.py), if the eyes can tell distances
        self.bumps = []                                # places where it got stuck: (east, north, fly at least this high)
        self.note = ""
        self.absent, self.looked = 0., None            # how long the green gate was not where it should be in the picture
        self.here = np.array([0., 0., -GROUND])        # the ground right below the drone
        self.rise, self.rises, self.way = None, 0, None  # the way climbs this steeply (radians); direction of flight

    def ground(self, p):
        """Height of the ground at these places: straight from the ground right here to the next gate."""
        p = np.atleast_2d(p)
        a, za = self.here[:2], self.here[2]
        g = self.target
        if g is None or g.g is None or g.sure > 4:
            return np.full(len(p), za)
        if g.flat:                                         # says nothing about the ground
            return np.full(len(p), za)
        b, zb = g.spot[:2], g.base
        ab = b - a
        far = math.hypot(*ab)
        if far < 1.5:
            return np.full(len(p), zb)
        return za + (zb - za) * np.clip((p[:, :2] - a) @ ab / far ** 2, 0, 1)

    def walk(self, x):
        """The drone moved: the ground below it as well."""
        z = self.ground(x)[0]
        self.here = np.array([x[0], x[1], z])
        if self.rise is not None:                          # everything of the line lies below this view: we fly over it
            self.here[2] = max(z, x[2] - 1.7)

    def climbs(self, uv, R, x):
        """Does the way go up ahead? The guide line lies on the ground, so on level ground it never reaches
        above the horizon. Returns how steep the drone has to climb at least to stay above it, or None."""
        d = gt.ray(uv, R)
        e = np.degrees(np.arcsin(np.clip(d[:, 2], -1, 1)))
        f = R[:, 2] if self.way is None else self.way
        e = e[(d[:, 0] * f[0] + d[:, 1] * f[1]) > .5 * np.hypot(d[:, 0], d[:, 1]) * math.hypot(f[0], f[1])]
        limit, g = 1.5, self.target
        if g is not None and g.g is not None and g.sure < 4:
            far = np.linalg.norm((g.spot - x)[:2])
            if far < 8:
                return None
            limit = max(limit, math.degrees(math.atan2(g.base - x[2], far)) + 2.5)
        e = np.sort(e)
        if len(e) < 12 or e[-6] < limit:
            return None
        return math.radians(float(min(e[-4], 50)))

    def see(self, sight, x, R, t, crossed=None):
        """One picture. crossed: the gate that was just flown through and is not confirmed yet."""
        self.walk(x)
        self.line.been(x, t)
        g = sight["green"]
        if sight.get("metres") is not None:
            if self.things is None:
                self.things = Obstacles(self.free)
            self.things.add(sight["metres"], x, R, gt.FX, gt.FY, sight.get("gate"))
        if crossed is None:
            self.doubt(g, x, R, t)
        k = g["corners"] if g is not None else np.zeros((4, 2))
        clear = (k[:, 0] > 5) & (k[:, 0] < gt.WIDE - 6) & (k[:, 1] > 5) & (k[:, 1] < gt.HIGH - 6)
        whole = g is not None and (g["sharp"] & clear).sum() >= 2 and g["size"] > 5 and slimness(k) > .14      # not from the side
        if g is not None:
            self.green_at = t
        if whole:
            uv, sharp = g["corners"], g["sharp"]
            same = None if self.target is None else self.target.agrees(x, R, uv)
            full = (sharp & clear).sum() >= 3 and slimness(uv) > .25
            if self.target is None or same is not True:
                self.other(t, x, R, uv, sharp, crossed, full)
            else:
                self.target.good += full
                self.target.add(t, x, R, uv, sharp)
                self.target.fit()
                self.new = None
        line = sight["line"]
        v, u = np.nonzero(line > .5)
        if len(u) > 8:
            self.line_seen = t
            pick = np.linspace(0, len(u) - 1, min(len(u), 260)).astype(int)
            uv = np.stack([u[pick] * 2. + .5, v[pick] * 2. + .5], 1)
            d = gt.ray(uv, R)
            z, down = np.full(len(d), self.ground(x)[0]), np.minimum(d[:, 2], -.02)
            for _ in range(4):
                s = np.clip((z - x[2]) / down, 0, 40)
                z = self.ground(x + d * s[:, None])
            p = x + d * s[:, None]
            ok = (d[:, 2] < -.09) & (s < 15) & (s > .4)
            self.line.add(p[ok, :2], s[ok])
            up = self.climbs(np.stack([u * 2. + .5, v * 2. + .5], 1), R, x)
            self.rises = min(self.rises + 1, 4) if up is not None else max(self.rises - 1, 0)
            self.rise = up if up is not None and self.rises >= 2 else self.rise if self.rises > 0 else None
            if self.done and self.done[-1].g is not None and self.done[-1].flat and np.linalg.norm(x - self.done[-1].spot) < 30:
                self.rise, self.rises = None, 0        # just dropped through a gate: the line above belongs to the way behind
        elif self.rises:
            self.rises -= 1
            self.rise = self.rise if self.rises else None
        if x[2] - self.ground(x)[0] > .7:
            self.line.fade(x, R, self.ground, _grow(line > .3))

    def doubt(self, green, x, R, t):
        """A gate that is not there when I look straight at its place was a mistake: forget it."""
        g, dt = self.target, min(t - (self.looked or t), .3)
        self.looked = t
        if g is None or g.g is None or g.certain:              # where the game counted one, there is one, even if I do not see it
            self.absent = 0.
            return
        if green is not None and g.agrees(x, R, green["corners"]) is not False:
            self.absent = 0.
            return
        k, z = gt.project(gt.corners(g.g), x, R)
        far = np.linalg.norm(g.spot - x)
        inside = (z > 1).all() and (k[:, 0] > 12).all() and (k[:, 0] < gt.WIDE - 12).all() and (k[:, 1] > 12).all() and (k[:, 1] < gt.HIGH - 12).all()
        if not inside or not 2.5 < far < 45 or slimness(k) < .3:
            return
        self.absent += dt
        if self.absent > (2.0 if g.good < 6 else 5.0):         # a well known one may stand behind a tree for a while
            g.denied = True
            self.target, self.absent = None, 0.
            self.note = "there is no checkpoint where I thought, looking again"

    def other(self, t, x, R, uv, sharp, crossed, full=True):
        """A green gate where none was known."""
        n = self.new
        if n is not None and (t - n.last > 1.0 or (n.g is not None and n.agrees(x, R, uv) is not True)):
            n = None
        if n is None:
            n = self.new = Gate()
        n.add(t, x, R, uv, sharp)
        n.good += full
        n.count = getattr(n, "count", 0) + 1
        n.fit()
        need = 2 if self.target is None else 3 if crossed is not None else 6
        if self.target is not None and self.target.remembered and crossed is None:
            need = 16                                  # what I remember from an earlier flight counts more than a glimpse
            if self.target.rough and same_gate(n, self.target, x):
                need = 6
            elif n.good < 8 or n.sure > .5:
                return
        if n.count >= need and t - n.first > .05 * need and n.misfit < (3.5 if n.count < 6 else 5.):
            if self.target is not None and same_gate(n, self.target, x):
                if self.target.rough and crossed is None and n.good >= 5 and n.sure < .4:
                    n.certain = self.target.certain        # so far only a point inside it was known, now it is measured
                    self.target = n
                self.new = None                            # the known one, seen from very close or from behind
                return
            old = self.done[-1] if self.done else None
            if old is not None and same_gate(n, old, x):
                if t - self.finished > 1.3:                # still green long after it was counted: it was not counted
                    self.undone = True
                else:
                    self.new = None
                return
            if self.target is not None and crossed is None and self.target.last is not None and t - self.target.last < .6:
                return                                 # the old one was green a moment ago
            self.moved = t if self.target is not None else None
            if self.target is not None and crossed is None:
                self.note = "the green gate is somewhere else than I thought"
            if crossed is None:
                self.target = n
            self.next = n
            self.new = n if crossed is not None else None

    def finish(self, gate, nxt=None, t=-99.):
        self.done.append(gate)
        self.finished = t
        self.here = np.array([*gate.spot[:2], min(gate.base, gate.spot[2] - 1.5)])
        self.target, self.new, self.moved = nxt, None, None


def slimness(k):
    """How narrow a gate looks: 1 like a square, 0 like a line."""
    side = lambda i, j: np.linalg.norm(k[i] - k[j])
    a, b = side(0, 1) + side(3, 2), side(0, 3) + side(1, 2)
    return min(a, b) / max(a, b, 1e-6)


def same_gate(a, b, x):
    return a.g is not None and b.g is not None and np.linalg.norm(a.spot - b.spot) < 1.3 + .12 * np.linalg.norm(b.spot - x) and abs(a.face @ b.face) > .7


def _grow(m):
    out = m.copy()
    for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0), (0, 2), (0, -2)):
        out |= np.roll(m, (a, b), (0, 1))
    return out


class Route:
    """The way to the green gate and a bit beyond: a point every 25 cm."""

    def __init__(self, world, pos, vel, quick=False):
        g = world.target
        self.gate, self.sure = g, g.sure
        self.spot, self.head = g.spot.copy(), g.g[3]
        if self.yours(world, np.asarray(pos, float), np.asarray(vel, float), g):
            return
        if g.flat:
            self.drop(world, np.asarray(pos, float), np.asarray(vel, float), g)
            self.finish()
            return
        face = self.through(world, np.asarray(pos, float), g)
        here = np.asarray(pos, float)
        ahead = here + np.asarray(vel) * .25
        far = float(np.linalg.norm((g.spot - here)[:2]))
        room = float((g.spot - here) @ face)                # how far in front of the gate we are
        side = float((here - g.spot) @ g.right)
        if room < 1.8 and (abs(side) > .55 * g.half or room < -.3):
            self.around(here, g, room, side)
            self.finish(world)
            return
        before = min(3.0, max(.3 * far, .5))
        gatepoint = g.spot[:2] - face[:2] * before
        if far > 5 and room > 0 and not quick:
            way, on = find_way(world.line, ahead, gatepoint)
            self.share = float(on.mean())
            way = even(np.vstack([here[:2], ahead[:2], way[1:-1], gatepoint]), .25)
            way = smooth(smooth(way, .9), .9) if len(way) > 12 else way
        else:
            self.share = 0.
            way = even(np.vstack([here[:2], ahead[:2] if room > 1.5 else here[:2] + face[:2] * .01, gatepoint if room > before + .5 else g.spot[:2] - face[:2] * max(room * .5, .05)]), .25)
            way = smooth(way, .5) if len(way) > 8 else way
        out = even(np.vstack([way[-1], g.spot[:2], g.spot[:2] + face[:2] * 9.0]), .25)
        flat = np.vstack([way, out[1:]])
        if len(way) > 10:                                   # round the bend into the gate, but keep the gate itself
            k = len(way)
            flat[:k + 6] = smooth(flat, .6)[:k + 6]
        self.at = int(np.argmin(np.linalg.norm(flat - g.spot[:2], axis=1)))
        s = np.arange(len(flat)) * .25
        end = s[self.at]
        ground = world.ground(np.c_[flat, np.zeros(len(flat))])
        lift = np.clip(g.half, 1.4, 2.2) + .03 * min(end, 25) * np.sin(np.clip(s / max(end, 1), 0, 1) * math.pi)
        z = ground + lift
        for e, n, up in world.bumps:
            d = np.linalg.norm(flat - (e, n), axis=1)
            z = np.maximum(z, up - .25 * np.maximum(d - 2.5, 0))
        if world.rise is not None:                          # stairs or a hill ahead
            z = np.maximum(z, here[2] + s * math.tan(world.rise) + np.minimum(.18 * s, 1.0))
        w = np.clip((end - s) / 5.0, 0, 1)
        w = w * w * (3 - 2 * w)
        z = np.where(s < end, g.spot[2] * (1 - w) + z * w, g.spot[2])
        w = np.exp(-s / 2.5)
        z = z * (1 - w) + here[2] * w if end > 6 else np.where(s < end, here[2] + (z - here[2]) * np.clip(s / max(end - 1., .5), 0, 1), z)
        self.line = np.c_[flat, z]
        self.finish(world)

    known = False                                          # is it the line that somebody flew here?

    def yours(self, world, here, vel, g):
        """Follows the line of an earlier flight, if there is one for this part of the race."""
        if world.ways is None or g.other_way:
            return False
        found = world.ways.leg(len(world.done), here, vel, g.spot, g.face)
        if found is None:
            return False
        line, at, beside = found
        room, off = float((here - g.spot) @ g.face), here - g.spot
        if beside > 1.5 and np.linalg.norm(off) < 12 and (room > -1.0 and np.linalg.norm(off - room * g.face) > .5 * g.half or room > .3):
            return False                                   # beside the gate or behind it: turn round first
        way = line[min(at + 2, len(line) - 1)] - line[max(at - 2, 0)]
        way /= max(np.linalg.norm(way), 1e-6)
        if way @ g.face < .3 and abs(way[2]) < .6:         # it does not go through this gate
            return False
        self.line, self.at, self.share, self.known = line, at, 1., True
        self.finish(world)
        return True

    SLANT = 30.0                                           # a gate may be flown through at this angle

    def through(self, world, here, g):
        """Direction in which to fly through the gate. Not always at a right angle: whoever comes from the left and must
        go on to the right crosses it at a slant, in one smooth curve."""
        face = g.face
        come = (g.spot - here) * [1, 1, 0]
        far = np.linalg.norm(come)
        if far < 2.5:                                      # too late to change it
            return getattr(g, "slant", face)
        come /= far
        go = face
        p, q = world.line.points(g.spot[:2] - 7, g.spot[:2] + 7)
        if len(p) > 6:                                     # the guide line shows where it comes from and where it goes on
            d = p - g.spot[:2]
            r = np.linalg.norm(d, axis=1)
            for before in (True, False):
                m = (r > 2.5) & (r < 6.5) & (d @ face[:2] * (-1 if before else 1) > .4 * r)
                if m.sum() > 3 and (far > 8 or not before):
                    c = np.average(d[m], axis=0, weights=q[m]) * (-1 if before else 1)
                    c = np.array([*(c / np.linalg.norm(c)), 0.])
                    come, go = (c, go) if before else (come, c)
        if come @ face < .2:
            come = face
        if go @ face < 0:
            go = face
        d = come + go
        a = math.degrees(math.atan2(face[0] * d[1] - face[1] * d[0], face @ d))
        a = math.radians(float(np.clip(a, -self.SLANT, self.SLANT)))
        g.slant = np.array([face[0] * math.cos(a) - face[1] * math.sin(a), face[0] * math.sin(a) + face[1] * math.cos(a), 0.])
        return g.slant

    def around(self, here, g, room, side):
        """Beside the gate or behind it: past its edge to the front, then through."""
        f, r = g.face, g.right * (1. if side >= 0 else -1.)
        clear, s = g.half + 1.7, abs(side)
        pts = [here]
        if room < .8:
            if s < clear - .4:
                pts.append(here + r * (clear - s))
            pts.append(g.spot + r * max(clear, min(s, clear + 1)) - f * 2.2)
        pts += [g.spot - f * 4.2 + r * min(s, 1.0), g.spot - f * 1.5, g.spot, g.spot + f * 6]
        pts = np.array(pts)
        pts[1:, 2] = g.spot[2]
        line = even(pts, .25)
        self.share = 0.
        self.line = smooth(line, .45)
        self.at = int(np.argmin(np.linalg.norm(self.line - g.spot, axis=1)))

    def drop(self, world, here, vel, g):
        """Through a gate that lies flat: first to a point 2.5 m over it (or under it), then straight through."""
        n = g.face
        top = g.spot - 2.5 * n
        beside = float(np.linalg.norm((here - g.spot)[:2]))
        if (here - g.spot) @ n > -1.0 and beside > .5 * g.half:   # not above it yet: climb outside its edge first
            out = (here - g.spot) * [1, 1, 0]
            out = g.spot + out / max(beside, 1e-6) * max(beside, g.half + 1.5)
            pts = np.array([here, [out[0], out[1], top[2]], top, g.spot, g.spot + 2.2 * n])
        elif beside > .35 * g.half:
            pts = np.array([here, top if beside > 3 else [g.spot[0], g.spot[1], here[2]], g.spot, g.spot + 2.2 * n])
        else:
            pts = np.array([here, g.spot, g.spot + 2.2 * n])
        if beside > 8:                                      # along the guide line, rising slowly to the height over the gate
            way, on = find_way(world.line, here + vel * .25, g.spot[:2] - (g.spot - here)[:2] / beside * 2.5)
            way = smooth(even(np.vstack([here[:2], way]), .25), .9)
            s = np.arange(len(way)) * .25
            z = here[2] + (pts[1][2] - here[2]) * np.clip((s - 1.5) / max(s[-1] - 5, 1), 0, 1)
            if world.rise is not None:
                z = np.maximum(z, here[2] + s * math.tan(world.rise) + np.minimum(.18 * s, 1.0))
            pts = np.vstack([np.c_[way, z], pts[2:]])
        line = even(pts, .25)
        self.share = 0.
        self.line = smooth(line, .5) if len(line) > 8 else line
        self.at = int(np.argmin(np.linalg.norm(self.line - g.spot, axis=1)))

    worst = 0.                                             # how solid the most solid place on this way is

    def finish(self, world=None):
        if world is not None and world.things is not None:     # bend it around trees and walls
            way = np.gradient(self.line, axis=0)
            way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6)
            self.line, self.worst = world.things.around(self.line, way, self.at)
        way = np.gradient(self.line, axis=0)
        self.way = way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6)
        turn = np.zeros(len(self.line))
        if len(turn) > 8:                                   # angle between the directions 1.5 m apart
            turn[3:-3] = np.arccos(np.clip((self.way[6:] * self.way[:-6]).sum(1), -1, 1)) / 1.5
        self.turn = turn                                    # radians per metre
        c = np.gradient(smooth(self.way, .4), .25, axis=0)  # how the way bends: times speed squared = acceleration
        self.curve = c * np.minimum(1, .5 / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-6))
        self.k = 0

    def follow(self, pos):
        """Index of the nearest point, never far back."""
        i = np.arange(max(self.k - 6, 0), min(self.k + 24, len(self.line)))
        self.k = int(i[np.argmin(np.linalg.norm(self.line[i] - pos, axis=1))])
        return self.k

    def limit(self, k, pace, side=5.0, brake=4.5):
        """Speed at point k so that every bend ahead can still be flown."""
        part = np.arange(k, min(k + 80, len(self.line)))
        v = np.sqrt(side / np.maximum(self.turn[part], side / 400))
        return float(min(pace, np.sqrt(v ** 2 + 2 * brake * .25 * (part - k)).min()))
