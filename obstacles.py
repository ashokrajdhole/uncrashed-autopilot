"""
obstacles.py - a small map of everything solid around the drone: trees, walls, lamp posts, railings, the ground.

The eyes say for every pixel how near it is. With the drone's position each pixel becomes a point in the world.
The space around the drone is divided into little cubes. A point makes its cube more solid, and every cube
between the drone and the point more empty: if I can look through it, nothing is there. So one wrong
look does no harm, and what was seen a moment ago is still known when it is no longer in the picture.

    add()      one look
    known      places where a drone has been in an earlier flight: they are free, whatever it looks like now
    around()   bends a planned way around what is solid
    free()     how far it is free in one direction
"""
import math

import cv2
import numpy as np

CELL = .4                                              # size of a cube in metres
N, NZ = 128, 32                                        # so many cubes are remembered (51 x 51 x 13 m)
NEAR, HIGH = 40, 11                                    # half size of the part that is used for planning
REACH = 13.0                                           # farther points are not exact enough
STEP = 4                                               # every 4th pixel of the 192 x 128 map
SCALE = 200.0                                          # the network's number for "one metre away"
SOLID = 2.0                                            # so much evidence it takes (one near look gives .7, one look through it takes .3)
NEED = 2.6                                             # the planned way is only bent where its price is higher than this
PRICES = (6.0, 1.5, .3)                                # what it costs to be 1, 2 or 3 cubes away from something solid

W, H = 384, 256
HUD = np.ones((H // 2, W // 2), bool)                  # what the game writes over the picture
for x0, y0, x1, y1 in ((0, 144, 26, 194), (0, 186, 66, 256), (147, 208, 238, 256), (336, 208, 382, 252), (344, 14, 384, 60), (0, 20, 44, 72), (160, 18, 232, 36)):
    HUD[y0 // 2:(y1 + 1) // 2, x0 // 2:(x1 + 1) // 2] = False


class Obstacles:
    SIDE = np.array([-3.2, -2.4, -1.7, -1.1, -.6, -.25, 0, .25, .6, 1.1, 1.7, 2.4, 3.2])      # possible detours in metres
    UP = np.array([-.6, -.3, 0, .3, .7, 1.2, 1.8, 2.5, 3.3])

    def __init__(self, known=None):
        """known: (n, 3) places where somebody flew before."""
        self.known = None
        if known is not None and len(known) > 1:
            p = np.asarray(known, float)
            gap = np.linalg.norm(np.diff(p, axis=0), axis=1)
            more = [p] + [p[:-1] + (p[1:] - p[:-1]) * s for s in (.25, .5, .75)]
            more = np.concatenate([more[0]] + [m[gap < 1.5] for m in more[1:]])        # but nothing in between where the recording has a gap
            c = np.concatenate([self.cell(more + d) for d in np.r_[np.zeros((1, 3)), .3 * np.eye(3), -.3 * np.eye(3)]])
            self.known = np.unique(c, axis=0)
        self.solid = np.zeros((N, N, NZ), np.float32)
        self.key = np.full((N, N, NZ), -1, np.int64)   # which part of the world a cube belongs to at the moment
        v, u = np.mgrid[STEP // 2:H // 2:STEP, STEP // 2:W // 2:STEP]
        self.v, self.u, self.keep = v, u, HUD[v, u]
        self.cost, self.origin = None, None
        self.looks = 0
        self.side, self.up = None, None                # the detour of the last plan
        d = (np.stack(np.meshgrid(self.SIDE, self.SIDE, indexing="ij"), 0)[1] - np.stack(np.meshgrid(self.SIDE, self.SIDE, indexing="ij"), 0)[0]) ** 2
        e = (self.UP[None, :] - self.UP[:, None]) ** 2
        self.turn = (d[:, None, :, None] + e[None, :, None, :]).reshape(len(self.SIDE) * len(self.UP), -1)

    @staticmethod
    def cell(p):
        return np.floor(np.asarray(p) / CELL).astype(np.int64)

    def at(self, c):
        """Place of cubes in the memory. Cubes that still belong to another part of the world are emptied."""
        i = (c[:, 0] % N, c[:, 1] % N, c[:, 2] % NZ)
        k = (c[:, 0] // N + 5000) * 100000000 + (c[:, 1] // N + 5000) * 10000 + c[:, 2] // NZ + 500
        old = self.key[i] != k
        if old.any():
            j = tuple(a[old] for a in i)
            self.solid[j], self.key[j] = 0., k[old]
        return i

    def add(self, near, x, R, fx, fy, hide=None):
        """near: nearness of every pixel (128 x 192), SCALE at one metre. hide: pixels that are not to be used (the green gate)."""
        x = np.asarray(x, float)
        n = near[self.v, self.u] / SCALE               # 1 / metres
        ok = self.keep.copy()
        if hide is not None:
            ok &= ~hide[self.v, self.u]
        far = 1 / np.maximum(n, 1e-3)
        ray = np.stack([(self.u * 2 + 1.5 - W / 2) / fx, (self.v * 2 + 1.5 - H / 2) / fy, np.ones(self.u.shape)], -1) @ R.T
        size = np.linalg.norm(ray, axis=-1)
        # what lies in between is empty
        ray_, far_ = ray[ok], np.minimum(far[ok], REACH)
        s = np.arange(.5, REACH, CELL * 1.25)
        depth = s[None] / size[ok][:, None]
        inside = depth < far_[:, None] * .8 - .3
        p = x + ray_[:, None] * depth[..., None]
        i = self.at(self.cell(p[inside]))
        self.solid[i] = np.maximum(self.solid[i] - .3, -1.2)
        # and there is something
        hit = ok & (far < REACH) & (far > .35)
        p = x + ray[hit] * far[hit][:, None]
        i = self.at(self.cell(p))
        self.solid[i] = np.minimum(self.solid[i] + np.where(far[hit] < 6, .7, .45), 3.)
        self.looks += 1
        self.refresh(x, R[:, 2])

    def refresh(self, x, ahead):
        """The part around the drone, with a price for every place: high inside something solid, falling to 0 at 1.6 m from it."""
        c = self.cell(x + np.array([ahead[0], ahead[1], 0]) * 6)
        a, b = c - (NEAR, NEAR, HIGH), c + (NEAR, NEAR, HIGH)
        ix, iy, iz = (np.arange(a[k], b[k]) for k in range(3))
        i = np.ix_(ix % N, iy % N, iz % NZ)
        k = (ix[:, None, None] // N + 5000) * 100000000 + (iy[None, :, None] // N + 5000) * 10000 + iz[None, None, :] // NZ + 500
        q = ((self.solid[i] >= SOLID) & (self.key[i] == k)).astype(np.uint8)
        grow = np.ones((3, 3), np.uint8)
        cost, level = q.astype(np.float32) * 10, q
        for price in PRICES:                   # one cube more in every direction each time
            level = cv2.dilate(level, grow)
            high = level.copy()
            high[..., 1:] |= level[..., :-1]
            high[..., :-1] |= level[..., 1:]
            level = high
            cost = np.maximum(cost, level * np.float32(price))
        if self.known is not None:
            k = self.known - a
            k = k[((k >= 0) & (k < cost.shape)).all(1)]
            cost[k[:, 0], k[:, 1], k[:, 2]] = 0
        self.cost, self.origin = cost, a

    def price(self, p):
        """What it costs to be at these places. Outside the known part: nothing."""
        cost, origin = self.cost, self.origin
        if cost is None:
            return np.zeros(np.shape(p)[:-1])
        c = np.floor(np.asarray(p) / CELL).astype(np.int64) - origin
        ok = ((c >= 0) & (c < cost.shape)).all(-1)
        c = np.where(ok[..., None], c, 0)
        return np.where(ok, cost[c[..., 0], c[..., 1], c[..., 2]], 0.)

    def free(self, x, way, most=6.0):
        """How many metres it is free in this direction (a tube of the drone's size)."""
        s = np.arange(.4, most, .2)
        hit = np.flatnonzero(self.price(x + np.asarray(way) * s[:, None]) >= PRICES[0])
        # it may already be close to something: only what gets worse counts
        return most if not len(hit) else float(s[hit[0]])

    def around(self, line, way, gate=None, opening=1.2, face=None):
        """line: points every 25 cm. gate: number of the point in the gate, which stays where it is.
        Returns the bent line and the highest price on it (PRICES[0] and more: no free way found)."""
        n = len(line)
        last = min(n - 1, 56 if gate is None else min(56, gate + 8))
        at = np.arange(4, last + 1, 4)                 # a decision every metre
        if self.cost is None or len(at) < 3:
            return line, 0.
        flat = np.stack([way[:, 1], -way[:, 0], 0 * way[:, 0]], 1)
        flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-6)
        S, U = len(self.SIDE), len(self.UP)
        shift = lambda i: flat[i][:, None, None] * self.SIDE[:, None, None] + np.array([0, 0, 1.]) * self.UP[None, :, None]
        P = line[at][:, None, None] + shift(at)        # (steps, side, up, 3)
        C = self.price(P)
        mid = line[at - 2][:, None, None] + shift(at)
        C = np.maximum(C, .8 * self.price(mid))
        if gate is not None:                           # in the opening of the gate it is free, and only there one may fly through
            d = np.abs(at - gate) * .25
            room = np.maximum(d * .7, .3)
            off = np.maximum(np.abs(self.SIDE)[None, :, None], np.abs(self.UP)[None, None, :])
            C = np.where((d[:, None, None] < 1.3) & (off < .5), 0., C)
            C = C + 30. * (off > room[:, None, None])
        plain = C[:, list(self.SIDE).index(0), list(self.UP).index(0)]
        if plain.max() < (NEED if self.side is None else min(NEED, 1.)):      # nothing in the way
            self.side = None
            return line, float(plain.max())
        keep = .10 * self.SIDE[:, None] ** 2 + np.where(self.UP < 0, .5, .12)[None] * self.UP[None] ** 2
        C = (C * 1.0 + keep).reshape(len(at), S * U)
        total, came = C[0] + 1.2 * (np.abs(self.SIDE)[:, None] ** 2 + np.abs(self.UP)[None] ** 2).ravel(), []
        for k in range(1, len(at)):
            t = total[:, None] + .8 * self.turn
            j = t.argmin(0)
            came.append(j)
            total = t[j, np.arange(S * U)] + C[k]
        i = int(total.argmin())
        pick = [i]
        for j in came[::-1]:
            i = int(j[i])
            pick.append(i)
        pick = np.array(pick[::-1])
        side, up = self.SIDE[pick // U], self.UP[pick % U]
        k = np.arange(n)
        side, up = (np.interp(k, np.r_[0, at, at[-1] + 8], np.r_[0, q, 0 if gate is not None else q[-1]]) for q in (side, up))
        g = np.exp(-.5 * (np.arange(-6, 7) / 2.6) ** 2)
        g /= g.sum()
        smooth = lambda q: np.convolve(np.r_[np.full(6, q[0]), q, np.full(6, q[-1])], g, "valid")
        side, up = smooth(side), smooth(up)
        side[0] = up[0] = 0
        bent = line + flat * side[:, None] + np.array([0, 0, 1.]) * up[:, None]
        self.side = side if np.abs(side).max() + np.abs(up).max() > .2 else None
        worst = self.price(bent[4:last + 1])
        if gate is not None:
            worst = np.where(np.abs(np.arange(4, last + 1) - gate) < 6, 0., worst)
        return bent, float(worst.max())
