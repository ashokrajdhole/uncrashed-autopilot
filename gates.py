"""
gates.py - turns what the network sees (corners of a gate in one picture) into the
place of that gate in the world.

One picture gives the direction to a gate very exactly and the distance roughly. The
panel tells how far the drone moved between two pictures, so many pictures together give
the place to a few centimetres. Nothing here knows the course in advance.
"""

import math

import numpy as np

WIDE, HIGH = 384, 256                               # size of the picture the network sees
FX, FY = 176.7 * 384 / 612, 176.7 * 256 / 398       # 120 degrees wide
CX, CY = 191.5, 199 * 256 / 398 - .5
SQUARE = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1.]])        # left top, right top, right bottom, left bottom


def camera(pitch, roll, heading):
    """Columns: right, down, forward of the camera. Radians; nose down, right side down, clockwise from north."""
    f = np.array([math.sin(heading), math.cos(heading), 0.])
    side = np.array([math.cos(heading), -math.sin(heading), 0.])
    up = np.array([0, 0, 1.])
    r = math.cos(roll) * side - math.sin(roll) * up             # the game turns by heading, then roll, then pitch
    u = math.cos(roll) * up + math.sin(roll) * side
    return np.stack([r, -(math.cos(pitch) * u + math.sin(pitch) * f), math.cos(pitch) * f - math.sin(pitch) * u], 1)


def ray(uv, R):
    """Directions in the world (length 1) of points in the picture."""
    q = np.stack([(uv[..., 0] - CX) / FX, (uv[..., 1] - CY) / FY, np.ones(uv.shape[:-1])], -1) @ R.T
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def corners(g):
    """The four corners in the world of a gate (east, north, up, heading, tilt, half size)."""
    e, n, u, h, t, s = g
    r, f = np.array([math.cos(h), -math.sin(h), 0]), np.array([math.sin(h), math.cos(h), 0])
    v = math.cos(t) * np.array([0, 0, 1.]) + math.sin(t) * f
    return np.array([e, n, u]) + s * (SQUARE[:, :1] * r + SQUARE[:, 1:] * v)


def project(P, x, R):
    q = (P - x) @ R
    z = np.maximum(q[..., 2], .1)
    return np.stack([FX * q[..., 0] / z + CX, FY * q[..., 1] / z + CY], -1), q[..., 2]


class Gate:
    """One gate, from everything seen of it so far."""

    SIZE, LOOSE = 1.6, .16                          # usual half size in metres; how far others are from it (log)
    remembered, denied = False, False               # from the map of an earlier flight; looked for, and it was not there
    certain, rough = False, False                   # the game counted it there; only its place is known, not its size and direction
    LEAN = 0.                                       # upright; +90 degrees: lies flat, flown through from above

    def __init__(self):
        self.seen = []                              # (place, camera, corners, trust of each corner)
        self.g = None                               # east, north, up, heading, tilt, half size
        self.other_way = False                      # flown through from the side where it was not seen from
        self.sure = 99.                             # metres, how exactly the middle is known (one sigma)
        self.misfit = 99.
        self.nearest = 99.
        self.first = self.last = None
        self.good = 0                               # how often it was seen whole
        self.anchor = None                          # known from an earlier lap: (place, how exactly for each number)

    @classmethod
    def known(cls, g, trust=.15, rough=False):
        """A gate from the map of an earlier lap: (east, north, up, heading in degrees, half size).
        rough: only a point inside the gate is known, because somebody flew through it there."""
        new = cls()
        new.g = np.array([g[0], g[1], g[2], math.radians(g[3]), 0., g[4]], float)
        new.sure, new.misfit, new.good = trust, 1., 9
        new.remembered, new.rough = True, rough
        new.anchor = (new.g.copy(), np.array([1 / trust] * 3 + ([1 / .06, 1 / .03, 1 / .04] if not rough else [1 / .4, 1 / .1, 1 / .3])))
        return new

    @property
    def spot(self):
        return self.g[:3]

    @property
    def half(self):
        return float(self.g[5])

    @property
    def face(self):
        """Direction of the flight through the gate: away from where it was seen. Down through a gate that lies flat."""
        t = self.g[4]
        n = np.array([math.sin(self.g[3]) * math.cos(t), math.cos(self.g[3]) * math.cos(t), -math.sin(t)])
        return -n if self.other_way else n

    @property
    def up(self):
        t = self.g[4]
        return np.array([math.sin(self.g[3]) * math.sin(t), math.cos(self.g[3]) * math.sin(t), math.cos(t)])

    @property
    def flat(self):
        """Lies flat like a ring on the ground: flown through from above or from below."""
        return abs(math.sin(self.g[4])) > .7

    @property
    def base(self):
        """Height of its lower edge."""
        return float(self.g[2] - self.g[5] * abs(math.cos(self.g[4])))

    @property
    def right(self):
        return np.array([math.cos(self.g[3]), -math.sin(self.g[3]), 0.])

    def add(self, t, x, R, uv, sharp):
        """Remembers one sighting; keeps the ones from different places."""
        uv, sharp = np.asarray(uv, float), np.asarray(sharp, bool)
        size = math.sqrt(max(1., .5 * abs(np.dot(uv[:, 0], np.roll(uv[:, 1], 1)) - np.dot(uv[:, 1], np.roll(uv[:, 0], 1)))))
        inside = (uv[:, 0] > 5) & (uv[:, 0] < WIDE - 6) & (uv[:, 1] > 5) & (uv[:, 1] < HIGH - 6)      # at the edge it is cut off
        sigma = np.where(sharp & inside, .9 + .012 * size, 5. + .30 * size)
        self.first = t if self.first is None else self.first
        self.last = t
        s = (np.array(x, float), R, uv, 1 / sigma, t)
        if self.seen and np.linalg.norm(self.seen[-1][0] - s[0]) < .25 and len(self.seen) > 1 and np.linalg.norm(self.seen[-2][0] - s[0]) < .5:
            self.seen[-1] = s                       # hardly moved: the newer picture replaces the last one
        else:
            self.seen.append(s)
        if len(self.seen) > 36:                     # thin out the old ones, keep the near ones
            del self.seen[1 + int(np.argmin([np.linalg.norm(a[0] - b[0]) for a, b in zip(self.seen[1:-6], self.seen[2:-5])]))]

    def guess(self, s):
        """First idea from a single picture: a square gate of the usual size."""
        x, R, uv, w, _ = s
        best = None
        d = ray(uv, R)
        mid = d.mean(0)
        mid /= np.linalg.norm(mid)
        tall = .5 * (np.linalg.norm(uv[3] - uv[0]) + np.linalg.norm(uv[2] - uv[1]))
        far = 2 * self.SIZE * FY / max(tall, 2.) * 1.
        z = max(float(mid @ R[:, 2]), .2)
        c = x + mid * far / z
        base = math.atan2(mid[0], mid[1])
        for turn in np.radians([-65, -45, -25, -8, 8, 25, 45, 65]):
            g = np.array([*c, base + turn, self.LEAN, self.SIZE])
            g, cost = self.solve(g, [s], 6)
            if best is None or cost < best[1]:
                best = (g, cost)
        return best[0]

    def solve(self, g, seen, rounds=5):
        tilt0 = self.LEAN if abs(self.LEAN) > .1 else 0.
        X = np.array([s[0] for s in seen])
        Rs = np.array([s[1] for s in seen])
        UV = np.array([s[2] for s in seen])
        W = np.array([s[3] for s in seen])
        g = np.array(g, float)
        size0 = math.log(self.SIZE)

        def errors(g):
            P = corners(g)
            q = np.einsum("nkj,nji->nki", P[None] - X[:, None], Rs)
            z = np.maximum(q[..., 2], .15)
            e = np.stack([(FX * q[..., 0] / z + CX - UV[..., 0]) * W, (FY * q[..., 1] / z + CY - UV[..., 1]) * W], -1)
            return np.where((q[..., 2] > .15)[..., None], e, np.sign(e) * 5)
        scale = np.array([.01, .01, .01, .004, .004, .004])
        prior = np.array([0, 0, 0, 0, 1 / math.radians(3), 1 / self.LOOSE])
        lam = 1e-3
        e = errors(g)
        rho = lambda e: (np.minimum(np.abs(e), 2.5) * (2 * np.abs(e) - np.minimum(np.abs(e), 2.5))).sum()
        a0, aw = self.anchor if self.anchor is not None else (np.zeros(6), np.zeros(6))

        def pull(g):                                # how far from what is already known
            d = np.r_[g[:5] - a0[:5], math.log(g[5] / a0[5]) if a0[5] > 0 else 0.]
            d[3] = (d[3] + math.pi / 2) % math.pi - math.pi / 2
            return d * aw
        extra = lambda g: ((g[4] - tilt0) * prior[4]) ** 2 + ((math.log(g[5]) - size0) * prior[5]) ** 2 + (pull(g) ** 2).sum()
        cost = rho(e) + extra(g)
        A = np.eye(6)
        for _ in range(rounds):
            J = np.stack([(errors(self.moved(g, k, scale[k])) - e) / scale[k] for k in range(6)], -1).reshape(-1, 6)
            w = (1 / np.maximum(1, np.abs(e) / 2.5)).reshape(-1)
            A = (J * w[:, None]).T @ J + np.diag(prior ** 2 + aw ** 2)
            A[np.diag_indices(6)] += 1e-3
            b = (J * w[:, None]).T @ e.reshape(-1) + np.array([0, 0, 0, 0, (g[4] - tilt0) * prior[4] ** 2, (math.log(g[5]) - size0) * prior[5] ** 2]) + pull(g) * aw
            for _ in range(4):
                step = -np.linalg.solve(A + lam * np.diag(np.diag(A)), b)
                step[:3] *= min(1, 12 / max(np.linalg.norm(step[:3]), 1e-9))
                new = g + np.r_[step[:3], np.clip(step[3], -.6, .6), np.clip(step[4], -.3, .3), 0]
                new[5] = float(np.clip(g[5] * math.exp(np.clip(step[5], -.4, .4)), .5, 6))
                e2 = errors(new)
                c2 = rho(e2) + extra(new)
                if c2 < cost:
                    done = cost - c2 < 1e-3 * cost + 1e-4
                    g, e, cost, lam = new, e2, c2, max(lam * .3, 1e-6)
                    break
                lam *= 6
            else:
                break
            if done:
                break
        self.A, self.err = A, e
        return g, cost

    @staticmethod
    def moved(g, k, d):
        g = g.copy()
        g[5] = g[5] * math.exp(d) if k == 5 else g[5]
        if k < 5:
            g[k] += d
        return g

    def fit(self):
        s = self.seen
        if self.g is None:
            self.g = self.guess(s[-1])
        g, cost = self.solve(self.g, s)
        n = 8 * len(s)
        self.misfit = math.sqrt(cost / max(n - 4, 2))
        if self.misfit > 1.8 and len(s) < 12:       # perhaps the wrong mirror image of the heading: try the others
            for i in (len(s) - 1, 0):
                g2, c2 = self.solve(self.guess(s[i]), s, 8)
                if c2 < cost * .8:
                    g, cost = g2, c2
            self.misfit = math.sqrt(cost / max(n - 4, 2))
        if self.misfit > 1.5 and len(s) >= 2 and self.anchor is None and (len(s) < 10 or len(s) % 6 == 0):
            keep, A, best = self.LEAN, self.A, (cost + (6. if self.LEAN else 0.), g, self.LEAN)
            for lean in (0., math.pi / 2, -math.pi / 2):    # does it lie flat?
                if lean == keep:
                    continue
                self.LEAN = lean
                for i in {len(s) - 1, len(s) // 2}:
                    g2, c2 = self.solve(self.guess(s[i]), s, 8)
                    if c2 + (6. if lean else 0.) < best[0] * .7:
                        best, A = (c2 + (6. if lean else 0.), g2, lean), self.A
            self.LEAN, self.A = best[2], A
            g, cost = best[1], best[0] - (6. if best[2] else 0.)
            self.misfit = math.sqrt(cost / max(n - 4, 2))
        x = s[-1][0]
        self.g = g
        if not self.other_way and self.face @ (g[:3] - np.mean([a[0] for a in s], 0)) < 0 and abs(math.sin(g[4])) < .7:
            g[3] += math.pi
            g[4] = -g[4]
        self.g = g
        try:
            C = np.linalg.inv(self.A) * max(1., self.misfit) ** 2
            self.sure = math.sqrt(max(np.trace(C[:3, :3]), 0)) + .02
            self.sure_turn = math.degrees(math.sqrt(max(C[3, 3], 0)))
        except np.linalg.LinAlgError:
            self.sure = 99.
        self.nearest = float(np.linalg.norm(x - g[:3]))
        return self

    def agrees(self, x, R, uv):
        """Does this sighting belong to the gate? Distance in the picture, measured in gate sizes and pixels."""
        K, z = project(corners(self.g), x, R)
        if (z < .3).any():
            return None                             # beside or behind the drone: nothing to compare
        a, b = K.mean(0), np.asarray(uv).mean(0)
        size = lambda k: max(math.sqrt(.5 * abs(np.dot(k[:, 0], np.roll(k[:, 1], 1)) - np.dot(k[:, 1], np.roll(k[:, 0], 1)))), 3.)
        far = np.linalg.norm(self.g[:3] - x)
        slack = 5. + .35 * size(uv) + FX * min(self.sure, 4.) / max(far, 1.) * 1.5
        ratio = size(K) / size(np.asarray(uv))
        return bool(np.linalg.norm(a - b) < slack and .45 < ratio < 2.2)
