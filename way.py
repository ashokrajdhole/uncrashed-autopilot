"""
way.py - your own line through a race, for the drone to follow.

The drone used to work out its way from the guide line, and at stairs, trees and sharp corners that was slow.
Where you flew, it is free, and the height is right. So your line becomes the racing line:

    from_flight()   takes your flown path and cuts out detours and loops
    Way             rounds it inside a narrow tube (TUBE) around your path, so that it can be flown fast,
                    and leads it exactly through the checkpoints
    leg()           the piece that the pilot needs now, starting where the drone is

    TUBE            how far (metres) the racing line may be away from where you flew
"""
import math

import numpy as np

STEP = .25
TUBE = .55
GATE = .35                                             # and in the opening of a checkpoint


def even(p, step=STEP):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    keep = np.r_[True, np.diff(d) > 1e-6]
    p, d = p[keep], d[keep]
    s = np.arange(0, d[-1] + step / 2, step)
    return np.stack([np.interp(s, d, p[:, k]) for k in range(3)], 1)


def blur(p, metres):
    n = max(1, int(3 * metres / STEP))
    k = np.exp(-.5 * (np.arange(-n, n + 1) * STEP / metres) ** 2)
    k /= k.sum()
    q = np.concatenate([np.repeat(p[:1], n, 0), p, np.repeat(p[-1:], n, 0)])
    return np.stack([np.convolve(q[:, i], k, "valid") for i in range(3)], 1)


def from_flight(x, gates):
    """x: places of one flight in order. gates: the checkpoints [east, north, up, ...] in order.
    Returns (points, index of every checkpoint in them); index -1 where the flight says nothing useful."""
    x, out, at, i, last = np.asarray(x, float), [], [], 0, None
    for g in gates:
        d = np.linalg.norm(x[i:] - g[:3], axis=1)
        near = np.flatnonzero(d < 3.)
        if not len(near):
            at.append(-1)
            last = None
            continue
        a = b = near[0]
        while b + 1 < len(d) and d[b + 1] < 4.:
            b += 1
        j = i + a + int(d[a:b + 1].argmin())
        piece, k = [x[i]], i                           # from the last checkpoint to this one, without going round in circles
        while k < j:
            ahead = np.linalg.norm(x[k + 1:j + 1] - x[k], axis=1)
            come = np.flatnonzero(ahead < .7)          # was it here again later? then everything in between was a detour
            k = k + 1 + (int(come[-1]) if len(come) else 0)
            piece.append(x[k])
        piece = np.array(piece)
        far, long = np.linalg.norm(piece[-1] - piece[0]), np.linalg.norm(np.diff(piece, axis=0), axis=1).sum()
        good = long < 1.8 * far + 12 and (last is not None or not at)
        if len(piece) > 1 and long > .3:
            piece = even(piece)
        out.append(piece if not out else piece[1:])
        last = sum(map(len, out)) - 1
        at.append(last if good else -1 - last)         # below zero: the place is right, but the way to it is not a good one
        i = j
    out.append(x[i:][: 60])
    return np.concatenate(out), at


class Way:
    def __init__(self, points, at, gates):
        """gates: what the drone knows about the checkpoints: (place, direction, half size), more exact than your flight."""
        x = np.array(points, float)
        self.at = [a if a >= 0 else -1 for a in at]
        self.place = [a if a >= 0 else (-1 - a if a < -1 else None) for a in at]
        n = len(x)
        self.spots = [np.array(g[0], float) for g in gates]
        self.goal = list(self.spots)                   # where exactly to fly through
        room = np.full(n, TUBE)
        for n_, (a, (spot, face, half)) in enumerate(zip(self.place, gates)):
            if a is None:
                continue
            e = spot - x[a]
            e = e - (e @ face) * face
            if np.linalg.norm(e) > 4:                  # that is not the same place
                continue
            if np.linalg.norm(e) > 1:                  # you were inside, and so was the drone: the middle of both is inside as well
                e = .5 * e
                self.goal[n_] = x[a] + e
            s = np.abs(np.arange(n) - a) * STEP
            w = np.clip(1 - s / max(6., 3 * np.linalg.norm(e)), 0, 1)
            x += (w * w * (3 - 2 * w))[:, None] * e
            room = np.minimum(room, np.maximum(GATE, .35 * s))
        first = x.copy()
        for metres in (1.8, 1.2, .8, .5):              # as round as possible, but never outside the tube
            for _ in range(25):
                d = x + .8 * (blur(x, metres) - x) - first
                far = np.linalg.norm(d, axis=1)
                x = first + d * np.minimum(1, room / np.maximum(far, 1e-6))[:, None]
        self.x = blur(x, .35)

    def leg(self, n, here, vel, spot, face):
        """The way to checkpoint n (from 0) and 25 m on: (line, index of the checkpoint, metres beside it now), or None if there is none."""
        if n >= len(self.at) or self.at[n] < 0:
            return None
        b = self.at[n]
        a = 0 if n == 0 else self.place[n - 1]
        if a is None:
            return None
        ahead = here + vel * .15
        i = np.arange(max(0, a - 12), b + 1)
        d = np.linalg.norm(self.x[i] - ahead, axis=1)
        i = int(i[d.argmin()])
        if d.min() > 6 or b - i < 4:
            return None
        line = self.x[i:b + 100].copy()
        s = np.arange(len(line)) * STEP
        off, left = here - line[0], (b - i) * STEP
        long = min(max(3.5 * float(np.linalg.norm(off)), .5 * float(np.linalg.norm(vel)), 1.5), .85 * left)
        w = np.clip(1 - s / long, 0, 1)
        line += (w * w * (3 - 2 * w))[:, None] * off
        e = self.goal[n] + spot - self.spots[n] - self.x[b]      # exactly through the middle, also if it was measured better since then
        e = e - (e @ face) * face
        if .03 < np.linalg.norm(e) < 3:
            w = np.clip(1 - np.abs(s - left) / min(6., max(left, 1.)), 0, 1)
            line += (w * w * (3 - 2 * w))[:, None] * e
        return line, b - i, float(d.min())
