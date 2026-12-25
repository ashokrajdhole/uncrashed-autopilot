"""
distances.py - finds out how far everything in a recorded picture is, so that the eyes can learn it.

Two sources that need each other:
    1. a big ready-made network (Depth Anything V2 Small, 25 million weights) sees the shape of a scene very
       well: this trunk is in front of that hedge. But it does not know metres. It is the teacher.
    2. your flight. The same point is followed through several pictures, and the panel tells how far the drone
       moved in between. That gives its true distance, like two eyes do.
The teacher's picture is stretched until it fits the true points. The small network then learns to do the same alone,
about 30 times faster.
"""
import math
import sys
import pathlib

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gates as gt                                     # noqa: E402

W, H, F = 612, 398, 176.7                              # recorded pictures, without the title bar
CX, CY = W / 2 - .5, H / 2 - .5
AROUND = (2, 3, 4, 6, 8, -2, -3, -4, -6)               # which pictures before and after are compared
USE = np.ones((H, W), np.uint8)
for x0, y0, x1, y1 in ((0, 150, 18, 190), (0, 192, 49, 256), (147, 210, 238, 256), (336, 210, 380, 250), (0, 18, 60, 70), (320, 10, 384, 130), (160, 18, 232, 36), (180, 0, 206, 18)):
    USE[y0 * H // 256:y1 * H // 256, x0 * W // 384:x1 * W // 384] = 0


class Scene:
    """The pictures of one flight with the exact place and direction of the camera."""

    def __init__(self, flight):
        self.f, self.ks, self.kept = flight, np.array(sorted(flight.frames)), {}
        x, a = flight.x, flight.a
        new = np.r_[True, (np.abs(np.diff(x, axis=0)).sum(1) > 0) | (np.abs(np.diff(a, axis=0)).sum(1) > 1e-9)]
        i = np.flatnonzero(new)
        self.of = np.searchsorted(i, np.arange(len(x)), "right") - 1
        self.x, self.a, self.t = x[i], a[i], flight.t[i]
        self.busy = len(i) > 2 and np.median(np.diff(self.t)) > .031      # then every picture of the game is a step of 1/30 s

    def pose(self, k):
        t = k / 1000
        j = int(np.argmin(np.abs(self.f.t - t)))
        q = self.of[j]
        if abs(self.f.t[j] - t) > .02 or q < 1 or q >= len(self.x) - 1:
            return None
        back, on = self.x[q] - self.x[q - 1], self.x[q + 1] - self.x[q]
        good = np.linalg.norm(back) < 1.6 * max(np.linalg.norm(on), .02)       # not across a missed picture
        step, turn = (back, self.a[q] - self.a[q - 1]) if good else (on, self.a[q + 1] - self.a[q])
        dt = 1 / 30 if self.busy else float(np.clip(self.t[q] - self.t[q - 1], .008, .1))
        return self.x[q] + step / dt * .015, gt.camera(*(self.a[q] + turn / dt * .033))      # the panel is a little behind the picture

    def picture(self, k):
        if k not in self.kept:
            if len(self.kept) > 40:
                self.kept.pop(next(iter(self.kept)))
            im = self.f.picture(k)
            im = im if im.shape[:2] == (H, W) else cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
            self.kept[k] = im, cv2.createCLAHE(4., (12, 8)).apply(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        return self.kept[k]

    def points(self, k):
        """Points of picture k in the world."""
        here = self.pose(k)
        if here is None:
            return None
        g0 = self.picture(k)[1]
        p = cv2.goodFeaturesToTrack(g0, 900, .003, 6, mask=USE, blockSize=5)
        if p is None:
            return None
        j, found = int(np.searchsorted(self.ks, k)), [[] for _ in p]
        d = np.c_[(p[:, 0, 0] - CX) / F, (p[:, 0, 1] - CY) / F, np.ones(len(p))]
        for r in AROUND:
            if not 0 <= j + r < len(self.ks):
                continue
            k1 = int(self.ks[j + r])
            there = self.pose(k1)
            if there is None or abs(k1 - k) > 1500 or not .25 < np.linalg.norm(there[0] - here[0]) < 5:
                continue
            g1 = self.picture(k1)[1]
            q = (d * 8 @ here[1].T + here[0] - there[0]) @ there[1]            # first guess: everything is 8 m away
            guess = np.where(q[:, 2:] > 1, q[:, :2] / np.maximum(q[:, 2:], .1) * F + (CX, CY), p[:, 0]).astype(np.float32)[:, None]
            how = dict(winSize=(17, 17), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, criteria=(3, 25, .02))
            n, ok, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p, guess.copy(), **how)
            m, ok2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, n, p.copy(), **how)   # and back again: only points that return count
            good = (ok[:, 0] > 0) & (ok2[:, 0] > 0) & (np.linalg.norm((m - p)[:, 0], axis=1) < .8)
            a, c = d @ (there[1].T @ here[1]).T, (here[0] - there[0]) @ there[1]
            u = (n[:, 0] - (CX, CY)) / F
            A = np.stack([a[:, 0] - u[:, 0] * a[:, 2], a[:, 1] - u[:, 1] * a[:, 2]], 1)
            B = np.stack([u[:, 0] * c[2] - c[0], u[:, 1] * c[2] - c[1]], 1)
            z = (A * B).sum(1) / np.maximum((A * A).sum(1), 1e-9)
            P = a * z[:, None] + c
            with np.errstate(divide="ignore", invalid="ignore"):
                off = np.linalg.norm(P[:, :2] / P[:, 2:] - u, axis=1) * F
                moved = np.linalg.norm(a[:, :2] / a[:, 2:] - u, axis=1) * F
            for i in np.flatnonzero(good & (P[:, 2] > .3) & (off < 1.8) & (moved > 3.5) & (z > .3)):
                found[i].append((1 / z[i], moved[i]))
        out = []
        for i, q in enumerate(found):
            if len(q) > 1:
                q = np.array(q)
                near = np.average(q[:, 0], weights=q[:, 1])
                if np.median(np.abs(q[:, 0] - near)) < .12 * near + .004:
                    out.append(d[i] / near)
        return np.array(out) @ here[1].T + here[0] if out else None


def stretch(seen, near):
    """seen = a * near + b, without being fooled by points that do not fit."""
    A, w = np.c_[near, np.ones(len(near))], np.ones(len(near))
    for _ in range(12):
        c = np.linalg.lstsq(A * w[:, None], seen * w, rcond=None)[0]
        e = np.abs(A @ c - seen)
        w = 1 / np.sqrt(1 + (e / (1.5 * np.median(e) + 1e-6)) ** 2)
    return c


def distances_from(flight, teacher, most=150, say=print):
    """Lessons with a map of distances from one flight."""
    s = Scene(flight)
    ks = [int(k) for k in s.ks[8:-8:max(1, len(s.ks) // most)]]
    found = {k: p for k in ks if (p := s.points(k)) is not None}
    at, out = np.array(sorted(found)), []
    for n, k in enumerate(ks):
        here = s.pose(k)
        near = at[np.abs(at - k) < 4000] if len(at) else []
        if here is None or not len(near):
            continue
        c = (np.concatenate([found[j] for j in near]) - here[0]) @ here[1]     # also what was found in the pictures before and after
        z = c[:, 2]
        uv = c[:, :2] / np.maximum(z, .1)[:, None] * F + (CX, CY)
        ok = (z > .8) & (z < 60) & (uv > 2).all(1) & (uv[:, 0] < W - 3) & (uv[:, 1] < H - 3)
        q = uv[ok].round().astype(int)
        free = USE[q[:, 1], q[:, 0]] > 0
        q, z = q[free], z[ok][free]
        if len(z) < 30:
            continue
        im = s.picture(k)[0]
        t = cv2.resize(teacher(im), (W, H))
        v = t[q[:, 1], q[:, 0]]
        a, b = stretch(v, 1 / z)
        if a <= 0:
            continue
        fits = np.abs((v - b) / a - 1 / z) / (1 / z + .02) < .25
        if fits.mean() < .5 or fits.sum() < 25 or np.ptp(np.percentile(1 / z[fits], (5, 95))) < .04:
            continue
        m = cv2.resize(np.clip((t - b) / a, 0, 1.2), (192, 128), interpolation=cv2.INTER_AREA)
        out.append(dict(name=f"{flight.folder.name}/{k:07d}", picture=cv2.resize(im, (384, 256), interpolation=cv2.INTER_AREA), line=None, gates=[],
                        only=True, exam=n % 8 == 5, near=np.uint8(np.round(200 * m))))
    say(f"  {flight.folder.name}: distances for {len(out)} of {len(ks)} pictures")
    return out
