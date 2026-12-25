"""
lessons.py - makes the training pictures and their right answers.

Every time a picture is used it is changed a little: turned, zoomed, mirrored, recoloured, blurred. So the network
never sees the same picture twice and has to learn what a gate IS instead of learning pictures by heart.
The outlines are turned and zoomed in exactly the same way.
"""
import math
import queue
import threading

import cv2
import numpy as np

from net import OUT

W, H = 384, 256                                        # picture
OW, OH = W // 2, H // 2                                # maps
FX, FY, CX, CY = 176.7 * 384 / 612, 176.7 * 256 / 398, 192., 128.
YY, XX = np.mgrid[0:OH, 0:OW].astype(np.float32)
XX, YY = XX * 2 + .5, YY * 2 + .5                      # middle of every map pixel, in picture pixels


def cut(q):
    """Cuts off what lies behind the camera."""
    out = []
    for a in range(4):
        p, n = q[a], q[(a + 1) % 4]
        if p[2] > .12:
            out.append(p)
        if (p[2] > .12) != (n[2] > .12):
            out.append(p + (.12 - p[2]) / (n[2] - p[2]) * (n - p))
    return np.array(out) if len(out) > 2 else None


def signed_area(k):
    return .5 * (np.dot(k[:, 0], np.roll(k[:, 1], -1)) - np.dot(k[:, 1], np.roll(k[:, 0], -1)))


def recolour(im, g):
    """Other light, other colours, blur, noise, bad compression. g: random numbers."""
    a = im.astype(np.float32)
    if g.random() < .8:
        a *= g.uniform(.86, 1.14, 3).astype(np.float32)
        grey = a.mean(2, keepdims=True)
        a = grey + (a - grey) * g.uniform(.6, 1.35)
        a = np.clip(a * g.uniform(.6, 1.5) + g.uniform(-15, 35), 0, 255) / 255
        a = a ** g.uniform(.65, 1.5) * 255
    im = np.clip(a, 0, 255).astype(np.uint8)
    if g.random() < .25:
        im = cv2.GaussianBlur(im, (0, 0), g.uniform(.3, 1.1))
    if g.random() < .3:
        im = np.clip(im + g.normal(0, g.uniform(2, 9), im.shape), 0, 255).astype(np.uint8)
    if g.random() < .3:
        im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, int(g.integers(45, 90))])[1], 1)
    return im


def turn(im, line, gates, g, near=None):
    """Turns, zooms and moves the picture. Returns it with the line map and the 2 x 3 matrix that does the same to points.
    near: a map of distances that is turned as well (in place)."""
    zoom = math.exp(g.uniform(math.log(.7), math.log(3.) if g.random() < .4 else math.log(1.35)))
    a = math.radians(g.normal(0, 14))
    c, s, x, y = zoom * math.cos(a), zoom * math.sin(a), W / 2, H / 2
    ahead = [np.reshape(q[3:], (4, 3)).mean(0) for q in gates if q[0] == 0 and q[2] > 2]
    if zoom > 1.3 and ahead and ahead[0][2] > 1:       # zoom in on the green gate, not on the grass
        p = ahead[0]
        x, y = FX * p[0] / p[2] + CX + g.normal(0, 18), FY * p[1] / p[2] + CY + g.normal(0, 14)
    M = np.array([[c, -s, W / 2 + g.normal(0, 14) - c * x + s * y], [s, c, H / 2 + g.normal(0, 12) - s * x - c * y]], np.float32)
    mirrored = g.random() < .35
    if mirrored:
        M = (np.array([[-1, 0, W - 1], [0, 1, 0]]) @ np.vstack([M, [0, 0, 1]])).astype(np.float32)
    im = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_LINEAR if zoom > .9 else cv2.INTER_AREA,
                        borderMode=cv2.BORDER_REFLECT_101 if g.random() < .3 else cv2.BORDER_CONSTANT)
    half = M.copy()
    half[:, 2] = (M[:, 2] + M[:, 0] * .5 + M[:, 1] * .5 - .5) / 2
    if near is not None:                               # twice as big looks like half as far
        near[0] = cv2.warpAffine(near[0], half, (OW, OH), flags=cv2.INTER_LINEAR) * np.float32(zoom)
        near[1] = cv2.warpAffine(near[1], half, (OW, OH), flags=cv2.INTER_NEAREST)
    return im, cv2.warpAffine(line, half, (OW, OH), flags=cv2.INTER_LINEAR), M, mirrored


def answer(line, gates, M, mirrored=False, only=False):
    """The 24 maps the network should give for this picture.

    gates: [colour (0 green, 1 pink), how much of it is visible (0 to 1), distance, 4 corners x 3 numbers]
    only:  nothing but the green gate is known here, so the other maps are not judged
    Returns the maps, how much each pixel of the first three counts, how much each corner vote counts, and
    whether the corner maps count."""
    T = np.zeros((OUT, OH, OW), np.float32)
    count, votes, corners = np.ones((3, OH, OW), np.float32), np.zeros((2, OH, OW), np.float32), 1.
    if only:
        count[1:] = 0
    T[2] = np.clip(line.astype(np.float32) / 110, 0, 1)
    A, b = M[:, :2], M[:, 2]
    for colour, visible, _, *q in sorted(gates, key=lambda q: -q[2]):        # far ones first, near ones over them
        P = np.array(q, np.float32).reshape(4, 3)
        o = cut(P)
        if o is None:
            continue
        uv = np.stack([FX * o[:, 0] / o[:, 2] + CX - .5, FY * o[:, 1] / o[:, 2] + CY - .5], 1) @ A.T + b
        m = np.zeros((OH, OW), np.uint8)
        cv2.fillPoly(m, [np.clip((uv / 2 - .25) * 16, -1e6, 1e6).astype(np.int32)], 1, cv2.LINE_8, 4)
        m, n, area = m > 0, int(m.sum()), abs(signed_area(uv))
        if n == 0 and area < 3:
            continue
        if visible < .32 or n < 4:                     # nearly hidden: neither right nor wrong
            if visible > .06 or n < 4:
                count[colour][cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
            if colour == 0 and visible > .06:
                corners = 0.
            continue
        T[colour][m] = 1
        z, whole = np.maximum(P[:, 2], .05), (P[:, 2] > .15).all()
        K = np.stack([FX * P[:, 0] / z + CX - .5, FY * P[:, 1] / z + CY - .5], 1) @ A.T + b
        if (signed_area(K) < 0) if whole else mirrored:        # corners are always named as they are seen: left top first, clockwise
            K, P = K[[1, 0, 3, 2]], P[[1, 0, 3, 2]]
        if whole and np.abs(K - [W / 2, H / 2]).max() < 700:
            first = 7 + 8 * colour
            for c in range(4):
                T[first + 2 * c][m] = ((K[c, 0] - XX) / 64)[m]
                T[first + 2 * c + 1][m] = ((K[c, 1] - YY) / 64)[m]
            votes[colour][m] = min(64 / max(6., math.sqrt(area)), 6.) / max(n, 30) ** .5
        if colour == 0:
            for c in range(4):
                if P[c, 2] > .15 and -8 < K[c, 0] < W + 8 and -8 < K[c, 1] < H + 8:
                    T[3 + c] = np.maximum(T[3 + c], np.exp(-((XX - K[c, 0]) ** 2 + (YY - K[c, 1]) ** 2) / (2 * 2.2 ** 2)))
    return T, count, votes, corners


SAME = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
FREE = np.ones((OH, OW), np.float32)                   # 0 where the game writes over the picture: no distance can be learned there
for x0, y0, x1, y1 in ((0, 150, 18, 190), (0, 192, 49, 256), (147, 208, 238, 256), (336, 208, 382, 252), (344, 14, 384, 60), (0, 20, 44, 72), (160, 18, 232, 36)):
    FREE[y0 // 2:(y1 + 1) // 2, x0 // 2:(x1 + 1) // 2] = 0


def unpack(l):
    im = l["picture"] if l["picture"].ndim == 3 else cv2.imdecode(l["picture"], cv2.IMREAD_COLOR)
    line = np.zeros((OH, OW), np.uint8) if l["line"] is None else l["line"] if l["line"].ndim == 2 else cv2.imdecode(l["line"], 0)
    near = l.get("near")
    near = near if near is None or near.ndim == 2 else cv2.imdecode(near, 0)
    return im, line, near


def lesson(l, g=None):
    """One picture and its answer. Without random numbers g it is left as it is."""
    im, line, near = unpack(l)
    M, mirrored = SAME, False
    far = [np.zeros((OH, OW), np.float32), np.zeros((OH, OW), np.float32)] if near is None else [near.astype(np.float32) * (3 / 200), FREE]
    if g is not None:
        if g.random() < .75:
            im, line, M, mirrored = turn(im, line, l["gates"], g, far)
        im = recolour(im, g)
    T, count, votes, corners = answer(line, l["gates"], M, mirrored, l["only"])
    if near is not None and not l["gates"]:            # a picture for learning distances only
        count[:], corners = 0, 0.
    T[23] = np.minimum(far[0], 3.6)                    # map 23: 3 / distance in metres
    return im, T, count, votes, corners, far[1]


class Feed:
    """Prepares batches in the background. shelves: list of (share, lessons)."""

    def __init__(self, shelves, batch, seed=0, workers=3):
        self.shelves, self.batch, self.q = [s for s in shelves if s[1]], batch, queue.Queue(8)
        total = sum(s[0] for s in self.shelves)
        self.p = [s[0] / total for s in self.shelves]
        for w in range(workers):
            threading.Thread(target=self.run, args=(np.random.default_rng([seed, w]),), daemon=True).start()

    def run(self, g):
        while True:
            some = []
            for _ in range(self.batch):
                shelf = self.shelves[int(g.choice(len(self.p), p=self.p))][1]
                some.append(lesson(shelf[int(g.integers(len(shelf)))], g))
            self.q.put([np.stack([s[0] for s in some]).transpose(0, 3, 1, 2)] + [np.stack([s[k] for s in some]) for k in (1, 2, 3)]
                       + [np.array([s[4] for s in some], np.float32), np.stack([s[5] for s in some])])

    def next(self):
        return self.q.get()
