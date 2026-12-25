"""
pictures.py - turns recorded flights into lessons for the drone's eyes.

A network learns from pictures with the right answer beside them. Drawing thousands of outlines by hand would
take weeks, so the answers are worked out: the panel tells where the drone was, and the same gate was seen from
many places before it was crossed. That gives its exact place in the world, and so its outline in every
picture, also in those where it was too far away or too dark for the network. Then the outline is
moved by the last few pixels until it sits on the green edge. If it does not fit, the picture is not used.

    school/pictures/<flight>.npz     lessons from one flight
    school/pictures/base_*.npz       what the first training used: your first race, two other maps, drawn pictures
"""
import csv
import json
import math
import pathlib
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gates as gt                                     # noqa: E402
from explore import World                              # noqa: E402
from screen import title_bar                           # noqa: E402
from splits import Counter                             # noqa: E402

W, H = 384, 256                                        # size of the picture the network sees
INNER = .79                                            # inner edge of a gate, compared with its outer edge
ALBUM = HERE / "pictures"


# ---------------------------------------------------------------- files

def write(file, lessons):
    """lessons: list of dict(name, picture, line or None, gates, only, exam, near or None). Pictures are kept as JPG,
    the maps as PNG. near: 200 / distance in metres for every map pixel, 0 for the sky."""
    none = np.zeros(0, np.uint8)
    png = lambda m: none if m is None else cv2.imencode(".png", m)[1].ravel()
    parts = dict(jpg=[l["picture"] if l["picture"].ndim == 1 else cv2.imencode(".jpg", l["picture"], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].ravel() for l in lessons],
                 png=[png(l["line"]) for l in lessons], near=[png(l.get("near")) for l in lessons])
    text = json.dumps([[l["name"], l["gates"], bool(l["only"]), bool(l["exam"])] for l in lessons])
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(file, text=np.frombuffer(text.encode(), np.uint8), **{k: np.concatenate(v) if v else none for k, v in parts.items()},
             **{k + "_size": [len(a) for a in v] for k, v in parts.items()})


def read(file):
    d = np.load(file)
    text = json.loads(d["text"].tobytes())
    cut = {}
    for k in ("jpg", "png", "near"):
        if k in d:
            ends = np.cumsum(d[k + "_size"]).astype(int)
            whole = d[k]
            cut[k] = [whole[b - n:b] if n else None for b, n in zip(ends, d[k + "_size"])]
        else:
            cut[k] = [None] * len(text)
    return [dict(name=name, gates=gates, only=only, exam=exam, picture=a, line=b, near=c)
            for (name, gates, only, exam), a, b, c in zip(text, cut["jpg"], cut["png"], cut["near"])]


# ---------------------------------------------------------------- where the drone was

class Flight:
    def __init__(self, folder):
        self.folder = pathlib.Path(folder)
        with (self.folder / "flight.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if None not in r.values()]
        col = lambda *names: np.array([[float(r[n]) for n in names] for r in rows])
        t = col("t")[:, 0]
        keep = np.r_[True, np.diff(t) > 1e-6]
        self.t = t[keep]
        x = col("east", "north", "up")[keep]
        d = col("digits_x", "digits_y", "digits_z")[keep] * [.01, -.01, .01]
        d -= d[0]                                      # the panel is exact to a centimetre but shows only the last three digits
        exact = d + 10 * np.round((x - d) / 10)
        self.x = np.where(np.abs(exact - x) < 1.5, exact, x)
        self.a = np.unwrap(np.radians(col("pitch", "roll", "heading")[keep]), axis=0)
        n = col("counted")[keep][:, 0]
        self.passed = [float(self.t[i]) for i in np.nonzero(np.diff(n) > 0)[0] + 1]
        self.frames = {int(p.stem): p for p in sorted((self.folder / "frames").glob("*.jpg"))}
        bars = [title_bar(cv2.imread(str(p))) for p in sorted((self.folder / "sharp").glob("*.jpg"))[1:40:4]]
        bars = sorted(b for b in bars if b is not None)
        self.bar = bars[len(bars) // 2] // 2 + bars[len(bars) // 2] % 2 if bars else 0      # frames/ has half the size
        counter = Counter(HERE.parent / "box.onnx")    # early recordings missed some split times during the flight
        boxes = [k / 1000 for k in self.frames if counter.look(cv2.imread(str(self.frames[k])), self.bar, k / 1000)]
        if len(boxes) >= len(self.passed):
            self.passed = boxes

    def pose(self, t):
        """Place and camera at this moment, or None where the recording has a gap."""
        j = int(np.searchsorted(self.t, t))
        if j < 1 or j >= len(self.t) or self.t[j] - self.t[j - 1] > .15:
            return None
        x = np.array([np.interp(t + .010, self.t, self.x[:, k]) for k in range(3)])      # the panel runs a little behind the picture
        a = [np.interp(t + .027, self.t, self.a[:, k]) for k in range(3)]
        return x, gt.camera(*a)

    def picture(self, k):
        return cv2.imread(str(self.frames[k]))[self.bar:]


# ---------------------------------------------------------------- outlines

def green(im):
    """Where is the green of the gate, together with its white band?"""
    b, g, r = (c.astype(np.float32) for c in cv2.split(im))
    lime = (g > 115) & (g > 1.38 * r) & (g > 1.38 * b) | (g > 200) & (g - r > 25) & (g - b > 32)
    near = cv2.dilate(lime.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    return lime, lime | near & (np.minimum(np.minimum(b, g), r) > 178)


def edge(q, n):
    """n points on each side of a gate."""
    a = ((np.arange(n) + .5) / n)[:, None]
    return np.concatenate([q[i] + (q[(i + 1) % 4] - q[i]) * a for i in range(4)])


def look(m, uv):
    v, u = np.clip(np.round(uv[:, 1]), 0, m.shape[0] - 1).astype(int), np.clip(np.round(uv[:, 0]), 0, m.shape[1] - 1).astype(int)
    return m[v, u]


def outline(im, gate, x, R):
    """The gate's corners as the camera sees them (metres: right, down, ahead) and how well they fit: 0 to 1."""
    h, w = im.shape[:2]
    f, cx, cy = w / 2 / math.tan(math.radians(60)), w / 2, h / 2
    lime, band = green(im)
    soft = cv2.GaussianBlur(band.astype(np.float32), (0, 0), .8)
    outer, inner = gt.corners(gate), gt.corners([*gate[:5], gate[5] * INNER])

    def project(p, x, R):
        q = (p - x) @ R
        z = np.maximum(q[:, 2], .05)
        return np.stack([f * q[:, 0] / z + cx, f * q[:, 1] / z + cy], 1), q
    dx, dw = np.zeros(3), np.zeros(3)                  # small corrections of place and direction
    steps = np.arange(-9, 9.1, .75)
    for turn in range(7):
        x1, R1 = x + dx, R @ cv2.Rodrigues(dw)[0]
        A, b, reach = [], [], 9 if turn < 3 else 4.5
        for q, side in ((outer, 1), (inner, -1)):
            p = edge(q, 14)
            uv, c = project(p, x1, R1)
            n = project(q.mean(0) + (p - q.mean(0)) * 1.05, x1, R1)[0] - uv
            size = np.linalg.norm(n, axis=1) * 20
            n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6) * side       # points out of the green band
            seen = (c[:, 2] > .35) & (uv[:, 0] > 4) & (uv[:, 0] < w - 5) & (uv[:, 1] > 5) & (uv[:, 1] < h - 5)
            if seen.sum() < 3:
                continue
            t = steps[None] * (np.minimum(reach, np.maximum(1.5, size * .17))[:, None] / 9)
            s = np.stack([look(soft, uv + n * t[:, [k]]) for k in range(len(steps))], 1)
            inside = np.cumsum(s, 1) - .5 * np.arange(1, s.shape[1] + 1)
            j, row = inside.argmax(1), np.arange(len(s))
            good = seen & (j > 1) & (j < s.shape[1] - 2) & (s[row, np.maximum(j - 2, 0)] > .6) & (s[row, np.minimum(j + 2, s.shape[1] - 1)] < .4)
            if good.sum() < 3:
                continue
            e, z = t[row, j], np.maximum(c[:, 2], .3)
            Ju = np.stack([f / z, 0 * z, -f * c[:, 0] / z ** 2], 1)
            Jv = np.stack([0 * z, f / z, -f * c[:, 1] / z ** 2], 1)
            J = n[:, :1] * Ju + n[:, 1:] * Jv
            weight = good / (1 + (np.abs(e) / 2) ** 2)
            A.append(np.c_[-J @ R1.T, -np.cross(c, J)] * weight[:, None])
            b.append(e * weight)
        if not A:
            break
        A, b, now = np.concatenate(A), np.concatenate(b), np.r_[dx, dw]
        trust = np.diag([1 / .18 ** 2] * 3 + [1 / .02 ** 2] * 3)
        d = np.linalg.solve(A.T @ A / .64 + trust, A.T @ b / .64 - trust @ now)
        dx, dw = dx + d[:3], dw + d[3:]
    x1, R1 = x + dx, R @ cv2.Rodrigues(dw)[0]
    p = np.concatenate([edge(inner + (outer - inner) * a, 24) for a in (.2, .5, .8)])
    uv, c = project(p, x1, R1)
    ok = (c[:, 2] > .25) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] > 1) & (uv[:, 1] < h)
    ok &= ~((uv[:, 0] < .118 * w) & (uv[:, 1] > .768 * h))       # not under the panel
    if ok.sum() < 12:
        return None, 0., 0.
    fit = float(look(cv2.dilate(band.astype(np.uint8), np.ones((3, 3), np.uint8)), uv[ok]).mean())
    around = np.concatenate([edge(inner * .86 + inner.mean(0) * .14, 24), edge(outer * 1.14 - outer.mean(0) * .14, 24)])
    uv2, c2 = project(around, x1, R1)
    ok2 = (c2[:, 2] > .25) & (uv2[:, 0] >= 0) & (uv2[:, 0] < w) & (uv2[:, 1] > 1) & (uv2[:, 1] < h)
    spill = float(look(lime, uv2[ok2]).mean()) if ok2.sum() > 8 else 0.
    return (outer - x1) @ R1, fit, spill


# ---------------------------------------------------------------- one flight

def lessons_from(folder, eyes, per_gate=16, say=print):
    """All usable pictures of one flight."""
    fl = Flight(folder)
    if not fl.passed or not fl.frames:
        return []
    ks, out, before, tried = np.array(sorted(fl.frames)), [], 0., 0
    for n, t1 in enumerate(fl.passed):
        world, seen = World(), []
        for k in ks[(ks > 1000 * max(before + .15, t1 - 14)) & (ks < 1000 * (t1 - .04))][::2]:
            pose = fl.pose(k / 1000)
            if pose is None:
                continue
            sight = eyes(fl.picture(k), 0, closer=False)
            world.see(dict(green=sight["green"], pink=[], line=np.zeros((128, 192), np.float32)), *pose, k / 1000)
            seen.append((int(k), *pose))
        before, g = t1, world.target
        here = fl.pose(t1 - .1)
        if g is None or g.g is None or g.sure > .5 or here is None or np.linalg.norm(here[0] - g.spot) > 4:
            continue                                   # not clear enough which gate it was
        far = [(np.linalg.norm(s[1] - g.spot), s) for s in seen]
        far = sorted((a for a in far if 1.2 < a[0] < 45), key=lambda a: a[0])
        for i in np.unique(np.linspace(0, len(far) - 1, min(per_gate, len(far))).astype(int)) if far else ():
            d, (k, x, R) = far[i]
            im = fl.picture(k)
            tried += 1
            corners, fit, spill = outline(im, g.g, x, R)
            if corners is None or fit < .55 or spill > .45:
                continue
            small = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
            out.append(dict(name=f"{fl.folder.name}/{k:07d}", picture=small, line=None, only=True, exam=n % 7 == 3,
                            gates=[[0, round(fit, 3), round(float(d), 2), *np.round(corners, 3).ravel().tolist()]]))
    say(f"  {fl.folder.name}: {len(fl.passed)} checkpoints, {len(out)} of {tried} pictures fit")
    return out
