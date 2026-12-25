"""
sight.py - the drone's eyes: one small neural network that looks at every picture.

It was trained on pictures of the game (the outlines of the gates are known there exactly)
and on thousands of drawn ones with all kinds of backgrounds. For every picture it says

    green   the gate that is next, with its four corners
    pink    the other gates
    line    the green guide line
    near    how near everything is (only if the network was trained with it)
"""

import math

import cv2
import numpy as np

import gates

WIDE, HIGH = 384, 256
OW, OH = WIDE // 2, HIGH // 2
YY, XX = np.mgrid[0:OH, 0:OW].astype(np.float32)
XX, YY = XX * 2 + .5, YY * 2 + .5
KERNEL = np.ones((3, 3), np.uint8)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def shoelace(k):
    return .5 * (np.dot(k[:, 0], np.roll(k[:, 1], -1)) - np.dot(k[:, 1], np.roll(k[:, 0], -1)))


def _peak(h, x, y, r):
    """The strongest corner response close to (x, y), to a fraction of a pixel."""
    u, v, r = (x - .5) / 2, (y - .5) / 2, r / 2
    x0, x1 = int(max(0, math.floor(u - r))), int(min(OW - 1, math.ceil(u + r)))
    y0, y1 = int(max(0, math.floor(v - r))), int(min(OH - 1, math.ceil(v + r)))
    if x1 <= x0 or y1 <= y0:
        return None
    w = h[y0:y1 + 1, x0:x1 + 1]
    a, b = divmod(int(w.argmax()), w.shape[1])
    if w[a, b] < -1.2:
        return None
    a, b = a + y0, b + x0
    part = np.s_[max(0, a - 2):min(OH, a + 3), max(0, b - 2):min(OW, b + 3)]
    q = sigmoid(h[part]) ** 2
    return (XX[part] * q).sum() / q.sum(), (YY[part] * q).sum() / q.sum()


def _gate(y, m, first, heat=None):
    """Every pixel of the gate has a vote on where its four corners are."""
    V = np.stack([np.stack([y[first + 2 * c][m] * 64 + XX[m], y[first + 2 * c + 1][m] * 64 + YY[m]], 1) for c in range(4)], 1)
    k = np.median(V, 0)
    size = math.sqrt(max(16., abs(shoelace(k))))
    spread = np.median(np.abs(V - k), 0).mean(1)
    sharp = np.zeros(4, bool)
    if heat is not None:
        for c in range(4):
            a, b = divmod(int(heat[c].argmax()), OW)       # there is only one green gate, so only one such corner
            p = _peak(heat[c], b * 2 + .5, a * 2 + .5, 6)
            if p and math.hypot(p[0] - k[c][0], p[1] - k[c][1]) > 8 + .8 * size:
                p = _peak(heat[c], *k[c], float(np.clip(size * .22 + 2 * spread[c], 3, 26)))
            if p:
                k[c], sharp[c] = p, True
    return dict(corners=k, sharp=sharp, size=size, spread=float(spread.mean()), area=int(m.sum()))


def decode(y):
    out = dict(green=None, pink=[], line=sigmoid(y[2]), near=None)
    n, lab, st, _ = cv2.connectedComponentsWithStats((y[0] > 0).astype(np.uint8), connectivity=4)
    if n > 1:
        i = 1 + int(np.argmax([sigmoid(y[0][lab == i]).sum() if st[i][4] > 3 else 0 for i in range(1, n)]))
        if st[i][4] >= 5:
            g = _gate(y, lab == i, 7, y[3:7])
            if shoelace(g["corners"]) > 4:
                out["green"] = g
    n, lab, st, _ = cv2.connectedComponentsWithStats((y[1] > 0).astype(np.uint8), connectivity=4)
    for i in range(1, n):
        if st[i][4] < 8:
            continue
        m = lab == i
        V = np.stack([y[15 + 2 * c][m] * 64 + XX[m] for c in range(4)]), np.stack([y[16 + 2 * c][m] * 64 + YY[m] for c in range(4)])
        mid = np.stack([V[0].mean(0), V[1].mean(0)], 1)
        left = np.ones(len(mid), bool)
        v, u = np.nonzero(m)
        for _ in range(3):                             # gates that touch in the picture: sort the pixels by their middle
            if left.sum() < 8:
                break
            k = np.median(mid[left], 0)
            near = left & (np.linalg.norm(mid - k, axis=1) < .45 * max(4, 2 * math.sqrt(left.sum())))
            if near.sum() < max(8, .35 * left.sum()):
                break
            part = np.zeros_like(m)
            part[v[near], u[near]] = True
            g = _gate(y, part, 15)
            if shoelace(g["corners"]) > 9:
                out["pink"].append(g)
            left &= ~near
    if len(y) > 23:
        out["near"] = np.maximum(y[23], 0)             # 3 means one metre, 0.3 means ten metres
    out["gate"] = cv2.dilate((y[0] > -1).astype(np.uint8), KERNEL) > 0
    return out


def hurry(level="user interactive"):
    """Tells macOS how urgent this thread is: urgent ones get the fast cores, background ones the slow cores."""
    import ctypes
    number = {"user interactive": 0x21, "utility": 0x11, "background": 0x09}[level]
    try:
        ctypes.CDLL(None).pthread_set_qos_class_self_np(ctypes.c_uint(number), ctypes.c_int(0))
    except (AttributeError, OSError):
        pass                                           # not a Mac


def fastest(path, example, same, threads=None, tell=None, name="eyes"):
    """Opens a network where it runs best on this Mac: on the Neural Engine if possible, because then the
    processor stays free for the game. same(a, b): do two results agree? Returns (session, input name, seconds, where)."""
    import time
    import onnxruntime as ort
    ways = [("processor", ["CPUExecutionProvider"], n) for n in ((threads,) if threads else (1, 2))]
    if threads is None and "CoreMLExecutionProvider" in ort.get_available_providers():
        ways += [(f"Neural Engine ({f})", [("CoreMLExecutionProvider", {"ModelFormat": f, "MLComputeUnits": "CPUAndNeuralEngine",
                  "RequireStaticInputShapes": "1"}), "CPUExecutionProvider"], 1) for f in ("MLProgram", "NeuralNetwork")]
    best, right, x = None, None, example.transpose(2, 0, 1)[None].astype(np.float32)
    for where, providers, n in ways:
        try:
            o = ort.SessionOptions()
            o.log_severity_level, o.intra_op_num_threads = 4, n
            o.add_session_config_entry("session.intra_op.allow_spinning", "0")
            net = ort.InferenceSession(str(path), o, providers=providers)
            key = net.get_inputs()[0].name
            y, took = net.run(None, {key: x})[0][0], []
            if right is None:
                right = y
            elif not same(y, right):
                raise ValueError("gives other results")
            for _ in range(2 if threads else 9):
                t = time.perf_counter()
                net.run(None, {key: x})
                took.append(time.perf_counter() - t)
            took = sorted(took)[len(took) // 2]
            if tell:
                tell(f"  {name} on the {where}{f', {n} threads' if n > 1 else ''}: {1000 * took:.0f} ms per look")
            if best is None or took < best[2] * (1.0 if "Neural" not in where else 1.6):    # leaves the processor to the game
                best = (net, key, took, where)
        except Exception as e:
            if tell:
                tell(f"  {name} on the {where}: not usable ({type(e).__name__}: {str(e)[:80]})")
    return best


class Eyes:
    """The two networks: eyes.onnx finds gates and the guide line, depth.onnx tells how far everything is."""

    def __init__(self, path, threads=None, tell=None):
        from pathlib import Path
        test = np.random.default_rng(0).integers(0, 255, (HIGH, WIDE, 3)).astype(np.uint8)
        test[60:180, 120:250] = (90, 250, 130)
        self.net, self.name, self.seconds, self.where = fastest(path, test, lambda a, b: np.abs(sigmoid(a[:7]) - sigmoid(b[:7])).max() < .15
                                                                and np.abs(a[7:23] - b[7:23]).mean() < .05, threads, tell)
        self.metres = self.net.get_modelmeta().custom_metadata_map.get("near") == "metres"      # was it taught true distances?
        self.deep, self.turn, self.every = None, 0, 1
        self.shown = None                              # the last distances, for the live page
        deep = Path(path).with_name("depth.onnx")
        if deep.exists():
            self.deep, self.deep_name, took, where = fastest(deep, test, lambda a, b: np.abs(a - b).mean() < .08, threads, tell, "distances")
            self.every = 1 if took < .02 else 2 if took < .05 else 3       # a slow Mac looks less often

    def run(self, small):
        return self.net.run(None, {self.name: small.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]

    def distances(self, small):
        """200 / metres for every map pixel, or None if it is not its turn."""
        self.turn += 1
        if self.deep is None or self.turn % self.every:
            return None
        return self.deep.run(None, {self.deep_name: small.transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0] * (200. / 3)

    @staticmethod
    def shrink(frame, top):
        """The game's picture without the window's title bar, 384 x 256."""
        return cv2.resize(frame[top:], (WIDE, HIGH), interpolation=cv2.INTER_AREA)

    def __call__(self, frame, top=0, closer=True):
        """top: height of the title bar in the picture."""
        gates.FY = frame.shape[1] / (2 * math.tan(math.radians(60))) * HIGH / (frame.shape[0] - top)      # the game shows 120 degrees across
        small = self.shrink(frame, top)
        out = decode(self.run(small))
        out["picture"] = small
        out["metres"] = self.distances(small)
        if out["metres"] is None and self.deep is None and self.metres and out["near"] is not None:
            out["metres"] = out["near"] * (200. / 3)
        if out["metres"] is not None:
            self.shown = out["metres"]
        out["shown"] = self.shown
        g = out["green"]
        if closer and g is not None and g["size"] < 40 and frame.shape[1] > 1.4 * WIDE:
            self.closer(frame, top, out)
        return out

    def closer(self, frame, top, out):
        """A second look at a small far gate, at the full sharpness of the screen."""
        g = out["green"]
        full = frame[top:]
        fx, fy = full.shape[1] / WIDE, full.shape[0] / HIGH
        zoom = min(3.0, max(fx, 1.0), 70 / g["size"])
        if zoom < 1.3:
            return
        w, h = WIDE / zoom, HIGH / zoom
        c = g["corners"].mean(0)
        x0, y0 = float(np.clip(c[0] - w / 2, 0, WIDE - w)), float(np.clip(c[1] - h / 2, 0, HIGH - h))
        part = full[int(round(y0 * fy)):int(round((y0 + h) * fy)), int(round(x0 * fx)):int(round((x0 + w) * fx))]
        x0, y0 = round(x0 * fx) / fx, round(y0 * fy) / fy
        better = decode(self.run(cv2.resize(part, (WIDE, HIGH), interpolation=cv2.INTER_AREA if fx > zoom else cv2.INTER_LINEAR)))["green"]
        if better is None:
            return
        k = better["corners"]
        k = np.stack([(k[:, 0] + .5) * part.shape[1] / fx / WIDE + x0 - .5, (k[:, 1] + .5) * part.shape[0] / fy / HIGH + y0 - .5], 1)
        if np.linalg.norm(k.mean(0) - c) < .5 * g["size"] + 3 and better["sharp"].sum() >= g["sharp"].sum():
            out["green"] = dict(better, corners=k, size=better["size"] / zoom)
