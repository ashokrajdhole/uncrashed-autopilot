"""
maps.py - turns what was learned in a slow lap into a course that can be raced (like track.json).
"""

import math

import numpy as np

from explore import LineMap, even, find_way, smooth


def line_of(m):
    lm = LineMap()
    if m.get("line"):
        a = np.array(m["line"])
        lm.add(a[:, :2], 1 / np.maximum(a[:, 2], .05))
    return lm


def track(m):
    """The racing line through all gates of a map: along the guide line, at the heights that were flown."""
    gates, lm = np.array(m["gates"], float), line_of(m)
    flown = np.array(m["trail"], float)
    face = lambda g: np.array([math.sin(math.radians(g[3])), math.cos(math.radians(g[3])), 0.])
    parts, at = [], np.zeros(3)
    out = np.array([math.sin(math.radians(m["start_heading"])), math.cos(math.radians(m["start_heading"])), 0.])
    for g in gates:
        f, c = face(g), g[:3]
        d = float(np.linalg.norm((c - at)[:2]))
        lead = min(2.0, .25 * d)
        a, b = at + out * lead, c - f * lead
        if d > 9:
            way, _ = find_way(lm, a, b)
            flat = np.vstack([at[:2], a[:2], way[1:-1], b[:2], c[:2]])
        else:
            flat = np.vstack([at[:2], a[:2], b[:2], c[:2]])
        flat = even(flat, .25)
        n = len(flat)
        for s in (1.2, 1.2):                               # round, but the gates stay where they are
            r = smooth(flat, s)
            w = np.clip(np.minimum(np.arange(n), n - 1 - np.arange(n)) * .25 / 2.0, 0, 1)[:, None]
            flat = r * w + flat * (1 - w)
        s = np.linspace(0, 1, n)
        z = at[2] + (c[2] - at[2]) * s
        if len(flown):                                     # what was flown is known to be free
            j = np.linalg.norm(flat[:, None] - flown[None, :, :2], axis=2)
            near = j.argmin(1)
            free = j.min(1) < 2.5
            z = np.where(free, flown[near, 2], z)
        k = np.clip(np.minimum(np.arange(n), n - 1 - np.arange(n)) * .25 / 3.0, 0, 1)
        z = z * k + (at[2] + (c[2] - at[2]) * s) * (1 - k)
        z = smooth(z[:, None], 1.5)[:, 0]
        z[0], z[-1] = at[2], c[2]
        parts.append(np.c_[flat, z][:-1])
        at, out = c, f
    parts.append(at + np.arange(0, 28)[:, None] * .25 * out)
    path = np.concatenate(parts)
    path[8:-8] = smooth(path, .5)[8:-8]
    path = even(path, .25)
    G = [[*g[:3], g[3], round(g[4] * .79 - .30, 3), 0.0, g[4]] for g in gates.tolist()]
    floor = path[:, 2] - 1.0
    return dict(name=m.get("name", "learned"), start_digits=m["start_digits"], start_heading=m["start_heading"], gates=G,
                path=np.round(path, 3).tolist(), floor=np.round(floor, 3).tolist())
