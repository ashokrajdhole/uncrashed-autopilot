"""
hands.py - learns how YOU move the sticks (imitation learning).

From every race that you flew (watch) it takes, 25 times a second:
    what you knew      the lean and the speed of the drone, how they change, and where you flew in the next 2 seconds
    what you did       the lean, the thrust and the turn that you asked for a moment later
and a small network learns to do the same: "this is where I am, that is where I want to go: what would you do now?"

Angle mode and acro mode can be mixed. In angle mode the stick is the wanted lean, in acro it is how fast the lean changes.
So the network does not learn sticks but the wanted lean, and the autopilot turns that into sticks.

A copy of you knows only situations that you flew yourself. For the others (blown off the way, far too fast) it also gets
examples from the normal control, flown in the practice world.
"""
import csv

import numpy as np

from screen import GameClock, Track

DT = .04
AHEAD = (.3, .6, 1.0, 1.5, 2.0)                        # seconds: where is the drone then?
LATE = .16                                             # seconds from a stick movement to the drone


def flight(file):
    """A recording in the time of the game, 25 times a second: place, speed, roll, pitch, heading (degrees), sticks."""
    track, clock, rows = Track(), GameClock(), []
    with open(file) as f:
        for r in csv.DictReader(f):
            if None in r.values():
                continue
            n = [float(r[k]) for k in ("angle_x", "angle_y", "angle_z")] + [0, 0, 0] + [float(r[k]) for k in ("digits_x", "digits_y", "digits_z")]
            if clock.tick(n, float(r["t"]), track.state):
                s = track.update(n, clock.now)
                if s is not None:
                    rows.append((clock.now, *s.pos, *s.vel, s.roll, s.pitch, s.heading, *(float(r["s_" + k]) for k in ("roll", "pitch", "throttle", "yaw"))))
    a = np.array(rows)
    if len(a) < 200:
        return None
    a[:, 9] = np.degrees(np.unwrap(np.radians(a[:, 9])))
    t = np.arange(a[0, 0], a[-1, 0], DT)
    out = np.stack([np.interp(t, a[:, 0], a[:, k]) for k in range(1, 14)], 1)
    gap = np.interp(t, a[1:, 0], np.diff(a[:, 0]))
    return out, gap < .2


def acro(a):
    """Was it flown in acro? There the lean stays when the stick goes back to the middle."""
    still = np.abs(a[:, 9]) < .04
    return bool(np.median(np.abs(a[still, 6])) > 6 or np.corrcoef(a[:-4, 9], a[4:, 6])[0, 1] < .5)


def turned(v, h):
    """East, north, up as the drone faces: right, ahead, up. h in radians."""
    s, c = np.sin(h), np.cos(h)
    return np.stack([v[..., 0] * c - v[..., 1] * s, v[..., 0] * s + v[..., 1] * c, v[..., 2]], -1)


def situation(vel, roll, pitch, rates, heading, way, nose, last):
    """What the network is told. way: (n, len(AHEAD), 3) places relative to the drone, nose: heading in 0.6 s minus now (degrees).
    last: lean that was asked for last (roll, pitch in degrees) and thrust."""
    h = np.radians(heading)
    w = turned(way, h[:, None]) / np.array(AHEAD)[None, :, None]           # as a speed: how fast do I have to be to get there?
    v = turned(vel, h)
    return np.concatenate([v / 8, (w - v[:, None]).reshape(len(v), -1) / 4, np.stack([roll, pitch], 1) / 30, rates / 120,
                           np.clip(nose, -60, 60)[:, None] / 40, last / (30, 30, 10)], 1).astype(np.float32)


def thrust(vel, roll, pitch, heading, drag=.62):
    """m/s2 along the propellers that explain how the speed changed."""
    acc = np.gradient(vel, DT, axis=0)
    acc = np.stack([np.convolve(acc[:, k], np.ones(5) / 5, "same") for k in range(3)], 1)
    r, p, h = np.radians(roll), np.radians(pitch), np.radians(heading)
    f, q = np.sin(p), np.cos(p) * np.sin(r)
    axis = np.stack([f * np.sin(h) + q * np.cos(h), f * np.cos(h) - q * np.sin(h), np.cos(p) * np.cos(r)], 1)
    return np.clip(((acc + drag * vel + (0, 0, 9.81)) * axis).sum(1), 3, 27)


def examples(a, ok):
    """Situations and what was done, from one flight."""
    p, v, roll, pitch, head = a[:, :3], a[:, 3:6], a[:, 6], a[:, 7], a[:, 8]
    n, late = len(a), round(LATE / DT)
    steps = [round(s / DT) for s in AHEAD]
    k = np.arange(3, n - steps[-1] - 1)
    rates = np.stack([(roll[k] - roll[k - 1]) / DT, (pitch[k] - pitch[k - 1]) / DT], 1)
    push = thrust(v, roll, pitch, head)
    way = np.stack([p[k + s] - p[k] for s in steps], 1)
    want = np.stack([roll[k + late + 2], pitch[k + late + 2], push[k + late], (head[k + late + 1] - head[k + late - 1]) / (2 * DT)], 1)
    last = np.stack([roll[k + late + 1], pitch[k + late + 1], push[k + late - 1]], 1)
    good = ok[k] & ok[k + steps[-1]] & (np.abs(roll[k]) < 65) & (np.abs(pitch[k]) < 65) & (np.abs(want[:, :2]) < 60).all(1) & (np.linalg.norm(v[k], axis=1) > .8)
    # crashes: nobody should learn those. A blow changes the speed faster than any motor.
    blow = np.linalg.norm(np.diff(v, axis=0), axis=1) / DT > 32
    near = np.convolve(blow, np.ones(60), "same") > 0
    good &= ~near[np.minimum(k, len(near) - 1)] & ~near[np.minimum(k + 40, len(near) - 1)]
    return situation(v[k], roll[k], pitch[k], rates, head[k], way, head[k + 15] - head[k], last)[good], want[good].astype(np.float32)


SIZE = np.array([30., 30., 10., 90.], np.float32)      # so that all four answers are about equally big


class Hands:
    """The learned hands, with nothing but numpy."""

    def __init__(self, file):
        d = np.load(file)
        self.w = [(d[f"w{i}"], d[f"b{i}"]) for i in range(3)]
        self.mean, self.spread = d["mean"], d["spread"]

    def __call__(self, x):
        x = np.clip((x - self.mean) / self.spread, -5, 5)
        for i, (w, b) in enumerate(self.w):
            x = x @ w + b
            if i < 2:
                x = np.tanh(x)
        return x * SIZE


def teach(sets, file, steps=6000, say=print):
    """sets: list of (share, situations, answers)."""
    import torch
    X = np.concatenate([s[1] for s in sets])
    mean, spread = X.mean(0), X.std(0) + .05
    data = [(s[0], torch.from_numpy((np.clip((s[1] - mean) / spread, -5, 5)).astype(np.float32)), torch.from_numpy(s[2] / SIZE)) for s in sets]
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 96), torch.nn.Tanh(), torch.nn.Linear(96, 96), torch.nn.Tanh(), torch.nn.Linear(96, 4))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    g, total = torch.Generator().manual_seed(0), 0.
    for i in range(steps):
        x, y = [], []
        for share, a, b in data:
            k = torch.randint(len(a), (round(512 * share),), generator=g)
            x.append(a[k])
            y.append(b[k])
        x, y = torch.cat(x), torch.cat(y)
        x = x + .03 * torch.randn(x.shape, generator=g)                    # the numbers are never exact
        loss = torch.nn.functional.smooth_l1_loss(net(x), y, beta=.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
        total = .99 * total + .01 * float(loss.detach()) if i else float(loss.detach())
        if i % 1500 == 1499:
            say(f"  hands: step {i + 1} of {steps}, error {total:.4f}")
    w = [(l.weight.detach().numpy().T, l.bias.detach().numpy()) for l in net if hasattr(l, "weight")]
    np.savez(file, mean=mean.astype(np.float32), spread=spread.astype(np.float32), **{f"w{i}": a for i, (a, b) in enumerate(w)}, **{f"b{i}": b for i, (a, b) in enumerate(w)})
    return total
