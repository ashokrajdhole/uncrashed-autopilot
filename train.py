#!/usr/bin/env python3
"""
train.py - reinforcement learning: teaches a small network to race a learned map.

    env/bin/python autopilot.py train                          shows all maps
    env/bin/python autopilot.py train park --minutes 60        trains for the map with this name (or a part of its name)
    env/bin/python autopilot.py train park --minutes 60 --more carries on with the network that is there already

Uncrashed runs in real time and one drone at a time, which is far too slow for this. So
the network practises in the simulator below: a thousand drones at once, built from the
numbers measured in your own race (drone.json), the gates of the map, and the line you flew
(way.py). The drones must stay in a corridor around that line, because only there do
we know that there is no tree or wall. No two practice drones are the same, so that the
network also copes with the real Uncrashed one.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

try:
    import jax
    import jax.numpy as jnp
except ImportError:                 # racing needs only numpy
    jax = jnp = None

DT, SUB = 0.04, 8                   # 25 decisions a second, 200 physics steps a second
BUFFER = 8                          # remembers this many past commands
MEMORY = 6                          # the network sees this many of them
G = 9.81
PUSH = (3.3, 27.0)                  # m/s2 at command -1 and +1
YAW_RATE = 200.0                    # deg/s at full command
STEP = 0.25                         # metres between two points of the line
AHEAD = (0, 4, 10, 20, 36, 60)      # the network sees these points of the line, counted from the nearest
FASTEST = 20.0                      # m/s; a speed limit ("pace") of this much means: as fast as you can
WIDE, SOFT = 1.7, 0.7               # corridor: crash outside WIDE metres, discouraged outside SOFT
LOW = 0.25                          # metres under the lowest known free height: crash
SMOOTH = 0.10                       # price of jerky sticks
PACES = (6., 16.)                   # speed limits it practises with, m/s
SPREAD = 0.7                        # how different the practice drones are from the measured one (1: very)
GOAL = 11.                          # the exam is flown with this speed limit
READY = 0.6                         # share of clean races that a network needs before it may fly
LOST = 8                            # points past a gate that was not flown through: out


# ---------------------------------------------------------------- the course

def course(track, xp=np):
    """The arrays that the simulator and the network need, from track.json."""
    g = np.array([r[:7] for r in track["gates"]], float)
    h, t = np.radians(g[:, 3]), np.radians(g[:, 5])
    face = np.stack([np.sin(h) * np.cos(t), np.cos(h) * np.cos(t), -np.sin(t)], 1)
    right = np.stack([np.cos(h), -np.sin(h), 0 * h], 1)
    line = np.array(track["path"], float)
    way = np.gradient(line, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    at, k = [], 0
    for c in g[:, :3]:                                   # which point of the line each gate is at
        near = np.linalg.norm(line[k:k + 700] - c, axis=1)
        near += 1e-3 * np.arange(len(near))
        k = k + int(np.argmin(near))
        at.append(k)
    last = len(line) - 1
    c = dict(spot=g[:, :3], face=face, right=right, up=np.cross(right, face), half=g[:, 4], frame=g[:, 6],
             at=np.array(at), line=line, way=way, floor=np.array(track["floor"], float))
    c["next"] = np.searchsorted(c["at"], np.arange(last + 1), side="right")   # first gate after each point
    return {k: xp.asarray(v) for k, v in c.items()}


# ---------------------------------------------------------------- the simulator

def draw_drones(key, n, d, spread):
    """n slightly different drones around the measured one."""
    u = lambda i, w: 1 + spread * w * jax.random.uniform(jax.random.fold_in(key, i), (n,), minval=-1, maxval=1)
    normal = lambda i, s: spread * jnp.array(s) * jax.random.normal(jax.random.fold_in(key, i), (n, 3))
    one = u(0, .05)
    return dict(full=jnp.stack([one * u(1, .04), one * u(2, .04)], 1), tilt_speed=d["tilt_speed"] * u(3, .2),
                damping=d["tilt_damping"] * u(4, .2), delay=d["delay"] * u(5, .25), yaw=u(6, .15), push=u(7, .12),
                bend=spread * .15 * jax.random.uniform(jax.random.fold_in(key, 8), (n,), minval=-1, maxval=1),
                along=d["drag_along"] * u(9, .3), across=d["drag_across"] * u(10, .3),
                wind=normal(11, [.6, .6, .2]), push_off=normal(12, [.5, .5, .3]),       # what the model gets wrong
                late=.05 + spread * .03 * jax.random.uniform(jax.random.fold_in(key, 13), (n,), minval=-1, maxval=1),
                map_off=normal(14, [.12, .12, .08]))                                     # gates marked a little wrong


def physics(s, c, par, d):
    """One control step of all drones with commands c (roll, pitch, push, yaw). It lasts s["dt"] seconds."""
    aim = c[:, :2] * jnp.radians(jnp.array([d["full_roll"], d["full_pitch"]])) * par["full"]
    turn = c[:, 3] * math.radians(YAW_RATE) * par["yaw"]
    x = (c[:, 2] + 1) / 2
    x = x + par["bend"] * x * (1 - x)                    # the throttle curve is not exactly the measured one
    push = (PUSH[0] + (PUSH[1] - PUSH[0]) * x) * par["push"]
    w, z, h = par["tilt_speed"][:, None], par["damping"][:, None], (s["dt"] / SUB)[:, None]
    h1 = h[:, 0]

    def small(x, _):
        p, v, a, r, yaw, yr, T = x
        r = r + (w * w * (aim - a) - 2 * z * w * r) * h
        a = a + r * h
        yr = yr + (turn - yr) * h1 / 0.05
        yaw = yaw + (yr + jnp.tan(jnp.clip(a[:, 1], -1.1, 1.1)) * r[:, 0]) * h1    # rolling while leaning also turns it
        T = T + (push - T) * h1 / 0.03
        ro, pi, sy, cy = a[:, 0], a[:, 1], jnp.sin(yaw), jnp.cos(yaw)
        f, q = jnp.sin(pi), jnp.cos(pi) * jnp.sin(ro)      # the game turns by heading, then roll, then pitch
        axis = jnp.stack([f * sy + q * cy, f * cy - q * sy, jnp.cos(pi) * jnp.cos(ro)], 1)
        rel = v - par["wind"]
        along = (rel * axis).sum(1, keepdims=True) * axis
        acc = T[:, None] * axis - par["along"][:, None] * along - par["across"][:, None] * (rel - along) + par["push_off"]
        v = v + (acc - jnp.array([0, 0, G])) * h
        return (p + v * h, v, a, r, yaw, yr, T), None

    x = tuple(s[k] for k in ("p", "v", "a", "r", "yaw", "yr", "T"))
    x, _ = jax.lax.scan(small, x, None, SUB)
    return {**s, **dict(zip(("p", "v", "a", "r", "yaw", "yr", "T"), x))}


def nearest(p, k, g, c, xp=jnp):
    """The point of the line closest to p, searched a little back and ahead of point k."""
    last = c["line"].shape[0] - 1
    gate = xp.minimum(g, c["at"].shape[0] - 1)
    limit = xp.where(g < c["at"].shape[0], c["at"][gate] + LOST + 1, last)       # not past a gate still to come
    i = xp.clip(k[:, None] + xp.arange(-6, 15), 0, xp.minimum(limit, last)[:, None])
    d = ((c["line"][i] - p[:, None]) ** 2).sum(2)
    return i[xp.arange(p.shape[0]), d.argmin(1)]


def feel(s, d, dt=DT, xp=jnp):
    """Works out what pushes the drone besides its own motors: wind, weaker or stronger motors, more drag.
    Compares the speed that the measured drone should have with the speed that is read. Returns a smoother
    speed and the unexplained push, both east, north, up."""
    lag = d["delay"] / DT
    i = int(lag)
    x = (s["past"][:, i, 2] * (1 - lag + i) + s["past"][:, i + 1, 2] * (lag - i) + 1) / 2
    push = PUSH[0] + (PUSH[1] - PUSH[0]) * x
    ro, pi, sy, cy = s["a"][:, 0], s["a"][:, 1], xp.sin(s["yaw"]), xp.cos(s["yaw"])
    f, q = xp.sin(pi), xp.cos(pi) * xp.sin(ro)
    axis = xp.stack([f * sy + q * cy, f * cy - q * sy, xp.cos(pi) * xp.cos(ro)], 1)
    along = (s["vh"] * axis).sum(1, keepdims=True) * axis
    acc = push[:, None] * axis - d["drag_along"] * along - d["drag_across"] * (s["vh"] - along) - xp.array([0, 0, G]) + s["bh"]
    guess = s["vh"] + acc * (dt if xp.ndim(dt) == 0 else dt[:, None])
    err = s["v"] - guess
    dt = dt if xp.ndim(dt) == 0 else dt[:, None]
    going = ((s["k"] > 2) | (xp.abs(s["v"]).max(1) > 1.))[:, None]        # the game does not hold it any more
    return xp.where(going, guess + 5.0 * dt * err, s["v"]), xp.where(going, xp.clip(s["bh"] + 6.0 * dt * err, -5, 5), 0.0)


def look(s, c, xp=jnp):
    """What the network is told. The same function is used in training and in the real race."""
    n, last = c["at"].shape[0], c["line"].shape[0] - 1
    sy, cy = xp.sin(s["yaw"]), xp.cos(s["yaw"])

    def turned(e):                  # east, north, up -> right, forward, up as the drone faces
        return xp.stack([e[:, 0] * cy - e[:, 1] * sy, e[:, 0] * sy + e[:, 1] * cy, e[:, 2]], 1)
    g1, g2 = xp.minimum(s["g"], n - 1), xp.minimum(s["g"] + 1, n - 1)
    if "blind" in s:                # the gate after the next one is not always known
        g2 = xp.where(s["blind"], g1, g2)
    near = lambda e: e / xp.maximum(1, xp.linalg.norm(e, axis=1, keepdims=True) / 25) / 10     # far away: direction only
    line = [turned(c["line"][xp.minimum(s["k"] + a, last)] - s["p"]) * (.5 if a == 0 else .1) for a in AHEAD]
    return xp.concatenate([
        near(turned(c["spot"][g1] - s["p"])), turned(c["face"][g1]), near(turned(c["spot"][g2] - s["p"])), turned(c["face"][g2]),
        *line, turned(s["v"]) / 10, turned(s["vh"]) / 10, turned(s["bh"]) / 3, s["a"], (s["p"][:, 2] - c["floor"][s["k"]])[:, None].clip(-1, 3) / 3,
        s["pace"][:, None] / FASTEST, s["past"][:, :MEMORY].reshape(s["p"].shape[0], -1)], 1)


def reading(s, par, key=None):
    """The state as the screen reader reports it: speed late and noisy, places a little off.
    (Measured in the recording: 0.06 s late, 0.4 m/s noise, 3 cm.)"""
    v, p = s["slow_v"], s["p"] + par["map_off"]
    if key is not None:
        noise = jax.random.normal(key, (2,) + p.shape)
        v, p = v + .3 * noise[0], p + .025 * noise[1]
    return {**s, "v": v, "p": p}


def uneven(key, beat):
    """How long the next step lasts. The game does not draw its pictures evenly: mostly one or two thirtieths of a second."""
    return jnp.clip(beat * jnp.exp(.3 * jax.random.normal(key, beat.shape)), .028, .1)


def place(key, n, c, par, start, pace=None):
    """Puts drones somewhere on the course, from hovering to fast; a share waits at the start."""
    k = jax.random.split(key, 10)
    if pace is None:
        pace = jnp.minimum(jax.random.uniform(k[9], (n,), minval=PACES[0], maxval=PACES[1]), FASTEST)
    pace = jnp.broadcast_to(pace, (n,)).astype(float)
    last = int(c["at"].shape[0]) - 1
    i = jax.random.randint(k[0], (n,), 0, c["line"].shape[0] - 40)
    first = jax.random.uniform(k[1], (n,)) < start
    i = jnp.where(first, 0, i)
    p = c["line"][i] + jnp.clip(jax.random.normal(k[2], (n, 3)) * jnp.array([.3, .3, .2]), -.6, .6) * ~first[:, None]
    p = p.at[:, 2].set(jnp.maximum(p[:, 2], c["floor"][i] + jnp.where(first, -9, .2)))
    v = c["way"][i] * jnp.minimum(jax.random.uniform(k[3], (n, 1), maxval=14.), 1.2 * pace[:, None]) * (jax.random.uniform(k[4], (n, 1)) > .2)
    v = (v + jax.random.normal(k[6], (n, 3)) * .4) * ~first[:, None]
    ahead = c["line"][jnp.minimum(i + 12, c["line"].shape[0] - 1)] - c["line"][i]
    yaw = jnp.arctan2(ahead[:, 0], ahead[:, 1]) + jax.random.normal(k[5], (n,)) * jnp.where(first, .05, .3)
    calm = 2 * (G - PUSH[0]) / (PUSH[1] - PUSH[0]) - 1
    past = jnp.zeros((n, BUFFER, 4)).at[:, :, 2].set(calm)
    wait = jnp.where(first, jax.random.randint(k[8], (n,), 1, 25), 0)
    return dict(p=p, v=v, slow_v=v, a=jax.random.normal(k[7], (n, 2)) * .12 * ~first[:, None], r=jnp.zeros((n, 2)), yaw=yaw,
                yr=jnp.zeros(n), T=jnp.full(n, G), dt=jnp.full(n, DT), beat=jax.random.uniform(jax.random.fold_in(key, 78), (n,), minval=.033, maxval=.052), clock=jnp.zeros(n), g=jnp.minimum(c["next"][i], last), k=i, past=past, wait=wait, pace=pace, vh=v, bh=jnp.zeros((n, 3)), blind=jax.random.uniform(jax.random.fold_in(key, 77), (n,)) < .5,
                age=jnp.zeros(n, int), passed=jnp.zeros(n, int))


def advance(s, action, c, par, d):
    """Moves every drone and hands out the rewards."""
    n, m = c["at"].shape[0], action.shape[0]
    a = jnp.clip(action, -1, 1)
    past = jnp.concatenate([a[:, None], s["past"][:, :-1]], 1)
    lag = jnp.clip(par["delay"] / s["dt"], 0, BUFFER - 2)
    i, row = lag.astype(int), jnp.arange(m)
    f = (lag - i)[:, None]
    felt = past[row, i] * (1 - f) + past[row, i + 1] * f
    new = physics({**s, "past": past}, felt, par, d)
    hold = s["wait"] > 0                                 # the game holds the drone in the air until the start signal
    keep = lambda x, y: jnp.where(hold.reshape((-1,) + (1,) * (x.ndim - 1)), x, y)
    new = {k: keep(s[k], v) if k in ("p", "v") else v for k, v in new.items()}
    new["slow_v"] = s["slow_v"] + (new["v"] - s["slow_v"]) * (s["dt"] / (par["late"] + s["dt"]))[:, None]

    g = jnp.minimum(s["g"], n - 1)
    before, after = s["p"] - c["spot"][g], new["p"] - c["spot"][g]
    x0, x1 = (before * c["face"][g]).sum(1), (after * c["face"][g]).sum(1)
    through = (x0 < 0) & (x1 >= 0) & (s["g"] < n)
    share = jnp.where(through, -x0 / jnp.maximum(x1 - x0, 1e-6), 0.)[:, None]
    at = before + (after - before) * share
    off = jnp.maximum(abs((at * c["right"][g]).sum(1)), abs((at * c["up"][g]).sum(1)))
    ok = through & (off < c["half"][g])
    hit = through & ~ok & (off < c["frame"][g] + .2)
    new["g"] = s["g"] + ok
    k = nearest(new["p"], s["k"], new["g"], c)
    e = new["p"] - c["line"][k]
    along = lambda p, k: k * STEP + ((p - c["line"][k]) * c["way"][k]).sum(1).clip(-.5, .5)
    gain = along(new["p"], k) - along(s["p"], s["k"])
    e = e - (e * c["way"][k]).sum(1, keepdims=True) * c["way"][k]
    away = jnp.linalg.norm(e, axis=1)
    low = c["floor"][k] - new["p"][:, 2]
    missed = (new["g"] < n) & (k > c["at"][jnp.minimum(new["g"], n - 1)] + LOST - 1)
    crash = (hit | missed | (away > WIDE) | (low > LOW) | (jnp.abs(new["a"]).max(1) > 1.4)) & ~hold
    finish = new["g"] >= n
    speed = jnp.hypot(new["v"][:, 0], new["v"][:, 1])
    side = 1 - (new["v"][:, 0] * jnp.sin(new["yaw"]) + new["v"][:, 1] * jnp.cos(new["yaw"])) / jnp.maximum(speed, .1)
    reward = gain + ok * (2.0 - 1.5 * (off / c["half"][g]) ** 2) - 20. * crash - s["dt"] \
        - 1. * jnp.maximum(away - SOFT, 0) ** 2 - .1 * jnp.maximum(jnp.linalg.norm(new["v"], axis=1) - s["pace"], 0) * (s["pace"] < FASTEST) - .5 * jnp.maximum(.25 + low, 0) \
        - 0.02 * side * (speed > 2) - SMOOTH * ((a - s["past"][:, 0]) ** 2).sum(1)
    new.update(k=k, age=s["age"] + 1, clock=s["clock"] + s["dt"] * ~hold, passed=s["passed"] + ok, wait=jnp.maximum(s["wait"] - 1, 0))
    return new, reward, crash, finish, away


# ---------------------------------------------------------------- the network

def network(key, sizes, last):
    out = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        key, k = jax.random.split(key)
        w = jax.random.orthogonal(k, max(a, b))[:a, :b] * (last if i == len(sizes) - 2 else math.sqrt(2))
        out.append((w, jnp.zeros(b)))
    return out


def think(net, x, xp=jnp):
    for w, b in net[:-1]:
        x = xp.tanh(x @ w + b)
    return x @ net[-1][0] + net[-1][1]


# ---------------------------------------------------------------- learning (PPO)

def train(d, track, minutes=20, envs=1024, seed=0, start=None, log=print, checks=40, keep=None, exam=None):
    """exam: another course (or several) for the tests; without it the tests are on the same course."""
    c = course(track, jnp)
    d = {k: v for k, v in d.items() if isinstance(v, (int, float))}
    key = jax.random.PRNGKey(seed)
    steps, batches, epochs, gamma, lam, limit = 32, 4, 4, 0.985, 0.95, 400
    k1, k2, k3, k4, key = jax.random.split(key, 5)
    par = draw_drones(k1, envs, d, SPREAD)
    s = place(k2, envs, c, par, .06)
    size = look(s, c).shape[1]
    net = start or dict(act=network(k3, (size, 128, 128, 4), .01), val=network(k4, (size, 128, 128, 1), 1.),
                        spread=jnp.array([-.7, -.7, -.7, -1.]))
    if start is None:                                      # begin near hover throttle
        w, b = net["act"][-1]
        net["act"][-1] = (w, b.at[2].set(2 * (G - PUSH[0]) / (PUSH[1] - PUSH[0]) - 1))
    adam = jax.tree.map(lambda x: (jnp.zeros_like(x), jnp.zeros_like(x)), net)

    def chance(spread, mean, a):
        return (-0.5 * ((a - mean) / jnp.exp(spread)) ** 2 - spread).sum(-1)

    def practise(carry, _):
        net, s, par, key = carry
        key, k1, k2, k3, k5, k6 = jax.random.split(key, 6)
        s = {**s, "dt": uneven(k6, s["beat"])}
        m = reading(s, par, k1)
        vh, bh = feel(m, d, s["dt"])
        s = {**s, "vh": vh, "bh": bh}
        o = look({**m, "vh": vh, "bh": bh}, c)
        mean = think(net["act"], o)
        a = mean + jnp.exp(net["spread"]) * jax.random.normal(k2, mean.shape)
        skip = jax.random.uniform(k5, (envs, 1)) < .05     # now and then a picture comes late
        new, r, crash, finish, away = advance(s, jnp.where(skip, s["past"][:, 0], a), c, par, d)
        late = (new["age"] > limit) & ~crash & ~finish
        end = crash | finish | late
        r = r * .2                                         # keeps the numbers handy for the value network
        r = r + gamma * late * think(net["val"], look(reading(new, par), c))[:, 0]
        kp, kd = jax.random.split(k3)
        fresh_par = draw_drones(kd, envs, d, SPREAD)
        pick = lambda x, y: jnp.where(end.reshape((-1,) + (1,) * (x.ndim - 1)), x, y)
        par2 = jax.tree.map(pick, fresh_par, par)
        fresh = place(kp, envs, c, par2, .06)
        out = dict(o=o, a=a, lp=chance(net["spread"], mean, a), r=r, end=end, crash=crash, ok=new["passed"] - s["passed"],
                   v=think(net["val"], o)[:, 0], speed=jnp.linalg.norm(new["v"], axis=1), away=away)
        return (net, jax.tree.map(pick, fresh, new), par2, key), out

    def loss(net, b, ent, clip=.2):
        mean, v = think(net["act"], b["o"]), think(net["val"], b["o"])[:, 0]
        ratio = jnp.exp(chance(net["spread"], mean, b["a"]) - b["lp"])
        adv = (b["adv"] - b["adv"].mean()) / (b["adv"].std() + 1e-6)
        gain = jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - clip, 1 + clip) * adv).mean()
        kl = ((ratio - 1) - jnp.log(ratio)).mean()
        return -gain + .25 * ((v - b["ret"]) ** 2).mean() - ent * net["spread"].sum(), kl

    @jax.jit
    def improve(net, adam, s, par, key, rate, count, ent):
        (net, s, par, key), x = jax.lax.scan(practise, (net, s, par, key), None, steps)
        final = think(net["val"], look(reading(s, par), c))[:, 0]

        def back(c, x):
            nxt, adv = c
            delta = x["r"] + gamma * nxt * ~x["end"] - x["v"]
            adv = delta + gamma * lam * adv * ~x["end"]
            return (x["v"], adv), adv
        _, adv = jax.lax.scan(back, (final, jnp.zeros(envs)), dict(r=x["r"], end=x["end"], v=x["v"]), reverse=True)
        flat = {k: y.reshape((-1,) + y.shape[2:]) for k, y in
                dict(o=x["o"], a=x["a"], lp=x["lp"], adv=adv, ret=adv + x["v"]).items()}

        def batch(c, idx):
            net, adam, count = c
            (_, kl), g = jax.value_and_grad(loss, has_aux=True)(net, {k: y[idx] for k, y in flat.items()}, ent)
            norm = jnp.sqrt(sum((y ** 2).sum() for y in jax.tree.leaves(g)))
            count = count + 1

            def adam_step(x, g, m):
                g = g * jnp.minimum(1., 1. / (norm + 1e-9))
                m1, m2 = .9 * m[0] + .1 * g, .999 * m[1] + .001 * g * g
                return x - rate * (m1 / (1 - .9 ** count)) / (jnp.sqrt(m2 / (1 - .999 ** count)) + 1e-8), (m1, m2)
            leaves, tree = jax.tree.flatten(net)
            both = [adam_step(x, a, b) for x, a, b in zip(leaves, tree.flatten_up_to(g), tree.flatten_up_to(adam))]
            return (tree.unflatten([b[0] for b in both]), tree.unflatten([b[1] for b in both]), count), kl
        key, k = jax.random.split(key)
        order = jnp.concatenate([jax.random.permutation(y, steps * envs).reshape(batches, -1)
                                 for y in jax.random.split(k, epochs)])
        (net, adam, count), kl = jax.lax.scan(batch, (net, adam, count), order)
        net["spread"] = jnp.clip(net["spread"], -2.5, 0.)
        info = dict(kl=kl.mean(), crash=x["crash"].mean() / DT, gates=x["ok"].mean() / DT, speed=x["speed"].mean(),
                    away=x["away"].mean())
        return net, adam, s, par, key, count, info

    began, rate, count, n, best = time.time(), 5e-4, 0, 0, None
    while (part := (time.time() - began) / (minutes * 60)) < 1:
        top = 1.2e-3 * min(1, 1.6 * (1 - part) + .05)      # calm down towards the end
        net, adam, s, par, key, count, info = improve(net, adam, s, par, key, min(rate, top), count, .002 * (1 - part))
        n += 1
        kl = float(info["kl"])
        rate = float(np.clip(rate * (1.3 if kl < .008 else 1 / 1.3 if kl > .02 else 1), 3e-5, 1.2e-3))
        if n % checks == 0:
            t, safe, far = test(net, d, exam or track, pace=GOAL)
            t1, safe1, _ = test(net, d, exam or track, pace=8.)
            score = t / max(safe * (.5 + .5 * safe1), 1e-3) ** 2 if safe > 0 else 1e9 - far          # finishing counts more than speed
            if best is None or score <= best[0]:
                best = (score, t, safe, jax.tree.map(np.asarray, net))
                if keep:
                    keep(best)
            log(f"{(time.time() - began) / 60:5.1f} min  {n * steps * envs / 1e6:6.1f} M steps   crashes/min {60 * float(info['crash']):4.1f}   "
                f"exam at {GOAL:.0f} m/s: {100 * safe:3.0f}% finish without a mistake{f', {t:.1f} s' if safe > 0 else ''} (on average they get to {far:.0f}%)   "
                f"at 8 m/s: {100 * safe1:3.0f}%{f', {t1:.1f} s' if safe1 > 0 else ''}", flush=True)
    return best


def test(net, d, track, drones=256, spread=SPREAD, seconds=260, pace=FASTEST):
    """Races many slightly different drones from the start. (race time, share that finish, how far they get in %)"""
    d = {k: v for k, v in d.items() if isinstance(v, (int, float))}
    return tuple(map(float, _test(net, tuple(sorted(d.items())), course(track, jnp), drones, spread, int(seconds / DT), pace)))


def _test(net, d, c, drones, spread, steps, pace):
    d = dict(d)
    par = draw_drones(jax.random.PRNGKey(7), drones, d, spread)
    s = place(jax.random.PRNGKey(8), drones, c, par, 2., pace)

    def one(x):
        s, dead, t, i = x
        s = {**s, "dt": uneven(jax.random.fold_in(jax.random.PRNGKey(10), i), s["beat"])}
        m = reading(s, par, jax.random.fold_in(jax.random.PRNGKey(9), i))
        vh, bh = feel(m, d, s["dt"])
        s = {**s, "vh": vh, "bh": bh}
        o = look({**m, "vh": vh, "bh": bh}, c)
        new, _, crash, finish, _ = advance(s, think(net["act"], o), c, par, d)
        stay = dead | (t > 0)
        new = jax.tree.map(lambda a, b: jnp.where(stay.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), s, new)
        return new, dead | (crash & ~stay), jnp.where(finish & ~stay & ~crash, new["clock"], t), i + 1
    wait = 0.
    s, dead, t, _ = jax.lax.while_loop(lambda x: (x[3] < steps) & ~(x[1] | (x[2] > 0)).all(), one,
                                       (s, jnp.zeros(drones, bool), jnp.zeros(drones), 0))
    done = ~dead & (t > 0)
    return (jnp.where(done.any(), ((t - wait) * done).sum() / jnp.maximum(done.sum(), 1), 999.), done.mean(),
            100 * (s["k"] / c["at"][-1]).clip(0, 1).mean())


if jax:
    _test = jax.jit(_test, static_argnums=(1, 3, 4, 5))


# ---------------------------------------------------------------- using it (no JAX needed here)

class Racer:
    """The trained network, flying from the numbers on the screen."""
    STRONG = 2.0                                           # how hard it changes its speed: m/s2 for every m/s that is missing

    def __init__(self, path, pace=FASTEST, track=None, drone=None):
        """path: the trained network. track: another course than the one it was saved with.
        Without a network (path None) it can only fly wishes, see sticks()."""
        self.pace = float(min(pace, FASTEST))
        self.net = None
        if path is not None:
            f = np.load(path, allow_pickle=False)
            self.net = [(f[f"w{i}"], f[f"b{i}"]) for i in range(3)]
            track, drone = track or json.loads(str(f["track"])), drone or json.loads(str(f["drone"]))
        self.track, self.drone = track, drone
        self.c = course(track) if track else dict(at=[])
        self.g, self.k, self.when, self.last = 0, 0, None, None
        self.crossed, self.off = None, 0.0
        self.past = np.zeros((1, BUFFER, 4))
        self.past[:, :, 2] = 2 * (G - PUSH[0]) / (PUSH[1] - PUSH[0]) - 1
        self.vh, self.bh = np.zeros((1, 3)), np.zeros((1, 3))
        s = np.linspace(-1, 1, 401)                        # stick positions for the wanted angle and turn
        curve = lambda e: s + e * (s ** 3 - s)
        y = self.drone["yaw"]
        self.tables = [(curve(self.drone["expo_roll"]), s), (curve(self.drone["expo_pitch"]), s),
                       (y[0] * s + y[1] * s ** 3 + y[2] * s ** 5, s)]

    def sticks(self, t, pos, vel, heading, roll, pitch, wish=None):
        """Roll, pitch, throttle and yaw stick, -1 to 1. Angles in degrees, right and nose down positive.
        wish: fly this command (roll, pitch, push, yaw, all -1 to 1) instead of the network's."""
        c, p, n = self.c, np.asarray(pos, float), len(self.c["at"])
        self.crossed = None                                # "in" or "out": just flew past the next gate
        if self.last is not None and self.g < n and wish is None:
            before, after = self.last - c["spot"][self.g], p - c["spot"][self.g]
            x0, x1 = before @ c["face"][self.g], after @ c["face"][self.g]
            if x0 < 0 <= x1:
                at = before + (after - before) * (-x0 / (x1 - x0))
                self.off = float(max(abs(at @ c["right"][self.g]), abs(at @ c["up"][self.g])))
                if self.off < 0.85 * c["frame"][self.g]:
                    self.crossed = "in"
                    self.g += 1
                elif self.off < c["frame"][self.g] + 2.5:
                    self.crossed = "out"
        self.last = p
        if wish is None:
            self.k = int(nearest(p[None], np.array([self.k]), np.array([self.g]), c, np)[0])
        if self.when is None or t - self.when > DT - .012:
            s = dict(p=p[None], v=np.asarray(vel, float)[None], a=np.radians([[roll, pitch]]), yaw=np.radians([heading]),
                     g=np.array([self.g]), k=np.array([self.k]), past=self.past, pace=np.array([self.pace]),
                     vh=self.vh, bh=self.bh)
            s["vh"], s["bh"] = self.vh, self.bh = feel(s, self.drone, DT if self.when is None else min(t - self.when, .1), np)
            a = np.clip(think(self.net, look(s, c, np), np) if wish is None else np.asarray(wish, float)[None], -1, 1)
            self.past = np.concatenate([a[:, None], self.past[:, :-1]], 1)
            self.when = t
        a = self.past[0, 0]
        push = PUSH[0] + (PUSH[1] - PUSH[0]) * (a[2] + 1) / 2
        return np.array([np.interp(a[0], *self.tables[0]), np.interp(a[1], *self.tables[1]),
                         np.interp(push, self.drone["push"], self.drone["push_throttle"]),
                         np.interp(a[3] * YAW_RATE, *self.tables[2])])

    def toward(self, speed, heading_wanted, heading, bend=(0, 0, 0), coming=None):
        """The command that brings the drone to this speed (east, north, up in m/s).
        bend: acceleration that the way itself needs. coming: the speed it will have when the command arrives."""
        v, d = self.vh[0], self.drone
        pull = self.STRONG * (np.asarray(speed, float) - (v if coming is None else coming)) + bend
        pull[:2] *= min(1.0, 8.0 / max(np.hypot(*pull[:2]), 1e-6))
        self.pull = pull
        want = np.clip(pull, (-8, -8, -6), (8, 8, 7)) - self.bh[0] + d["drag_across"] * v + (0, 0, G)
        for _ in range(2):                                 # moving along its own thrust costs more than moving across it
            axis = want / np.linalg.norm(want)
            push = want + (d["drag_along"] - d["drag_across"]) * (v @ axis) * axis
        want = push
        h = math.radians(heading)
        right, ahead = want[0] * math.cos(h) - want[1] * math.sin(h), want[0] * math.sin(h) + want[1] * math.cos(h)
        size = float(np.linalg.norm(want))
        pitch, roll = math.degrees(math.asin(np.clip(ahead / size, -1, 1))), math.degrees(math.atan2(right, max(want[2], 1.0)))
        turn = (heading_wanted - heading + 180) % 360 - 180
        return np.array([np.clip(roll, -42, 42) / d["full_roll"], np.clip(pitch, -42, 42) / d["full_pitch"],
                         2 * (size - PUSH[0]) / (PUSH[1] - PUSH[0]) - 1, np.clip(2.0 * turn / YAW_RATE, -.5, .5)])

    @property
    def finished(self):
        return self.g >= len(self.c["at"])

    def away(self):
        """Metres from the line."""
        return 0.0 if self.last is None else float(np.linalg.norm(self.last - self.c["line"][self.k]))


def save(path, net, track, drone):
    np.savez(path, track=json.dumps(track), drone=json.dumps(drone),
             **{f"{n}{i}": np.asarray(x) for i, layer in enumerate(net["act"]) for n, x in zip("wb", layer)},
             **{f"v{n}{i}": np.asarray(x) for i, layer in enumerate(net["val"]) for n, x in zip("wb", layer)},
             spread=np.asarray(net["spread"]))


def load(path):
    """A saved network, to carry on training it."""
    f = np.load(path)
    layers = lambda p: [(jnp.asarray(f[f"{p}w{i}"]), jnp.asarray(f[f"{p}b{i}"])) for i in range(3)]
    return dict(act=layers(""), val=layers("v"), spread=jnp.asarray(f["spread"]))


def track_from_map(m):
    """What the simulator needs, from a map of explore or watch: the gates, and your line through them."""
    import way
    if not m.get("yours"):
        raise SystemExit("There is no line of yours for this map yet. Fly the race once with: autopilot.py watch")
    gates = [np.array(g, float) for g in m["gates"]]
    points, at = way.from_flight(np.array(m["yours"]), [g[:3] for g in gates])
    faces = [np.array([math.sin(math.radians(g[3])), math.cos(math.radians(g[3])), 0.]) for g in gates]
    w = way.Way(points, at, list(zip([g[:3] for g in gates], faces, [g[4] for g in gates])))
    out, end = [], 0
    for n, (g, face, a) in enumerate(zip(gates, faces, w.place)):
        if a is None:
            print(f"Your line does not go through checkpoint {n + 1}, so I can train only up to checkpoint {n}.")
            break
        d = w.x[min(a + 2, len(w.x) - 1)] - w.x[max(a - 2, 0)]
        d /= np.linalg.norm(d)
        level = math.hypot(d[0], d[1])
        heading = float(g[3]) if d @ face > .5 else math.degrees(math.atan2(d[0], d[1])) % 360      # the way you flew through it counts
        tilt = math.copysign(90., -d[2]) if level < .7 else 0.
        spot = w.x[a] if np.linalg.norm(w.goal[n] - g[:3]) > .1 else g[:3]
        out.append([*np.round(spot, 3).tolist(), round(heading, 2), round(.57 * float(g[4]), 3), tilt, round(float(g[4]), 3)])
        end = a
    x = w.x[:end + 60]
    return dict(name="", start_digits=m["start_digits"], start_heading=m["start_heading"], gates=out, path=np.round(x, 3).tolist(),
                floor=np.round(x[:, 2] - .75, 3).tolist())


HERE = Path(__file__).resolve().parent


def find(name):
    """The map with this name, or None after a list of all maps."""
    import course as races
    races.learn_courses(HERE / "flights", HERE / "maps")           # your newest flights count, too
    files = sorted((HERE / "maps").glob("*.json"))
    maps = {f: json.loads(f.read_text()) for f in files}
    title = lambda f: " ".join([f.stem, str(maps[f].get("yours_from", "")), str(maps[f].get("title", ""))])
    hits = [f for f in files if name and name.lower() in title(f).lower()]
    if len(hits) == 1:
        return hits[0], maps[hits[0]]
    if len(hits) > 1:
        print(f"More than one map fits {name!r}:\n")
    for f in hits or files:
        m = maps[f]
        n = len(m["gates"])
        print(f"  {f.stem:28s} {n:3d} checkpoints   {'complete' if m['complete'] else 'not complete':12s}   "
              f"{'your line: ' + format(m['yours_seconds'], '.0f') + ' s, from ' + m['yours_from'] if m.get('yours') else 'no line of yours yet'}"
              f"{'   trained' if f.with_suffix('.racer.npz').exists() else ''}")
    return None, None


def main(words=None):
    p = argparse.ArgumentParser(prog="autopilot.py train", description="Reinforcement learning: trains a racing network for one of your maps.")
    p.add_argument("map", nargs="?", default="", help="name of the map or a part of it; without it you see all maps")
    p.add_argument("--minutes", type=float, default=60, help="how long to train (default 60)")
    p.add_argument("--seed", type=int, default=0, help="another number gives another training with the same settings")
    p.add_argument("--more", action="store_true", help="carry on from the network that is there already")
    args = p.parse_args(words)
    file, m = find(args.map)
    if file is None:
        print("\nTrain one of them with a part of its name, for example:  env/bin/python autopilot.py train 20261224_0033 --minutes 60")
        return
    if jax is None:
        raise SystemExit("Training needs JAX. Install it once:  env/bin/pip install jax")
    drone = json.loads(sorted((HERE / "flights").glob("mission_*/drone.json"))[-1].read_text())
    track, out, part = track_from_map(m), file.with_suffix(".racer.npz"), file.with_suffix(".racer.part.npz")      # part: still in training
    last = part if part.exists() else out
    long = STEP * len(track["path"])
    print(f"{file.stem}: {len(track['gates'])} checkpoints, {long:.0f} m. You needed {m['yours_seconds']:.0f} s.\n"
          f"{'Going on with the network that is there.' if args.more and last.exists() else 'A new network.'} 1024 drones practise at once for {args.minutes:.0f} minutes. Ctrl+C stops earlier; the best network is kept.\n")
    start = load(last) if args.more and last.exists() else None
    keep = lambda b: save(part, b[3], track, drone)
    kept, best = [], None
    try:
        best = train(drone, track, args.minutes, seed=args.seed, start=start, keep=lambda b: (keep(b), kept.append(b)))
    except KeyboardInterrupt:
        best = kept[-1] if kept else None
        print("Stopped.")
    if best is None:
        print("Too short: nothing was saved.")
        return
    exam = lambda net: (lambda a, b: (a[0], a[1], a[0] / max(a[1] * (.5 + .5 * b[1]), 1e-3) ** 2))(test(net, drone, track, pace=GOAL), test(net, drone, track, pace=8.))
    say = lambda e: f"{100 * e[1]:.0f}% finish without a mistake" + (f", {e[0]:.1f} s" if e[1] > 0 else "")
    new, old = exam(jax.tree.map(jnp.asarray, best[3])), exam(load(out)) if out.exists() else None
    if new[1] < READY:
        print(f"Not ready to fly yet: {say(new)}. Go on with the same command and --more.")
    elif old is not None and old[2] < new[2]:
        print(f"The network that flies now is still better ({say(old)}) than the new one ({say(new)}), so it stays.\nTo go on with the new one, use the same command and --more.")
    else:
        part.replace(out)
        print(f"Best: {say(new)}. Saved {out.name}." + (f" The old one: {say(old)}." if old else "") + "\nexplore uses it by itself the next time you open this race.")


if __name__ == "__main__":
    main()
