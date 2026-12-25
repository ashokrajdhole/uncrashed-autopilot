"""
learn.py - lets the drone's two networks learn from your own flights.

    env/bin/pip install torch onnx                     (once, a few hundred MB)
    env/bin/python autopilot.py learn                  (close the game first)
    env/bin/python autopilot.py learn --steps 4000     (longer)
    env/bin/python autopilot.py learn --only distances (only trees, walls, posts)

What happens:
  1. every new recording in flights/ is turned into lessons (pictures.py)
  2. the network practises on them, mixed with the pictures of the first training, so that it does not forget those
  3. old and new network sit the same exam, on pictures that were never used for practice
  4. only if the new one is better, it becomes eyes.onnx. The old one is kept in school/old/
  5. the same for depth.onnx, the network that knows how far away trees, walls and posts are
"""
import argparse
import json
import math
import pathlib
import shutil
import sys
import time
import warnings

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
HOME = HERE.parent
sys.path[:0] = [str(HERE), str(HOME)]
try:
    import torch
    import torch.nn.functional as F
except ImportError:
    sys.exit("The learning needs PyTorch. Please run this once:\n\n    env/bin/pip install torch onnx\n")

import deep                                            # noqa: E402
import lessons as ls                                   # noqa: E402
import pictures as pic                                 # noqa: E402
from depthnet import DepthNet                          # noqa: E402
from net import OUT, Net, load                         # noqa: E402
from sight import Eyes, decode                         # noqa: E402

WEIGHTS = HERE / "eyes.pt"                             # the same network as eyes.onnx, in the form that can go on learning
DEPTH = HERE / "depth.pt"                              # and depth.onnx


# ---------------------------------------------------------------- 1. lessons

def new_flights(book):
    """Recordings that were not used yet. book: the file with the names of the used ones."""
    used = json.loads(book.read_text()) if book.exists() else {}
    return used, [f for f in sorted((HOME / "flights").glob("*_*")) if f.name.split("_")[0] in ("watch", "explore") and f.name not in used
                  and (f / "flight.csv").exists() and (f / "frames").exists() and time.time() - (f / "flight.csv").stat().st_mtime > 60]


def collect(book, name, make):
    """Turns new recordings into lessons. make: how that is done."""
    book = pic.ALBUM / book
    used, new = new_flights(book)
    if new:
        print(f"   {name}: {len(new)} new recordings")
    for f in new:
        try:
            some = make(f)
        except Exception as e:                         # one damaged recording must not stop the rest
            print(f"  {f.name}: not usable now ({type(e).__name__}: {str(e)[:150]})")
            continue
        if some:
            pic.write(pic.ALBUM / f"{'distances_' if name == 'distances' else ''}{f.name}.npz", some)
        used[f.name] = len(some)
        book.parent.mkdir(exist_ok=True)
        book.write_text(json.dumps(used, indent=1))


def shelves():
    """All lessons about gates: for practice, by kind, and for the exam."""
    practice, exam = {"recorded": [], "drawn": [], "yours": []}, []
    for f in sorted(pic.ALBUM.glob("*.npz")):
        if "distances" in f.name:
            continue
        kind = "drawn" if "drawn" in f.name else "recorded" if f.name.startswith("base_") else "yours"
        for l in pic.read(f):
            (exam if l["exam"] else practice[kind]).append(l)
    return practice, exam


# ---------------------------------------------------------------- 2. practice

def loss(y, T, count, votes, corners, free):
    """How wrong the network is. Learning means: change the weights so that this number gets smaller."""
    # is it a gate, is it the line? (every pixel, and the areas as a whole)
    weight = torch.tensor([3., 2., 3.], device=y.device)[None, :, None, None]
    pixels = (F.binary_cross_entropy_with_logits(y[:, :3], T[:, :3], reduction="none", pos_weight=weight) * count).mean((2, 3)).sum(1).mean() * 4 / 3
    p, t = torch.sigmoid(y[:, :3]) * count, T[:, :3] * count
    areas = (1 - (2 * (p * t).sum((2, 3)) + 8) / ((p * p).sum((2, 3)) + (t * t).sum((2, 3)) + 8)).mean()
    # where are the corners of the green gate?
    h, t = y[:, 3:7], T[:, 3:7]
    peaks = ((F.binary_cross_entropy_with_logits(h, t, reduction="none") * (1 + 30 * t) * (t - torch.sigmoid(h)).abs().clamp(min=.02)).sum((1, 2, 3)) * corners / 60).mean()
    # does every pixel in a gate point to its corners?
    e = (y[:, 7:23] - T[:, 7:23]).abs()
    e = torch.where(e < .05, e * e * 10, e - .025)
    point = ((e[:, :8].mean(1) * votes[:, 0]).sum((1, 2)) + .5 * (e[:, 8:].mean(1) * votes[:, 1]).sum((1, 2))).mean() / 8
    return pixels + areas + peaks + point
    # a new map (number 24, say) needs one more line, for example:
    #   + F.binary_cross_entropy_with_logits(y[:, 24], T[:, 24])


def practise(net, practice, steps, batch, device, rate):
    shares = {"recorded": .45, "drawn": .25, "yours": .30}
    feed = ls.Feed([(shares[k], v) for k, v in practice.items()], batch, seed=int(time.time()))
    net.to(device).train()
    groups = [dict(params=[p for p in net.parameters() if p.ndim > 1], weight_decay=.02), dict(params=[p for p in net.parameters() if p.ndim <= 1], weight_decay=0.)]
    optimiser = torch.optim.AdamW(groups, rate)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rate, total_steps=steps + 1, pct_start=.08, final_div_factor=60)
    calm = {k: v.detach().clone() for k, v in net.state_dict().items()}          # running average of the weights: steadier than the last step
    began, average = time.time(), None
    for step in range(1, steps + 1):
        X, *answers = [torch.from_numpy(a).to(device) for a in feed.next()]
        l = loss(net(X.float()), *answers)
        l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.)
        optimiser.step()
        optimiser.zero_grad()
        schedule.step()
        keep = min(.998, step / (step + 20))
        for k, v in net.state_dict().items():
            calm[k] = calm[k] * keep + v.detach() * (1 - keep) if v.dtype.is_floating_point else v.clone()
        if step % 10 == 0 or step == 1:
            l = float(l.detach())
            average = l if average is None else .9 * average + .1 * l
            left = (time.time() - began) / step * (steps - step) / 60
            print(f"\r  step {step} of {steps}   error {average:.3f}   {left:.0f} min left   ", end="", flush=True)
    print()
    net.load_state_dict(calm)
    return net.cpu().eval()


# ---------------------------------------------------------------- 3. the exam

def examine(net, exam, name):
    """Returns the mean mistake in pixels: how far the corners are off, 12 for a gate that was missed or invented."""
    marks, found, gates, false, empty, off = [], 0, 0, 0, 0, []
    net.eval()
    for l in exam:
        im, T, _, _, sure, _ = ls.lesson(l)
        green = [q for q in l["gates"] if q[0] == 0]
        there = bool(green) and green[0][1] >= .32 and T[0].sum() > 8
        if green and not there or not sure:
            continue                                   # nearly hidden: no fair question
        with torch.no_grad():
            seen = decode(net(torch.from_numpy(im.transpose(2, 0, 1)[None].copy()).float())[0].numpy())["green"]
        if not there:
            empty += 1
            false += seen is not None
            marks.append(12. if seen is not None else 0.)
            continue
        gates += 1
        found += seen is not None
        P = np.array(green[0][3:]).reshape(4, 3)
        z = np.maximum(P[:, 2], .05)
        K = np.stack([ls.FX * P[:, 0] / z + ls.CX - .5, ls.FY * P[:, 1] / z + ls.CY - .5], 1)
        if ls.signed_area(K) < 0:
            K, P = K[[1, 0, 3, 2]], P[[1, 0, 3, 2]]
        inside = (P[:, 2] > .3) & (K[:, 0] > 3) & (K[:, 0] < ls.W - 4) & (K[:, 1] > 3) & (K[:, 1] < ls.H - 4)
        if seen is None:
            marks.append(12.)
        elif inside.any():
            # a gate turned by 45 degrees has no clear "left top" corner, so the names may be shifted
            off.append(min(float(np.linalg.norm(np.roll(seen["corners"], i, 0)[inside] - K[inside], axis=1).mean()) for i in range(4)))
            marks.append(min(off[-1], 12.))
    marks = marks or [0.]
    print(f"  {name}: found {found} of {gates} green gates, {false} false alarms in {empty} pictures without one, "
          f"corners off by {np.median(off) if off else math.nan:.2f} pixels (median). Mistakes: {np.mean(marks):.3f}")
    return float(np.mean(marks))


# ---------------------------------------------------------------- 4. into the drone

def export(net, file, answer="maps", **notes):
    """Writes a network in the form the autopilot uses, and checks that it still gives the same answers."""
    import onnx
    import onnxruntime as ort
    x = torch.rand(1, 3, ls.H, ls.W) * 255
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(net, x, str(file), input_names=["picture"], output_names=[answer], opset_version=17, dynamo=False)
    m = onnx.load(str(file))
    for k, v in notes.items():
        m.metadata_props.add(key=k, value=v)
    onnx.save(m, str(file))
    with torch.no_grad():
        a = net(x).numpy()
    b = ort.InferenceSession(str(file), providers=["CPUExecutionProvider"]).run(None, {"picture": x.numpy()})[0]
    if np.abs(a - b).max() > .02:
        raise RuntimeError("the exported network gives other answers")


def judge(new, before, after, weights, name, keep, **how):
    """Only a better network flies. The old one is kept."""
    stamp = time.strftime("%Y%m%d_%H%M")
    (HERE / "old").mkdir(exist_ok=True)
    fly = HOME / f"{name}.onnx"
    if after < .995 * before or keep:                  # a hair's breadth is only luck
        export(new, HERE / "new.onnx", **how)
        for f in (fly, weights):
            if f.exists():
                shutil.copy2(f, HERE / "old" / f"{name}_until_{stamp}{f.suffix}")
        torch.save(new.state_dict(), weights)
        (HERE / "new.onnx").replace(fly)
        why = "is better" if after < .995 * before else "is not better, but you asked for it"
        print(f"4. The new network {why} ({before:.3f} -> {after:.3f}). The drone uses it from now on. The old one is in school/old.\n")
    else:
        torch.save(new.state_dict(), HERE / "old" / f"{name}_not_better.pt")
        print(f"4. The new network is not better ({before:.3f} -> {after:.3f}), so the drone keeps the old one. More flights on other maps help most.\n")


def learn_gates(a, device):
    print("GATES AND GUIDE LINE\n1. Lessons from your flights")
    box = []

    def make(f):
        box.append(Eyes(HOME / "eyes.onnx")) if not box else None
        return pic.lessons_from(f, box[0])
    collect("used.json", "gates", make)
    practice, exam = shelves()
    print("   practice:", ", ".join(f"{len(v)} {k}" for k, v in practice.items()), f"   exam: {len(exam)}")
    if a.collect:
        return
    print("2. Practice")
    old = load(Net(OUT), WEIGHTS).eval()
    new = practise(load(Net(OUT), WEIGHTS), practice, a.steps, a.batch, device, a.rate)
    print("3. The exam")
    judge(new, examine(old, exam, "old eyes"), examine(new, exam, "new eyes"), WEIGHTS, "eyes", a.keep)


def learn_distances(a, device):
    print("HOW FAR ARE TREES, WALLS AND POSTS?\n1. Lessons from your flights (a big ready-made network and your own movement are the teachers)")
    box = []

    def make(f):
        from avoid import Depth
        import distances
        box.append(Depth(HOME)) if not box else None
        return distances.distances_from(pic.Flight(f), box[0])
    collect("used_distances.json", "distances", make)
    every = [l for f in sorted(pic.ALBUM.glob("*distances*.npz")) for l in pic.read(f)]
    practice, exam = [l for l in every if not l["exam"]], [l for l in every if l["exam"]]
    print(f"   practice: {len(practice)}   exam: {len(exam)}")
    if a.collect:
        return
    print("2. Practice")
    fresh = lambda: (lambda n: (n.load_state_dict(torch.load(DEPTH, map_location="cpu", weights_only=True)), n.eval())[1])(DepthNet())
    old, new = fresh(), deep.practise(fresh(), practice, a.steps, min(a.batch, 12), device, a.rate)
    print("3. The exam")
    before, after = [deep.examine(n, exam)["mistakes"] for n in (old, new)]
    judge(new, before, after, DEPTH, "depth", a.keep, answer="near", near="metres")


def learn(words=None):
    p = argparse.ArgumentParser(prog="autopilot.py learn", description="Lets the drone's networks learn from your flights.")
    p.add_argument("--steps", type=int, default=1500, help="how long to practise (default 1500)")
    p.add_argument("--batch", type=int, default=16, help="pictures per step (default 16)")
    p.add_argument("--rate", type=float, default=1e-3, help="how big the changes are (default 0.001)")
    p.add_argument("--only", choices=("gates", "distances"), help="only one of the two networks")
    p.add_argument("--collect", action="store_true", help="only turn the recordings into lessons")
    p.add_argument("--keep", action="store_true", help="use the new network even if the exam is not better")
    a = p.parse_args(words)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    print(f"The networks practise on the {dict(mps='graphics chip of this Mac', cuda='graphics card', cpu='processor (slow)')[device]}.\n")
    if a.only != "distances":
        learn_gates(a, device)
    if a.only != "gates" and DEPTH.exists():
        learn_distances(a, device)


if __name__ == "__main__":
    learn()
