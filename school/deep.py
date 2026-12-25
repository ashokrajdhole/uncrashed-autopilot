"""
deep.py - teaches the distance network (depthnet.py). Called by learn.py.
"""
import contextlib
import time

import numpy as np
import torch
import torch.nn.functional as F

import lessons as ls


def wrong(y, t, free):
    """How wrong are the distances? y, t: 3 / metres."""
    y, w = y[:, 0], free
    # what stands out of its surroundings (a post in front of a meadow) covers few pixels but matters most
    around = F.avg_pool2d(t[:, None], 21, 1, 10, count_include_pad=False)[:, 0]
    w = w * (1 + 5 * ((t > 1.25 * around) & (t > .25)).float() + 1.0 * t)
    plain = ((y - t).abs() * w).sum() / (w.sum() + 1)
    # the same in percent, so that far things count as well
    a, b = torch.log(y + .05), torch.log(t + .05)
    share = ((a - b).abs() * w * (t > .06)).sum() / ((w * (t > .06)).sum() + 1)
    # edges: where does one thing end and the next begin?
    edge = 0.
    for s in (1, 2, 4):
        d, f = (a - b)[:, ::s, ::s], free[:, ::s, ::s]
        edge = edge + ((d[:, 1:] - d[:, :-1]).abs() * f[:, 1:] * f[:, :-1]).mean() + ((d[:, :, 1:] - d[:, :, :-1]).abs() * f[:, :, 1:] * f[:, :, :-1]).mean()
    return plain + .7 * share + 1.0 * edge


def practise(net, lessons, steps, batch, device, rate, say=print, save=None):
    feed = ls.Feed([(1., lessons)], batch, seed=int(time.time()), workers=2)
    net.to(device).train()
    old = [p for n, p in net.named_parameters() if n.startswith(("blocks", "conv_stem", "bn1"))]
    new = [p for n, p in net.named_parameters() if not n.startswith(("blocks", "conv_stem", "bn1"))]
    opt = torch.optim.AdamW([dict(params=old, lr=rate * .4), dict(params=new, lr=rate)], weight_decay=.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [rate * .4, rate], total_steps=steps + 1, pct_start=.1, final_div_factor=40)
    calm = {k: v.detach().clone() for k, v in net.state_dict().items()}
    began, mean = time.time(), None
    for i in range(1, steps + 1):
        X, T, *_, free = feed.next()
        X, t, free = (torch.from_numpy(a).to(device) for a in (X, T[:, 23], free))
        with torch.autocast("cpu", torch.bfloat16) if device == "cpu" else contextlib.nullcontext():
            y = net(X.float())
        loss = wrong(y.float(), t, free)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.)
        opt.step()
        opt.zero_grad()
        plan.step()
        keep = min(.997, i / (i + 15))
        for k, v in net.state_dict().items():
            calm[k] = calm[k] * keep + v.detach() * (1 - keep) if v.dtype.is_floating_point else v.clone()
        if i % 10 == 0 or i == 1:
            v = float(loss.detach())
            mean = v if mean is None else .9 * mean + .1 * v
            say(f"\r  distances: step {i} of {steps}   error {mean:.3f}   {(time.time() - began) / i * (steps - i) / 60:.0f} min left   ", end="", flush=True)
        if save and i % 250 == 0:
            torch.save(calm, save)
    say("")
    net.load_state_dict(calm)
    return net.cpu().eval()


def examine(net, exam, say=print):
    """Median error in percent, how many of the near things it sees, and how much it sees that is not there."""
    off, seen, ghost, thin = [], [], [], []
    for l in exam:
        im, T, *_, free = ls.lesson(l)
        with torch.no_grad():
            y = net(torch.from_numpy(im.transpose(2, 0, 1)[None].copy()).float())[0, 0].numpy()
        t = T[23]
        m = (free > 0) & (t > .2)
        if m.sum() > 100:
            off.append(np.median(np.abs(y[m] / t[m] - 1)))
        m = (free > 0) & (t > .5)
        if m.sum() > 40:
            seen.append((y[m] > .65 * t[m]).mean())
        around = F.avg_pool2d(torch.from_numpy(t)[None, None], 21, 1, 10, count_include_pad=False)[0, 0].numpy()
        m = (free > 0) & (t > 1.25 * around) & (t > .3)
        if m.sum() > 25:
            thin.append((y[m] > .65 * t[m]).mean())
        ghost.append(((y > .6) & (t < .3) & (free > 0)).mean())
    r = dict(off=float(np.mean(off)), near=float(np.mean(seen)), thin=float(np.mean(thin)), ghost=float(np.mean(ghost)))
    r["mistakes"] = 2 * r["off"] + (1 - r["near"]) + (1 - r["thin"]) + 10 * r["ghost"]
    say(f"  distances: off by {100 * r['off']:.0f} %; near things seen {100 * r['near']:.0f} %, thin or standing out {100 * r['thin']:.0f} %; false alarms {100 * r['ghost']:.1f} % of the picture")
    return r
