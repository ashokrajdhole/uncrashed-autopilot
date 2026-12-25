"""
net.py - the drone's eyes: the neural network itself (PyTorch).

    picture 384 x 256, 3 colours  ->  24 maps of 192 x 128

It is a small "U-Net". On the way down it looks at larger and larger parts of the picture with more
and more filters (what is it?), on the way up it brings that back to the exact place (where is it?).

What the 24 maps mean:
     0        is this pixel inside the green gate?
     1        is it inside one of the other (pink) gates?
     2        is it the green guide line?
     3 - 6    is this pixel a corner of the green gate? left top, right top, right bottom, left bottom
     7 - 14   every pixel in the green gate points to its four corners (sideways, down) / 64 pixels
    15 - 22   the same for pink gates
    23        how near is this place (learned from a depth model, not used by the pilot)

To let it learn something new, add maps at the END (OUT = 25, ...), fill them in lessons.py, and give
them a line in the loss in learn.py. What it already knows is kept: see load() below.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = 24


def conv(a, b, step=1):
    """a filters in, b filters out: 3 x 3 convolution, normalisation, ReLU."""
    return nn.Sequential(nn.Conv2d(a, b, 3, step, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class Residual(nn.Module):
    """Two convolutions whose result is added to what came in, so that learning starts from "change nothing"."""

    def __init__(self, c):
        super().__init__()
        self.a = conv(c, c)
        self.b = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.b(self.a(x)))


class Net(nn.Module):
    DOWN = (16, 32, 64, 112, 160, 192)                 # filters on the way down; each step halves the picture
    UP = (24, 32, 64, 96, 128)                         # filters on the way up

    def __init__(self, out=OUT):
        super().__init__()
        c, d = self.DOWN, self.UP
        self.stem = conv(3, c[0], 2)
        self.down = nn.ModuleList([nn.Sequential(conv(c[i], c[i + 1], 2), Residual(c[i + 1])) for i in range(5)])
        self.lat = nn.ModuleList([nn.Conv2d(c[i], d[i], 1) for i in range(5)])      # bridges from down to up
        self.top = nn.Conv2d(c[5], d[4], 1)
        self.up = nn.ModuleList([nn.Sequential(conv(d[i], d[i]), nn.Conv2d(d[i], d[max(i - 1, 0)], 1)) for i in range(5)])
        self.head = nn.Sequential(conv(d[0], 32), nn.Conv2d(32, out, 1))

    def forward(self, x):                              # x: blue, green, red from 0 to 255
        x = self.stem(x / 255. - .45)
        steps = [x]
        for d in self.down:
            x = d(x)
            steps.append(x)
        y = self.top(steps[5])
        for i in (4, 3, 2, 1, 0):
            y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False) if i < 2 else F.interpolate(y, scale_factor=2, mode="nearest")
            y = self.up[i](y + self.lat[i](steps[i]))
        return self.head(y)


def load(net, file):
    """Takes over everything that fits. New maps at the end start empty."""
    old, new = torch.load(file, map_location="cpu", weights_only=True), net.state_dict()
    for k, v in old.items():
        if k in new:
            part = tuple(slice(0, min(a, b)) for a, b in zip(v.shape, new[k].shape))
            new[k][part] = v[part]
    for k in ("head.1.weight", "head.1.bias"):         # a new map says "nothing here" at first
        n = old[k].shape[0]
        if new[k].shape[0] > n:
            new[k][n:] = 0. if k.endswith("weight") else -3.
    net.load_state_dict(new)
    return net
