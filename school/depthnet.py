"""
depthnet.py - the second network of the drone: how far away is everything? (PyTorch)

    picture 384 x 256  ->  one map of 192 x 128: 3 / distance in metres (3 = one metre, 0.3 = ten metres, 0 = sky)

The way down is EfficientNet-Lite0, which had already learned from 1.3 million photos (ImageNet) what trees, posts and
walls look like. Only the way up is new. So a thousand pictures of the game are enough to teach it distances.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

STAGES = ((16, 1, 1, 3, 1), (24, 2, 2, 3, 6), (40, 2, 2, 5, 6), (80, 3, 2, 3, 6), (112, 3, 1, 5, 6), (192, 4, 2, 5, 6))      # filters, blocks, step, size, wider


class First(nn.Module):
    def __init__(self, a, b, k, s):
        super().__init__()
        self.conv_dw, self.bn1 = nn.Conv2d(a, a, k, s, k // 2, groups=a, bias=False), nn.BatchNorm2d(a)
        self.conv_pw, self.bn2 = nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b)

    def forward(self, x):
        return self.bn2(self.conv_pw(F.relu6(self.bn1(self.conv_dw(x)))))


class Block(nn.Module):
    """Makes it wide, looks at the surroundings of each filter separately, makes it narrow again."""

    def __init__(self, a, b, k, s, e):
        super().__init__()
        c = a * e
        self.conv_pw, self.bn1 = nn.Conv2d(a, c, 1, bias=False), nn.BatchNorm2d(c)
        self.conv_dw, self.bn2 = nn.Conv2d(c, c, k, s, k // 2, groups=c, bias=False), nn.BatchNorm2d(c)
        self.conv_pwl, self.bn3 = nn.Conv2d(c, b, 1, bias=False), nn.BatchNorm2d(b)
        self.same = s == 1 and a == b

    def forward(self, x):
        y = F.relu6(self.bn1(self.conv_pw(x)))
        y = F.relu6(self.bn2(self.conv_dw(y)))
        y = self.bn3(self.conv_pwl(y))
        return x + y if self.same else y


def light(a, b):
    return nn.Sequential(nn.Conv2d(a, a, 3, 1, 1, groups=a, bias=False), nn.BatchNorm2d(a), nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class DepthNet(nn.Module):
    UP = (24, 32, 48, 72, 96)

    def __init__(self):
        super().__init__()
        self.conv_stem, self.bn1 = nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32)
        stages, a = [], 32
        for b, n, s, k, e in STAGES:
            stages.append(nn.Sequential(*[(First(a if i == 0 else b, b, k, s if i == 0 else 1) if e == 1 else Block(a if i == 0 else b, b, k, s if i == 0 else 1, e)) for i in range(n)]))
            a = b
        self.blocks = nn.ModuleList(stages)
        d = self.UP
        self.lat = nn.ModuleList([nn.Conv2d(c, k, 1) for c, k in zip((16, 24, 40, 112, 192), d)])
        self.up = nn.ModuleList([light(d[i], d[i - 1]) for i in range(1, 5)])
        self.near = nn.ModuleList([light(d[i], d[i]) for i in range(4)])
        self.head = nn.Sequential(nn.Conv2d(d[0], 24, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(24, 1, 1))
        self.register_buffer("mean", torch.tensor([103.53, 116.28, 123.675]).view(1, 3, 1, 1))      # blue, green, red
        self.register_buffer("spread", torch.tensor([57.375, 57.12, 58.395]).view(1, 3, 1, 1))

    def forward(self, x):                              # x: blue, green, red from 0 to 255
        x = ((x - self.mean) / self.spread).flip(1)
        x = F.relu6(self.bn1(self.conv_stem(x)))
        f = []
        for i, b in enumerate(self.blocks):
            x = b(x)
            if i in (0, 1, 2, 4, 5):
                f.append(x)
        y = self.lat[4](f[4])
        for i in (3, 2, 1, 0):
            y = F.interpolate(self.up[i](y), scale_factor=2, mode="bilinear", align_corners=False) + self.lat[i](f[i])
            y = self.near[i](y)
        return F.softplus(self.head(y))


def begin(file):
    """A new network with what was learned from photos."""
    net, old = DepthNet(), torch.load(file, map_location="cpu", weights_only=True)
    r = net.load_state_dict({k: v for k, v in old.items() if k in net.state_dict() and v.shape == net.state_dict()[k].shape}, strict=False)
    left = [k for k in r.missing_keys if k.startswith(("blocks", "conv_stem", "bn1"))]
    if left:
        raise RuntimeError(f"these parts are missing in {file}: {left[:5]}")
    return net
