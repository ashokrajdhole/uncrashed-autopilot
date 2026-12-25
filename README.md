# A drone that races by sight

A program that flies an FPV racing drone by itself in the simulator [Uncrashed](https://store.steampowered.com/app/1682970/). It gets only the picture on the screen and moves the same four sticks as a pilot. It finds the gates with a neural network, builds its own map while it flies, and gets faster from flight to flight.

![The park race as the drone knows it](docs/park_race.png)

```mermaid
flowchart TD
    A[Picture of the game] --> B[Eyes<br/>network: gates and guide line]
    A --> C[Panel and clock<br/>position, angles, speed]
    A --> D[Distances<br/>network: trees, walls, posts]
    B --> E[Map of the race]
    C --> E
    D --> E
    E --> F[Pilot<br/>normal code, flies any race]
    E --> G[Racer<br/>network, fast on a learned map]
    F --> H[Four sticks]
    G --> H
```

## What it can do

- Fly races that it has never seen, only by looking for the next green gate
- Make a complete map of a race from **one** flight of a person
- Follow the line that the person flew, and learn how fast it can take every leg
- Train a racing network for a learned map with reinforcement learning (PPO, written in JAX)
- See trees, walls and posts, and steer around them
- Show live in the browser what it sees

## What you need

- A Mac with Apple silicon and Uncrashed (Steam)
- A radio that works as a USB joystick (built with a RadioMaster Pocket ELRS)
- Python 3.10 or newer, and Apple's command line tools (`xcode-select --install`)

## Install

```bash
git clone https://github.com/ashokrajdhole/uncrashed-autopilot.git
cd uncrashed-autopilot
python3 -m venv env
env/bin/pip install -r requirements.txt
```

For training as well: `env/bin/pip install -r requirements-train.txt`

## Use it

| Command | What it does |
| --- | --- |
| `env/bin/python autopilot.py watch` | You fly a race once, and it makes a map |
| `env/bin/python autopilot.py explore` | The AI flies it |
| `env/bin/python autopilot.py train` | Reinforcement learning. Shows your maps, then for example `train 194549 --minutes 60` |
| `env/bin/python autopilot.py learn` | Trains the eyes on your recordings |

In the game, choose Angle mode and show the panel with Ctrl+Shift+I. Move roll, pitch or yaw at any time to take the drone back.

More about training: [docs/TRAINING.md](docs/TRAINING.md). How everything works: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md).

## The files

| File | What it does |
| --- | --- |
| `autopilot.py` | The commands |
| `live.py` | `watch` and `explore`: start, stop, recording, maps |
| `uncrashed_link.py`, `stick_hook.c` | Pass the sticks to the game |
| `screen.py`, `splits.py` | Read the picture: panel, clock, split times |
| `sight.py`, `eyes.onnx`, `depth.onnx` | The networks that see |
| `gates.py`, `explore.py`, `obstacles.py` | The map: gates in metres, guide line, solid things |
| `way.py`, `course.py` | The line and the map from a flight of yours |
| `pilot.py`, `hands.py` | The normal pilot, and a test that copies a person's sticks (not used now) |
| `train.py` | The simulator and the reinforcement learning |
| `maps/` | The known races, and the racing network of each trained race (`.racer.npz`) |
| `keep.py`, `avoid.py`, `mission.py`, `maps.py` | Copies of flights, simple obstacle avoidance, the first recorder and map maker |
| `school/` | Training of the eyes and of the distance network |

## Fair play

This is a study project. Do not use it to set times on public leaderboards: other people fly there by hand. While the Mac is online, the program lets go of the sticks before the last checkpoint.

The project has nothing to do with the makers of Uncrashed.

## Thanks to

- [Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2) (Apache 2.0): teacher for the distance network
- [EfficientNet-Lite0 from timm](https://github.com/huggingface/pytorch-image-models) (Apache 2.0): start weights for the distance network
- [ONNX Runtime](https://onnxruntime.ai), [JAX](https://github.com/jax-ml/jax), [PyTorch](https://pytorch.org), [OpenCV](https://opencv.org)
