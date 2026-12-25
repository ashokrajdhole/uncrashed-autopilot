# How to train the models

There are three things that can learn, and each learns in its own way.

| What | Command | Learns from | When to do it |
| --- | --- | --- | --- |
| The eyes and the distances | `learn` | Your recorded flights | After you have flown new maps |
| The racer | `train` | Millions of tries in a simulator | When a map is known and you want it fast |
| The speed of every leg | nothing to do | Every flight of the AI | Happens by itself in `explore` |

All commands start with `env/bin/python autopilot.py`.

## 1. Record

```bash
env/bin/python autopilot.py watch
```

Fly every race to the end. Good recordings are

- on **new maps**: one race on a new map teaches more than ten on an old one,
- **clean**: for the racer, your fastest clean flight becomes the line it follows,
- with the **panel visible** (Ctrl+Shift+I). Without it there are no right answers to learn from.

## 2. Train the eyes and the distances

Close the game first, because the training needs the graphics chip.

```bash
env/bin/python autopilot.py learn
```

What happens:

1. **Lessons.** Every new recording becomes pictures with the right answer. Nobody draws anything by hand: many views of one gate give its exact place, and from that the program calculates the outline in every picture.
2. **Practice.** The network sees 16 pictures, compares its answer with the right one, and every weight moves a tiny bit in the direction that makes the error smaller. This is repeated 1,500 times.
3. **Exam.** The old and the new network answer the same pictures, which they never practised on.
4. **Only the better one flies.** The old one is kept in `school/old`.

Longer training: `learn --steps 4000`. Only one of the two: `learn --only gates` or `learn --only distances`.

**How to read it:** the number called *error* should fall slowly. It jumps up and down, which is normal. Only the exam counts.

## 3. Train the racer (reinforcement learning)

This shows your maps:

```bash
env/bin/python autopilot.py train
```

This trains for one of them:

```bash
env/bin/python autopilot.py train 194549 --minutes 60
```

`194549` is a part of the map's name. Use any part that fits only one map.

What happens: 1,024 drones fly the race at the same time in a small simulator, 25 decisions a second. Every drone is a little different (stronger motors, more wind, later answers), so the network also copes with the real one. Nobody tells it what to do. It gets points:

| | Points |
| --- | --- |
| Every metre forward along the line | +1 |
| Every gate, more in its middle | +0.5 to +2 |
| Every second | −1 |
| A crash or a missed gate | −20 |
| Jerky sticks, and being far off the line | a little less |

It tries small random changes. What brought more points than expected is done more often. This method is called PPO (proximal policy optimization).

**How to read it:** every line of the output is an exam.

```
54.4 min   125.8 M steps   crashes/min  0.3   exam at 11 m/s:  96% finish without a mistake, 89.3 s
```

- *125.8 M steps*: so many decisions were practised.
- *96% finish without a mistake*: 96 of 100 slightly different drones fly the whole race cleanly.
- *89.3 s*: their average time.

Above 90 % it is ready to fly. If it stops getting better, stop it with Ctrl+C. The best network is always kept.

At the end, the new network and the one that flies now take the same exam. Only the better one flies. A network below 60 % does not fly at all: go on with the same command and `--more`.

Another try from zero: `--seed 1`.

## 4. Fly with it

```bash
env/bin/python autopilot.py explore
```

If there is a network for the race, `explore` uses it by itself. It begins at 9 m/s. After every clean flight it may fly 1 m/s faster, after a mistake 1 m/s slower. If it gets off its line, the normal pilot takes over and brings it back.

- Try a speed yourself: `explore --pace 11`
- Fly without the racing network: `explore --no-racer`

## Settings you can change

In `train.py`, at the top:

| Name | Meaning | Try |
| --- | --- | --- |
| `PACES` | Speeds it practises with, m/s | `(8., 20.)` for a faster racer |
| `GOAL` | Speed of the exam, m/s | the speed that you want to fly |
| `SMOOTH` | Price of jerky sticks | higher is smoother and slower |
| `SPREAD` | How different the practice drones are | higher is safer and slower |
| `WIDE`, `SOFT` | How far from your line it may fly, m | wider is faster, but trees may be there |

Change one thing at a time, train again with the same number of minutes, and compare the exam.
