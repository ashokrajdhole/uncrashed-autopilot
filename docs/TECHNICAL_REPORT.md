# Technical report: a drone that races by sight

## The problem

A program flies a racing drone in the simulator Uncrashed. It gets only what a pilot gets, the picture on the screen, and it moves only what a pilot moves: the four sticks.

Every race is a row of gates. The next gate is green, the later ones are pink, and a thin green line on the ground shows the way. A checkpoint counts only if the drone flies through its opening.

Three things make this hard:

- **Everything arrives late.** A stick command works about 0.15 seconds after it was sent, and the drone needs time to lean. At 10 m/s it flies almost 3 m before anything changes.
- **The picture comes unevenly.** The game draws 20 to 40 pictures per second, and the physics never moves by more than 1/30 second per picture.
- **Nothing is marked.** Nobody tells the program where the gates, trees or walls are.

## How it works

```mermaid
flowchart TD
    A[Picture of the game] --> B[Eyes: gates and guide line]
    A --> C[Panel and clock: position, angles, speed]
    A --> D[Distances: trees, walls, posts]
    B --> E[Map of the race]
    C --> E
    D --> E
    E --> F[Pilot: normal code, any race]
    E --> G[Racer: network, learned maps]
    F --> H[Four sticks]
    G --> H
```

This runs about 30 times a second. Four ideas make it work:

1. **Corners become metres.** A gate has a known shape. If its four corners are seen from several places, only one position in space fits all views. That gives the gate's place to within 10 to 30 cm.
2. **The program looks ahead.** It works out where the drone will be when a command arrives, and decides for that moment.
3. **The person's line is the way.** Where a person flew, there is no tree. The program rounds this line inside a tube of 55 cm and follows it.
4. **There is always a safety net.** The racer flies only near its line. If it leaves the line or misses a gate, the normal pilot takes over at once and brings the drone back.

## The models

| Network | What goes in | What comes out | Weights |
| --- | --- | --- | --- |
| Eyes | One picture, 384 × 256 pixels | Where gates, their corners and the guide line are | 2.3 million |
| Distances | The same picture | How far away everything is | 2.4 million |
| Split box | A tiny cut-out, 64 × 24 pixels | Is the split time on the screen: yes or no | 8 thousand |
| Racer | 67 numbers: speed, lean, the next gates, the line ahead | The four sticks | 26 thousand |

The racer never sees a picture. It gets clean numbers from the map, so it can be small and learn fast. The normal pilot is not a network but ordinary code, and it can fly a race that nobody has flown before.

## How the training is done

**Learning from examples: the eyes and the distances.** The network sees a picture, gives an answer, and is told the right one. Every weight then moves a tiny bit in the direction that makes the mistake smaller. Nobody draws the right answers by hand. Many views of one gate give its exact place, and from that the program calculates its outline in every picture. For distances, the big network Depth Anything V2 says what is near and what is far, and the known gates turn that into metres.

**Learning by trying: the racer.** This is reinforcement learning. Nobody shows the right answer, there are only points: for metres forward, for gates, minus points for time, crashes and jerky sticks. 1,024 drones fly at the same time in a small simulator that was fitted to a recorded flight. Changes that brought more points than expected are done more often (PPO, proximal policy optimization). Every practice drone is a little different, so the network also copes with the real game.

How to do it yourself: [TRAINING.md](TRAINING.md)

## Results

Time from the start to checkpoint 28 of 34 in the park race, flown by the program in the game:

| Flight | Seconds |
| --- | --- |
| 23 Dec 2026, 20:00 | 314 |
| 23 Dec 2026, 22:51 | 245 |
| 23 Dec 2026, 23:46 | 233 |
| 23 Dec 2026, 23:52 | 222 |
| 24 Dec 2026, 02:54 | 141 |
| 24 Dec 2026, 16:44 | 147 |
| 24 Dec 2026, 20:31 | 136 |

The whole race with the racer and the normal pilot as its safety net, **only in the simulator so far**:

| Top speed | Races finished | Without a missed gate | Usual time |
| --- | --- | --- | --- |
| 9 m/s | 12 of 12 | 12 of 12 | 1:47 |
| 10 m/s | 11 of 12 | 11 of 12 | 1:37 |
| 11 m/s | 12 of 12 | 10 of 12 | 1:30 |
| 13 m/s | 9 of 12 | 6 of 12 | 1:19 |

## Limits

- The racer's times come from the simulator, not from the game.
- A racer knows one map. Another map needs its own training.
- It follows the line of a person. A shortcut that nobody flew stays unknown.
- On a real drone, the position does not stand on the screen. There it must come from sensors and a camera.
- While the Mac is online, the program lets go before the last checkpoint, so no computer time reaches the leaderboard.

## Read more

- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- [Champion-level drone racing using deep reinforcement learning](https://doi.org/10.1038/s41586-023-06419-4)
