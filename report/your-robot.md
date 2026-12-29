# Read the wear of your own robot

[Back to the overview](../README.md)

**Not proven on a worn robot.** It was tested on simulated robots and on a real G1's recordings with wear added by calculation. Start by only reading. Correct later, on a robot that hangs in a harness.

## What you need

From about two minutes of ordinary walking when the robot is new, and 40 seconds at every later check, one row per moment and one column per joint:

| Name | What it is |
|---|---|
| `speed` | joint speed (rad/s) |
| `asked` | the torque the controller asked the motor for (N m) |
| `needed` | the torque the motion needed (N m), from inverse dynamics on the maker's model |

And for each joint `limit`, the motor's peak torque, and `quiet`, its mean absolute torque in quiet walking (both N m).

**`needed` is the hard part.** Use only moments when one foot is on the ground: the force on it then follows from the body's balance, and no force sensor is needed. [`recorded`](../robot/real_g1.py) does this for a G1 with its IMU, [`rows_of`](../robot/sensing.py) for any MuJoCo model. Smooth all signals with the same filter.

## Read it

```python
import numpy as np

from robot.ageing import corrected, direction, read


def signals(speed, asked, needed):
    possible = np.all(np.abs(needed) <= limit, axis=1)        # more than a motor can give: a sensor or the model was wrong
    speed, asked, needed = speed[possible], asked[possible], needed[possible]
    return {"missing": (needed - asked) / quiet, "asked": asked / quiet, "way": np.tanh(speed / 0.1), "free": np.abs(asked) < limit}


new = read(signals(*first_walks), None, None)        # once, when the robot is new; keep it for life
now = read(signals(*todays_walk), new, new)          # at every check
wear = corrected(new, now, quiet)
print(np.round(wear.loss, 2))                        # share of each motor's strength that is gone
print(np.round(wear.friction, 1))                    # added friction of each joint (N m)


def command(u, speed):
    """The torque to ask for, so that a worn joint gives what a new one would have given for u."""
    friction = 0.7 * np.maximum(wear.friction, 0)
    return np.clip((u + friction * direction(speed, u, friction)) / np.clip(1 - np.maximum(wear.loss, 0), 0.3, 1), -limit, limit)
```

Run it from a checkout of this repository after `uv sync --locked --group physx`.

## What went wrong for us, so that it does not for you

- **Compare a robot only with itself.** Another robot's first reading gives three to four times the false wear.
- **Check the first recording.** One whose torques were 35 ms out of step with the motion spoiled every later reading.
- **Compare walking with walking.** Dancing shifts the reading by more than wear does.
- **Read the ankles only while their foot is in the air.** On the ground, the unknown point of contact hides their friction.
- **Something heavy in its hands looks like wear.** Check with empty hands.
- **On real signals expect errors** of about 0.09 in lost strength and 0.10 quiet torques in friction at hips and knees. Longer walks help, up to about five minutes.
