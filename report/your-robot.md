# Read the wear of your own robot

[Back to the overview](../README.md)

**Not proven on a worn robot.** It was tested on simulated robots and on a real G1's recordings with wear added by calculation. Start by only reading. Correct later, on a robot that hangs in a harness.

## What you need

From about two minutes of ordinary walking when the robot is new, and 40 seconds at every later check, one row per moment and one column per joint:

| Name | What it is |
|---|---|
| `speed` | joint speed (rad/s) |
| `asked` | the torque really sent to the motor, **after** any correction (N m). With the controller's own wish instead, a corrected joint reads as new and the correction switches itself off |
| `needed` | the torque the motion needed (N m), from inverse dynamics on the maker's model |

And for each joint `limit`, the motor's peak torque, and `quiet`, its mean absolute torque in quiet walking (both N m); and `ankles`, the numbers of the ankle joints.

**`needed` is the hard part.** Use only moments when one foot is on the ground: the force on it then follows from the body's balance, and no force sensor is needed. [`recorded`](../robot/real_g1.py) does this for a G1 with its IMU, [`rows_of`](../robot/sensing.py) for any MuJoCo model. Smooth all signals with the same filter.

## Read it

```python
import numpy as np

from robot.ageing import corrected, direction, read


def signals(speed, asked, needed):
    possible = np.all(np.abs(needed) <= limit, axis=1)        # more than a motor can give: a sensor or the model was wrong
    speed, asked, needed = speed[possible], asked[possible], needed[possible]
    way = np.tanh(speed / 0.1)
    use = (np.abs(asked) < limit) & (np.abs(way) >= 0.5)      # not at the motor's limit, and really moving
    use[:, ankles] = False                                    # ankles are neither read nor corrected
    return {"missing": (needed - asked) / quiet, "asked": asked / quiet, "way": way, "free": use}


new = read(signals(*first_walks), None, None)        # once, when the robot is new; keep it for life
now = read(signals(*todays_walk), new, new)          # at every check
wear = corrected(new, now, quiet)
print(np.round(wear.loss, 2))                        # share of each motor's strength that is gone
print(np.round(wear.friction, 1))                    # added friction of each joint (N m)
if np.max(np.abs(wear.loss)) > 0.4:
    raise ValueError("Not believable: correct nothing, walk and read again, then look at the joint")


def command(u, speed):
    """The torque to ask for, so that a worn joint gives what a new one would have given for u."""
    friction = 0.7 * np.maximum(wear.friction, 0)
    return np.clip((u + friction * direction(speed, u, friction)) / (1 - np.maximum(wear.loss, 0)), -limit, limit)
```

Run it from a checkout of this repository after `uv sync --locked --group physx`.

## Before you let it change a torque

- **It asks motors for more.** `limit` is a peak, not what a motor can give all day. Watch its temperature, and keep the maker's own limits and emergency stop on.
- **Stop correcting a joint that gets hotter or wears faster than the others.** If heat speeds up wear, correcting can feed on itself: in simulation a few joints ran away. Such a joint needs replacing.
- **Bring the correction in slowly,** from none to full over several walks in the harness, and take it out if the robot shakes.
- **Correct only what two or three checks agree on.** On a real G1 without wear, one 40 s check was wrong by up to 0.27 of a joint's strength.
- **Do not expect our fall numbers.** This version is more careful than the one in our tests: it leaves out the ankles and refuses very worn joints.
- **Do not believe a sudden jump.** Wear is slow; a big change since the last check is far more likely an error. The limit of 0.4 in the code is our choice, not a measured one.

## What went wrong for us, so that it does not for you

- **Compare a robot only with itself.** Another robot's first reading gives three to four times the false wear.
- **Check the first recording.** One whose torques were 35 ms out of step with the motion spoiled every later reading. [`lag`](../robot/real_g1.py) finds such a recording.
- **Compare walking with walking.** Dancing shifts the reading by more than wear does.
- **Leave the ankles alone at first.** On the ground, the unknown point of contact makes a healthy ankle look badly worn, and correcting for that is dangerous. [`felt`](../robot/real_g1.py) shows how we read their friction, only while their foot is in the air.
- **Something heavy that it carries looks like wear.** Check with empty hands.
- **On real signals expect errors** of about 0.09 in lost strength and 0.10 quiet torques in friction at hips and knees. Longer walks help, up to about five minutes.
