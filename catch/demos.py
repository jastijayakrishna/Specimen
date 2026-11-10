"""Step-0 rules for a job's demos: which control mode to use and how long an episode may run (spec 4.1)."""
import math

# Order of preference. The policy recipe's default comes first.
MODES = ("pd_ee_delta_pos", "pd_ee_delta_pose", "pd_joint_delta_pos")
REPLAY_NEED = 0.9     # a mode is usable when at least this share of demos still succeed in it


def pick_control_mode(rates: dict, need: float = REPLAY_NEED):
    """The first mode, in order of preference, whose replay success rate is high enough. None if there is none."""
    for mode in MODES:
        if rates.get(mode, 0.0) >= need:
            return mode
    return None


def time_limit(demo_lengths) -> int:
    """Control steps allowed per episode: twice the mean demo length, rounded up."""
    return math.ceil(2 * sum(demo_lengths) / len(demo_lengths))
