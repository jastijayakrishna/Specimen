"""Pinned facts about the Catch world: jobs, seed ranges and constants."""
from dataclasses import dataclass

PINS = {
    "mani_skill": "3.0.1",
    "sapien": "3.0.3",
    # Tag v3.0.1 of github.com/haosulab/ManiSkill: source of examples/baselines/diffusion_policy/train_rgbd.py
    "maniskill_git": "a4a4f9272ad64b1564035874b605ceb687b63ed8",
    # The policy recipe leaves diffusers unpinned. The newest release needs torch >= 2.6; this one runs on older torch too.
    "diffusers": "0.31.0",
}

SIM_HZ = 100          # physics steps per second
CTRL_HZ = 20          # control steps per second
SIM_DT = 1.0 / SIM_HZ
CONTACT_N = 0.5       # a contact counts from this force (N), as in ManiSkill's is_grasping

# Arm drive, read from the simulator (spec section 2).
ARM_KP, ARM_KD, ARM_FORCE_LIMIT = 1000.0, 100.0, 100.0

# Momentum observer gain (1/s): the estimate follows a change in about 1/gain = 20 ms.
# Fixed in step 0L on PickCube demo replays, where 25, 50 and 100 gave the same free-motion error.
OBSERVER_GAIN = 50.0


@dataclass(frozen=True)
class Job:
    env_id: str
    role: str                 # "practice", "new" or "spare"
    grasp: bool               # does the job grasp something?
    objects: tuple            # env attributes of the task objects; the first is touched first
    demo_source: str          # "motionplanning" or "rl"


_J = [
    Job("PickCube-v1", "practice", True, ("cube",), "motionplanning"),
    Job("PushCube-v1", "practice", False, ("obj",), "motionplanning"),
    Job("StackCube-v1", "practice", True, ("cubeA", "cubeB"), "motionplanning"),
    Job("LiftPegUpright-v1", "new", True, ("peg",), "rl"),
    Job("PullCubeTool-v1", "new", True, ("l_shape_tool", "cube"), "motionplanning"),
    Job("PokeCube-v1", "new", True, ("peg", "cube"), "rl"),
    Job("PegInsertionSide-v1", "new", True, ("peg", "box"), "motionplanning"),
    Job("StackPyramid-v1", "new", True, ("cubeC", "cubeA", "cubeB"), "motionplanning"),
    Job("PushT-v1", "spare", False, ("tee",), "rl"),
    Job("RollBall-v1", "spare", False, ("ball",), "rl"),
]
JOBS = {j.env_id: j for j in _J}
PRACTICE = [j.env_id for j in _J if j.role == "practice"]
NEW = [j.env_id for j in _J if j.role == "new"]
SPARES = [j.env_id for j in _J if j.role == "spare"]

# One seed range per use, so no episode is ever shared between uses (spec 4.4, A4).
SEEDS_PER_JOB = 100_000
SEED_BASE = {
    "gate": 10_000_000,
    "det_train": 20_000_000,
    "calib": 30_000_000,
    "practice": 40_000_000,
    "labeler": 50_000_000,
    "final": 60_000_000,
    "pilot": 70_000_000,
    "false_alarms": 80_000_000,     # a large sample of normal runs that no detector is fitted or calibrated on
    "live": 90_000_000,             # step 8's live learning: every try from a start of its own
}


def seed(use: str, job: str, i: int) -> int:
    """Seed number i for one use and one job."""
    if not 0 <= i < SEEDS_PER_JOB:
        raise ValueError(f"seed index {i} outside 0..{SEEDS_PER_JOB - 1}")
    return SEED_BASE[use] + list(JOBS).index(job) * SEEDS_PER_JOB + i
