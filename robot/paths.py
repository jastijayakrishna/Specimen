"""Locations shared by the robot programs in a Specimen checkout."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "humanoid"
GYM = DATA / "unitree_rl_gym"
PLAYGROUND = DATA / "playground" / "rss2025" / "mujoco_playground"      # google-deepmind/mujoco_playground at f94196458d
MENAGERIE = DATA / "menagerie"                                             # google-deepmind/mujoco_menagerie at 1b86ece576
REPORT = ROOT / "report"
RESULTS = ROOT / "results"
