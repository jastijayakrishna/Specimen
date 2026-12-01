"""Locations shared by the robot programs in a Specimen checkout."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "humanoid"
GYM = DATA / "unitree_rl_gym"
REPORT = ROOT / "report"
RESULTS = ROOT / "results"
