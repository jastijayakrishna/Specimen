"""Phase 2, recovery: does acting on the alarm turn failures into successes? Run everything from the repo root."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parents[1] / "scripts"))     # pilot_eval, policy_eval, policy_record
