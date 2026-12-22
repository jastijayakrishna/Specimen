"""Golden master: saved pushes re-simulated must give their archived outcomes exactly.

The archive, not the code, is the authority: when the code is restructured, these trials must still come out the same."""

import json

import pytest

from robot.checkpoint import read_json, read_trials
from robot.stages import coin_flip, hidden_damage

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("robot", ["h1", "g1"])
def test_stage_cf_every_replay_of_a_push(robot: str) -> None:
    row = next(r for r in read_trials(coin_flip.TRIALS)[robot]["1.5"] if r["alarm"] is not None)
    assert coin_flip.push((robot, 1.5, row["seed"])) == row


@pytest.mark.parametrize(("robot", "kind", "level"), [("g1", "strength", 0.5), ("h1", "friction", 1.0)])
def test_stage_dv_damage_hidden_from_the_owner(robot: str, kind: str, level: float) -> None:
    saved, name = read_json(hidden_damage.OUT)[robot], f"{kind} {level}"
    rows = read_trials(hidden_damage.TRIALS)[robot][name]
    for row in [*rows[:2], next(r for r in rows if r["alone"] != r["knob"])]:
        assert hidden_damage.push((robot, kind, level, saved["strength"], row["seed"])) == row
    assert json.loads(json.dumps(hidden_damage.quiet((robot, kind, level, hidden_damage.QUIET_SEED)))) == saved["walks"][name][0]
