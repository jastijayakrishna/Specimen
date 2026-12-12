"""Five-walk updates, replay isolation and verification of the payload study."""

import numpy as np
import pytest

from report.check_payload import REPEATS, audit, check_repeats
from robot.checkpoint import read_json
from robot.paths import RESULTS
from robot.payload import Experiment, update
from robot.speed_transfer import TARGET, push


def test_feedback_bounds_and_deadband():
    assert update(1.0, 0.72, 0.70) == 1.0
    assert update(1.0, 0.90, 0.70) == 1.18
    assert update(1.18, 0.60, 0.70) == 1.09
    assert update(1.49, 3.0, 0.70) == 1.5
    assert update(1.01, 0, 0.70) == 1.0
    for bad in (np.inf, np.nan, -np.inf):
        with pytest.raises(ValueError):
            update(1.0, bad, 0.70)


def test_replay_all_updates_and_paired_outcomes():
    check_repeats(read_json(REPEATS))
    data = read_json(RESULTS / "payload.json")
    audit(data)
    data["rows"][1]["seed"] = data["rows"][0]["seed"]
    with pytest.raises(ValueError, match="mismatched"):
        audit(data)


@pytest.mark.sim
def test_mass_and_gain_do_not_accumulate_and_no_load_replays_original():
    sim = Experiment()
    seed = 656000
    reference = push(sim.walker, seed, TARGET, 1.25, sim.gyro, ["quicker"])
    first = sim.measure(seed, 14, 1.3)
    sim.measure(seed, 6, 1.1)
    assert sim.measure(seed, 14, 1.3) == first
    replay = sim.trial(seed, 0, 1.0, False)
    assert np.isclose(sim.walker.model.body_subtreemass[0], sim.total)
    np.testing.assert_array_equal(sim.walker.kp, sim.kp)
    np.testing.assert_array_equal(sim.walker.kd, sim.kd)
    assert replay["alarm"] == reference["alarm"]
    assert replay["fall"] == reference["terminal"].get("quicker", {}).get("row")


def test_reject_data_leakage_and_invalid_feedback():
    data = read_json(RESULTS / "payload.json")
    block = data["training"]["blocks"]["6"]
    old = block["history"][0]["seed"]
    block["history"][0]["seed"] = data["rows"][0]["seed"]
    with pytest.raises(ValueError, match="practice seeds"):
        audit(data)
    block["history"][0]["seed"] = old
    block["history"][0]["next"] = 1.5
    with pytest.raises(ValueError, match="learner update"):
        audit(data)


def test_replay_covers_every_learned_failure():
    rows = read_json(RESULTS / "payload.json")["rows"]
    failed = [r["seed"] for r in rows if not r["quiet"] and r["outcomes"]["learned"]["fall"] is not None]
    replays = read_json(RESULTS / "payload-failures.json")
    assert [r["seed"] for r in replays] == failed
    assert all(r["falls"]["learned"] for r in replays)


def test_fresh_recovery_comparison_is_disjoint_and_reproduces_counts():
    rows = read_json(RESULTS / "payload-confirm.json")
    assert [r["seed"] for r in rows] == [657000 + 100 * i + j for i in range(2) for j in range(32)]
    previous = {r["seed"] for r in read_json(RESULTS / "payload.json")["rows"]}
    assert previous.isdisjoint(r["seed"] for r in rows)
    for name, expected in {"learned": 9, "cap": 8, "stiff": 13, "carry_on": 21}.items():
        assert sum(r["falls"][name] for r in rows) == expected
