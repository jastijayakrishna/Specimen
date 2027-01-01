"""The layer's check: what it trusts, what it refuses, and the sums of its test."""

import mujoco
import numpy as np
import pytest

from robot import brains, layer, stop


def felt(loss: np.ndarray, friction: np.ndarray, extra: float = 0.0) -> dict[str, np.ndarray]:
    """What twelve joints feel in 400 samples when this is their wear, with an extra torque that no wear explains."""
    rng = np.random.default_rng(0)
    asked, way = rng.normal(0, 1, (400, 12)), rng.choice([-1.0, 1.0], (400, 12))
    return {"asked": asked, "way": way, "free": np.ones((400, 12), bool), "missing": 0.1 - loss * asked - friction * way + extra * rng.normal(0, 1, (400, 12))}


NEW = {"loss": [0.05] * 12, "friction": [0.1] * 12, "offset": [0.1] * 12}
FALLING = """<mujoco><option timestep='.002'/><worldbody><geom name='floor' type='plane' size='0 0 1'/>
        <body name='trunk' pos='0 0 .3'><freejoint name='f'/><geom type='box' size='.2 .1 .05' mass='5'/>
        <body name='arm' pos='.2 0 0'><joint name='j' axis='0 1 0' range='-1 1' actuatorfrcrange='-9 9'/><geom type='capsule' size='.05 .1' pos='.15 0 0' euler='0 90 0' mass='1'/>
        <body name='fixed' pos='.3 0 0'><geom type='sphere' size='.05' mass='.5'/></body></body></body></worldbody><actuator><motor joint='j'/></actuator></mujoco>"""
WORN = np.array([0.4] + [0.0] * 11), np.array([1.5] + [0.0] * 11)


def test_a_right_reading_is_trusted_and_a_wrong_one_is_not() -> None:
    x, legs = felt(0.05 + WORN[0], 0.1 + WORN[1]), np.arange(12)
    assert stop.explained(x, NEW, WORN, legs)[0] == pytest.approx(1)
    assert stop.explained(x, NEW, (np.zeros(12), np.zeros(12)), legs)[0] == pytest.approx(0)
    other = np.roll(WORN[0], 6), np.roll(WORN[1], 6)
    share = stop.explained(x, NEW, other, legs)
    assert share[6] < 0 and stop.trusted(share)[[0, 6]].tolist() == [0, 0]
    unknown = stop.explained(felt(0.05 + WORN[0], 0.1 + WORN[1], extra=3.0), NEW, WORN, legs)
    assert unknown[0] < stop.DOUBT


def test_the_check_judges_what_the_motors_would_really_use() -> None:
    x = felt(np.full(12, -2.0), np.full(12, 0.1))                         # a joint that seems stronger than new is never corrected, so nothing is explained
    assert np.allclose(stop.explained(x, NEW, (np.full(12, -2.05), np.zeros(12)), np.arange(12)), 0)


def test_trust_grows_from_doubt_to_trust() -> None:
    assert np.allclose(stop.trusted(np.array([-5, 0.7, 0.8, 0.9, 1.0])), [0, 0, 0.5, 1, 1])


def test_the_comparisons_count_the_falls() -> None:
    a = {k: i for i, k in enumerate(stop.ARMS)}
    falls = np.zeros((5, 4, 3, 5), int)                                    # life, age, push, arm
    falls[..., a["none"]] = 1
    falls[0, 1:, 0, a["stiffer"]] = falls[1:, :, 0, a["unchecked"]] = falls[:, :, 0, a["half"]] = 1
    trials = [{"task": [n, k, s], "falls": falls.tolist(), "trust": np.ones((5, 4, 12)).tolist()} for n in brains.BRAINS for k in stop.KINDS for s in range(3)]
    r = stop.analysed(trials)
    c = r["comparisons"]
    assert c["SS1"] == {"falls": [0, 2304], "walks": 2304, "value": -100, "interval": [-100, -100]}
    assert c["SS2"]["value"] == pytest.approx(100 / 3, abs=1e-3) and c["SS5"]["value"] == pytest.approx(100 / 3, abs=1e-3)
    assert c["SS6"]["falls"] == [144, 0] and c["SS6"]["walks"] == 432 and c["SS7"]["value"] == 0
    assert c["SS4"]["value"] == 1 and all(r["met"].values())
    assert r["walks per number"] == 144 and r["falls by age"]["right"]["none"] == [144] * 4


def test_a_load_makes_the_trunk_heavier_and_moves_its_centre_back(monkeypatch: pytest.MonkeyPatch) -> None:
    m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><body name='torso_link'><freejoint/><inertial pos='0 0 .1' mass='10' diaginertia='1 1 1'/><geom size='.1'/>"  # type: ignore[attr-defined]
                                       + "".join(f"<body name='b{i}'><joint name='j{i}' range='-1 1' actuatorfrcrange='-9 9'/><geom size='.1'/></body>" for i in range(12)) + "</body></worldbody></mujoco>")
    seen = {}
    monkeypatch.setitem(brains.BRAINS, "none", lambda: type("B", (), {"robot": "g1", "kp": np.ones(12)})())
    monkeypatch.setattr(brains, "model", lambda _: m)
    monkeypatch.setattr(brains, "walk", lambda b, m, *_: seen.update(mass=m.body_mass[1], at=m.body_ipos[1].copy()) or (None, 0))
    monkeypatch.setattr(layer.Motors, "heat", 0.0, raising=False)
    with pytest.raises(ZeroDivisionError):                                 # the stand-in never walks, so it has no heat to average
        layer.walk("none", {"mass": np.ones(m.nbody), "strength": np.ones(12), "friction": np.zeros(12)}, layer.NONE, layer.NONE, 1, load=10.0)
    assert seen["mass"] == 20 and np.allclose(seen["at"], [-0.025, 0, 0.125])


def test_capsules_boxes_and_fixed_parts_rest_and_are_pushed_alike_in_both_engines() -> None:
    m = mujoco.MjModel.from_xml_string(FALLING)  # type: ignore[attr-defined]
    m.jnt_actfrcrange[1] = [-9, 9]
    ends = []
    for step in (mujoco.mj_step, stop.physics(m)):  # type: ignore[attr-defined]
        d, before = mujoco.MjData(m), 0.0  # type: ignore[attr-defined]
        for t in range(600):
            if t == 50:                                                    # in the air, where only the push decides
                before = d.qvel[0]
                d.qvel[0] += 0.5
            step(m, d)
            if t == 50:
                ends.append(d.qvel[0] - before)
        ends.append(d.qpos[2])
    assert ends[0] == pytest.approx(0.5, abs=0.02) and ends[2] == pytest.approx(0.5, abs=0.02)
    assert ends[1] == pytest.approx(0.05, abs=0.01) and ends[3] == pytest.approx(0.05, abs=0.01)


def trials_where(falls: dict[str, int], cost: dict[str, list[float] | None]) -> list[dict[str, object]]:
    row = [[[falls[a] for a in stop.ARMS]] * 3] * 4
    return [{"task": [n, k, s], "falls": [row] * 5, "cost": [[[cost[a] for a in stop.ARMS]] * 4] * 5, "trust": np.ones((5, 4, 12)).tolist()} for n in brains.BRAINS for k in stop.KINDS for s in range(3)]


@pytest.mark.parametrize(("falls", "use"), [((1, 1, 1, 1, 0), "checked"), ((1, 1, 0, 1, 0), "half"), ((1, 1, 0, 0, 0), "unchecked"), ((1, 1, 0, 1, 1), "half")])
def test_the_simpler_rule_is_used_unless_the_check_falls_less(falls: tuple[int, ...], use: str) -> None:
    r = stop.fair(trials_where(dict(zip(stop.ARMS, falls, strict=True)), {a: [1.0, 1.0] for a in stop.ARMS}))
    assert r["use"] == use and r["met"]["FH1"] == (use == "checked")


def test_heat_and_shaking_are_compared_where_neither_robot_fell() -> None:
    trials = trials_where(dict.fromkeys(stop.ARMS, 0), {"none": [1.0, 2.0], "stiffer": [1.5, 3.0], "half": [1.2, 5.0], "unchecked": None, "checked": [2.4, 4.0]})
    trials[0]["cost"] = [[[[9.0, 9.0], None, None, None, None]] * 4] * 5                    # only the robot without a correction stayed up
    times = stop.fair([{**t, "cost": [[[c or ([7.0, 7.0] if a == "unchecked" else None) for a, c in zip(stop.ARMS, age, strict=True)] for age in life] for life in t["cost"]]} for t in trials])["times no correction"]  # type: ignore[attr-defined]
    worn = times["heat"]["right"]["worn"]
    assert worn["stiffer"] == {"value": 1.5, "interval": [1.5, 1.5]} and worn["half over checked"]["value"] == 0.5
    assert times["shaking"]["late"]["new"]["half"]["value"] == 2.5


def test_shaking_is_what_is_faster_than_15_hz() -> None:
    t, legs = np.arange(4000) * brains.DT, np.arange(12)
    for hz, left in ((2, 0.0), (40, 1.0)):
        log = [(None, np.full(18, np.sqrt(2) * np.sin(2 * np.pi * hz * x))) for x in t]
        assert stop.shaking(log, legs) == pytest.approx(left, abs=0.02)
