"""A load is what physics says it is, and the everyday reader tells it from wear, and a stuck joint from a weak one."""

from typing import Any

import mujoco
import numpy as np
import pytest

from robot import ageing as ag
from robot import ageing_everyday as el
from robot import sensing, simulated

KG, PLACE = 5.0, [0.3, -0.1, 0.35]


def state(m: Any, foot: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(3)
    turn = np.array([0.95, 0.1, -0.2, 0.15])
    qpos = np.r_[0.2, 0.1, 0.9, turn / np.linalg.norm(turn), rng.uniform(-0.3, 0.3, m.nq - 7)]
    return {"qpos": qpos[None], "qvel": rng.normal(size=(1, m.nv)), "qacc": rng.normal(size=(1, m.nv)), "body": np.array([foot]), "command": np.zeros((1, m.nv - 6)), "free": np.ones((1, m.nv - 6))}


def test_a_carried_load_moves_as_a_point_mass_on_the_trunk_and_leaves_with_the_robot() -> None:
    m = simulated.damaged("h1", {}).model
    d, s = mujoco.MjData(m), state(m, 1)                                                      # type: ignore[attr-defined]
    before = [x[1].copy() for x in (m.body_mass, m.body_ipos, m.body_iquat, m.body_inertia)]

    def inertia() -> np.ndarray:
        out = np.zeros((m.nv, m.nv))
        d.qpos[:] = s["qpos"][0]
        mujoco.mj_forward(m, d)                                                              # type: ignore[attr-defined]
        mujoco.mj_fullM(m, out, d.qM)                                                       # type: ignore[attr-defined]
        return out

    bare, at = inertia(), np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, at, None, d.xpos[1] + d.xmat[1].reshape(3, 3) @ PLACE, 1)        # type: ignore[attr-defined]
    simulated.damaged("h1", {"carried": [KG, PLACE]})
    assert np.allclose(inertia(), bare + KG * at.T @ at, atol=1e-9)
    simulated.damaged("h1", {})
    assert all(np.array_equal(x[1], y) for x, y in zip((m.body_mass, m.body_ipos, m.body_iquat, m.body_inertia), before, strict=True))


def test_what_a_kg_asks_of_each_joint_is_what_the_model_with_that_kg_needs_more(monkeypatch: pytest.MonkeyPatch) -> None:
    walker = simulated.damaged("g1", {})
    sensing.prepared("g1", walker)
    n, s = walker.legs, state(walker.model, walker.feet[0])
    row = sensing.rows_of(s, n, [PLACE])[0][1]
    monkeypatch.setitem(sensing.nominal, "model", simulated.damaged("g1", {"carried": [KG, PLACE]}).model)
    assert np.allclose(sensing.rows_of(s, n)[0][1][:n] - row[:n], KG * row[3 * n :], atol=1e-9)


def walks(loss: list[float], friction: list[float], load: float, stuck: float) -> dict[str, Any]:
    """Two joints; the second is stuck a share of the time: then its friction cancels the motor's pull, and it only jitters."""
    rng = np.random.default_rng(0)
    asked, way, kg = rng.normal(0, 2, (3000, 2)), rng.choice([-1.0, 1.0], (3000, 2)), rng.normal(0, 0.1, (1, 3000, 2))
    pull, still = -np.array(loss) * asked - load * kg[0], np.zeros((3000, 2), bool)
    still[:, 1] = rng.random(3000) < stuck
    holds = -np.clip(0.9 * asked, -np.array(friction), np.array(friction))
    way[still] = rng.uniform(-0.6, 0.6, still.sum())
    return {"asked": asked, "way": way, "free": np.ones((3000, 2), bool), "load": kg, "missing": pull + np.where(still, holds, -np.array(friction) * way) + rng.normal(0, 0.02, (3000, 2))}


def test_the_reader_tells_wear_from_a_load_and_a_stuck_joint_from_a_weak_one() -> None:
    new: dict[str, Any] = {k: np.zeros(2) for k in ("loss", "friction", "offset", "held")}
    x = walks([0.1, 0.1], [0.5, 2.0], 4.0, 0.97)
    now, published = el.read(x, new, new, 0.0), ag.read(x, new, new)
    assert np.allclose(now["loss"], 0.1, atol=0.03) and np.allclose(now["friction"], [0.5, 2.0], atol=0.1) and np.isclose(now["load"][0], 4, atol=0.2)
    assert published["loss"][1] > 0.4
    assert now["unread"] == [False, False]


def test_a_joint_that_never_moves_is_called_unread_and_shows_the_friction_it_withstands() -> None:
    new: dict[str, Any] = {k: np.zeros(2) for k in ("loss", "friction", "offset", "held")}
    now = el.read(walks([0.1, 0.0], [0.5, 1.5], 0.0, 1.0), new, new, 0.0)
    assert now["unread"] == [False, True]
    assert 1.0 < now["friction"][1] < 2.0 and abs(now["loss"][1]) < 0.15


def test_a_robot_pushed_at_an_age_has_a_reading_a_quarter_of_a_life_old() -> None:
    body = {"wear": {"strength": [0.2], "friction": [1.0]}}
    life = [{"age": age, "loss": [age / 10], "friction": [age]} for age in el.CHECKS]
    own, true = (el.told(arm, body, life, 1.5, 0.25, [10.0]) for arm in ("everyday", "perfect"))
    assert own is not None and true is not None and el.told("reflex", body, life, 1.5, 0.25, [10.0]) is None
    assert np.allclose([own.correction.loss[0], own.correction.friction[0], true.correction.loss[0], true.correction.friction[0]], [0.125, 1.25, 0.25, 12.5])
