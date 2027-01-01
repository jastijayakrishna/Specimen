"""The C++ layer gives the answers of the Python code that was tested."""

import ctypes
import os
import shutil
import subprocess
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from robot import ageing, brains, layer, stop
from robot.paths import ROOT


@pytest.fixture(scope="module")
def cpp(tmp_path_factory: pytest.TempPathFactory) -> Any:
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None and "CI" not in os.environ:
        pytest.skip("no C++ compiler")
    out = tmp_path_factory.mktemp("cpp") / "wear_layer.so"
    subprocess.run([str(compiler), "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(ROOT / "robot" / "wear_layer.cpp"), "-o", str(out)], check=True)
    lib = ctypes.CDLL(str(out))
    lib.wear_torque.argtypes, lib.wear_torque.restype = [ctypes.c_double] * 6, ctypes.c_double
    lib.wear_trust.argtypes, lib.wear_trust.restype = [ctypes.c_int, *[ctypes.c_void_p] * 4, *[ctypes.c_double] * 5], ctypes.c_double
    return lib


def test_every_step_asks_for_the_same_torque(cpp: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ageing, "SPEED_NOISE", 0.0)
    rng, legs = np.random.default_rng(0), brains.LEGS["g1"]
    n, limit = int(max(legs)) + 1, np.full(12, 88.0)
    capped = 0
    for _ in range(300):
        loss, friction, trust = rng.uniform(-0.3, 1.2, 12), rng.uniform(-5, 30, 12), rng.choice([0, 0.4, 1], 12)
        m = SimpleNamespace(nv=6 + n, jnt_actfrcrange=np.tile([-88.0, 88.0], (1 + n, 1)), dof_frictionloss=np.zeros(6 + n))
        motor = layer.Motors("g1", m, np.ones(12), np.zeros(12), (trust * loss, trust * friction), 0, 0.0, False)
        asked, speed = rng.normal(0, 40, n), rng.normal(0, 0.5, 6 + n) * rng.choice([0, 1, 10], 6 + n)
        python = motor(SimpleNamespace(qvel=speed, time=0.0), asked)[legs]
        ours = [cpp.wear_torque(asked[j], speed[6 + j], loss[k], friction[k], trust[k], limit[k]) for k, j in enumerate(legs)]
        assert np.allclose(ours, python, rtol=0, atol=1e-10)
        capped += np.sum(np.abs(python) == 88)
    assert 100 < capped < 3500                                             # both sides of the motor's limit were tried


def test_a_reading_is_trusted_as_much(cpp: Any) -> None:
    rng, seen = np.random.default_rng(1), []
    for _ in range(100):
        new = {k: rng.uniform(-0.1, 0.2, 12) for k in ("loss", "friction", "offset")}
        worn, asked, way = (rng.uniform(0, 0.9, 12), rng.uniform(0, 2, 12)), rng.normal(0, 1, (300, 12)), rng.uniform(-1, 1, (300, 12))
        missing = new["offset"] - (new["loss"] + worn[0]) * asked - (new["friction"] + worn[1]) * way + rng.uniform(0, 0.6, 12) * rng.normal(0, 1, (300, 12))
        x = {"missing": missing, "asked": asked, "way": way, "free": rng.random((300, 12)) < 0.7}
        own = worn[0] + rng.normal(0, 0.1, 12), worn[1] + rng.normal(0, 0.3, 12)
        python = stop.trusted(stop.explained(x, new, own, np.arange(12)))
        for j in range(12):
            columns = [np.ascontiguousarray(x[k][:, j]) for k in ("missing", "asked", "way", "free")]
            ours = cpp.wear_trust(300, *[c.ctypes.data for c in columns], new["loss"][j], new["friction"][j], new["offset"][j], own[0][j], own[1][j])
            assert ours == pytest.approx(python[j], abs=1e-10)
            seen.append(ours)
    assert min(seen) == 0 and max(seen) == 1 and sum(0 < s < 1 for s in seen) > 100


def test_a_joint_that_never_moved_is_trusted_blindly_in_both(cpp: Any) -> None:
    assert cpp.wear_trust(0, None, None, None, None, 0.0, 0.0, 0.0, 0.5, 1.0) == 1.0 == stop.trusted(stop.explained(
        {k: np.zeros((0, 12), bool if k == "free" else float) for k in ("missing", "asked", "way", "free")}, {k: np.zeros(12) for k in ("loss", "friction", "offset")}, (np.full(12, 0.5), np.ones(12)), np.arange(12)))[0]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_what_is_not_a_number_never_reaches_the_motor(cpp: Any, bad: float) -> None:
    good = [20.0, 0.1, 0.3, 8.0, 1.0, 88.0]                                # asked, speed, loss, friction, trust, limit
    for i in (1, 2, 3, 4):
        assert abs(cpp.wear_torque(*[bad if k == i else x for k, x in enumerate(good)])) <= 88
    assert cpp.wear_torque(20.0, np.nan, 0.3, 8.0, 1.0, 88.0) == 20 and cpp.wear_torque(200.0, 0.1, np.nan, 8.0, 1.0, 88.0) == 88
    asked, way, usable = np.linspace(-1, 1, 50), np.ones(50), np.ones(50, bool)
    missing = -0.5 * asked
    data = [c.ctypes.data for c in (missing, asked, way, usable)]
    assert cpp.wear_trust(50, *data, 0.0, 0.0, 0.0, 0.5, 0.0) == 1
    missing[7] = bad
    assert cpp.wear_trust(50, *data, 0.0, 0.0, 0.0, 0.5, 0.0) == 0


def test_it_refuses_to_build_without_its_protection(cpp: Any) -> None:
    built = subprocess.run([shutil.which("g++") or "clang++", "-std=c++17", "-ffast-math", "-fsyntax-only", str(ROOT / "robot" / "wear_layer.cpp")], capture_output=True, text=True)
    assert built.returncode and "not numbers" in built.stderr
