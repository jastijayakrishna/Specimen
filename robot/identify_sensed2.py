"""Stage SN2: Stage SN with every fixable failure it found fixed, on fresh robots. Settings were chosen on throwaway seeds; protocol in
report/notes.md.

    acceleration   the forward difference of smoothed speed, which Euler integration makes exact (v[t+1] = v[t] + h a[t]); Stage SN's
                   centred derivative of the gyro lagged half a step
    speed          joint speed as the motors report it, noisy, instead of differentiated angles
    smoothing      one Gaussian of 5 steps (was 10)
    stance         one sole clearly above the other (the lowest collision point, not the ankle), the feet not touching each other,
                   no joint at its stop anywhere in the window, and not the last second before a fall
    baseline       the mean fit of healthy calibration robots on separate walks, removed from every fit
    flag           a joint reading both weakness and friction is reported as "weak or sticky"

    python -m robot.identify_sensed2 --workers 16
"""

import argparse
from collections.abc import Callable
from typing import Any

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

from robot import identify_sensed as sn
from robot import stethoscope as st
from robot.checkpoint import Checkpoint, read_json, write_json, write_trials
from robot.core import HORIZON, realistic_walker
from robot.paths import RESULTS
from robot.stages import identify as idf
from robot.stages.identify_free import LIMIT_GAP
from robot.walker import DECIMATION

OUT, TRIALS = RESULTS / "identify-sensed2.json", RESULTS / "identify-sensed2-trials.json.gz"
BASE = {"h1": 9_300_000, "g1": 9_600_000}   # conditions +0; walks +100,000 + 100 per condition (+50 probed); calibration robots after them
SIGMA, APART, CALIBRATION = 5, 0.01, 6      # smoothing width (steps); feet at least this far apart (m); healthy calibration robots
NOISE = {"zero": {"angle": 0, "speed": 0, "gyro": 0, "accel": 0, "tilt": 0},
         "real": {"angle": 0.001, "speed": 0.02, "gyro": 0.02, "accel": 0.05, "tilt": 0.01},
         "worst": {"angle": 0.01, "speed": 0.2, "gyro": 0.2, "accel": 0.5, "tilt": 0.05}}
NOISES = ("none", "zero", "real", "worst")  # none: the true state and contacts, as in Stage IB


def configs() -> list[tuple[str, bool]]:
    return [(noise, probe) for probe in (False, True) for noise in NOISES]


def name(noise: str, probe: bool) -> str:
    return f"{'probe' if probe else 'quiet'}-{noise}"


def prepared(robot: str, walker: Any, variant: tuple[str, Callable[[Any, Any], None]] | None = None) -> None:
    """The identification models: the nominal one and the +1 kg probe one, both changed once by `variant` (name, change) if given.
    Another robot or variant reloads them, so no earlier variant's change can survive into this one."""
    key = (robot, variant[0] if variant else None)
    if sn.nominal.get("key") != key:
        n = walker.legs
        plain, heavy = realistic_walker(robot)[0].model, realistic_walker(robot)[0].model
        heavy.body_mass[heavy.body("pelvis").id] += 1.0
        if variant:
            variant[1](plain, heavy)
        for m in (plain, heavy):
            mujoco.mj_setConst(m, mujoco.MjData(m))  # type: ignore[attr-defined]  # constants derived from the masses, as changed
        joints = plain.actuator_trnid[:n, 0]
        soles = {f: [g for g in range(plain.ngeom) if plain.geom_bodyid[g] == f and (plain.geom_contype[g] or plain.geom_conaffinity[g])] for f in walker.feet}
        sn.nominal.clear()
        sn.nominal.update(key=key, robot=robot, plain=plain, heavy=heavy, dp=mujoco.MjData(plain), dh=mujoco.MjData(heavy), soles=soles, floor=walker.floor,  # type: ignore[attr-defined]
                          limit=plain.jnt_actfrcrange[joints].copy(), range=plain.jnt_range[joints].copy())
    for m in (sn.nominal["plain"], sn.nominal["heavy"]):
        m.opt.gravity[:] = walker.model.opt.gravity     # the gravity sensor reads the slope


def sensed(rec: dict[str, np.ndarray], noise: dict[str, float], rng: np.random.Generator, n: int, feet: list[int]) -> dict[str, np.ndarray]:
    """What the fit is given: every signal noisy and smoothed once by the same Gaussian, the command included; the pelvis's linear speed
    left at zero, which Galilean invariance allows (checked to 1e-14); the stance body, −1 where none is used."""
    m, d, edge, soles, floor = sn.nominal["plain"], sn.nominal["dp"], sn.nominal["range"], sn.nominal["soles"], sn.nominal["floor"]
    dt, steps, reach = m.opt.timestep, len(rec["qpos"]), 3 * SIGMA

    def smooth(x: np.ndarray) -> np.ndarray:
        return gaussian_filter1d(x, SIGMA, axis=0, mode="nearest")

    def noisy(x: np.ndarray, size: float) -> np.ndarray:
        return x + rng.uniform(-1, 1, x.shape) * size

    limit = sn.nominal["limit"]
    command = np.clip(rec["ctrl"][:, :n], limit[:, 0], limit[:, 1])
    qpos, qvel, qacc = rec["qpos"].copy(), np.zeros_like(rec["qvel"]), np.zeros_like(rec["qacc"])
    qpos[:, 7:] = smooth(noisy(rec["qpos"][:, 7:], noise["angle"]))
    qvel[:, 6:] = smooth(noisy(rec["qvel"][:, 6:], noise["speed"]))
    roll, pitch = rng.uniform(-1, 1, 2) * noise["tilt"]                 # the orientation estimate's error, fixed over the walk
    qpos[:, 3:7] = [sn.tilted(q, roll, pitch) for q in qpos[:, 3:7]]
    qvel[:, 3:6] = smooth(noisy(rec["qvel"][:, 3:6], noise["gyro"]))
    qacc[:, 3:] = np.r_[np.diff(qvel[:, 3:], axis=0), np.zeros((1, m.nv - 3))] / dt
    gravity = m.opt.gravity
    accel = np.einsum("tji,tj->ti", np.array([sn.q2m(q) for q in rec["qpos"][:, 3:7]]), rec["qacc"][:, :3] - gravity)
    qacc[:, :3] = np.einsum("tij,tj->ti", np.array([sn.q2m(q) for q in qpos[:, 3:7]]), smooth(noisy(accel, noise["accel"]))) + gravity
    body = np.full(steps, -1)
    for t in range(steps):
        d.qpos[:] = qpos[t]
        mujoco.mj_kinematics(m, d)  # type: ignore[attr-defined]
        (low, foot), (high, _) = sorted((min(mujoco.mj_geomDistance(m, d, g, floor, 1.0, None) for g in soles[f]), f) for f in feet)  # type: ignore[attr-defined]
        apart = min(mujoco.mj_geomDistance(m, d, a, b, 1.0, None) for a in soles[feet[0]] for b in soles[feet[1]])  # type: ignore[attr-defined]
        if high - low > sn.GAP and apart > APART:
            body[t] = foot
    body[np.any((qpos[:, 7:] < edge[:, 0] + LIMIT_GAP) | (qpos[:, 7:] > edge[:, 1] - LIMIT_GAP), axis=1)] = -1
    if steps < HORIZON * DECIMATION:
        body[-int(1 / dt):] = -1
    steady = [reach <= t < steps - reach and body[t] >= 0 and np.all(body[t - reach : t + reach + 1] == body[t]) for t in range(steps)]
    free = command == rec["ctrl"][:, :n]
    free = np.array([free[max(0, t - reach) : t + reach + 1].all(0) for t in range(steps)])
    return {"qpos": qpos, "qvel": qvel, "qacc": qacc, "body": np.where(np.array(steady), body, -1), "command": smooth(command), "free": free}


def identified(task: tuple[str, int, dict[str, Any], int]) -> dict[str, Any]:
    robot, c, condition, base = task
    walker = st.damaged(robot, condition)
    n = walker.legs
    prepared(robot, walker)
    torque = np.array(read_json(st.ROOT / f"{robot}.json")["plan"]["torque"])
    records = {probe: [sn.walked(walker, base + 100_000 + 100 * c + 50 * probe + i, probe) for i in range(idf.WALKS)] for probe in (False, True)}
    out = {"condition": c, "fell": {str(p): sum(len(r["qpos"]) < HORIZON * DECIMATION for r in recs) for p, recs in records.items()}}
    for noise, probe in configs():
        rng = np.random.default_rng([base, c, NOISES.index(noise), int(probe)])
        states = [sn.sensed(rec, "true", {}, rng, n, walker.feet) if noise == "none" else sensed(rec, NOISE[noise], rng, n, walker.feet) for rec in records[probe]]
        rows = [row for state in states for _, row in sn.rows_of(state, n)]
        fit = sn.fitted(np.array(rows), n, torque) if rows else {"lambda": [None] * n, "friction": [None] * n, "payload": None}
        out[name(noise, probe)] = {"condition": c, "samples": len(rows)} | fit
    return out


def corrected(rows: list[dict[str, Any]], calibration: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every fit less the calibration robots' mean fit."""
    usable = [r for r in calibration if r["payload"] is not None]
    if not usable:
        raise ValueError("no calibration robot gave a fit: the fits cannot be calibrated")
    lam, fri, kg = (np.mean([np.array(r[k], float) for r in usable], 0) for k in ("lambda", "friction", "payload"))
    return [r if r["payload"] is None else r | {"lambda": (np.array(r["lambda"]) - lam).tolist(), "friction": (np.array(r["friction"]) - fri).tolist(),
                                                "payload": float(r["payload"] - kg)} for r in rows]


def flags(conds: list[dict[str, Any]], rows: list[dict[str, Any]], torque: list[float]) -> dict[str, Any]:
    """The "weak or sticky" flag (weakness and friction both read on one joint), and whether each single fault's joint at least shows its kind."""
    on_healthy, on_misses, misses, kind, singles = 0, 0, 0, 0, 0
    joints = 0
    for cond, row in zip(conds, rows, strict=True):
        if row["payload"] is None:
            continue
        lam, fri = np.array(row["lambda"], float), np.array(row["friction"], float) / np.array(torque)
        flagged = (lam > idf.LAMBDA_TOL) & (fri > idf.FRICTION_TOL)
        truth = {f["joint"]: f for f in cond.get("faults", [])}
        for j in range(len(torque)):
            f = truth.get(j)
            right = f is not None and (abs(lam[j] - (1 - f["level"] if f["kind"] == "strength" else 0)) <= idf.LAMBDA_TOL
                                       and abs(fri[j] - (f["level"] if f["kind"] == "friction" else 0)) <= idf.FRICTION_TOL)
            if f is None:
                joints += 1
                on_healthy += bool(flagged[j])
            elif not right:
                misses += 1
                on_misses += bool(flagged[j])
        if len(truth) == 1 and cond["kind"] in ("strength", "friction"):
            (j, f), = truth.items()
            singles += 1
            kind += bool(lam[j] > idf.LAMBDA_TOL if f["kind"] == "strength" else fri[j] > idf.FRICTION_TOL)
    return {"flags_on_healthy_joints": round(on_healthy / max(joints, 1), 4), "misses_flagged": round(on_misses / max(misses, 1), 4),
            "kind_found": round(kind / max(singles, 1), 4)}


def summarised(robot: str, t: dict[str, Any]) -> dict[str, Any]:
    rows, torque = t["rows"], t["torque"]
    conds = t["conditions"][: len(rows) - CALIBRATION]
    tests, calibration = rows[: len(conds)], rows[len(conds) :]
    out = {"fell": {p: sum(r["fell"][p] for r in tests) for p in ("False", "True")},
           "no_samples": {name(*cfg): sum(r[name(*cfg)]["payload"] is None for r in rows) for cfg in configs()}}
    for config in configs():
        raw = [r[name(*config)] for r in tests]
        fits = corrected(raw, [r[name(*config)] for r in calibration])
        out[name(*config)] = sn.finite(idf.analysed(robot, conds, fits, torque, strict=True) | flags(conds, fits, torque)
                                       | {"without_baseline": {k: v for k, v in idf.analysed(robot, conds, raw, torque, strict=True).items()
                                                               if k in ("strength_found", "friction_found", "clean_joints", "doubles_found", "payload_found", "no_false_payload", "faulted_right")}})
    return out


def run(workers: int) -> None:
    result: dict[str, Any] = {}
    trials: dict[str, Any] = {}
    for robot in ("h1", "g1"):
        torque = read_json(st.ROOT / f"{robot}.json")["plan"]["torque"]
        conds = idf.conditions(torque, BASE[robot])
        everyone = conds + [{"kind": "healthy", "joint": None, "level": 1.0}] * CALIBRATION
        rows = Checkpoint(st.ROOT / f"identify-sensed2-{robot}.json", {"robot": robot, "base": BASE[robot], "conditions": everyone, "walks": idf.WALKS}).collect_in(
            "rows", [(robot, c, cond, BASE[robot]) for c, cond in enumerate(everyone)], identified, workers)
        trials[robot] = {"conditions": everyone, "rows": rows, "torque": torque}
        result[robot] = summarised(robot, trials[robot])
        write_json(OUT, result)
        write_trials(TRIALS, trials)
        for k, v in result[robot].items():
            print(robot, k, v if k in ("fell", "no_samples") else {m: v[m] for m in ("samples", "strength_found", "friction_found", "clean_joints", "doubles_found",
                                                                                    "payload_found", "no_false_payload", "faulted_right", "flags_on_healthy_joints", "kind_found")}, flush=True)
    quiet, probe = name("real", False), name("real", True)
    verdicts = {f"sn2_{i + 1}": all(r[quiet][k] for r in result.values()) for i, k in enumerate(("id1", "id2", "id3", "id4", "id5"))}
    verdicts |= {"sn2_6": all(r[probe]["faulted_right"] >= r[quiet]["faulted_right"] + 0.05 for r in result.values()),
                 "sn2_7": all(r[quiet]["flags_on_healthy_joints"] <= 0.01 for r in result.values()),
                 "sn2_8": all(r[quiet]["kind_found"] >= 0.9 for r in result.values())}
    write_json(OUT, result | {"verdicts": verdicts})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
