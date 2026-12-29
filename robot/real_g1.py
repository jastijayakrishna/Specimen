"""Stage RG: Stage AG's wear reader, unchanged, on the joint and IMU recordings of three real Unitree G1s. Protocol in report/notes.md.

No recording comes with known wear, so three questions are asked. Does the reader see wear where there is none, minutes after its first
reading? If the same motion had been made by a robot worn as Stage AG's robots are, so that its motors had been asked for more, would it
read that wear from the real signals? And do Stage AG's simulated robots still fall less when they correct for what was read this way?

    python -m robot.real_g1 --workers 17        (recordings and robot model: report/reproduce.md)
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

from robot import ageing as ag
from robot import sensing, simulated
from robot.checkpoint import Checkpoint, read_trials, start_worker, write_json, write_trials
from robot.paths import DATA, RESULTS
from robot.stats import above, at_least
from robot.walker import SIM_DT

LOGS, MODEL = DATA.parent / "real-g1", DATA / "menagerie" / "unitree_g1" / "scene.xml"
OUT, TRIALS = RESULTS / "real-g1.json", RESULTS / "real-g1-trials.json.gz"
WALKING = {"10871": "10871_humanoid_20260520_2", "10708": "10708_navigation", "11083": "11083_walking"}        # each robot's walking session; the first is the test
N, EVERY, CHECK, FIRST, ENOUGH = 12, 2, 40.0, 3, 300       # leg joints; every 2nd sample (100 a second); a check's seconds; checks that make the first reading; samples a check needs
FIRM, ANKLES = [0, 1, 2, 3, 6, 7, 8, 9], [4, 5, 10, 11]     # hips and knees; ankles
LATE = 0.02                                                 # s: a recording whose motor torques lead or lag the motion by more is out of step (Stage RG2)


@lru_cache(maxsize=1)
def body() -> tuple[Any, Any, list[int], dict[int, list[int]]]:
    model = mujoco.MjModel.from_xml_path(str(MODEL))        # type: ignore[attr-defined]
    feet = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
    return model, mujoco.MjData(model), feet, {f: [g for g in range(model.ngeom) if model.geom_bodyid[g] == f and model.geom_contype[g]] for f in feet}        # type: ignore[attr-defined]


def recorded(clip: Path, points: Any = ()) -> dict[str, np.ndarray]:
    """One recording: time, the legs' speeds and motor torques as logged, and, at each usable sample, the torque the motion needed at each
    joint. Usable: one foot clearly lower than the other for the whole smoothing width. The torques balance on that foot, so the force on
    it need not be measured. All of it is smoothed as the simulated robots' sensors are. load: what one more kg at each of `points` (body, place
    on it) would ask of each joint."""
    m, d, feet, soles = body()
    joints, t = np.load(clip / "joints.npy").astype(float), np.load(clip / "time_ns.npy") / 1e9
    imu, pose = (np.array(np.load(clip / f"{k}.npy", mmap_mode="r")[0], float) for k in ("imus", "pose"))
    width = sensing.SIGMA * SIM_DT / float(np.median(np.diff(t)))
    q, dq, accel, gyro = (gaussian_filter1d(x, width, axis=0, mode="nearest") for x in (joints[:, :, 0], joints[:, :, 1], imu[:, :3], imu[:, 3:6]))
    ddq, turn = np.gradient(dq, t, axis=0), np.gradient(gyro, t, axis=0)
    qpos, height = np.c_[np.zeros((len(t), 3)), pose[:, [6, 3, 4, 5]], q], np.zeros((len(t), 2))
    for k in range(len(t)):
        d.qpos[:] = qpos[k]
        mujoco.mj_kinematics(m, d)        # type: ignore[attr-defined]
        height[k] = [min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in soles[f]) for f in feet]
    foot = np.where(np.abs(height[:, 0] - height[:, 1]) > sensing.GAP, height.argmin(1), -1)
    foot[1:][np.diff(t) > 0.02] = -1                         # a gap in the recording
    edge, reach = m.jnt_range[1 : N + 1], int(np.ceil(3 * width))
    foot[np.any((q[:, :N] < edge[:, 0] + sensing.LIMIT_GAP) | (q[:, :N] > edge[:, 1] - sensing.LIMIT_GAP), axis=1)] = -1
    at = [k for k in range(reach, len(t) - reach, EVERY) if foot[k] >= 0 and np.all(foot[k - reach : k + reach + 1] == foot[k])]
    needed, loads, inertia, turned = [], [], np.zeros((m.nv, m.nv)), np.zeros(9)
    for k in at:
        d.qpos[:], d.qvel[:] = qpos[k], np.r_[0, 0, 0, gyro[k], dq[k]]
        mujoco.mj_fwdPosition(m, d)        # type: ignore[attr-defined]
        mujoco.mj_fwdVelocity(m, d)        # type: ignore[attr-defined]
        mujoco.mj_fullM(m, inertia, d.qM)        # type: ignore[attr-defined]
        mujoco.mju_quat2Mat(turned, qpos[k, 3:7])        # type: ignore[attr-defined]
        qacc = np.r_[turned.reshape(3, 3) @ accel[k] + m.opt.gravity, turn[k], ddq[k]]
        force = inertia @ qacc + d.qfrc_bias
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacBody(m, d, jacp, jacr, feet[foot[k]])        # type: ignore[attr-defined]
        jac = np.r_[jacp, jacr]
        held = [force[:6]]
        for body_name, point in points:                       # one more kg there
            on, move, change = m.body(body_name).id, np.zeros((3, m.nv)), np.zeros((3, m.nv))
            place = d.xpos[on] + d.xmat[on].reshape(3, 3) @ point
            mujoco.mj_jac(m, d, move, None, place, on)        # type: ignore[attr-defined]
            mujoco.mj_jacDot(m, d, change, None, place, on)        # type: ignore[attr-defined]
            held.append(move[:, :6].T @ (move @ qacc + change @ d.qvel - m.opt.gravity))
        borne = -jac[:, 6 : 6 + N].T @ np.linalg.solve(jac[:, :6].T, np.array(held).T)
        needed.append(force[6 : 6 + N] + borne[:, 0])
        loads.append(borne[:, 1:].T)
    return {"time": t - t[0], "speed": joints[:, :N, 1], "torque": joints[:, :N, 2], "width": np.array(width), "at": np.array(at, int), "needed": np.array(needed).reshape(-1, N), "stance": foot[at],
            "load": np.array(loads).reshape(len(at), len(points), N).swapaxes(0, 1)}


def lag(clip: dict[str, np.ndarray], reach: int = 12) -> float:
    """How far (s) the hip-roll motors' torques must be shifted to match best what the motion needed; the worse of the two hips. In a
    recording whose signals are in step it is about zero: these joints carry the body's weight in every step."""
    inside = (clip["at"] >= reach) & (clip["at"] < len(clip["time"]) - reach)
    at, need = clip["at"][inside], clip["needed"][inside]
    best = [max(range(-reach, reach + 1), key=lambda k, j=j: np.corrcoef(need[:, j], clip["torque"][at + k, j])[0, 1]) for j in (1, 7)]
    return float(max(map(abs, best)) * np.median(np.diff(clip["time"])))


def checks(clips: list[dict[str, np.ndarray]]) -> list[tuple[int, float]]:
    """The recordings cut into checks of CHECK seconds, those with too little single-foot stance left out: (clip, start)."""
    return [(i, float(a)) for i, x in enumerate(clips) for a in np.arange(0, x["time"][-1] - CHECK / 2, CHECK)
            if np.sum((x["time"][x["at"]] >= a) & (x["time"][x["at"]] < a + CHECK)) >= ENOUGH]


def felt(clip: dict[str, np.ndarray], start: float, torque: np.ndarray, loss: Any = 0.0, friction: Any = 0.0, air: Any = ()) -> dict[str, np.ndarray]:
    """What `ageing.read` is given, from one check. With wear (loss; friction in quiet torques): the same motion, the motors asked for what
    that wear would have cost them. Slow samples are left out, which turns off the reader's rule for still joints: on the two practice
    robots it took sensor error for friction. The joints in `air` are read only while their own foot is off the ground, and only for
    friction: with nothing pushing on the foot, what its ankle needs is small and known, so its strength cannot be read but its friction can."""
    asked = (clip["torque"] + np.asarray(friction) * torque * np.tanh(clip["speed"] / ag.SPEED_NOISE)) / (1 - np.asarray(loss))
    asked, way = (gaussian_filter1d(x, float(clip["width"]), axis=0, mode="nearest") for x in (asked, np.tanh(clip["speed"] / ag.TURN)))
    now = (clip["time"][clip["at"]] >= start) & (clip["time"][clip["at"]] < start + CHECK)
    asked, way = asked[clip["at"][now]] / torque, way[clip["at"][now]]
    up = np.isin(np.arange(N), air)
    swings = clip["stance"][now][:, None] != np.arange(N) // (N // 2)
    return {"missing": clip["needed"][now] / torque - asked, "asked": np.where(up, 0, asked), "way": way, "free": (np.abs(way) >= ag.STILL) & (swings | ~up)}


def change(clip: dict[str, np.ndarray], start: float, torque: np.ndarray, new: dict[str, Any], loss: Any = 0.0, friction: Any = 0.0, air: Any = ()) -> list[list[float]]:
    """The wear read in one check since `new`: loss and friction (quiet torques) of each joint."""
    now = ag.read(felt(clip, start, torque, loss, friction, air), new, new)
    return [np.subtract(now[k], new[k]).round(5).tolist() for k in ("loss", "friction")]


def first(clips: list[dict[str, np.ndarray]], torque: np.ndarray, air: Any = ()) -> dict[str, Any]:
    """The first reading, from a robot's first FIRST checks."""
    parts = [felt(clips[i], a, torque, air=air) for i, a in checks(clips)[:FIRST]]
    return ag.read({k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, None, None)


def rms(x: Any, joints: list[int]) -> list[float]:
    return [round(float(np.sqrt(np.mean(np.array(x)[:, k][:, joints] ** 2))), 4) for k in (0, 1)]


def analysed(t: dict[str, Any], aged: dict[str, Any]) -> dict[str, Any]:
    """False wear, wear added to the real signals read back, and the falls of Stage AG's robots correcting for those readings."""
    true, got = np.array(t["worn"]["true"]), np.array(t["worn"]["read"])
    out: dict[str, Any] = {"checks": len(t["quiet"]["own"]), "false_wear": {k: {"hips_knees": rms(v, FIRM), "ankles": rms(v, ANKLES)} for k, v in t["quiet"].items()}}
    out["read_back"] = {name: {k: {"corr": round(float(np.corrcoef(true[:, i][:, joints].ravel(), got[:, i][:, joints].ravel())[0, 1]), 6) if np.ptp(got[:, i][:, joints]) > 0 else None,
                                   "slope": round(float(np.polyfit(true[:, i][:, joints].ravel(), got[:, i][:, joints].ravel(), 1)[0]), 4)} for i, k in enumerate(("loss", "friction"))}
                        for name, joints in (("hips_knees", FIRM), ("ankles", ANKLES))}
    new = [x[0] for x in aged["falls"]["reflex"]]                                        # no wear, no correction
    falls = {"reflex": aged["falls"]["reflex"], "simulated": aged["falls"]["self"]} | {k: [[n, *x] for n, x in zip(new, v, strict=True)] for k, v in t["falls"].items()}
    out["fall_rate"], interval = {k: np.array(v, float).mean((0, 2)).round(4).tolist() for k, v in falls.items()}, ag.intervals(falls)
    out["removed"] = {k: interval(ag.removed(k)) for k in t["falls"]}
    loss, friction = out["false_wear"]["own"]["hips_knees"]
    others = [v["hips_knees"][0] for k, v in out["false_wear"].items() if k != "own"]
    back = out["read_back"]["hips_knees"]
    out["verdicts"] = {"rg1": not above(loss, 0.1) and not above(friction, 0.15), "rg2": bool(at_least(back["friction"]["corr"], 0.8) and at_least(back["loss"]["corr"], 0.5)),
                       "rg3": bool(at_least(min(others), 1.5 * loss)), "rg4": bool(at_least(out["removed"][next(iter(t["falls"]))]["ci95"][0], 0.5))}
    ankle = out["read_back"]["ankles"]["friction"]["corr"]
    out["verdicts"]["ankles"] = not above(out["false_wear"]["own"]["ankles"][1], 0.15) and bool(at_least(ankle, 0.8))
    return out


def staged(kept: Checkpoint, part: str, of: dict[str, list[dict[str, np.ndarray]]], torque: np.ndarray, aged: dict[str, Any], arms: dict[str, list[int]], workers: int, air: Any = ()) -> dict[str, Any]:
    """One pass over the recordings `of` each robot; the first robot is the test. arms: the joints each arm corrects; the first arm is judged. air: see `felt`."""
    test, *others = of
    news = {robot: first(clips, torque, air) for robot, clips in of.items()}
    later = checks(of[test])[FIRST:]
    trials: dict[str, Any] = {"quiet": {name: [change(of[test][i], a, torque, news[robot], air=air) for i, a in later] for name, robot in (("own", test), *((f"of {r}", r) for r in others))}}
    rng, true, got, tasks = np.random.default_rng(0), [], [], []
    for c, b in enumerate(aged["bodies"]):
        for k, age in enumerate(ag.PUSHED):
            wear = [(age * np.array(b["wear"][key])).tolist() for key in ("strength", "friction")]
            i, a = later[rng.integers(len(later))]
            true.append(wear)
            got.append(change(of[test][i], a, torque, news[test], *wear, air=air))
            condition = ag.aged(b, age, torque.tolist(), np.random.default_rng([ag.BASE["g1"], c, 101 + k]))
            for joints in arms.values():
                loss, friction = (np.isin(np.arange(N), joints) * np.array(x) for x in got[-1])
                tasks.append(("g1", c, condition, age, "real", ag.Correction(tuple(loss.tolist()), tuple((friction * torque).tolist()))))
    rows = [r["real"] for r in kept.collect_in(part, tasks, ag.tried, workers)]
    per = len(ag.PUSHED) * len(arms)
    return trials | {"worn": {"true": true, "read": got}, "falls": {arm: [rows[i + n : i + per : len(arms)] for i in range(0, len(rows), per)] for n, arm in enumerate(arms)}}


def main(workers: int) -> None:
    torque, aged = np.array(simulated.quiet_torques("g1")), read_trials(ag.TRIALS)["g1"]
    kept = Checkpoint(simulated.ROOT / "real-g1.json", {"walking": WALKING, "pushed": ag.PUSHED})
    paths = {robot: sorted(p for p in LOGS.glob(f"{start}*") if p.is_dir()) for robot, start in WALKING.items()}
    with ProcessPoolExecutor(min(workers, 14), initializer=start_worker) as pool:
        of = {robot: list(pool.map(recorded, p)) for robot, p in paths.items()}
    late = {robot: {p.name: round(lag(x), 4) for p, x in zip(paths[robot], of[robot], strict=True)} for robot in of}
    in_step = {robot: [x for x, s in zip(of[robot], late[robot].values(), strict=True) if s <= LATE] for robot in of}
    trials = {"rg": staged(kept, "pushes", of, torque, aged, {"all joints": list(range(N))}, workers),
              "rg2": staged(kept, "pushes of rg2", in_step, torque, aged, {"hips and knees": FIRM, "all joints": list(range(N))}, workers) | {"lag": late},
              "rg3": staged(kept, "pushes of rg3", in_step, torque, aged, {"all joints": list(range(N))}, workers, ANKLES)}
    write_trials(TRIALS, trials)
    write_json(OUT, {stage: analysed(t, aged) for stage, t in trials.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=17)
    main(parser.parse_args().workers)
