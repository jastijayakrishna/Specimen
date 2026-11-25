"""Stage J: the trigger, the knobs, and a residual with the same budget. The protocol is Stage J in NOTES.md, written before these runs.

Record, one piece per process:
    .venv/Scripts/python.exe -I experiments/step7_humanoid/claim.py g1 triggers 1.5
    .venv/Scripts/python.exe -I experiments/step7_humanoid/claim.py g1 knobs 1.5
    .venv/Scripts/python.exe -I experiments/step7_humanoid/claim.py g1 quiet
    .venv/Scripts/python.exe -I experiments/step7_humanoid/claim.py g1 residual 0
    .venv/Scripts/python.exe -I experiments/step7_humanoid/claim.py g1 contact-quiet
    .venv/Scripts/python.exe -I experiments/step7_humanoid/claim.py g1 contact 1.5
Then:  .venv/Scripts/python.exe -I experiments/step7_humanoid/claim.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[2])]
import h1
import levers as stage_c
from branch import LOGGED
from catch.score import first_alarm, held_maxima
from decide import INPUTS, alarm_state
from learn import compare
from levers import branch, lever
from practice import ROBOTS as PRACTICE_ROBOTS
from run import CALIBRATE, FIT, calibration, scores
from self_found import KNOBS, ROBOTS, found, response
from walker import CTRL_HZ, CONTACT_N, SECONDS, Episode, Walker, fallen

OUT = Path(__file__).with_name("results") / "claim.json"
DATA = Path("data/humanoid/claim")
TRIGGERS = ("velocity", "gyro", "blind")
JOINT_KINDS = ("knee", "ankle_pitch", "ankle_roll")
OFF = {"forward": 0.0, "sideways": 0.0, "clock": 1.0, "torques": 1.0, "hold_s": 0.0, "ease_s": 0.0}
WATCH = 10 * CTRL_HZ
QUIET_SEED, QUIET_RUNS = 170_000, 150
RESIDUAL_SEED = {"g1": 200_000, "h1": 220_000}
RESIDUAL_GAP = 2_000
CONTACT_QUIET_SEED, CONTACT_QUIET_RUNS = 190_000, 350
SEARCH, CONFIRM = 1500, 500
DIM = INPUTS


def ablate(knobs, name) -> np.ndarray:
    """The response with one knob put back to off. The other five stay."""
    out = np.array(knobs, dtype=float)
    out[KNOBS.index(name)] = OFF[name]
    return out


def threshold_matching(maxima, target) -> tuple:
    """A threshold the same number of maxima exceed as `target`, or as close as the values allow.

    A tie on that distance keeps the smaller count, then the higher threshold."""
    maxima = np.asarray(maxima, float)
    if len(maxima) == 0:
        return np.inf, 0
    candidates = np.unique(maxima)

    def count(threshold):
        return int(np.sum(maxima > threshold))

    options = [float(candidates.min() - 1.0), *[float(v) for v in candidates], float(candidates.max() + 1.0)]
    chosen = min(options, key=lambda threshold: (abs(count(threshold) - target), count(threshold), -threshold))
    return chosen, count(chosen)


def matched(score, velocity_threshold) -> dict:
    """Gyro threshold and blind-alarm plan fit on the quiet runs that did not set the velocity threshold."""
    fresh = slice(FIT + CALIBRATE, None)
    velocity, gyro = held_maxima(score["velocity"][fresh]), held_maxima(score["tilt_rate"][fresh])
    target = int(np.sum(velocity > velocity_threshold))
    gyro_threshold, gyro_hits = threshold_matching(gyro, target)
    rows = [first_alarm(run, velocity_threshold) for run in score["velocity"][fresh]]
    rows = [row for row in rows if row is not None]
    return {"gyro_threshold": gyro_threshold, "velocity_false_alarms": target, "of": int(len(velocity)),
            "gyro_false_alarms": gyro_hits, "blind_rate": target / len(velocity) if len(velocity) else 0.0, "blind_rows": rows}


def blind_row(seed, rate, when, stream=11) -> int:
    """The row a blind alarm fires on this run, or -1 when it does not. Fixed by the seed."""
    rng = np.random.default_rng([int(seed), stream])
    if not len(when) or rng.random() >= rate:
        return -1
    return int(when[rng.integers(len(when))])


def frozen(robot) -> np.ndarray:
    """The six numbers of the robot's first Stage I practice."""
    return np.array([found(robot, 0)["knobs"][name] for name in KNOBS])


def tests_of(robot) -> dict:
    return ROBOTS[robot][3]


def pushes_of(robot) -> tuple:
    return PRACTICE_ROBOTS[robot][2]


def sensors(robot, normal=None):
    return calibration(normal if normal is not None else h1.quiet(None) if robot == "h1" else None)


def directory(robot) -> Path:
    path = DATA / robot
    path.mkdir(parents=True, exist_ok=True)
    return path


def with_watch(horizon):
    """Branch outcomes are read this many control steps after the alarm, then the module's own watch is put back."""
    class Watch:
        def __enter__(self):
            self.kept = stage_c.HORIZON
            stage_c.HORIZON = horizon
            return horizon

        def __exit__(self, *args):
            stage_c.HORIZON = self.kept
    return Watch()


def save_rows(path, states):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{key: np.array([state[key] for state in states]) for key in states[0]})
    print(path, len(states), flush=True)


def forward(walker, seed, strength, expected, velocity_threshold, gyro_threshold, blind, limit=SECONDS * CTRL_HZ):
    """One unintervened run, with the simulator state saved at each trigger's first firing."""
    run, rows, caught = Episode(walker, seed, "push" if strength is not None else None, strength), [], {}
    while len(rows) < limit:
        rows.append(run.step())
        score = scores({key: np.array([[row[key] for row in rows]]) for key in LOGGED}, expected)
        alarms = {"velocity": first_alarm(score["velocity"][0], velocity_threshold),
                  "gyro": first_alarm(score["tilt_rate"][0], gyro_threshold),
                  "blind": blind if blind == len(rows) - 1 else None}
        for name, alarm in alarms.items():
            if name not in caught and alarm is not None:
                if alarm != len(rows) - 1:
                    raise RuntimeError(f"{name} alarm at row {alarm} was not saved on that step")
                caught[name] = (run.save(), rows[-1]["felt_v"].copy(), alarm)
        if fallen(rows[-1]["height"], rows[-1]["tilt"], walker.fall_height):
            break
    return run, caught, bool(fallen(np.array([row["height"] for row in rows]), np.array([row["tilt"] for row in rows]), walker.fall_height).any())


def one_trigger_run(walker, seed, strength, expected, velocity_threshold, match, response_lever):
    plan = blind_row(seed, match["blind_rate"], match["blind_rows"])
    run, caught, fell = forward(walker, seed, strength, expected, velocity_threshold, match["gyro_threshold"], plan)
    carry, response_fall, alarms = lever(), {}, {}
    for name in TRIGGERS:
        if name not in caught:
            response_fall[name], alarms[name] = np.nan, -1
            alarms[f"{name}_carry"] = np.nan
            continue
        saved, felt, alarm = caught[name]
        run.load(saved)
        with with_watch(WATCH):
            response_fall[name] = float(branch(run, [response_lever], felt)[0])
            run.load(saved)
            alarms[f"{name}_carry"] = float(branch(run, [carry], felt)[0])
        alarms[name] = alarm
    return {"seed": seed, "strength": strength if strength is not None else np.nan, "fell_unintervened": fell,
            **{f"alarm_{name}": alarms[name] for name in TRIGGERS},
            **{f"fall_{name}": response_fall[name] for name in TRIGGERS},
            **{f"carry_{name}": alarms[f'{name}_carry'] for name in TRIGGERS}}


def record_triggers(robot, strength):
    strengths, seed = tests_of(robot)[float(strength)]
    expected, threshold, _, score = sensors(robot)
    match = matched(score, threshold["velocity"])
    walker, knobs = Walker(robot), frozen(robot)
    path = directory(robot) / f"triggers_{strengths[0]}.npz"
    if path.exists():
        return
    states = [one_trigger_run(walker, int(seed) + i, float(strengths[i]), expected, threshold["velocity"], match, response(knobs))
              for i in range(len(strengths))]
    save_rows(path, states)


def record_quiet(robot):
    expected, threshold, _, score = sensors(robot)
    match = matched(score, threshold["velocity"])
    walker, knobs, path = Walker(robot), frozen(robot), directory(robot) / "quiet.npz"
    if path.exists():
        return
    states = [one_trigger_run(walker, QUIET_SEED + i, None, expected, threshold["velocity"], match, response(knobs)) for i in range(QUIET_RUNS)]
    save_rows(path, states)


def record_knobs(robot, strength):
    strengths, seed = tests_of(robot)[float(strength)]
    expected, threshold = sensors(robot)[:2]
    knobs = frozen(robot)
    levers = {"carry_on": lever(), "intact": response(knobs)}
    levers |= {name: response(ablate(knobs, name)) for name in KNOBS}
    walker, path = Walker(robot), directory(robot) / f"knobs_{strengths[0]}.npz"
    if path.exists():
        return
    with with_watch(WATCH):
        states = [alarm_state(walker, int(seed) + i, "push", float(strengths[i]), expected, threshold, levers) for i in range(len(strengths))]
    save_rows(path, states)


class Residual:
    """A linear policy over the six knobs. The mean action is what a finished practice plays. See NOTES.md, Stage J."""

    def __init__(self, lr=0.01, sigma=0.5):
        self.lr, self.sigma, self.baseline = lr, sigma, 0.5
        self.w, self.mean = np.zeros((6, DIM)), np.zeros(6)

    def _knobs(self, unconstrained):
        unit = 1 / (1 + np.exp(-np.clip(unconstrained, -20, 20)))
        return self_found_box()[0] + (self_found_box()[1] - self_found_box()[0]) * unit

    def sample(self, x, rng):
        z = self.mean + self.w @ np.tanh(x)
        sample = z + self.sigma * rng.normal(size=6)
        return self._knobs(sample), sample, z

    def mean_knobs(self, x):
        return self._knobs(self.mean + self.w @ np.tanh(x))

    def update(self, x, sample, z, reward):
        advantage = reward - self.baseline
        self.baseline = float(np.clip(self.baseline + 0.05 * advantage, 0, 1))
        grad = (sample - z) / self.sigma ** 2
        self.w = np.clip(self.w + self.lr * advantage * np.outer(grad, np.tanh(x)), -2, 2)
        self.mean = np.clip(self.mean + self.lr * advantage * grad, -2, 2)


def self_found_box():
    from self_found import BOX
    return BOX


def fisher_fewer(up_new, tries_new, up_old, tries_old) -> float:
    """One-sided p that the new rule falls less often than the old, on these tries."""
    table = [[tries_new - up_new, up_new], [tries_old - up_old, up_old]]
    return float(fisher_exact(table, alternative="less")[1])


def replay(rows) -> Residual:
    """The practice as the saved tries left it. Confirmation tries do not change it."""
    policy = Residual()
    for row in rows:
        if row[2] == 0 and row[3] >= 0:          # a search try that raised the alarm
            policy.update(row[18:18 + DIM], row[6:12], row[12:18], row[5])
    return policy


def residual_rows(path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", ndmin=2) if path.exists() else np.empty((0, 18 + DIM))


def record_residual(robot, practice):
    practice = int(practice)
    seed0 = RESIDUAL_SEED[robot] + practice * RESIDUAL_GAP
    low, high = pushes_of(robot)
    strengths = np.random.default_rng([seed0, 3]).uniform(low, high, SEARCH + CONFIRM)
    expected, threshold = sensors(robot)[:2]
    walker, path = Walker(robot), directory(robot) / f"residual_{practice}.csv"
    rows = residual_rows(path)
    policy = replay(rows)
    for i in range(len(rows), SEARCH + CONFIRM):
        seed = seed0 + i
        phase = 0 if i < SEARCH else 1
        if phase == 0:
            drawn = {}

            def choose(x, drawn=drawn, seed=seed):
                knobs, sample, z = policy.sample(x, np.random.default_rng([seed, 9]))
                drawn.update(knobs=knobs, sample=sample, z=z, x=np.tanh(x))
                return response(knobs)

            state = alarm_state(walker, seed, "push", float(strengths[i]), expected, threshold, {"residual": choose})
            alarmed = state["alarm_row"] >= 0
            reward = float(np.isnan(state["fall_s"][0])) if alarmed else np.nan
            if alarmed:
                policy.update(state["x"], drawn["sample"], drawn["z"], reward)
                sample, z, features = drawn["sample"], drawn["z"], state["x"]
            else:
                sample, z, features = np.zeros(6), np.zeros(6), np.zeros(DIM)
        else:
            use_mean = i % 2 == 0

            def choose(x, use_mean=use_mean):
                return response(policy.mean_knobs(x)) if use_mean else lever()

            state = alarm_state(walker, seed, "push", float(strengths[i]), expected, threshold, {"choice": choose})
            alarmed = state["alarm_row"] >= 0
            reward = float(np.isnan(state["fall_s"][0])) if alarmed else np.nan
            sample, z, features = np.zeros(6), np.zeros(6), state["x"]
        row = np.concatenate([[seed, strengths[i], phase, state["alarm_row"], state["fall_s"][0], 0 if np.isnan(reward) else reward], sample, z, features])
        rows = np.vstack([rows, row]) if len(rows) else row[None, :]
        with path.open("a") as file:
            file.write(",".join(map(str, row)) + "\n")
        if i % 25 == 0:
            print(robot, practice, i, "up" if reward == 1 else "down" if reward == 0 else "no-alarm", flush=True)
    test_path = directory(robot) / f"residual_{practice}_test.npz"
    if test_path.exists():
        return
    policy = replay(residual_rows(path)[:SEARCH])          # the practice as it stood when confirmation began
    adopted = adopted_mean(residual_rows(path))

    def choose(x, policy=policy, adopted=adopted):
        return response(policy.mean_knobs(x)) if adopted else lever()

    states = []
    with with_watch(WATCH):
        for strength, (values, seed) in tests_of(robot).items():
            for i, value in enumerate(values):
                state = alarm_state(walker, int(seed) + i, "push", float(value), expected, threshold, {"reported": choose, "mean": lambda x, policy=policy: response(policy.mean_knobs(x))})
                states.append(state)
    save_rows(test_path, states)


def adopted_mean(rows) -> bool:
    """True when the confirmation tries say the mean action falls less often than doing nothing.

    Even seeds are the mean action and odd seeds are doing nothing, because the practice seed is even and confirmation starts on an even try."""
    confirm = rows[(rows[:, 2] == 1) & (rows[:, 3] >= 0)]
    mean = confirm[confirm[:, 0].astype(np.int64) % 2 == 0]
    nothing = confirm[confirm[:, 0].astype(np.int64) % 2 == 1]
    stayed = lambda part: int(np.isnan(part[:, 4]).sum()) if len(part) else 0
    if min(len(mean), len(nothing)) == 0:
        return False
    return fisher_fewer(stayed(mean), len(mean), stayed(nothing), len(nothing)) < 0.05


def actuated_index(model, side, kind) -> int:
    return int(model.jnt_dofadr[model.joint(f"{side}_{kind}_joint").id]) - 6


def balanced(predicted, down) -> float:
    down = np.asarray(down, bool)
    true_positive = predicted[down].mean() if down.any() else 0.0
    true_negative = (~predicted[~down]).mean() if (~down).any() else 0.0
    return float(0.5 * (true_positive + true_negative))


def fit_threshold(torque, down) -> tuple:
    magnitude = np.abs(np.asarray(torque, float)).ravel()
    down = np.asarray(down, bool).ravel()
    grid = np.quantile(magnitude, np.linspace(0.02, 0.98, 49))
    best = max(grid, key=lambda threshold: balanced(magnitude >= threshold, down))
    return float(best), balanced(magnitude >= best, down)


def fit_contact(model, log) -> dict:
    """The joint kind and the two thresholds. Fit on the first quiet runs only."""
    force, torque = log["foot_force"][:FIT], log["torque"][:FIT]
    best = None
    for kind in JOINT_KINDS:
        indices, thresholds, score = [], [], []
        for side, foot in (("left", 0), ("right", 1)):
            index = actuated_index(model, side, kind)
            threshold, accuracy = fit_threshold(torque[:, :, index], force[:, :, foot] >= CONTACT_N)
            indices.append(index)
            thresholds.append(threshold)
            score.append(accuracy)
        if best is None or np.mean(score) > best["balanced_accuracy"]:
            best = {"joint": kind, "indices": indices, "thresholds": thresholds, "balanced_accuracy": float(np.mean(score)),
                    "per_foot_balanced_accuracy": [float(s) for s in score]}
    return best


def quiet_log(robot):
    return sensors(robot)[2]


def record_contact_quiet(robot):
    spec = fit_contact(Walker(robot).model, quiet_log(robot))
    path, meta = directory(robot) / "contact_quiet.npz", directory(robot) / "contact.json"
    meta.write_text(json.dumps(spec))
    if path.exists():
        return spec
    walker = Walker(robot, noise=1.0)
    walker.estimate_contact(spec["indices"], spec["thresholds"])
    from noise import logs
    logs(walker, path, range(CONTACT_QUIET_SEED, CONTACT_QUIET_SEED + CONTACT_QUIET_RUNS))
    print(path, flush=True)
    return spec


def record_contact(robot, strength):
    spec = json.loads((directory(robot) / "contact.json").read_text()) if (directory(robot) / "contact.json").exists() else record_contact_quiet(robot)
    if not (directory(robot) / "contact_quiet.npz").exists():
        record_contact_quiet(robot)
        spec = json.loads((directory(robot) / "contact.json").read_text())
    normal = dict(np.load(directory(robot) / "contact_quiet.npz"))
    expected, threshold = sensors(robot, normal)[:2]
    strengths, seed = tests_of(robot)[float(strength)]
    knobs = frozen(robot)
    walker, path = Walker(robot, noise=1.0), directory(robot) / f"contact_{strengths[0]}.npz"
    walker.estimate_contact(spec["indices"], spec["thresholds"])
    if path.exists():
        return
    levers = {"carry_on": lever(), "response": response(knobs)}
    with with_watch(WATCH):
        states = [alarm_state(walker, int(seed) + i, "push", float(strengths[i]), expected, threshold, levers) for i in range(len(strengths))]
    save_rows(path, states)


def _fell(times):
    return ~np.isnan(np.asarray(times, float))


def _paired(response_falls, carry_falls, rng) -> dict:
    alarmed = ~np.isnan(response_falls) & ~np.isnan(carry_falls)
    out = {"alarms": int(alarmed.sum()), "runs": int(len(response_falls))}
    if alarmed.any():
        out["where_it_fired"] = compare(_fell(response_falls[alarmed]), _fell(carry_falls[alarmed]), rng)
        out["falls_where_it_fired"] = {"response": int(_fell(response_falls[alarmed]).sum()), "carry_on": int(_fell(carry_falls[alarmed]).sum())}
    return out


def load_set(robot, pattern) -> list:
    return [dict(np.load(path)) for path in sorted(directory(robot).glob(pattern))]


def tables() -> dict:
    rng = np.random.default_rng(0)
    out = {}
    for robot in ("g1", "h1"):
        _, threshold, _, score = sensors(robot)
        part = {"match": {key: value for key, value in matched(score, threshold["velocity"]).items() if key != "blind_rows"},
                "frozen_knobs": dict(zip(KNOBS, frozen(robot).tolist()))}
        triggers = load_set(robot, "triggers_*.npz")
        if triggers:
            pooled = {key: np.concatenate([cell[key] for cell in triggers]) for key in triggers[0]}
            part["triggers"] = {name: _paired(pooled[f"fall_{name}"], pooled[f"carry_{name}"], rng) for name in TRIGGERS}
        knobs = load_set(robot, "knobs_*.npz")
        if knobs:
            fall = ~np.isnan(np.concatenate([cell["fall_s"] for cell in knobs]))
            names = ("carry_on", "intact", *KNOBS)
            part["knobs"] = {"falls": {name: int(fall[:, i].sum()) for i, name in enumerate(names)},
                             "against_intact": {name: compare(fall[:, i], fall[:, 1], rng) for i, name in enumerate(names) if i != 1},
                             "against_carry_on": {name: compare(fall[:, i], fall[:, 0], rng) for i, name in enumerate(names) if i}}
        quiet = directory(robot) / "quiet.npz"
        if quiet.exists():
            logged = dict(np.load(quiet))
            part["quiet"] = {name: _paired(logged[f"fall_{name}"], logged[f"carry_{name}"], rng) for name in TRIGGERS}
        practices = []
        for n in range(3):
            rows_path = directory(robot) / f"residual_{n}.csv"
            test_path = directory(robot) / f"residual_{n}_test.npz"
            if rows_path.exists() and len(residual_rows(rows_path)) == SEARCH + CONFIRM and test_path.exists():
                rows, test = residual_rows(rows_path), dict(np.load(test_path))
                fell = ~np.isnan(test["fall_s"])
                practices.append({"adopted": adopted_mean(rows), "falls_reported": int(fell[:, 0].sum()), "falls_mean_action": int(fell[:, 1].sum()),
                                  "runs": int(len(fell))})
        if practices:
            part["residual"] = practices
        contact = load_set(robot, "contact_*.npz")
        contact = [cell for cell in contact if "fall_s" in cell]
        if contact and (directory(robot) / "contact.json").exists():
            fall = ~np.isnan(np.concatenate([cell["fall_s"] for cell in contact]))
            part["contact"] = {"spec": json.loads((directory(robot) / "contact.json").read_text()),
                               "falls": {"carry_on": int(fall[:, 0].sum()), "response": int(fall[:, 1].sum())},
                               "against_carry_on": compare(fall[:, 1], fall[:, 0], rng)}
        out[robot] = part
    return out


def write_note(result) -> None:
    """The four-page note. Numbers come only from results/claim.json."""
    lines = ["# Catch · What the push-recovery result depends on", "",
             "Jaya Krishna J · Independent robotics research · November 2026", "",
             "This note asks three questions about the humanoid result in `docs/report.md`. The protocol was written in `experiments/step7_humanoid/NOTES.md` (Stage J) before these seeds were run. The response is each robot's first search, not the search with the fewest falls.", ""]
    for robot, part in result.items():
        lines.append(f"## {robot.upper()}")
        lines.append("")
        match = part.get("match", {})
        if match:
            lines.append(f"On the quiet runs held out from the velocity threshold, the velocity alarm fired on {match.get('velocity_false_alarms')} of {match.get('of')} runs. The gyro threshold matched to that count fired on {match.get('gyro_false_alarms')}.")
            lines.append("")
        triggers = part.get("triggers")
        if triggers:
            lines.append("| Trigger | Alarms / runs | Falls, response | Falls, carry on | Prevented | Caused |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for name, said in triggers.items():
                fired = said.get("where_it_fired", {})
                falls = said.get("falls_where_it_fired", {})
                lines.append(f"| {name} | {said.get('alarms')} / {said.get('runs')} | {falls.get('response', '–')} | {falls.get('carry_on', '–')} | {fired.get('falls_prevented', '–')} | {fired.get('falls_caused', '–')} |")
            lines.append("")
        knobs = part.get("knobs")
        if knobs:
            lines.append("Falls on the paired pushes, one knob put back to off:")
            lines.append("")
            lines.append("| | " + " | ".join(knobs["falls"]) + " |")
            lines.append("|---|" + "|".join("---:" for _ in knobs["falls"]) + "|")
            lines.append("| Falls | " + " | ".join(str(v) for v in knobs["falls"].values()) + " |")
            lines.append("")
        if "residual" in part:
            lines.append("Residual practices (reported falls use the adopted rule; the mean action is the unfiltered policy):")
            lines.append("")
            for n, practice in enumerate(part["residual"]):
                lines.append(f"- Practice {n}: adopted {practice['adopted']}, reported falls {practice['falls_reported']} of {practice['runs']}, mean-action falls {practice['falls_mean_action']}.")
            lines.append("")
        if "contact" in part:
            spec, contact = part["contact"]["spec"], part["contact"]
            lines.append(f"Estimated contact used the {spec['joint']} torque (balanced accuracy {spec['balanced_accuracy']:.2f} on the fit runs). With full training noise, carry on fell {contact['falls']['carry_on']} times and the frozen response {contact['falls']['response']} times.")
            lines.append("")
        if "quiet" in part:
            lines.append("Mishap-free runs, cost of acting when the trigger fires:")
            lines.append("")
            for name, said in part["quiet"].items():
                fired = said.get("where_it_fired", {})
                lines.append(f"- {name}: {said.get('alarms')} alarms in {said.get('runs')} runs, falls caused {fired.get('falls_caused', 0)}.")
            lines.append("")
    lines += ["## What would change the claim", "",
              "The velocity trigger is doing work only if it prevents more falls than the gyro trigger and the blind trigger at the same false-alarm rate. The six-number search is a serious baseline only if its test falls are in the same range as the residual that had the same 2,000 pushes and the same adoption rule. The published fall counts use exact simulator foot forces; the contact section is the count under an estimate and the policy's training noise.", "",
              "Rebuild: `python -m experiments.step7_humanoid.claim` writes `experiments/step7_humanoid/results/claim.json` from the saved trials. It does not resimulate.", ""]
    Path("docs/claim.md").write_text("\n".join(lines))


def record(robot, part, arg=None):
    if part == "triggers":
        record_triggers(robot, arg)
    elif part == "knobs":
        record_knobs(robot, arg)
    elif part == "quiet":
        record_quiet(robot)
    elif part == "residual":
        record_residual(robot, arg)
    elif part == "contact-quiet":
        record_contact_quiet(robot)
    elif part == "contact":
        record_contact(robot, arg)
    else:
        raise SystemExit(f"unknown part {part}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        record(*sys.argv[1:])
    else:
        result = tables()
        OUT.write_text(json.dumps(result, indent=1))
        write_note(result)
        print(OUT.read_text())
