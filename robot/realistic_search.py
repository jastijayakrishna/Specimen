"""Stage K: the Stage I search rerun under realistic sensing. Protocol in report/notes.md.

Estimated foot contact, the policy's full training sensor noise, 200 ms forces and the calibrated gyro trigger, the arm that won
the sensor study. The search, its box and its adoption rule are Stage I's, unchanged.

    python -m robot.realistic_search --run-dir data/humanoid/realistic_search
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import fisher_exact

from robot.checkpoint import Checkpoint, append_csv_row, read_csv_rows, read_json, write_json
from robot.locks import one_walker
from robot.paths import DATA, REPORT, RESULTS
from robot.practice import saved
from robot.self_found import CONFIRM, KNOBS, PRACTICES, SEARCH, practise, response, verdict
from robot.self_found import OUT as STAGE_I
from robot.self_found import ROBOTS as STAGE_I_ROBOTS
from robot.sensor_factorial import ARCHIVE, FEASIBILITY
from robot.sensors import TriggerWatch, rollout_baseline
from robot.stats import compare
from robot.validation import HORIZON, build_episode, recovery_outcome, require_run_directory
from robot.walker import CTRL_HZ, Walker

ROOT = DATA / "realistic_search"
OUT_JSON, OUT_MD = RESULTS / "realistic-search.json", REPORT / "realistic-search.md"
TEST_STRENGTH = {"g1": 1.25, "h1": 1.5}  # the sensor study's frozen force levels
PRACTICE_SEED = {"g1": 500_000, "h1": 520_000}  # practice n starts at seed + 2,000 n
TEST_SEED = {"g1": 530_000, "h1": 531_000}  # 256 forced runs, then 40 quiet runs from seed + 500
TEST_N, QUIET_N = 256, 40
PRACTICE_FORCES = {robot: (min(levels), max(levels)) for robot, levels in FEASIBILITY.items()}  # drawn evenly, as Stage I drew pushes
SWEEP = {robot: tuple(v for v in levels if v != TEST_STRENGTH[robot]) for robot, levels in FEASIBILITY.items()}  # the other screened levels
SWEEP_SEED, SWEEP_N = {"g1": 532_000, "h1": 533_000}, 128
CARRY_SEED = {"g1": 540_000, "h1": 545_000}  # Stage L: Stage I response n confirmed from seed + 500 n


def realistic_walker(robot: str) -> tuple[Walker, float]:
    """A walker with full training noise and estimated contact, and its calibrated gyro threshold."""
    spec = read_json(ARCHIVE)[robot]["both"]
    walker = Walker(robot, noise=1)
    walker.estimate_contact(spec["contact_fit"]["indices"], spec["contact_fit"]["thresholds"])
    return walker, float(spec["calibration"]["gyro"])


def at_alarm(walker: Walker, gyro: float, seed: int, strength: float | None) -> tuple[Any, Any, int | None, np.ndarray]:
    """Walk the run unchanged to its end: the run, the gyro alarm snapshot (None if it never fired), the fall row and the command."""
    run = build_episode(walker, seed, strength, True)
    command = walker.cmd.copy()
    caught, fall, _, _, _ = rollout_baseline(run, TriggerWatch(np.inf, gyro, None), HORIZON, observe_until=1)
    return run, caught.get("gyro"), fall, command


def practice(robot: str, n: int, root: Path) -> None:
    """One Stage I practice on realistic sensing, each try appended to its CSV as it ends; restarted, it carries on."""
    walker, gyro = realistic_walker(robot)
    path = root / f"practice-{robot}-{n}.csv"

    def outcome(seed: int, strength: float, choice: int, knobs: np.ndarray) -> tuple[int, int, float]:
        run, snapshot, fall, command = at_alarm(walker, gyro, seed, strength)
        if snapshot is None:
            return -1, run.at, np.nan if fall is None else 0.0
        fell = recovery_outcome(run, snapshot, response(knobs), command, fall, [])["fall_row"]
        return snapshot[2], run.at, np.nan if fell is None else (fell - snapshot[2]) / CTRL_HZ

    for row in practise(outcome, PRACTICE_SEED[robot] + n * (SEARCH + CONFIRM), PRACTICE_FORCES[robot], saved(path, repair=True)):
        append_csv_row(path, row)


def found(robot: str, root: Path) -> dict[str, dict[str, Any]]:
    """Each finished practice's verdict and cost."""
    out = {}
    for n in range(PRACTICES):
        rows = saved(root / f"practice-{robot}-{n}.csv")
        assert len(rows) == SEARCH + CONFIRM, f"{robot} practice {n} is not finished"
        out[f"realistic_{n}"] = verdict(rows, PRACTICE_SEED[robot] + n * (SEARCH + CONFIRM)) | {
            "tries_with_no_alarm": int((rows[:, 3] < 0).sum()),
            "falls_in_practice": int((~np.isnan(rows[:, 5])).sum()),
        }
    return out


def choices(robot: str, root: Path) -> dict[str, tuple[Any, ...]]:
    """Every response tried on the test: the hand-written levers, Stage I's three and this stage's three."""
    stage_i = read_json(STAGE_I)[robot]["practices"]
    out = {name: lever for name, lever in STAGE_I_ROBOTS[robot][2].items() if name != "carry_on"}
    out |= {name: response([said["knobs"][k] for k in KNOBS]) for name, said in stage_i.items()}
    return out | {name: response([said["knobs"][k] for k in KNOBS]) for name, said in found(robot, root).items()}


def branches(walker: Walker, gyro: float, levers: dict[str, tuple[Any, ...]], case: tuple[int, float | None]) -> dict[str, Any]:
    """One run walked unchanged, then every choice branched from its gyro alarm: each choice's fall row (None: no fall)."""
    seed, strength = case
    run, snapshot, fall, command = at_alarm(walker, gyro, seed, strength)
    falls = {name: recovery_outcome(run, snapshot, lever, command, fall, [])["fall_row"] for name, lever in levers.items()}
    return {"seed": seed, "onset": run.at, "alarm": None if snapshot is None else snapshot[2], "falls": {"carry_on": fall} | falls}


def evaluate(robot: str, root: Path) -> None:
    """Every choice branched from the same gyro alarm on the fresh forced runs and the quiet runs."""
    walker, gyro = realistic_walker(robot)
    levers = choices(robot, root)
    first = TEST_SEED[robot]
    progress = Checkpoint(root / f"test-{robot}.checkpoint.json", {"choices": list(levers), "first_seed": first, "strength": TEST_STRENGTH[robot]})
    progress.collect("forced", [(s, TEST_STRENGTH[robot]) for s in range(first, first + TEST_N)], lambda case: branches(walker, gyro, levers, case))
    progress.collect("quiet", [(s, None) for s in range(first + 500, first + 500 + QUIET_N)], lambda case: branches(walker, gyro, levers, case))


def sweep(robot: str, root: Path) -> None:
    """The same choices at the other two screened force levels, 128 fresh runs each (secondary; added before any result)."""
    walker, gyro = realistic_walker(robot)
    levers = choices(robot, root)
    progress = Checkpoint(root / f"sweep-{robot}.checkpoint.json", {"choices": list(levers), "strengths": SWEEP[robot]})
    for i, strength in enumerate(SWEEP[robot]):
        first = SWEEP_SEED[robot] + 200 * i
        progress.collect(str(strength), [(s, strength) for s in range(first, first + SWEEP_N)], lambda case: branches(walker, gyro, levers, case))


def carry_over(robot: str, n: int, root: Path) -> None:
    """Stage L: Stage I's response n confirmed under realistic sensing, alternating with doing nothing; restarted, it carries on.

    Row: seed, force, 0 for the response or 1 for doing nothing, alarm row (-1: none), whether it fell."""
    walker, gyro = realistic_walker(robot)
    knobs = read_json(STAGE_I)[robot]["practices"][f"self_found_{n}"]["knobs"]
    lever = response([knobs[k] for k in KNOBS])
    first, path = CARRY_SEED[robot] + n * CONFIRM, root / f"carry-{robot}-{n}.csv"
    forces = np.random.default_rng([first, 3]).uniform(*PRACTICE_FORCES[robot], CONFIRM)
    for i in range(len(read_csv_rows(path, default_width=5, min_commas=4, repair=True)), CONFIRM):
        run, snapshot, fall, command = at_alarm(walker, gyro, first + i, float(forces[i]))
        if i % 2 == 0 and snapshot is not None:
            fall = recovery_outcome(run, snapshot, lever, command, fall, [])["fall_row"]
        append_csv_row(path, [first + i, forces[i], i % 2, -1 if snapshot is None else snapshot[2], int(fall is not None)])


def carried(robot: str, root: Path) -> dict[str, Any]:
    """Each carried-over response's confirmation: no falls of alarmed tries for it and for doing nothing, Fisher p, adoption, cost."""
    out = {}
    for n in range(PRACTICES):
        rows = read_csv_rows(root / f"carry-{robot}-{n}.csv", default_width=5, min_commas=4)
        assert len(rows) == CONFIRM, f"{robot} carry-over {n} is not finished"
        alarmed = rows[rows[:, 3] >= 0]
        counts = [[int(alarmed[(alarmed[:, 2] == arm), 4].sum()), int((alarmed[:, 2] == arm).sum())] for arm in (0, 1)]
        p = float(fisher_exact([[fell, tries - fell] for fell, tries in counts], alternative="less").pvalue)  # type: ignore[attr-defined]
        out[f"self_found_{n}"] = {
            "no_fall_of_tries": {"response": [counts[0][1] - counts[0][0], counts[0][1]], "do_nothing": [counts[1][1] - counts[1][0], counts[1][1]]},
            "fisher_p": p,
            "adopted": p < 0.05,
            "falls_spent": int(rows[:, 4].sum()),
        }
    return out


def tables(root: Path) -> dict[str, Any]:
    """The practices' verdicts and the paired test tables, from the saved runs."""
    out: dict[str, Any] = {}
    for robot in TEST_STRENGTH:
        rng = np.random.default_rng(0)
        own = found(robot, root)
        rows = read_json(root / f"test-{robot}.checkpoint.json")["rows"]
        fell = {name: np.array([r["falls"][name] is not None for r in rows["forced"]]) for name in rows["forced"][0]["falls"]}
        hand = [name for name in STAGE_I_ROBOTS[robot][2] if name not in ("carry_on", "dummy_0")]
        best = min(hand, key=lambda name: int(fell[name].sum()))  # picked with hindsight on these runs
        against = {ref: {name: compare(fell[name], fell[ref], rng) for name in fell if name != ref} for ref in ("carry_on", best, "self_found_0")}
        quiet = rows["quiet"]
        adopted = [name for name, said in own.items() if said["adopted"]]
        out[robot] = {
            "practices": own,
            "test": {
                "runs": len(rows["forced"]),
                "strength": TEST_STRENGTH[robot],
                "alarms": sum(r["alarm"] is not None for r in rows["forced"]),
                "falls": {name: int(f.sum()) for name, f in fell.items()},
                "best_hand_written": best,
                "against": against,
            },
            "quiet": {
                "runs": len(quiet),
                "alarms": sum(r["alarm"] is not None for r in quiet),
                "falls_caused": {name: sum(r["falls"][name] is not None and r["falls"]["carry_on"] is None for r in quiet) for name in quiet[0]["falls"]},
            },
            "success": len(adopted) >= 2 and all(against["carry_on"][n]["difference_in_fall_rate"] < 0 and against["carry_on"][n]["mcnemar_p"] < 0.05 for n in adopted),
            "beats_hand_written": bool(adopted) and all(int(fell[n].sum()) < int(fell[best].sum()) for n in adopted),
        }
        sweep_path = root / f"sweep-{robot}.checkpoint.json"
        if sweep_path.exists():
            out[robot]["sweep"] = {}
            for strength, sweep_rows in read_json(sweep_path)["rows"].items():
                f = {name: np.array([r["falls"][name] is not None for r in sweep_rows]) for name in sweep_rows[0]["falls"]}
                out[robot]["sweep"][strength] = {
                    "runs": len(sweep_rows),
                    "alarms": sum(r["alarm"] is not None for r in sweep_rows),
                    "falls": {name: int(v.sum()) for name, v in f.items()},
                    "against": {ref: {n: compare(f[n], f[ref], rng) for n in adopted} for ref in ("carry_on", best)},
                }
        if (root / f"carry-{robot}-{PRACTICES - 1}.csv").exists():
            out[robot]["carry_over"] = carried(robot, root)
    return out


def write_report(result: dict[str, Any]) -> None:
    """Write `report/realistic-search.md` from `results/realistic-search.json`."""
    lines = [
        "# Stage K: the search rerun under realistic sensing",
        "",
        "Stage I's search, box and adoption rule, unchanged, with estimated foot contact, the policy's full training sensor noise, 200 ms forces and the calibrated gyro trigger. Protocol fixed beforehand in [notes.md](notes.md#stage-k-the-search-under-realistic-sensing-realistic_searchpy-fixed-before-any-outcome-was-seen).",
        "",
        "## Practices",
        "",
        "| Practice | Finalist's knobs (forward, sideways, clock, torques, hold s, ease s) | Confirmation: finalist / do nothing (no fall of 250) | Fisher p | Adopted | Falls in 2,000 pushes |",
        "|---|---|---|---:|---|---:|",
    ]
    for robot, r in result.items():
        for name, said in r["practices"].items():
            c = said["no_fall_of_tries_in_confirmation"]
            knobs = ", ".join(f"{v:.2f}" for v in said["knobs"].values())
            lines.append(f"| {robot.upper()} {name} | {knobs} | {c['finalist'][0]} / {c['do_nothing'][0]} | {said['fisher_p']:.2g} | {'yes' if said['adopted'] else 'no'} | {said['falls_in_practice']} |")
    lines += ["", "## Test: falls on fresh forced runs, every choice from the same gyro alarm", ""]
    for robot, r in result.items():
        t, best = r["test"], r["test"]["best_hand_written"]
        lines += [
            f"**{robot.upper()}**, {t['runs']} runs at {t['strength']} m/s, gyro alarm on {t['alarms']}. Best hand-written (picked on these runs): `{best}`.",
            "",
            f"| Choice | Falls | vs carry on (prevented / caused, p) | vs `{best}` (p) | vs Stage I `self_found_0` (p) | Quiet falls caused |",
            "|---|---:|---|---|---|---:|",
        ]
        for name, falls in t["falls"].items():
            cells = []
            for ref in ("carry_on", best, "self_found_0"):
                c = t["against"][ref].get(name)
                cells.append("" if c is None else f"{c['falls_prevented']} / {c['falls_caused']}, p={c['mcnemar_p']:.2g}")
            lines.append(f"| `{name}` | {falls} | {' | '.join(cells)} | {r['quiet']['falls_caused'][name]} |")
        lines += ["", f"Success as fixed: **{'met' if r['success'] else 'not met'}**. Every adopted response has fewer falls than the best hand-written lever: **{'yes' if r['beats_hand_written'] else 'no'}**. Quiet runs: {r['quiet']['alarms']} alarms of {r['quiet']['runs']}.", ""]
    if all("sweep" in r for r in result.values()):
        lines += ["## Secondary: the other screened force levels (128 fresh runs each)", "", "Adopted Stage K responses against carry on and against the main test's best hand-written lever (prevented / caused, exact McNemar p).", ""]
        for robot, r in result.items():
            best = r["test"]["best_hand_written"]
            for strength, s in r["sweep"].items():
                falls = ", ".join(f"`{name}` {v}" for name, v in s["falls"].items())
                lines.append(f"- **{robot.upper()} at {strength} m/s** (alarm on {s['alarms']} of {s['runs']}): {falls}.")
                for name, c in s["against"]["carry_on"].items():
                    h = s["against"][best][name]
                    lines.append(f"  - `{name}`: vs carry on {c['falls_prevented']} / {c['falls_caused']}, p={c['mcnemar_p']:.2g}; vs `{best}` {h['falls_prevented']} / {h['falls_caused']}, p={h['mcnemar_p']:.2g}.")
        lines.append("")
    if all("carry_over" in r for r in result.values()):
        lines += [
            "## Stage L: carry Stage I's response over and only confirm it",
            "",
            "500 fresh realistic pushes per response, alternating with doing nothing; Stage I's adoption rule.",
            "",
            "| Response | No fall: response / do nothing | Fisher p | Adopted | Falls spent |",
            "|---|---|---:|---|---:|",
        ]
        for robot, r in result.items():
            for name, c in r["carry_over"].items():
                a, b = c["no_fall_of_tries"]["response"], c["no_fall_of_tries"]["do_nothing"]
                lines.append(f"| {robot.upper()} `{name}` | {a[0]}/{a[1]} / {b[0]}/{b[1]} | {c['fisher_p']:.2g} | {'yes' if c['adopted'] else 'no'} | {c['falls_spent']} |")
        lines.append("")
    lines += ["Reproduce: `python -m robot.realistic_search --run-dir <dir>`.", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def export_trials(root: Path) -> None:
    """Write `results/realistic-search-trials.csv`: one row per test, quiet or sweep run and choice, with the fall row (blank: no fall)."""
    lines = ["robot,cohort,force_m_s,seed,onset,alarm,choice,fall_row"]
    for robot, strength in TEST_STRENGTH.items():
        cohorts = read_json(root / f"test-{robot}.checkpoint.json")["rows"]
        cohorts = {"test": cohorts["forced"], "quiet": cohorts["quiet"]} | read_json(root / f"sweep-{robot}.checkpoint.json")["rows"]
        for cohort, rows in cohorts.items():
            force = {"test": strength, "quiet": ""}.get(cohort, cohort)
            for r in rows:
                for choice, fall in r["falls"].items():
                    lines.append(",".join(str("" if v is None else v) for v in (robot, "sweep" if cohort not in ("test", "quiet") else cohort, force, r["seed"], r["onset"], r["alarm"], choice, fall)))
    (RESULTS / "realistic-search-trials.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(root: Path, workers: int) -> None:
    """All six practices in parallel, then both tests and the force sweep, then the tables and the report."""
    with one_walker(root), ProcessPoolExecutor(max_workers=workers) as pool:
        for job in [pool.submit(practice, robot, n, root) for robot in TEST_STRENGTH for n in range(PRACTICES)]:
            job.result()
        for job in [pool.submit(part, robot, root) for part in (evaluate, sweep) for robot in TEST_STRENGTH]:
            job.result()
        for job in [pool.submit(carry_over, robot, n, root) for robot in TEST_STRENGTH for n in range(PRACTICES)]:
            job.result()
    result = tables(root)
    write_json(OUT_JSON, result)
    write_report(result)
    export_trials(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    require_run_directory(args.run_dir)
    run(args.run_dir, args.workers)
