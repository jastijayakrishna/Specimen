"""Stage RT: do learned joint moves belong to the body, or to the walker they were learned on? Protocol in report/notes.md.

Three H1 walkers share one body: the shipped one, Stage Q2's PPO-retrained one and Stage Q's evolution-strategies-retrained one.
Moves learned on each (Stage P on the shipped walker, Stage Q3 on the PPO one, and here on the ES one) are tried, unchanged, on all three.

    python -m robot.recovery.reflex_transfer --workers 16
"""

import argparse
from typing import Any

import numpy as np

from robot.checkpoint import Checkpoint, read_json, write_json, write_trials
from robot.core import TEST_STRENGTH, Walker, arms, network, realistic_walker
from robot.paths import DATA, RESULTS
from robot.recovery.baselines import actor, retrain, whole
from robot.recovery.new_moves import OUT as STAGE_P
from robot.recovery.new_moves import train, unpack
from robot.recovery.ppo import OUT as STAGE_Q2
from robot.recovery.ppo import es_delta
from robot.recovery.ppo_moves import OUT as STAGE_Q3
from robot.recovery.selector import menu
from robot.stats import compare

ROOT, OUT, TRIALS = DATA / "reflex_transfer", RESULTS / "reflex-transfer.json", RESULTS / "reflex-transfer-trials.json.gz"
PRACTICE_SEED, TEST_N = 2_100_000, 1_024
TEST_SEED = {"shipped": 2_110_000, "ppo": 2_120_000, "es": 2_130_000}
LEARNED_ON = {"stage_p": "shipped", "stage_q3": "ppo", "stage_rt": "es"}
ALPHA = 0.05 / 6                                        # the six moves-on-another-walker comparisons


def walker_of(name: str) -> tuple[Walker, float]:
    """One of the three H1 walkers, with the gyro threshold its own 60 quiet walks gave (Stage Q2)."""
    walker, gyro = realistic_walker("h1")
    if name != "shipped":
        retrain(walker, [p.detach().clone() for p in actor(walker)], np.array(read_json(STAGE_Q2)["training"]["delta"] if name == "ppo" else es_delta()))
        gyro = read_json(STAGE_Q2)["quiet_walking"][name]["gyro"]
    return walker, gyro


def es_walker() -> tuple[Walker, float]:
    return walker_of("es")


worker: dict[str, Any] = {}


def test_case(task: tuple[str, int, dict[str, list[float]]]) -> dict[str, Any]:
    name, seed, thetas = task
    if worker.get("name") != name:
        walker, gyro = walker_of(name)
        worker.update(name=name, walker=walker, gyro=gyro, base=menu("h1")["realistic_0"],
                      moves={"knob": None} | {k: network(unpack(np.array(t), "h1"), walker) for k, t in thetas.items()})
    w, strength = worker["walker"], TEST_STRENGTH["h1"]
    row = arms(w, worker["gyro"], seed, strength, worker["base"], worker["moves"])
    return row if row["alarm"] is not None else row | dict.fromkeys(worker["moves"], whole(w, np.inf, worker["base"], seed, strength)[0])


def tested(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Each walker: falls under each set of moves, each set against the knob response, and the share of the native moves' gain kept."""
    out: dict[str, Any] = {}
    for name, cohort in rows.items():
        fell = {k: np.array([r[k] for r in cohort]) for k in ("knob", *LEARNED_ON)}
        native = next(k for k, v in LEARNED_ON.items() if v == name)
        cells = {}
        for moves in LEARNED_ON:
            c = compare(fell[moves], fell["knob"], np.random.default_rng(0))
            gain, native_gain = fell["knob"].sum() - fell[moves].sum(), fell["knob"].sum() - fell[native].sum()
            cells[moves] = c | {"falls": int(fell[moves].sum()), "native": moves == native, "share_of_native_gain": round(float(gain / native_gain), 3) if native_gain > 0 else None,
                                "met": moves == native or (c["difference_in_fall_rate"] < 0 and c["mcnemar_p"] < ALPHA)}
        out[name] = {"pushes": len(cohort), "alarmed": sum(r["alarm"] is not None for r in cohort), "knob_falls": int(fell["knob"].sum()), "moves": cells}
    transfers = [c["met"] for w in out.values() for c in w["moves"].values() if not c["native"]]
    return {"walkers": out, "transfers_met": f"{sum(transfers)} of {len(transfers)}", "success": all(transfers)}


def run(workers: int) -> None:
    trained = train("h1", workers, PRACTICE_SEED, es_walker)
    thetas = {"stage_p": read_json(STAGE_P)["h1"]["theta"], "stage_q3": read_json(STAGE_Q3)["theta"], "stage_rt": trained["theta"]}
    rows = {}
    for name, start in TEST_SEED.items():
        progress = Checkpoint(ROOT / f"test-{name}.json", {"seeds": [start, TEST_N], "theta": trained["theta"]})
        rows[name] = progress.collect_in("rows", [(name, s, thetas) for s in range(start, start + TEST_N)], test_case, workers)
    result = tested(rows)
    write_json(OUT, {"training": {k: v for k, v in trained.items() if k != "theta"}, "theta": trained["theta"]} | result)
    write_trials(TRIALS, rows)
    print({k: (v["knob_falls"], {m: (c["falls"], c["met"]) for m, c in v["moves"].items()}) for k, v in result["walkers"].items()}, result["success"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
