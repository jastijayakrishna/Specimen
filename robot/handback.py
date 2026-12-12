"""Stage T: is the walker's memory why the per-push choice's recoveries fall after they hand control back?

Protocol in report/notes.md. On fresh H1 pushes under realistic sensing, Stage N2's selector picks a recovery at the gyro alarm.
From that state the recovery runs three ways, identical until it hands control back: as deployed; with the walker's LSTM memory
replaced at hand-back by a shadow copy's that read the run's own command throughout instead of the recovery's (memory); and with
that copy also reading the gait clock at its normal pace, which the walker then takes over too (memory and clock).

    python -m robot.handback --workers 10
"""

import argparse
import copy
import gzip
import json
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from typing import Any

import numpy as np
import torch

from robot.checkpoint import Checkpoint, write_json
from robot.core import HORIZON, Alarm, build_episode, realistic_walker, steps, to_alarm
from robot.paths import DATA, RESULTS
from robot.realistic_search import TEST_STRENGTH
from robot.selector import menu, sense, stage_n2_policy
from robot.stats import compare
from robot.walker import DECIMATION, PERIOD, SIM_DT, config, fallen

ROOT, OUT, TRIALS = DATA / "handback", RESULTS / "handback.json", RESULTS / "handback-trials.json.gz"
TEST_SEED, TEST_N, CHUNK = 874_000, 2048, 50
ARMS = ("deployed", "memory", "memory_and_clock")
ALPHA = 0.05 / 2
COMMAND, CMD_SCALE = slice(6, 9), np.array(config("g1")["cmd_scale"], np.float32)    # the command's place and scale in the observation


def handback(choice: tuple[Any, ...]) -> int:
    """The row after the alarm, counted from 0, from which the walker is back in control: core.steps lets go there."""
    hold, *ease = choice[4:]
    return hold + ease[0] - 1 if ease else hold


def outcome(alarm: Alarm, choice: tuple[Any, ...], arm: str, shadow: Any) -> int | None:
    """The fall row under the recovery from the alarm (None: upright at the end), with the arm's memory change at hand-back."""
    run = alarm.run
    run.load(alarm.state)
    walker, back = run.walker, handback(choice)
    shadow.hidden_state.copy_(walker.policy.hidden_state)
    shadow.cell_state.copy_(walker.policy.cell_state)
    clock = walker.clock
    for k, row in enumerate(steps(run, choice, alarm.felt, alarm.command, HORIZON - run.row, observe=False)):
        if fallen(row["height"], row["tilt"], walker.fall_height):
            return alarm.row + 1 + k
        if arm == "deployed" or k >= back:
            continue
        clock += DECIMATION
        obs = walker.obs.copy()
        obs[COMMAND] = alarm.command * CMD_SCALE
        if arm == "memory_and_clock":
            phase = 2 * np.pi * (clock * SIM_DT % PERIOD / PERIOD)
            obs[-2:] = np.sin(phase), np.cos(phase)
        with torch.no_grad():
            shadow(torch.from_numpy(obs)[None])
        if k == back - 1:
            walker.policy.hidden_state.copy_(shadow.hidden_state)
            walker.policy.cell_state.copy_(shadow.cell_state)
            if arm == "memory_and_clock":
                walker.clock = clock
    return None


@cache
def chooser() -> Any:
    return stage_n2_policy()


def record(start: int) -> list[dict[str, Any]]:
    walker, gyro = realistic_walker("h1")
    levers, shadow = menu("h1"), copy.deepcopy(walker.policy)
    names, choose = list(levers), chooser()
    todo = list(range(TEST_SEED + start, TEST_SEED + min(start + CHUNK, TEST_N)))

    def one(seed: int) -> dict[str, Any]:
        recent: deque = deque(maxlen=6)
        alarm, fall = to_alarm(build_episode(walker, seed, TEST_STRENGTH["h1"], True), gyro, see=recent.append)
        if alarm is None:
            return {"seed": seed, "alarm": None, "falls": dict.fromkeys(ARMS, fall)}
        pick = names[int(choose(sense(recent, alarm.command, walker)[None])[0])]
        falls = {arm: outcome(alarm, levers[pick], arm, shadow) for arm in ARMS}
        return {"seed": seed, "alarm": alarm.row, "pick": pick, "handback": alarm.row + 1 + handback(levers[pick]), "falls": falls}

    return Checkpoint(ROOT / f"test-{start}.json", {"gyro": gyro, "seeds": todo}).collect("rows", todo, one)


def tables(rows: list[dict[str, Any]]) -> dict[str, Any]:
    alarmed = [r for r in rows if r["alarm"] is not None]
    fell = {a: np.array([r["falls"][a] is not None for r in rows]) for a in ARMS}
    rng = np.random.default_rng(0)
    tests = {a: compare(fell[a], fell["deployed"], rng) for a in ARMS[1:]}

    def before(r: dict[str, Any], arm: str) -> int | None:
        f = r["falls"][arm]
        return f if f is not None and f < r["handback"] else None

    return {
        "pushes": len(rows),
        "alarmed": len(alarmed),
        "picks": dict(Counter(r["pick"] for r in alarmed).most_common()),
        "falls": {a: int(f.sum()) for a, f in fell.items()},
        "falls_after_handback": {a: sum(r["falls"][a] is not None and r["falls"][a] >= r["handback"] for r in alarmed) for a in ARMS},
        "arms_agree_before_handback": all(len({before(r, a) for a in ARMS}) == 1 for r in alarmed),
        **{f"{a}_vs_deployed": t for a, t in tests.items()},
        "verdicts": {a: t["difference_in_fall_rate"] < 0 and t["mcnemar_p"] < ALPHA for a, t in tests.items()},
    }


def run(workers: int) -> None:
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for chunk in pool.map(record, range(0, TEST_N, CHUNK)) for r in chunk]
    TRIALS.write_bytes(gzip.compress(json.dumps({"rows": rows}).encode(), mtime=0))
    result = tables(rows)
    write_json(OUT, result)
    print(result["falls"], result["falls_after_handback"], result["verdicts"], result["arms_agree_before_handback"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
