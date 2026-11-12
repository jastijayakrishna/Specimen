"""The robot meets one new thing after another and works out by itself how to pick each. Does it get quicker at it?

For each thing: it tries its unchanged way; if that mostly works it changes nothing. Otherwise it searches the dial
settings, one try at a time, keeps its best find only if fresh tries prove it better than the unchanged way, and then
remembers what it learned beside what the thing felt like. With memory on, what worked on things that felt alike is
tried first on the next thing. The proof never uses memory: a wrong memory costs tries and cannot cause an adoption.

Tries come from the bank of experiments/step8_pick/things.py, so every learner meets the same recorded tries.

  python -m experiments.step8_pick.learn          # writes experiments/step8_pick/results/learned.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

from experiments.step8_pick.things import DATA, DIALS, THINGS

OUT = Path(__file__).with_name("results") / "learned.json"
LOOKS = (5, 10, 15)             # tries of each way at which the proof is checked; the 5% is shared among the looks
ENOUGH = 4                      # of the first 5 unchanged tries: with this many successes nothing needs changing
SEARCH, FOUND = 40, 3           # most tries spent searching; a setting is the find once it has worked this often and more often than not
PRIOR = 3.0                     # memory counts as at most this many tries of a setting, so a few real tries outweigh it
REPEATS = 300


def signature(q, torque, target) -> np.ndarray:
    """What one unchanged try felt like, from the robot's own readings: how wide the fingers stopped, how much the arm's torques
    rose after closing, how far the fingers closed in the end, and how long the try took."""
    closing = np.flatnonzero(target[:, 7] < 0)
    if not len(closing):
        return np.array([q[-1, 7:].sum(), 0.0, q[-1, 7:].sum(), len(q)])
    start = closing[0]
    held = q[min(start + 10, len(q) - 1), 7:].sum()
    return np.array([held, np.abs(torque[start:] - torque[start]).max(), q[-1, 7:].sum(), len(q)])


class Memory:
    """What the robot learned on earlier things: for each, what it felt like and how often each setting worked there."""

    def __init__(self):
        self.felt, self.worked, self.tried = [], [], []

    def add(self, felt, worked, tried):
        self.felt.append(felt), self.worked.append(worked), self.tried.append(tried)

    def prior(self, felt) -> tuple:
        """Beta parameters per setting for a thing that feels like `felt`: things that felt alike count most, PRIOR tries at most in all."""
        flat = np.ones(len(DIALS))
        if not self.felt:
            return flat, flat.copy()
        known = np.array(self.felt)
        gap = (known - felt) / (known.std(axis=0) + 1e-9)
        weight = np.exp(-0.5 * (gap ** 2).sum(axis=1))
        worked, tried = weight @ np.array(self.worked), weight @ np.array(self.tried)
        rate, trust = (worked + 1) / (tried + 2), PRIOR * tried / (tried + 1)        # little evidence nearby: little trust
        return 1 + trust * rate, 1 + trust * (1 - rate)


def proven(new, old) -> bool:
    """Do these fresh tries of the new way (successes, tries) beat those of the old at this look? One-sided exact test, 5% shared among the looks."""
    table = [[new[0], new[1] - new[0]], [old[0], old[1] - old[0]]]
    return fisher_exact(table, alternative="greater")[1] < 0.05 / len(LOOKS)


def meet(ok, felt, rng, memory=None) -> dict:
    """One new thing. ok[setting, try]: the recorded tries, used in a random order and never twice. felt[try]: the unchanged tries' signatures."""
    order = [list(rng.permutation(ok.shape[1])) for _ in DIALS]
    worked, tried = np.zeros(len(DIALS)), np.zeros(len(DIALS))

    def attempt(d) -> bool:
        result = bool(ok[d, order[d].pop()])
        worked[d] += result
        tried[d] += 1
        return result
    first = [order[0][-1 - n] for n in range(LOOKS[0])]
    for _ in range(LOOKS[0]):
        attempt(0)
    out = {"tries_unchanged": LOOKS[0], "tries_search": 0, "tries_proof": 0, "adopted": 0}
    if worked[0] < ENOUGH:
        a, b = memory.prior(felt[first].mean(axis=0)) if memory else (np.ones(len(DIALS)), np.ones(len(DIALS)))
        find = 0
        while not find and out["tries_search"] < SEARCH:
            draw = rng.beta(a + worked, b + tried - worked)
            draw[0] = -1                                                            # the unchanged way is not searched
            draw[tried >= ok.shape[1] - LOOKS[-1]] = -1                             # the bank must keep enough fresh tries of a setting for its proof
            d = int(draw.argmax())
            attempt(d)
            out["tries_search"] += 1
            if worked[d] >= FOUND and worked[d] > tried[d] / 2:
                find = d
        if find:
            new, old = [0, 0], [int(worked[0]), int(tried[0])]
            for look in LOOKS:
                while new[1] < look:
                    new[0] += bool(ok[find, order[find].pop()])
                    new[1] += 1
                    out["tries_proof"] += 1
                while old[1] < look:
                    old[0] += attempt(0)
                    old[1] += 1
                    out["tries_proof"] += 1
                if proven(new, old):
                    out["adopted"] = find
                    break
            worked[find] += new[0]
            tried[find] += new[1]
    if memory is not None:
        memory.add(felt[first].mean(axis=0), worked.copy(), tried.copy())
    return out | {"tries": out["tries_unchanged"] + out["tries_search"] + out["tries_proof"]}


def bank() -> tuple:
    """ok[thing, setting, try] and felt[thing, try, 4] of the unchanged tries, from the recorded bank."""
    files = [np.load(DATA / f"thing_{t}.npz") for t in range(THINGS)]
    tries = files[0]["ok"].shape[1]
    felt = np.array([[signature(f[f"q_0_{n}"], f[f"torque_0_{n}"], f[f"target_0_{n}"]) for n in range(tries)] for f in files])
    return np.array([f["ok"] for f in files]), felt, np.array([f["thing"] for f in files])


def sequence(ok, felt, rng, remember, wrong=False) -> list:
    """Every thing once, in a random order. wrong: the memory is filled first with other things' lessons under shuffled signatures."""
    memory = Memory() if remember else None
    if wrong:
        for t in rng.permutation(len(ok)):
            memory.add(felt[rng.integers(len(ok))].mean(axis=0), ok[t].sum(axis=1).astype(float), np.full(len(DIALS), float(ok.shape[2])))
    out = []
    for position, t in enumerate(rng.permutation(len(ok))):
        rate = ok[t].mean(axis=1)
        m = meet(ok[t], felt[t], rng, memory)
        out.append(m | {"position": position, "thing": int(t), "rate_unchanged": float(rate[0]), "rate_after": float(rate[m["adopted"]]), "rate_best": float(rate.max())})
    return out


def table(ok, felt) -> dict:
    out = {}
    for name, kwargs in (("no_memory", {"remember": False}), ("memory", {"remember": True}), ("wrong_memory", {"remember": True, "wrong": True})):
        rng = np.random.default_rng(0)
        runs = [sequence(ok, felt, rng, **kwargs) for _ in range(REPEATS)]
        hard = [[m for m in run if m["rate_unchanged"] < 0.7] for run in runs]
        fifths = np.array_split(np.arange(len(ok)), 5)
        out[name] = {
            "tries_per_hard_thing_by_fifth_of_the_sequence": [float(np.mean([m["tries"] for run in hard for m in run if m["position"] in part])) for part in fifths],
            "search_tries_per_hard_thing_by_fifth": [float(np.mean([m["tries_search"] for run in hard for m in run if m["position"] in part])) for part in fifths],
            "success_after_by_fifth": [float(np.mean([m["rate_after"] for run in runs for m in run if m["position"] in part])) for part in fifths],
            "hard_things_with_an_adoption": float(np.mean([m["adopted"] > 0 for run in hard for m in run])),
            "adoptions_no_better_than_unchanged": float(np.mean([m["adopted"] > 0 and m["rate_after"] <= m["rate_unchanged"] for run in runs for m in run])),
            "tries_per_thing": float(np.mean([m["tries"] for run in runs for m in run]))}
    rate = ok.mean(axis=2)
    return out | {"things": len(ok), "hard_things": int((rate[:, 0] < 0.7).sum()), "success_unchanged": float(rate[:, 0].mean()),
                  "success_one_best_setting_for_all": float(rate.mean(axis=0).max()), "the_one_best_setting": list(DIALS[int(rate.mean(axis=0).argmax())]),
                  "success_best_setting_per_thing": float(rate.max(axis=1).mean())}


if __name__ == "__main__":
    ok, felt, _ = bank()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(table(ok, felt), indent=1))
    print(OUT.read_text())
