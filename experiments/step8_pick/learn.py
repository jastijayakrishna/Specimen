"""The robot meets one new thing after another and works out by itself how to pick each. Does it get quicker at it?

For each thing: it tries its unchanged way; if that mostly works it changes nothing. Otherwise it searches the dial
settings, one try at a time, keeps its best find only if fresh tries prove it better than the unchanged way, and then
remembers how every setting went there, beside what the thing felt like. With memory on, it asks of each new thing
which remembered thing it is like, by its feel and by how its own tries have gone so far, tries first what worked
there, and stops searching when the things it resembles could not be helped. The proof never uses memory: a wrong
memory costs tries and cannot cause an adoption.

Tries come from the bank of experiments/step8_pick/things.py, so every learner meets the same recorded tries.

  python -m experiments.step8_pick.learn          # writes experiments/step8_pick/results/learned.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.special import betaln
from scipy.stats import fisher_exact

from experiments.step8_pick.things import DATA, DIALS, THINGS

OUT = Path(__file__).with_name("results") / "learned.json"
LOOKS = (4, 8, 12)              # tries of each way at which the proof is checked; the 5% is shared among the looks
ENOUGH = 3                      # of the first 4 unchanged tries: with this many successes nothing needs changing
SEARCH, FOUND = 40, 3           # most tries spent searching; a setting is the find once it has worked this often and more often than not
NEW_KIND = 1.0                  # how much "like nothing I remember" weighs beside the remembered things, before any try
HOPE, GIVE_UP, AT_LEAST = 0.2, 0.1, 3      # the search stops once the chance that some setting beats the unchanged way by HOPE is under GIVE_UP, after AT_LEAST tries
REPEATS = 100


def signature(q, torque, target) -> np.ndarray:
    """What one unchanged try felt like, from the robot's own readings: how wide the fingers stayed once closed (the thing's size),
    and how much the load on the shoulder and elbow rose while they held it (its weight, as far as the grip carried it)."""
    closing = np.flatnonzero(target[:, 7] < 0)
    if not len(closing):
        return np.zeros(2)
    start = closing[0]
    gap = q[start + 6:start + 14, 7:].sum(axis=1)
    load = np.abs(torque[start + 6:, [1, 3]] - torque[max(start - 5, 0):start + 1, [1, 3]].mean(axis=0))
    return np.array([np.median(gap) if len(gap) else 0.0, load.max() if len(load) else 0.0])


class Memory:
    """What the robot learned on earlier things: for each, what it felt like and how each setting went there (a Beta posterior per setting)."""

    def __init__(self):
        self.felt, self.a, self.b = [], [], []

    def add(self, felt, worked, tried):
        self.felt.append(felt), self.a.append(1 + worked), self.b.append(1 + tried - worked)

    def like(self, felt, worked, tried) -> np.ndarray:
        """The chance that this thing is like each remembered one and, last, like none of them: from how alike they felt and
        from how well each one's record fits this thing's tries so far."""
        none = NEW_KIND * np.exp(betaln(1 + worked, 1 + tried - worked).sum())
        if not self.felt:
            return np.ones(1)
        known, a, b = np.array(self.felt), np.array(self.a), np.array(self.b)
        feel = np.exp(-0.5 * (((known - felt) / (known.std(axis=0) + 1e-9)) ** 2).sum(axis=1))
        rate = a / (a + b)
        fit = np.exp((worked * np.log(rate) + (tried - worked) * np.log(1 - rate)).sum(axis=1))
        weight = np.append(feel * fit, none)
        return weight / weight.sum()

    def draw(self, felt, worked, tried, rng, n) -> np.ndarray:
        """[n, setting]: n guesses at each setting's chance of working on this thing, each from one thing it may be like, with this thing's own tries added."""
        kind = rng.choice(len(self.felt) + 1, size=n, p=self.like(felt, worked, tried))
        a, b = np.array(self.a + [np.ones(len(worked))])[kind], np.array(self.b + [np.ones(len(worked))])[kind]
        return rng.beta(a + worked, b + tried - worked)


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
        feel, find = felt[first].mean(axis=0), 0
        while not find and out["tries_search"] < SEARCH:
            draws = memory.draw(feel, worked, tried, rng, 30) if memory else rng.beta(1 + worked, 1 + tried - worked, size=(30, len(DIALS)))
            if out["tries_search"] >= AT_LEAST and np.mean(draws[:, 1:].max(axis=1) > draws[:, 0] + HOPE) < GIVE_UP:
                break                                                               # nothing it knows of is likely to help here
            draw = draws[0]
            draw[0] = -1                                                            # the unchanged way is not searched
            draw[tried >= ok.shape[1] - LOOKS[-1]] = -1                             # the bank must keep enough fresh tries of a setting for its proof
            d = int(draw.argmax())
            attempt(d)
            out["tries_search"] += 1
            if worked[d] >= FOUND and worked[d] > tried[d] / 2:
                find = d
        if find:
            new, old = [0, 0], [0, 0]                       # both ways afresh: the first tries made it search because they went badly, so they would flatter the find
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
