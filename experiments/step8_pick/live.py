"""Fourth version: the robot meets new things live, searches a box of motions, and remembers with neural networks. See NOTES.md.

Every try is a fresh simulator run that the learner chooses at that moment. For each new thing: 4 tries of the unchanged
way; if they mostly work it changes nothing; if not, 4 more, and only a thing that stays bad is searched on. It searches the motions of experiments/step8_pick/motion.py with a
small evolving bandit, proves its find on up to 24 fresh tries of each way (learn.proven), and adopts only a proven
find. Its memory is five small networks, retrained after every thing on all of its own tries so far, that say from what a
thing felt like and a motion's knobs the chance that the motion picks it. With memory the search starts from the motions
the networks rate best and stops when they see no hope. The proof never uses the memory.
The third version (code at commit 9ac5594; data/pick/live, results/live.json) confirmed nothing before searching, proved
on 12 tries a way, and met things of the bank's family.

  python -m experiments.step8_pick.live memory 0     # one sequence per process: arm (none, memory, wrong) and number (0 to 2); started again, it carries on
  python -m experiments.step8_pick.live baseline     # the unchanged way, and the bank's one best setting, on every thing's measuring starts
  python -m experiments.step8_pick.live              # writes experiments/step8_pick/results/live5.json
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import betaln
from scipy.stats import beta, binomtest

from catch.score import bootstrap_ci
from catch.world import seed
from experiments.step2_recover.run import setup
from experiments.step3_learn.learner import COPIES, EDGE, STEPS
from experiments.step8_pick import things as bank
from experiments.step8_pick.learn import AT_LEAST, ENOUGH, FOUND, GIVE_UP, HOPE, LOOKS, NEW_KIND, SEARCH, proven
from experiments.step8_pick.learn import OUT as BANK_RESULT
from experiments.step8_pick.motion import NEUTRAL, Light, Motion, tried
from experiments.step8_pick.things import HALF, JOB, Thing

OUT, DATA = Path(__file__).with_name("results") / "live5.json", Path("data/pick/live5")      # the fourth version's run: live4, with 3 sequences from 30,000
ARMS = ("none", "memory", "wrong")
THINGS, SEQUENCES, FIRST = 120, 2, 67_000              # things, each met once in every sequence; sequences per arm; seed indices start after FIRST
MASS, FRICTION = (3.0, 20.0), (0.08, 0.4)               # x mass and x friction, on a log scale: the heavy and slippery side of the bank's family, where the unchanged way fails
CONFIRM, PROOF = 4, (8, 16, 24)                         # searched on only if at most CONFIRM of 8 unchanged tries worked; tries of each way at the proof's three looks
SLOTS, MEASURE = 2 * LOOKS[0] + SEARCH + 2 * PROOF[-1], 12      # the most learning tries one meeting can take; tries that measure a way on a thing
CANDIDATES, GENERATION, STEP = 8, 8, 0.15               # motions in play; tries between two changes of them; a changed copy's step, as a share of each knob's range
POOL, FRESH = 256, 2                                    # random motions the networks rate for a thing; starting candidates that are not the networks' choice


def things() -> np.ndarray:
    """[thing, 3]: mass factor, friction factor, half side of every live thing, drawn from the bank's family with a seed of their own."""
    rng = np.random.default_rng(seed("live", JOB, FIRST))
    return np.stack([np.exp(rng.uniform(*np.log(MASS), THINGS)), np.exp(rng.uniform(*np.log(FRICTION), THINGS)), rng.uniform(*HALF, THINGS)], axis=1)


def seed_index(k, t, n) -> int:
    """The seed index of try n of thing t in sequence k, the same in every arm. Tries from SLOTS on measure, on starts that are the thing's own in every sequence."""
    return FIRST + 1 + ((k * THINGS + t) * SLOTS + n if n < SLOTS else SEQUENCES * THINGS * SLOTS + t * MEASURE + n - SLOTS)


def search(attempt, rng, start, hope=None) -> tuple:
    """The search for a motion that picks a thing, one try at a time. attempt(point): did a fresh try of that motion work.

    Each try goes to the candidate with the highest draw from its Beta posterior (flat prior). After every GENERATION tries
    the half with the lower posterior means goes (on a tie the earlier candidate stays) and each of the others adds a copy
    of itself with every knob moved by a random step. The find is the first candidate to have worked FOUND times and more
    often than not. Without one the search ends after SEARCH tries, or after AT_LEAST when hope(points, worked, tried), the
    chance that anything helps here, is under GIVE_UP. Returns the find or None, and every try's (point, ok)."""
    points, alive, worked, tried, tries = np.array(start), np.arange(len(start)), np.zeros(len(start)), np.zeros(len(start)), []
    while len(tries) < SEARCH and not (hope and len(tries) >= AT_LEAST and hope(points, worked, tried) < GIVE_UP):
        if tries and len(tries) % GENERATION == 0:
            keep = alive[np.argsort(-(1 + worked[alive]) / (2 + tried[alive]), kind="stable")[:len(alive) // 2]]
            alive = np.concatenate([keep, len(points) + np.arange(len(keep))])
            points = np.vstack([points, np.clip(points[keep] + STEP * rng.normal(size=(len(keep), points.shape[1])), 0, 1)])
            worked, tried = (np.concatenate([count, np.zeros(len(keep))]) for count in (worked, tried))
        c = alive[np.argmax(rng.beta(1 + worked[alive], 1 + tried[alive] - worked[alive]))]
        ok = attempt(points[c])
        worked[c] += ok
        tried[c] += 1
        tries.append((points[c], ok))
        if worked[c] >= FOUND and worked[c] > tried[c] / 2:
            return points[c], tries
    return None, tries


def networks(x, ok):
    """COPIES small networks that learn from rows x whether ok. Step 3's Ensemble (32 hidden units, each copy on its own resample
    of the rows, inputs scaled and held within EDGE standard deviations), trained side by side so that training after every
    thing stays quick. Returns the function from rows to each copy's chance of ok: [copy, row]."""
    torch.set_num_threads(1)                                # the same numbers on every run: a sequence that is started again must train the same networks
    torch.manual_seed(0)
    x, ok = np.asarray(x, dtype=np.float32), torch.as_tensor(np.asarray(ok, dtype=np.float32))
    mean, scale = x.mean(axis=0), x.std(axis=0) + 1e-6
    weights = [(torch.randn(COPIES, *shape) / shape[0] ** 0.5).requires_grad_() for shape in ((x.shape[1], 32), (32, 1))]
    shifts = [torch.zeros(COPIES, 1, width, requires_grad=True) for width in (32, 1)]

    def said(x):
        x = torch.as_tensor(np.clip((np.asarray(x, dtype=np.float32) - mean) / scale, -EDGE, EDGE))
        return (torch.relu(x @ weights[0] + shifts[0]) @ weights[1] + shifts[1])[..., 0]
    rows, opt = torch.randint(len(x), (COPIES, len(x))), torch.optim.Adam(weights + shifts, lr=1e-2, weight_decay=1e-3)
    for _ in range(STEPS):
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(said(x[rows]), ok[rows], reduction="none").mean(axis=1).sum().backward()
        opt.step()
    return lambda x: torch.sigmoid(said(x)).detach().numpy()


class Memory:
    """What the robot learned on earlier things, as networks: from what a thing felt like and a motion's knobs, each of COPIES
    networks says the chance that the motion picks it. wrong: every thing's tries are filed under another thing's feel."""

    def __init__(self, wrong=False):
        self.wrong, self.feel, self.tries, self.net = wrong, [], [], None

    def add(self, feel, tries, rng):
        """One more thing: what it felt like and every try on it, (point, ok). New networks are then trained on all tries so far."""
        self.feel.append(feel)
        self.tries.append(tries)
        filed = np.array(self.feel)
        if self.wrong:
            order = rng.permutation(len(filed))
            filed[order] = filed[np.roll(order, 1)]
        self.x = np.array([[*felt, *point] for felt, tries in zip(filed, self.tries) for point, _ in tries])
        self.net = networks(self.x, [ok for tries in self.tries for _, ok in tries])

    def chances(self, feel, points) -> np.ndarray:
        """[network, point]: each network's chance that each motion picks a thing that feels like this."""
        return self.net(np.hstack([np.tile(feel, (len(points), 1)), points]))

    def start(self, feel, pool, rng) -> np.ndarray:
        """The first candidates for a thing: for each place but FRESH, the motion of the pool that one network, drawn at random,
        rates best among those not yet taken; then the pool's first FRESH as they come."""
        rated, chosen = self.chances(feel, pool), list(range(FRESH))
        while len(chosen) < CANDIDATES:
            rating = rated[rng.integers(COPIES)].copy()
            rating[chosen] = -1
            chosen.append(int(rating.argmax()))
        return pool[chosen[FRESH:] + chosen[:FRESH]]

    def hope(self, feel, old, pool, points, worked, tried) -> float:
        """The chance that some motion picks this thing better by HOPE than the unchanged way, whose tries so far are old = [successes, tries].

        Each network answers by its chance for the motion the other networks rate best (the one it rates best itself is mostly
        its own luck), and counts by how well it foretold the search's tries so far. Beside them stands "like nothing I
        remember", which always hopes and counts as in learn.Memory.like: it gains on the networks when a try goes against
        what they said."""
        said = np.clip(self.chances(feel, np.vstack([pool, points])), 1e-6, 1 - 1e-6)
        best = said[np.arange(COPIES), (said.sum(axis=0) - said).argmax(axis=1)]
        fit = np.exp((worked * np.log(said[:, len(pool):]) + (tried - worked) * np.log(1 - said[:, len(pool):])).sum(axis=1)) / COPIES
        none = NEW_KIND * np.exp(betaln(1 + worked, 1 + tried - worked).sum())
        return float((fit @ beta.cdf(best - HOPE, 1 + old[0], 1 + old[1] - old[0]) + none) / (fit.sum() + none))


def meet(attempt, rng, memory=None) -> tuple:
    """One new thing. attempt(point or None): one fresh try of a motion, or of the unchanged way: did it work, and what it felt like.
    Returns the meeting's record, and what the memory gets: the thing's feel and every try, the unchanged ones as the neutral motion."""
    first = [attempt(None) for _ in range(LOOKS[0])]
    out = {"unchanged_ok": sum(ok for ok, _ in first), "hard": False, "tries_search": 0, "tries_proof": 0, "adopted": None}
    if out["unchanged_ok"] < ENOUGH:                        # as many again, to tell a hard thing from bad luck
        first += [attempt(None) for _ in range(LOOKS[0])]
    feel, old = np.mean([felt for _, felt in first], axis=0), [sum(ok for ok, _ in first), len(first)]
    tries, out["hard"] = [(NEUTRAL, ok) for ok, _ in first], len(first) > LOOKS[0] and old[0] <= CONFIRM
    if out["hard"]:
        pool, knows = rng.random((POOL, len(NEUTRAL))), memory is not None and memory.net is not None
        find, searched = search(lambda point: attempt(point)[0], rng, memory.start(feel, pool, rng) if knows else pool[:CANDIDATES],
                                (lambda *counts: memory.hope(feel, old, pool, *counts)) if knows else None)
        tries, out["tries_search"] = tries + searched, len(searched)
        if find is not None:
            new, old = [0, 0], [0, 0]                       # both ways afresh: the first tries made it search because they went badly, so they would flatter the find
            for look in PROOF:
                for way, point in ((new, find), (old, None)):
                    while way[1] < look:
                        ok = attempt(point)[0]
                        way[0] += ok
                        way[1] += 1
                        tries.append((NEUTRAL if point is None else find, ok))
                if proven(new, old):
                    out["adopted"] = find.tolist()
                    break
            out["tries_proof"] = len(tries) - len(first) - len(searched)
    return out | {"tries": len(tries)}, feel, tries


def sequence(try_, count, k, arm) -> list:
    """Things 0 to count - 1, each met once, in the k-th random order, which is the same in every arm. try_(t, n, point): try
    number n of thing t. An adopted motion is then measured on MEASURE further tries, which teach nothing."""
    memory, out = None if arm == "none" else Memory(arm == "wrong"), []
    for position, t in enumerate(np.random.default_rng(k).permutation(count).tolist()):
        n, rng = itertools.count(), np.random.default_rng([k, t])
        m, feel, tries = meet(lambda point: try_(t, next(n), point), rng, memory)
        if memory is not None:
            memory.add(feel, tries, rng)
        out.append(m | {"position": position, "thing": t, "measured": m["adopted"] and [try_(t, SLOTS + j, np.array(m["adopted"]))[0] for j in range(MEASURE)]})
        print(f"{arm} {k}: {position} thing {t}: {out[-1]['unchanged_ok']} of 4, search {m['tries_search']}, proof {m['tries_proof']}, adopted {m['adopted'] is not None}", flush=True)
    return out


class Saved:
    """Tries that are each written to `path` as they end: thing, number, ok, the feel, the motion (nan: the unchanged way).
    Asked for a try that is saved, it gives the saved outcome, so a sequence that was stopped carries on as if it had not been."""

    def __init__(self, path, run):
        self.path, self.run = path, run
        self.done = {(int(row[0]), int(row[1])): row for row in (np.loadtxt(path, delimiter=",", ndmin=2) if path.exists() else [])}

    def __call__(self, t, n, point):
        asked = NEUTRAL * np.nan if point is None else point
        if (t, n) not in self.done:
            ok, felt = self.run(t, n, point)
            self.done[t, n] = np.array([t, n, ok, *felt, *asked], dtype=float)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as file:
                file.write(",".join(map(repr, self.done[t, n].tolist())) + "\n")
        row = self.done[t, n]                               # the saved numbers also on the first asking: a feel read back must equal the feel first used
        assert np.array_equal(row[5:], asked, equal_nan=True),f"try {n} of thing {t} was saved with another motion: {self.path} is not this sequence"
        return bool(row[2]), row[3:5]


class Sim:
    """Fresh tries on the simulator for sequence k. dials: the setting of things.Thing that stands for the unchanged way."""

    def __init__(self, k, dials=bank.DIALS[0]):
        self.k, self.dials, self.things, self.env = k, dials, things(), None

    def __call__(self, t, n, point):
        if self.env is None:                                # the simulator is started by the first try that is not saved
            self.env, _, self.policy = setup(JOB)
            self.rec = Light(self.env)
        way = Thing(self.policy, self.env, self.things[t], self.dials) if point is None else Motion(self.policy, self.env, self.things[t], point)
        return tried(self.env, self.rec, way, seed("live", JOB, seed_index(self.k, t, n)))


def bank_setting():
    """The one setting that was best over all things of the second bank, if its result is there and is not the unchanged way."""
    if BANK_RESULT.exists():
        result = json.loads(BANK_RESULT.read_text())
        if result["things"] == bank.THINGS and tuple(result["the_one_best_setting"]) in bank.DIALS[1:]:
            return tuple(result["the_one_best_setting"])


def measured(name, dials=bank.DIALS[0]) -> np.ndarray:
    """[thing, try]: did a setting of things.Thing pick each live thing on its measuring starts. Tried on the simulator where not yet saved."""
    try_ = Saved(DATA / f"{name}.csv", Sim(0, dials))
    return np.array([[try_(t, SLOTS + j, None)[0] for j in range(MEASURE)] for t in range(THINGS)])


def table(runs, unchanged) -> dict:
    """runs[arm][sequence]: the meetings' records. unchanged[thing, try]: the unchanged way on each thing's measuring starts.
    A hard thing is one the learner searched on: its own first unchanged tries, the same in every arm, stayed bad."""
    thirds, out = np.array_split(np.arange(len(runs["none"][0])), 3), {}
    for arm, sequences in runs.items():
        meetings = [m for run in sequences for m in run]
        hard = [m for m in meetings if m["hard"]]
        bad = sum(m["adopted"] is not None and sum(m["measured"]) <= unchanged[m["thing"]].sum() for m in meetings)
        after = {m["position"]: [] for m in meetings}
        for m in meetings:
            after[m["position"]].append(np.mean(m["measured"] if m["adopted"] else unchanged[m["thing"]]))
        out[arm] = {
            "search_tries_per_hard_thing_by_third": [float(np.mean([m["tries_search"] for m in hard if m["position"] in part])) for part in thirds],
            "hard_things": len(hard), "hard_things_with_an_adoption": float(np.mean([m["adopted"] is not None for m in hard])),
            "adoptions_no_better_than_unchanged": [int(bad), len(meetings)],
            "adoptions_no_better_than_unchanged_interval": list(binomtest(int(bad), len(meetings)).proportion_ci(method="exact")),
            "success_after_by_third": [float(np.mean([rate for position in part for rate in after[position]])) for part in thirds],
            "tries": sum(m["tries"] for m in meetings), "tries_per_thing": float(np.mean([m["tries"] for m in meetings]))}
    late = set(thirds[2].tolist())

    def against(arm, value, hard_only, other="none") -> dict:
        """Each thing of the last third met by this arm and by the other one, in the same sequence at the same place
        and from the same starts: the mean of value(arm's meeting) - value(the other's), with its 95% paired bootstrap interval."""
        d = []
        for ours, theirs in zip(runs[arm], runs[other]):
            for m, n in zip(ours, theirs):
                assert (m["thing"], m["position"], m["hard"]) == (n["thing"], n["position"], n["hard"])     # same order, same first tries
                if m["position"] in late and (m["hard"] or not hard_only):
                    d.append(value(m) - value(n))
        return {"things": len(d), "mean": float(np.mean(d)), "ci95": list(bootstrap_ci(np.array(d, dtype=float), np.random.default_rng(0)))}

    def after(m) -> float:
        return float(np.mean(m["measured"] if m["adopted"] else unchanged[m["thing"]]))
    for arm in ARMS[1:]:
        out[arm] |= {"late_hard_things_search_tries_against_no_memory": against(arm, lambda m: m["tries_search"], True),
                     "late_things_success_after_against_no_memory": against(arm, after, False)}
    # Added after the fourth version's outcome, and part 5 of the pass rule of its replication: is the gain the memory of each
    # thing's feel, or what any memory learns about the family? The wrong memory keeps the second and loses the first.
    out["memory"] |= {"late_hard_things_search_tries_against_wrong_memory": against("memory", lambda m: m["tries_search"], True, "wrong"),
                      "late_things_success_after_against_wrong_memory": against("memory", after, False, "wrong")}
    none, memory, wrong = (out[arm] for arm in ARMS)
    share = lambda arm: arm["adoptions_no_better_than_unchanged"][0] / arm["adoptions_no_better_than_unchanged"][1]
    search = "search_tries_per_hard_thing_by_third"
    return out | {"success_unchanged": float(unchanged.mean()), "pass_rule": {
        "1_search_shorter_late_than_early_and_than_without_memory": bool(memory[search][2] < memory[search][0] and memory["late_hard_things_search_tries_against_no_memory"]["ci95"][1] < 0),
        "2_bad_adoptions_at_most_5_percent_in_every_arm": all(share(arm) <= 0.05 for arm in (none, memory, wrong)),
        "3_success_late_higher_with_memory": bool(memory["success_after_by_third"][2] > none["success_after_by_third"][2]),
        "4_wrong_memory_costs_at_most_1.5_times_the_tries_and_keeps_2": bool(wrong["tries"] <= 1.5 * none["tries"] and share(wrong) <= 0.05),
        "5_recognition_by_feel_fewer_late_search_tries_than_the_wrong_memory": bool(memory["late_hard_things_search_tries_against_wrong_memory"]["ci95"][1] < 0)}}


if __name__ == "__main__":
    if len(sys.argv) > 2:
        arm, k = sys.argv[1], int(sys.argv[2])
        (DATA / f"{arm}_{k}.json").write_text(json.dumps(sequence(Saved(DATA / f"{arm}_{k}.csv", Sim(k)), THINGS, k, arm)))
    elif len(sys.argv) > 1:
        measured("unchanged")
        if bank_setting():
            measured("bank_setting", bank_setting())
    else:
        runs = {arm: [json.loads((DATA / f"{arm}_{k}.json").read_text()) for k in range(SEQUENCES)] for arm in ARMS}
        result = table(runs, measured("unchanged"))
        if (DATA / "bank_setting.csv").exists():
            result |= {"the_banks_one_best_setting": bank_setting(), "success_the_banks_one_best_setting": float(measured("bank_setting", bank_setting()).mean())}
        OUT.write_text(json.dumps(result, indent=1))
        print(OUT.read_text())
