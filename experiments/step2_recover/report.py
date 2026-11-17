"""Tables of the paired experiment (experiments/step2_recover/run.py): what acting on the alarm buys, on the seeds every arm has run.

  python -m experiments.step2_recover.report PickCube-v1        (writes experiments/step2_recover/results/<job>.json)

Drop and bump runs count where the mishap landed on the plain policy. Differences are per seed, with a 95%
bootstrap interval over seeds. Home against timer is the value of an early alarm.
"""
import json
import sys
from pathlib import Path

import numpy as np

from scipy.stats import binomtest

from catch.score import bootstrap_ci
from catch.world import CTRL_HZ
from experiments.step2_recover.run import ARMS, DATA

SETS = ("clean", "drop", "bump")
KEYS = ("ok", "steps", "mishap_applied", "alarm_row", "fix_steps")


def load(folder, name):
    """{i: what the tables need of run i} for one arm and set."""
    out = {}
    for path in folder.glob(f"{name}_*.npz"):
        e = np.load(path)
        out[int(path.stem.split("_")[1])] = {k: e[k].item() for k in KEYS if k in e}
    return out


def paired(a, b, rng):
    """Arm a against arm b on the same seeds: the difference in success rate with its bootstrap interval, and the exact McNemar
    test (a two-sided binomial test on the runs where one arm alone succeeded), which stays honest when those runs are few."""
    d, only_a, only_b = a.astype(float) - b, int((a & ~b).sum()), int((b & ~a).sum())
    return {"difference": float(d.mean()), "ci95": bootstrap_ci(d, rng), "only_first_succeeded": only_a, "only_second_succeeded": only_b,
            "mcnemar_p": float(binomtest(only_a, only_a + only_b).pvalue) if only_a + only_b else 1.0}


def table(job, data=DATA):
    rng, out = np.random.default_rng(0), {}
    for name in SETS:
        runs = {arm: load(data / job / arm, name) for arm in ARMS}
        seeds = sorted(set.intersection(*(set(r) for r in runs.values())))
        if name != "clean":
            seeds = [i for i in seeds if runs["none"][i]["mishap_applied"]]
        if not seeds:
            continue
        ok = {arm: np.array([runs[arm][i]["ok"] for i in seeds]) for arm in ARMS}
        out[name] = {"counted": len(seeds)}
        for arm in ARMS:
            counted = [runs[arm][i] for i in seeds]
            entry = {"succeeded": int(ok[arm].sum()),
                     "median_seconds_when_succeeded": float(np.median([e["steps"] for e in counted if e["ok"]])) / CTRL_HZ if ok[arm].any() else None}
            if arm != "none":
                entry.update(vs_none=paired(ok[arm], ok["none"], rng), successes_lost=int((ok["none"] & ~ok[arm]).sum()),
                             alarms=sum(e["alarm_row"] >= 0 for e in counted), fixes=sum(e["fix_steps"] > 0 for e in counted))
            out[name][arm] = entry
        out[name]["home_vs_timer"] = paired(ok["home"], ok["timer"], rng)
    return out


def text(p):
    return f"{p['difference']:+.2f} ({p['ci95'][0]:+.2f} to {p['ci95'][1]:+.2f})"


def main(job):
    out = table(job)
    path = Path(__file__).with_name("results") / f"{job}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    for name, res in out.items():
        print(f"\n{name}: {res['counted']} runs counted")
        print("arm    succeeded  median s  against none (95% interval)  lost  alarms  fixes")
        for arm in ARMS:
            e = res[arm]
            line = f"{arm:6} {e['succeeded']:9}  {e['median_seconds_when_succeeded'] or float('nan'):8.2f}"
            if arm != "none":
                line += f"  {text(e['vs_none']):>27}  {e['successes_lost']:4}  {e['alarms']:6}  {e['fixes']:5}"
            print(line)
        print("home against timer:", text(res["home_vs_timer"]))
    print("\nwrote", path)


if __name__ == "__main__":
    main(sys.argv[1])
