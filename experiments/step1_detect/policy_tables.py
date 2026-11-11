"""Print the closed-loop pilot's tables as markdown, from experiments/step1_detect/results/policy/<job>.json."""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

LABELS = {
    "physics_checks": "Physics checks",
    "catch": "Catch, as specified",
    "catch_job_expect": "Catch, job's own expectation",
    "catch_job_expect_gripper_only": "same, gripper signals only",
    "catch_job_expect_gripper_only_plus_physics": "gripper-only Catch + physics checks (fused)",
}


def pct(x):
    return "–" if x is None else f"{100 * x:.0f}%"


def spread(values):
    values = [v for v in values if v is not None]
    if not values:
        return "–"
    lo, hi = min(values), max(values)
    return pct(lo) if round(100 * lo) == round(100 * hi) else f"{100 * lo:.0f}–{100 * hi:.0f}%"


def main(job, folder="experiments/step1_detect/results/policy"):
    r = json.loads((Path(folder) / f"{job}.json").read_text())
    p = r["policy"]
    print(f"## The policy on {job}\n")
    print("| Runs | Counted | Succeeded | Mean length |")
    print("|---|---|---|---|")
    for name, label in (("clean", "nothing goes wrong"), ("drop", "drop landed"), ("bump", "bump landed")):
        d = p[name]
        print(f"| {label} | {d['counted']} of {d['episodes']} | {d['succeeded']} ({pct(d['succeeded'] / d['counted'])}) | {d['mean_seconds']:.1f} s |")

    print("\n## Detectors at the nominal error level (range over three training seeds)\n")
    seeds = r["level_1"]
    first = next(iter(seeds.values()))
    n_fail = first["physics_checks"]["bump"]["failures"]
    n_drop = first["physics_checks"]["drop"]["mishap_applied"]
    print(f"| Detector | False alarms | Bump failures caught in time ({n_fail}) | Reaction | Drops noticed within 0.5 s ({n_drop}) |")
    print("|---|---|---|---|---|")
    for key, label in LABELS.items():
        rows = [s[key] for s in seeds.values() if key in s]
        if not rows:
            continue
        react = [x["bump"].get("median_reaction_s@calibrated") for x in rows]
        react = [v for v in react if v is not None]
        print(f"| {label} | {spread([x['false_alarm_rate@calibrated'] for x in rows])} | "
              f"{spread([x['bump'].get('catch_rate@calibrated') for x in rows])} | "
              f"{(f'{np.median(react):.2f} s') if react else '–'} | "
              f"{spread([x['drop'].get('noticed_rate@calibrated') for x in rows])} |")

    print("\n## By sensor-error level (training seed 0)\n")
    levels = sorted((k for k in r if k.startswith("level_")), key=lambda k: int(k.split("_")[1]))
    print("| Detector | Measure | " + " | ".join(k.replace("_", " ") for k in levels) + " |")
    print("|---|---|" + "---|" * len(levels))
    for key, label in LABELS.items():
        for measure, get in (("false alarms", lambda d: d["false_alarm_rate@calibrated"]),
                             ("bump failures caught", lambda d: d["bump"].get("catch_rate@calibrated")),
                             ("drops noticed", lambda d: d["drop"].get("noticed_rate@calibrated"))):
            cells = [pct(get(r[k]["seed_0"][key])) if key in r[k].get("seed_0", {}) else "–" for k in levels]
            print(f"| {label} | {measure} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["PickCube-v1"]))          # job, then optionally the results folder
