"""Reconstruct all gain updates and list every fall and its branch replays."""

from collections import Counter

import numpy as np

from robot.checkpoint import read_json
from robot.continuous import CONDITIONS, METHODS, paired, summarize
from robot.paths import RESULTS
from robot.payload import FIXED, update
from robot.walker import CTRL_HZ


def check_walks(data):
    ref = data["reference"]
    for method in METHODS:
        errors, tracking, sixth, falls = [], [], [], []
        for pair in data["records"]:
            record = pair[method]
            if pair["adaptive"]["changes"] != pair["fixed"]["changes"]:
                raise ValueError("Mismatched switch times")
            gain = 1.0 if method == "adaptive" else FIXED
            if record["fall"]:
                falls.append((pair["seed"], record["fall"]))
            for w in record["windows"]:
                if gain != w["gain"]:
                    raise ValueError("Gain changed without feedback")
                errors.append(abs(w["knee"] - ref))
                tracking.append(w["tracking"])
                if method == "adaptive":
                    gain = update(gain, w["knee"], ref)
            for tick in record["changes"][1:]:
                # Use the sixth full window, excluding the window straddling the change.
                windows = [w for w in record["windows"] if w["end"] - CTRL_HZ >= tick]
                if len(windows) >= 6:
                    sixth.append(abs(windows[5]["knee"] - ref))
        print(method, "falls", falls, "mean knee error", np.mean(errors), "tracking", np.mean(tracking), "sixth within tolerance", sum(x <= 0.035 for x in sixth), len(sixth))


def ledger(data):
    reference = data["plan"]["reference"]
    if summarize(data["streams"], reference) != data["summary"]:
        raise ValueError("Result mismatch")
    rows = [r for s in data["streams"] for r in s]
    lines = [
        "# Every fall in the continuous push study",
        "",
        "Each line is one failed method on a matched push. Both methods can fail on the same seed. Times are milliseconds from force onset. Negative alarm times mean an early intervention. Angles are world-frame degrees from +X. The replay starts from this method’s own alarm state. A rescue shows what happened in simulation with hindsight.",
        "",
        "Carry leaves the walk alone, normal_clock removes the temporary tempo increase and cap limits the recovery multiplier to 1.5 times original stiffness. None means all three alternatives fell.",
        "",
        "| Seed | Method | Attempt | kg | Floor | Gain | Angle | Alarm | Fall | Upright alternatives |",
        "|---:|---|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        for method in METHODS:
            r = row[method]
            if r["fall"] is None:
                continue
            gain = row["gain"] if method == "adaptive" else FIXED
            alarm = "miss" if r["alarm"] is None else str((r["alarm"] - r["onset"]) * 1000 // CTRL_HZ)
            fall = (r["fall"] - r["onset"]) * 1000 // CTRL_HZ
            choices = ", ".join(r["audit"]["rescues"]) or "None"
            lines.append(
                f"| {row['seed']} | {method} | {row['attempt']} | {row['kg']} | {row['friction'] or 'normal'} | {gain:.3f} | {r['angle']:.0f} | {alarm} | {fall} | {choices} |"
            )
    return "\n".join(lines) + "\n"


def analyze(data):
    rows = [r for s in data["streams"] for r in s]
    ref = data["plan"]["reference"]
    print(data["summary"])
    for method in METHODS:
        failures = [r[method] for r in rows if r[method]["fall"] is not None]
        print(
            method,
            "misses",
            sum(r["alarm"] is None for r in failures),
            "early",
            sum(r["alarm"] is not None and r["alarm"] < r["onset"] for r in failures),
            "rescues",
            Counter(k for r in failures for k in r["audit"]["rescues"]),
            "no rescue",
            sum(not r["audit"]["rescues"] for r in failures),
        )
        for i in range(1, len(CONDITIONS)):
            phase = [r for r in rows if r["phase"] == i]
            print(i, [round(float(np.mean([abs(r[method]["knee"] - ref) for r in phase if r["attempt"] == t and r[method]["knee"] is not None])), 3) for t in (1, 2, 3, 4, 5, 6)])
    for method in METHODS:
        early = [r for r in rows if r[method]["alarm"] is not None and r[method]["alarm"] < r[method]["onset"]]
        print(method, "early alarms", len(early), paired(early))
        for sector, name in enumerate(("+X", "+Y", "-X", "-Y")):
            group = [r[method] for r in rows if int((r[method]["angle"] + 45) % 360 // 90) == sector]
            print(method, name, sum(r["fall"] is not None for r in group), "of", len(group))
    for category in ("load added", "load removed", "floor only"):
        phases = {"load added": (1, 2, 5), "load removed": (3, 6), "floor only": (4,)}[category]
        print(category, paired([r for r in rows if r["phase"] in phases]))
    for attempt in range(1, 7):
        attempts = [r for r in rows if r["phase"] > 0 and r["attempt"] == attempt]
        print(attempt, paired(attempts), [sum(r[m]["knee"] is not None and abs(r[m]["knee"] - ref) <= 0.035 for r in attempts) for m in METHODS])


if __name__ == "__main__":
    check_walks(read_json(RESULTS / "continuous-walk.json"))
    study = read_json(RESULTS / "continuous.json")
    print("Verified ledger lines", len(ledger(study).splitlines()))
    analyze(study)
