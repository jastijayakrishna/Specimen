"""Check the reported sensor-study counts with the Python standard library."""

import csv
import json
from collections import defaultdict
from math import isclose
from pathlib import Path
from typing import Any

RESULTS = Path(__file__).resolve().parents[2] / "results"
SUMMARY = RESULTS / "sensor-factorial.json"
MODES = ("exact", "contact", "noise", "both")
ARMS = ("carry_on", "gyro", "velocity")


def check_counts(rows: list[dict[str, str]], expected: dict[str, Any]) -> list[int]:
    """Check one cohort's per-arm and paired fall counts against the summary JSON."""
    if len(rows) != expected["runs"]:
        raise ValueError("Episode count differs from the summary")
    outcomes = {arm: [int(row[f"{arm}_fall"]) for row in rows] for arm in ARMS}
    for arm in ARMS:
        if sum(outcomes[arm]) != expected[arm]["falls"]:
            raise ValueError(f"Recorded {arm} falls differ from the summary")
    pairs = zip(outcomes["velocity"], outcomes["gyro"], strict=True)
    differences = [old - new for new, old in pairs]
    comparison = expected["velocity_against_gyro"]
    if (differences.count(1) != comparison["falls_prevented"]
            or differences.count(-1) != comparison["falls_caused"]
            or not isclose(-sum(differences) / len(rows), comparison["difference_in_fall_rate"], abs_tol=1e-12)):
        raise ValueError("Paired outcomes differ from the summary")
    return differences


def check() -> None:
    """Verify all feasibility, disturbed, quiet, and factorial contrast values against CSV records."""
    bundle = json.loads(SUMMARY.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    with (RESULTS / "sensor-factorial-trials.csv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            groups[row["robot"], row["sensor_mode"], row["cohort"]].append(row)
    for index, robot in enumerate(("g1", "h1")):
        plan, result = bundle["plan"][robot], bundle["results"][robot]
        feasibility = groups.pop((robot, "both", "feasibility"))
        for cell in plan["feasibility"]:
            check_counts([row for row in feasibility if float(row["force_m_s"]) == cell["strength"]], cell)
        first = 370000 + 1000 * index
        effects = []
        for mode in MODES:
            cell = result["cells"][mode]
            disturbed = groups.pop((robot, mode, "disturbed"))
            quiet = groups.pop((robot, mode, "quiet"))
            if ([int(row["seed"]) for row in disturbed] != list(range(first, first + len(disturbed)))
                    or [int(row["seed"]) for row in quiet] != list(range(first + 500, first + 500 + len(quiet)))
                    or any(float(row["force_m_s"]) != plan["strength"] for row in disturbed)):
                raise ValueError(f"{robot} {mode} does not match the frozen test cases")
            check_counts(disturbed, cell["disturbed"])
            check_counts(quiet, cell["quiet"])
            subset = disturbed[:cell["matched_64"]["runs"]]
            effects.append(sum(check_counts(subset, cell["matched_64"])) / len(subset))
        exact, contact, noise, both = effects
        contrasts = {"estimated_minus_exact": (contact + both - exact - noise) / 2,
                     "noise_on_minus_off": (noise + both - exact - contact) / 2,
                     "interaction": both - noise - contact + exact}
        for name, value in contrasts.items():
            if not isclose(value, result["factorial_contrasts"][name]["effect"], abs_tol=1e-12):
                raise ValueError(f"{robot} {name} differs from the paired trial data")
    if groups:
        raise ValueError("Trial export contains unexpected cohorts")
    print("Both robots' paired counts and factorial effects match the supplied trial data.")


if __name__ == "__main__":
    check()
