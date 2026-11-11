"""Why do the Catch detectors catch fewer bump failures with perfect sensors (level 0) than with noisy ones?

Three explanations are tested on the closed-loop pilot's runs (data/policy), per-job-expectation Catch:
  1. chance:      the same comparison over five training seeds;
  2. threshold:   the catch rate at the calibrated threshold and at the threshold that gives exactly 5%
                  false alarms on the test runs, plus the thresholds themselves;
  3. a mechanism: where the highest scores of normal runs come from, whether the expectation network fits
                  its own training runs much better than new ones, and two interventions: training on
                  noisy signals while testing on perfect ones, and giving the expectation more runs.

All of it uses the gripper-signals-only variant, the one inside the fused detector.
A diagnosis only: nothing here changes the detector. Writes experiments/step1_detect/results/policy/level0_check.json.

Run: uv run python -m experiments.step1_detect.policy_level0_check PickCube-v1 [seeds] [closely] [interventions]
     All three sections take about two hours on the laptop's CPU; they can run as separate processes.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from catch.detectors.catch_net import CatchDetector
from catch.score import IN_TIME_ROWS, PERSIST_ROWS, held_score
from catch.truth import STATE_NAMES
from catch.world import PRACTICE
from experiments.step1_detect import pilot_eval as pe, policy_eval

sys.stdout.reconfigure(encoding="utf-8")
SEEDS = (0, 1, 2, 3, 4)


def build(job, k_train, seed, use_arm, expect_runs=pe.EXPECT_RUNS):
    train = [(s, st) for j in PRACTICE if j != job for e, s, st in pe.episodes(j, "train", k_train)]
    det = CatchDetector(use_arm=use_arm, seed=seed)
    return det.fit(train, expect_runs=[s for e, s, _ in pe.episodes(job, "train", k_train)[:expect_runs]])


def measure(job, k_test, det):
    thr = pe.calibrated(job, k_test, det.score)
    res = pe.evaluate(job, k_test, det.score, None, {"calibrated": thr})
    return {"threshold": round(thr, 2), "threshold_for_5pct_on_test": round(float(np.quantile(tops(job, "clean", k_test, det), 0.95)), 2),
            "false_alarms": round(res["false_alarm_rate@calibrated"], 3),
            "caught": round(res["bump"]["catch_rate@calibrated"], 3),
            "caught_at_5pct_on_test": round(res["bump"]["catch_rate@five_percent_on_test"], 3),
            "failures": res["bump"]["failures"], "clean_runs": res["clean_runs"]}


def tops(job, name, k, det, first=None):
    """Highest held score of each successful run in a set."""
    runs = [s for e, s, _ in pe.episodes(job, name, k)[:first] if e["success"][-1]]
    return np.array([held_score(det.score(s), PERSIST_ROWS).max() for s in runs])


def where_the_peaks_are(job, k, det, share=0.1):
    """For the highest-scoring tenth of normal test runs: what the two networks said at the peak, and how
    far the peak is from the nearest change of the true contact state."""
    rows = []
    for e, s, st in pe.episodes(job, "clean", k):
        if not e["success"][-1]:
            continue
        held = held_score(det.score(s), PERSIST_ROWS)
        t = int(held.argmax())
        felt, expected = det.probs(s)
        changes = np.flatnonzero(np.diff(st) != 0) + 1
        rows.append({"top": float(held[t]), "felt": STATE_NAMES[int(felt[t].argmax())],
                     "expected": STATE_NAMES[int(expected[t].argmax())],
                     "felt_sure": float(felt[t].max()), "expected_sure": float(expected[t].max()),
                     "seconds_from_a_true_change": float(np.abs(changes - t).min() / 100) if len(changes) else None,
                     "rows_above_half_the_top": int((held > 0.5 * held[t]).sum())})
    rows.sort(key=lambda r: -r["top"])
    best = rows[:max(1, int(share * len(rows)))]
    near = [r["seconds_from_a_true_change"] for r in best if r["seconds_from_a_true_change"] is not None]
    return {"runs_looked_at": len(best), "lowest_top_score_among_them": round(best[-1]["top"], 2),
            "felt_then_expected": dict(Counter(f"felt {r['felt']}, expected {r['expected']}" for r in best).most_common(4)),
            "median_confidence_felt": round(float(np.median([r["felt_sure"] for r in best])), 4),
            "median_confidence_expected": round(float(np.median([r["expected_sure"] for r in best])), 4),
            "median_seconds_from_a_true_change": round(float(np.median(near)), 2),
            "share_within_0.2s_of_a_true_change": round(float(np.mean(np.array(near) <= 0.2)), 2),
            "median_rows_above_half_the_top": int(np.median([r["rows_above_half_the_top"] for r in best]))}


def failure_windows(job, k, det):
    """Top held score between the bump and 0.5 s after the trouble starts, for each failed bump run."""
    out = []
    for e, s, _ in pe.episodes(job, "bump", k):
        if e["mishap_applied"] and not e["success"][-1]:
            start = pe.onset(job, "bump", e, k)[0]
            out.append(held_score(det.score(s), PERSIST_ROWS)[int(e["mishap_row"]):start + IN_TIME_ROWS + 1].max())
    return np.array(out)


def quantiles(x, qs=(0.5, 0.9, 0.95, 0.99)):
    return [round(float(v), 2) for v in np.quantile(x, qs)]


def save(section, value):
    """Add one section to the results file. Sections may come from separate runs of this script."""
    path = Path("experiments/step1_detect/results/policy/level0_check.json")
    out = json.loads(path.read_text()) if path.exists() else {}
    out[section] = value
    path.write_text(json.dumps(out, indent=1))


def seeds(job):
    print("1. Chance? Five training seeds, bump failures caught at the calibrated threshold")
    out = {}
    for k in (0, 1):
        rows = [measure(job, k, build(job, k, seed, False)) for seed in SEEDS]
        out[f"level {k}"] = rows
        print(f"  level {k}: caught {[r['caught'] for r in rows]}  false alarms {[r['false_alarms'] for r in rows]}"
              f"  threshold {[r['threshold'] for r in rows]}  caught at 5% on test {[r['caught_at_5pct_on_test'] for r in rows]}",
              flush=True)
    save("seeds", out)


def closely(job):
    print("2. and 3. One detector per level (seed 0), looked at closely")
    out = {}
    for k in (0, 1):
        det = build(job, k, 0, False)
        windows = failure_windows(job, k, det)
        out[f"level {k}"] = entry = {
            **measure(job, k, det),
            "top_scores_50_90_95_99": {"expectation's own training runs": quantiles(tops(job, "train", k, det, pe.EXPECT_RUNS)),
                                       "calibration runs": quantiles(tops(job, "calib", k, det)),
                                       "normal test runs": quantiles(tops(job, "clean", k, det))},
            "failed_bump_windows_10_25_50_75": quantiles(windows, (0.1, 0.25, 0.5, 0.75)),
            "share_of_failure_windows_at_the_score_ceiling": round(float(np.mean(windows > 13.0)), 2),
            "highest_scoring_normal_runs": where_the_peaks_are(job, k, det)}
        print(f"  level {k}:", json.dumps(entry, indent=1), flush=True)
    save("closely", out)


def interventions(job):
    print("3. Interventions on the perfect-sensor test (level 0), five seeds. Compare with level 0 in section 1.")
    out = {"expectation_runs_available": len(pe.episodes(job, "train", 0))}
    for label, k_train, runs in (("trained on level 1 signals, calibrated and tested on level 0", 1, pe.EXPECT_RUNS),
                                 ("trained on level 0, expectation from all its successful runs", 0, None)):
        rows = [measure(job, 0, build(job, k_train, seed, False, runs)) for seed in SEEDS]
        out[label] = rows
        print(f"  {label}: caught {[r['caught'] for r in rows]}  false alarms {[r['false_alarms'] for r in rows]}"
              f"  threshold {[r['threshold'] for r in rows]}  caught at 5% on test {[r['caught_at_5pct_on_test'] for r in rows]}",
              flush=True)
    save("interventions", out)


SECTIONS = {"seeds": seeds, "closely": closely, "interventions": interventions}


def main(job, sections):
    for k in (0, 1):
        policy_eval.load(job, k, Path("data/policy") / job)
    for name in sections or SECTIONS:
        SECTIONS[name](job)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "PickCube-v1", sys.argv[2:])
