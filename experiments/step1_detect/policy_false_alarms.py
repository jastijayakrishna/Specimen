"""How firmly do the detectors keep to 5% false alarms? (spec 8.3)

Uses 2,000 more normal runs of the same policy that no detector was fitted or calibrated on:
  1. the false-alarm rate of the pilot's thresholds on those runs, with an exact 95% interval;
  2. thresholds drawn again and again from 100 normal runs: how much one threshold's rate varies;
  3. a threshold that keeps to 5% with 95% confidence (the 99th of 100), and what it costs in failures caught.

  uv run python -m experiments.step1_detect.policy_record PickCube-v1 --sets holdout      # about 40 minutes, CPU only
  uv run python -m experiments.step1_detect.policy_false_alarms PickCube-v1 [0 1 2 ...]   # which of RUNS; all by default
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest

from catch.calibrate import confident_threshold, conformal_threshold
from catch.detectors.catch_net import CatchDetector
from catch.detectors.physics_checks import PhysicsChecks
from catch.score import first_alarm, held_maxima, in_time, score_table
from catch.sense.errors import sense
from catch.sense.model import model_for_job
from catch.world import PRACTICE
from experiments.step1_detect import pilot_eval as pe, policy_eval

RUNS = [(1, 0), (1, 1), (1, 2), (0, 0), (2, 0), (4, 0)]          # (error level, training seed), as in policy_eval
DRAWS, CALIB, ALPHA = 2000, 100, 0.05


def rate(alarms, n):
    low, high = binomtest(int(alarms), int(n)).proportion_ci(0.95, method="exact")
    return {"alarms": int(alarms), "runs": int(n), "rate": round(alarms / n, 4), "ci95": [round(low, 4), round(high, 4)]}


def spread(rates):
    return {"mean": round(float(np.mean(rates)), 4), "middle_95_percent": np.quantile(rates, [0.025, 0.975]).round(4).tolist(),
            "share_above_5_percent": round(float(np.mean(np.array(rates) > ALPHA)), 3)}


def caught(job, k, score_fn, threshold):
    """Share of failed bump runs caught in time at one threshold."""
    failed = [(e, s) for e, s, _ in pe.episodes(job, "bump", k) if e["mishap_applied"] and not e["success"][-1]]
    return round(float(np.mean([in_time(first_alarm(score_fn(s), threshold), pe.onset(job, "bump", e, k)[0], int(e["mishap_row"]))
                                for e, s in failed])), 3)


def one_run(job, k, seed, data, rng):
    policy_eval.load(job, k, data)
    model = model_for_job(job)
    held_out = [sense(e, model, k, np.random.default_rng(int(e["seed"]) + 1000 * k + 7))
                for e in (dict(np.load(p)) for p in sorted(data.glob("holdout_*.npz"))) if bool(e["ok"])]
    calib = [s for e, s, _ in pe.episodes(job, "calib", k) if e["success"][-1]]
    clean = [s for e, s, _ in pe.episodes(job, "clean", k) if e["success"][-1]]
    pool, n_cal, new = calib + clean + held_out, len(calib), len(calib) + len(clean)

    train = [(s, st) for j in PRACTICE if j != job for e, s, st in pe.episodes(j, "train", k)]      # as in pilot_eval.run_fold
    own = [s for e, s, _ in pe.episodes(job, "train", k)[:pe.EXPECT_RUNS]]
    dets = {"physics checks": PhysicsChecks().fit([s for s, _ in train]).score,
            "Catch, job's own expectation": CatchDetector(seed=seed).fit(train, expect_runs=own).score,
            "Catch, gripper signals only": CatchDetector(use_arm=False, seed=seed).fit(train, expect_runs=own).score}
    tables = {name: score_table([fn(s) for s in pool]) for name, fn in dets.items()}
    maxima = {name: held_maxima(t) for name, t in tables.items()}
    out = {"calibration_runs": n_cal, "held_out_runs": len(held_out), "pool_for_redrawn_thresholds": len(pool)}

    for name, fn in dets.items():
        m, redrawn = maxima[name], {"plain": [], "confident": []}
        for _ in range(DRAWS):
            order = rng.permutation(len(m))
            cal, rest = m[order[:CALIB]], m[order[CALIB:]]
            redrawn["plain"].append(np.mean(rest > conformal_threshold(cal, ALPHA)))
            redrawn["confident"].append(np.mean(rest > confident_threshold(cal, ALPHA)))
        out[name] = {kind: {"held_out": rate((m[new:] > thr).sum(), len(held_out)), "bump_failures_caught": caught(job, k, fn, thr),
                            "redrawn": spread(redrawn[kind])}
                     for kind, thr in (("plain", conformal_threshold(m[:n_cal], ALPHA)), ("confident", confident_threshold(m[:n_cal], ALPHA)))}

    # Fused: each part's score over its own 2.5% threshold; an alarm when the larger one exceeds 1.
    (a, ma, fa), (b, mb, fb) = [(tables[n], maxima[n], dets[n]) for n in ("Catch, gripper signals only", "physics checks")]
    ta, tb = conformal_threshold(ma[:n_cal], ALPHA / 2), conformal_threshold(mb[:n_cal], ALPHA / 2)
    fused = {"held_out": rate((held_maxima(np.maximum(a / ta, b / tb))[new:] > 1).sum(), len(held_out)),
             "bump_failures_caught": caught(job, k, lambda s: np.maximum(fa(s) / ta, fb(s) / tb), 1.0)}
    rates = []
    for _ in range(DRAWS // 4):
        order = rng.permutation(len(ma))
        cal, rest = order[:CALIB], order[CALIB:]
        ta, tb = conformal_threshold(ma[cal], ALPHA / 2), conformal_threshold(mb[cal], ALPHA / 2)
        rates.append(np.mean(held_maxima(np.maximum(a[rest] / ta, b[rest] / tb)) > 1))
    out["fused"] = {"plain": {**fused, "redrawn": spread(rates)}}
    return out


def main(job, picks):
    data, path = Path("data/policy") / job, Path("experiments/step1_detect/results/policy/false_alarms.json")
    theory = beta(CALIB + 1 - 96, 96)                                # rate of the 96th smallest of 100 maxima
    for k, seed in [RUNS[int(i)] for i in picks] or RUNS:
        res = one_run(job, k, seed, data, np.random.default_rng(1000 * k + seed))
        results = json.loads(path.read_text()) if path.exists() else {}
        results["theory_plain_100"] = {"middle_95_percent": [round(theory.ppf(0.025), 4), round(theory.ppf(0.975), 4)],
                                       "share_above_5_percent": round(theory.sf(ALPHA), 3)}
        results[f"level_{k}_seed_{seed}"] = res
        path.write_text(json.dumps(results, indent=1, sort_keys=True))
        print(f"level {k} seed {seed}:", json.dumps({n: e for n, e in res.items() if isinstance(e, dict)}), flush=True)
        pe._cache.clear()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "PickCube-v1", sys.argv[2:])
