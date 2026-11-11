"""Does "expected versus felt contact" beat a generic anomaly score on the same signals? (research review, 2026-11-11)

Two generic detectors get what the Catch variants get from the closed-loop PickCube pilot and nothing more:
sensed signals of successful runs, the same split, and pilot_eval's thresholds and scoring, unchanged.
  mahalanobis: distance of a feature row from the rows of successful runs.
  rnd:         random network distillation, how badly a trained network predicts a fixed random one on a row.
Feature sets: "gripper" is what gripper-only Catch reads, the gripper signals and the robot's own commands;
"arm" adds the arm's force and torque.
Training runs: "own_job" is the job's first 50 successful runs, what Catch's expectation network gets from the
job; "three_jobs" adds the other two jobs' replays, what Catch's feel network also gets.

Run: python -m experiments.step5_baseline.anomaly_baseline     (about 30 minutes, CPU only; writes experiments/step5_baseline/results/anomaly_baseline.json)
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from catch.detectors.features import command_features, feel_features
from catch.world import PRACTICE
from experiments.step1_detect import pilot_eval as pe, policy_eval
from experiments.step1_detect.policy_tables import spread

JOB = "PickCube-v1"
DATA, CATCH, OUT = Path("data/policy") / JOB, Path("experiments/step1_detect/results/policy") / f"{JOB}.json", Path("experiments/step5_baseline/results/anomaly_baseline.json")
RND_SEEDS = {0: (0,), 1: (0, 1, 2), 2: (0,), 4: (0,)}     # per error level, as the Catch detectors' training seeds
RIDGE = 1e-3            # added to the covariance, as a share of each feature's own variance
STEPS, BATCH = 3000, 256
CATCH_ROWS = {"catch_job_expect": "Catch, job's own expectation (gripper and arm)",
              "catch_job_expect_gripper_only": "Catch, gripper signals only",
              "catch_job_expect_gripper_only_plus_physics": "gripper-only Catch + physics checks (fused)"}


def features(s, use_arm):
    return np.concatenate([feel_features(s, use_arm), command_features(s)], axis=1)


class Mahalanobis:
    def __init__(self, use_arm):
        self.use_arm = use_arm

    def fit(self, sensed_runs):
        x = np.concatenate([features(s, self.use_arm) for s in sensed_runs])
        cov = np.cov(x.T)
        self.mean, self.inverse = x.mean(axis=0), np.linalg.inv(cov + RIDGE * np.diag(np.diag(cov)))
        return self

    def score(self, s):
        d = features(s, self.use_arm) - self.mean
        return np.sqrt(np.einsum("ij,jk,ik->i", d, self.inverse, d))


def _net(n_in):
    return nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32))


class RND:
    def __init__(self, use_arm, seed):
        self.use_arm, self.seed = use_arm, seed

    def _rows(self, x):
        """Rows scaled by the training rows' mean and spread: the random network is fixed and cannot adapt to scale."""
        return torch.as_tensor((x - self.mean) / self.std, dtype=torch.float32)

    def fit(self, sensed_runs):
        torch.set_num_threads(1)
        x = np.concatenate([features(s, self.use_arm) for s in sensed_runs])
        self.mean, self.std = x.mean(axis=0), x.std(axis=0)
        x = self._rows(x)
        torch.manual_seed(self.seed)        # before the networks are made, so the seed alone fixes the detector
        self.target, self.predictor = _net(x.shape[1]), _net(x.shape[1])
        y = self.target(x).detach()
        opt = torch.optim.Adam(self.predictor.parameters(), lr=1e-3)
        for _ in range(STEPS):
            i = torch.randint(len(x), (BATCH,))
            opt.zero_grad()
            ((self.predictor(x[i]) - y[i]) ** 2).mean().backward()
            opt.step()
        return self

    def score(self, s):
        x = self._rows(features(s, self.use_arm))
        with torch.no_grad():
            return ((self.predictor(x) - self.target(x)) ** 2).mean(dim=1).numpy()


def level(k):
    """Every generic detector at one error level, thresholded and scored as pilot_eval.run_fold does for Catch."""
    policy_eval.load(JOB, k, DATA)
    own = [s for _, s, _ in pe.episodes(JOB, "train", k)[:pe.EXPECT_RUNS]]
    others = [s for job in PRACTICE if job != JOB for _, s, _ in pe.episodes(job, "train", k)]
    out = {f"seed_{seed}": {} for seed in RND_SEEDS[k]}
    for runs_name, runs in (("own_job", own), ("three_jobs", own + others)):
        for set_name, use_arm in (("gripper", False), ("arm", True)):
            detectors = [("mahalanobis", 0, Mahalanobis(use_arm))] + [("rnd", seed, RND(use_arm, seed)) for seed in RND_SEEDS[k]]
            for name, seed, det in detectors:
                det.fit(runs)
                thresholds = {"calibrated": pe.calibrated(JOB, k, det.score)}
                out[f"seed_{seed}"][f"{name}_{set_name}_{runs_name}"] = pe.evaluate(JOB, k, det.score, None, thresholds)
    pe._cache.clear()
    return out


def table(generic):
    """Generic detectors next to Catch (experiments/step1_detect/results/policy), at the calibrated threshold and at exactly 5% false alarms on the test's clean runs."""
    catch = json.loads(CATCH.read_text())
    print("| Level | Detector | False alarms | Bump failures caught | Reaction | Drops noticed | Bump failures caught at 5% | Drops noticed at 5% |")
    print("|---|---|---|---|---|---|---|---|")
    for lvl, seeds in generic.items():
        for key, label in (CATCH_ROWS | {key: key.replace("_", " ") for key in seeds["seed_0"]}).items():
            rows = [s[key] for s in (*catch[lvl].values(), *seeds.values()) if key in s]
            react = [x["bump"]["median_reaction_s@calibrated"] for x in rows if x["bump"]["median_reaction_s@calibrated"] is not None]
            print(f"| {lvl[-1]} | {label} | {spread([x['false_alarm_rate@calibrated'] for x in rows])} | "
                  f"{spread([x['bump']['catch_rate@calibrated'] for x in rows])} | "
                  f"{f'{np.median(react):.2f} s' if react else '–'} | "
                  f"{spread([x['drop']['noticed_rate@calibrated'] for x in rows])} | "
                  f"{spread([x['bump']['catch_rate@five_percent_on_test'] for x in rows])} | "
                  f"{spread([x['drop']['noticed_rate@five_percent_on_test'] for x in rows])} |")


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    for k in RND_SEEDS:
        results[f"level_{k}"] = level(k)
        OUT.write_text(json.dumps(results, indent=1))
    table(results)


if __name__ == "__main__":
    main()
