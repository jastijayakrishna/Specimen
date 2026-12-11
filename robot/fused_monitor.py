"""Exploratory: smoothed leg-odometry velocity, alone and fused with the gyro, on the sensor-factorial holdout.

The arm called imu_kinematics in the saved data is the leg-kinematics velocity low-pass filtered and rotated by the gyro's
yaw rate. The model has no accelerometer. Designed after the sensor study's results were seen, and scored on the same episodes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from robot.checkpoint import Checkpoint, read_json, write_json
from robot.learn import compare
from robot.locks import one_walker
from robot.paths import REPORT, RESULTS
from robot.run import BINS, START
from robot.sensors import TriggerWatch, _past, threshold_matching
from robot.support.score import PERSIST_ROWS, held_score
from robot.validation import (
    HORIZON,
    RAW,
    ForceEpisode,
    recovery_outcome,
    require_run_directory,
    runtime_signature,
    stage_i_response,
    tracking_error,
)
from robot.walker import DECIMATION, SIM_DT, Episode, Walker, fallen

DT = SIM_DT * DECIMATION
ARMS = ("carry_on", "gyro", "raw_velocity", "imu_kinematics", "fused")
ARCHIVE_SUMMARY = RESULTS / "sensor-factorial.json"
ARCHIVE_RAW = RAW / "sensor-factorial"
ROOT = RAW / "fused-monitor"
OUT_JSON = RESULTS / "fused-monitor.json"
OUT_MD = REPORT / "fused-monitor.md"


class FusedWatch(TriggerWatch):
    """TriggerWatch plus a low-pass filtered leg-odometry velocity score and its max with the gyro score, each scaled by its median quiet peak."""

    def __init__(
        self,
        vel_threshold: float,
        gyro_threshold: float,
        imu_threshold: float,
        fused_threshold: float,
        *,
        v_scale: float = 1.0,
        g_scale: float = 1.0,
        gain: float = 0.35,
    ) -> None:
        super().__init__(vel_threshold, gyro_threshold, None)
        self.imu_threshold = imu_threshold
        self.fused_threshold = fused_threshold
        self.v_scale = v_scale
        self.g_scale = g_scale
        self.gain = gain
        self.v_imu: list[np.ndarray] = []
        self.imu_gap: list[float] = []
        self.imu_score: list[float] = []
        self.fused_score: list[float] = []

    def see(self, row: dict[str, Any]) -> dict[str, int]:
        """Ingest one step row and return any newly fired triggers."""
        fired = super().see(row)
        index = len(self.v_imu)
        raw = np.asarray(row["felt_v"][:2], float)
        gyro = np.asarray(row["gyro"], float)
        if index == 0 or not np.isfinite(self.v_imu[-1]).all():
            v_est = raw.copy()
        else:
            prev = self.v_imu[-1]
            pred = np.array([prev[0] + DT * gyro[2] * prev[1], prev[1] - DT * gyro[2] * prev[0]])
            k = self.gain if np.max(row["foot_force"]) > 0.0 else 0.0
            v_est = (1.0 - k) * pred + k * raw
        self.v_imu.append(v_est)
        if index < BINS + 2:
            gap = 0.0
        else:
            ref = np.mean(self.v_imu[index - BINS - 2 : index - BINS + 3], axis=0)
            gap = float(np.linalg.norm(v_est - ref))
        self.imu_gap.append(gap)
        sc_imu = _past(self.imu_gap, index, PERSIST_ROWS)
        self.imu_score.append(sc_imu)
        sc_tilt = self.tilt[-1]
        if index < START:
            sc_fused = -np.inf
        elif np.isfinite(sc_imu) and np.isfinite(sc_tilt):
            sc_fused = max(sc_imu / self.v_scale, sc_tilt / self.g_scale)
        else:
            sc_fused = np.nan
        self.fused_score.append(sc_fused)
        for key, scores_list, thresh in (
            ("imu_kinematics", self.imu_score, self.imu_threshold),
            ("fused", self.fused_score, self.fused_threshold),
        ):
            if key not in self.rows and self._held(scores_list, index) > thresh:
                self.rows[key] = index
                fired[key] = index
        return fired


def calibrate_fused(robot: str, contact: dict[str, Any], cal_spec: dict[str, Any]) -> dict[str, Any]:
    """Calibrate `imu_kinematics` and `fused` thresholds on the exact 60 quiet seeds targeting 3/60 alarms."""
    walker = Walker(robot, noise=1)
    walker.estimate_contact(contact["indices"], contact["thresholds"])
    imu_peaks: list[float] = []
    tilt_peaks: list[float] = []
    watches: list[FusedWatch] = []
    for seed in range(cal_spec["first_seed"], cal_spec["first_seed"] + cal_spec["runs"]):
        run = Episode(walker, seed)
        watch = FusedWatch(np.inf, np.inf, np.inf, np.inf)
        for _ in range(HORIZON):
            row = run.step()
            if fallen(row["height"], row["tilt"], walker.fall_height):
                break
            watch.see(row)
        imu_peaks.append(float(held_score(watch.imu_score).max(initial=-np.inf)))
        tilt_peaks.append(float(held_score(watch.tilt).max(initial=-np.inf)))
        watches.append(watch)
    imu_t, imu_hits = threshold_matching(imu_peaks, cal_spec["runs"] // 20)
    v_scale = float(np.median(imu_peaks))
    g_scale = float(np.median(tilt_peaks))
    fused_peaks = [
        float(
            held_score(
                [max(a / v_scale, b / g_scale) if np.isfinite(a) and np.isfinite(b) else -np.inf for a, b in zip(w.imu_score, w.tilt, strict=True)]
            ).max(initial=-np.inf)
        )
        for w in watches
    ]
    fused_t, fused_hits = threshold_matching(fused_peaks, cal_spec["runs"] // 20)
    return {
        "velocity": cal_spec["velocity"],
        "gyro": cal_spec["gyro"],
        "imu_kinematics": imu_t,
        "imu_hits": imu_hits,
        "fused": fused_t,
        "fused_hits": fused_hits,
        "v_scale": v_scale,
        "g_scale": g_scale,
    }


def _eval_chunk(args: tuple[str, float | None, dict[str, Any], dict[str, Any], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    robot, strength, contact, cal, archived_rows = args
    walker = Walker(robot, noise=1)
    walker.estimate_contact(contact["indices"], contact["thresholds"])
    recovery = stage_i_response(robot)
    quiet = strength is None
    results: list[dict[str, Any]] = []
    for archived in archived_rows:
        seed = int(archived["seed"])
        run = Episode(walker, seed) if quiet else ForceEpisode(walker, seed, float(strength))
        command = walker.cmd.copy()
        watch = FusedWatch(
            cal["velocity"],
            cal["gyro"],
            cal["imu_kinematics"],
            cal["fused"],
            v_scale=cal["v_scale"],
            g_scale=cal["g_scale"],
        )
        saved: dict[str, tuple[tuple[Any, ...], np.ndarray, int]] = {}
        base_error: list[float] = []
        fall: int | None = None
        for index in range(HORIZON):
            sensing = quiet or len(saved) < 4
            row = run.step(observe=sensing)
            if quiet:
                base_error.append(tracking_error(walker, command))
            if fallen(row["height"], row["tilt"], walker.fall_height):
                fall = index
                break
            if sensing:
                for name, alarm in watch.see(row).items():
                    key = "raw_velocity" if name == "velocity" else name
                    saved[key] = (run.save(), row["felt_v"].copy(), alarm)
        if (fall is not None) != archived["carry_on"]["fall"]:
            raise ValueError(f"Parity mismatch on carry_on for {robot} seed {seed}")
        gyro_alarm = saved["gyro"][2] if "gyro" in saved else None
        if gyro_alarm != archived["gyro"]["alarm"]:
            raise ValueError(f"Parity mismatch on gyro alarm for {robot} seed {seed}: {gyro_alarm} vs {archived['gyro']['alarm']}")

        entry: dict[str, Any] = {
            "seed": seed,
            "strength": strength,
            "onset": None if quiet else run.at,
            "carry_on": archived["carry_on"],
            "gyro": archived["gyro"],
            "raw_velocity": archived["velocity"],
        }
        cache: dict[int | None, dict[str, Any]] = {
            archived["gyro"]["alarm"]: archived["gyro"],
            archived["velocity"]["alarm"]: archived["velocity"],
        }
        for arm in ("imu_kinematics", "fused"):
            snap = saved.get(arm)
            alarm = None if snap is None else snap[2]
            if alarm not in cache:
                cache[alarm] = recovery_outcome(run, snap, recovery, command, fall, base_error)
            entry[arm] = cache[alarm].copy()
        results.append(entry)
    return results


def _monitor_noise_isolation(robot: str, strength: float, contact: dict[str, Any], cal: dict[str, Any]) -> dict[str, Any]:
    """Compare trigger firing delays when monitor reads clean vs noisy signals while policy always sees noise=1."""
    walker = Walker(robot, noise=1)
    walker.estimate_contact(contact["indices"], contact["thresholds"])
    start = 370000 + (0 if robot == "g1" else 1000)
    # Clean thresholds calibrated on noise=0 exact/contact quiet runs are in sensor-factorial.json['contact']
    sf = read_json(ARCHIVE_SUMMARY)["results"][robot]["cells"]["contact"]["calibration"]
    delays_clean: dict[str, list[int]] = {"raw_velocity": [], "gyro": []}
    delays_noisy: dict[str, list[int]] = {"raw_velocity": [], "gyro": [], "imu_kinematics": [], "fused": []}
    for seed in range(start, start + 64):
        run = ForceEpisode(walker, seed, strength)
        w_noisy = FusedWatch(cal["velocity"], cal["gyro"], cal["imu_kinematics"], cal["fused"], v_scale=cal["v_scale"], g_scale=cal["g_scale"])
        w_clean = TriggerWatch(sf["velocity"], sf["gyro"], None)
        for _ in range(HORIZON):
            row = run.step()
            if fallen(row["height"], row["tilt"], walker.fall_height):
                break
            d = walker.data
            clean_ff = walker.foot_forces()
            clean_felt = walker.felt_velocity(d.qpos[7:].copy(), d.qvel[6:].copy(), d.qvel[3:6].copy(), clean_ff)
            clean_row = {
                "phase": row["phase"],
                "foot_force": clean_ff,
                "gyro": d.qvel[3:6].copy(),
                "tilt": row["tilt"],
                "felt_v": np.zeros(3) if clean_felt is None else clean_felt,
            }
            for name, al in w_clean.see(clean_row).items():
                if al >= run.at:
                    delays_clean["raw_velocity" if name == "velocity" else name].append((al - run.at) * 20)
            for name, al in w_noisy.see(row).items():
                if al >= run.at:
                    delays_noisy["raw_velocity" if name == "velocity" else name].append((al - run.at) * 20)
    return {
        "monitor_clean_policy_noisy_median_ms": {k: float(np.median(v)) if v else None for k, v in delays_clean.items()},
        "both_noisy_median_ms": {k: float(np.median(v)) if v else None for k, v in delays_noisy.items()},
    }


def summarize_robot(disturbed: list[dict[str, Any]], quiet: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize disturbed falls, post-onset median latencies, quiet false alarms, and paired comparisons."""
    rng = np.random.default_rng(101)
    falls = {arm: np.array([row[arm]["fall"] for row in disturbed], dtype=bool) for arm in ARMS}
    out: dict[str, Any] = {"runs": len(disturbed), "quiet_runs": len(quiet)}
    for arm in ARMS:
        hit = falls[arm]
        cell: dict[str, Any] = {"falls": int(hit.sum()), "falls_per_100": 100.0 * float(hit.mean())}
        if arm != "carry_on":
            alarms = [row[arm]["alarm"] for row in disturbed]
            onsets = [row["onset"] for row in disturbed]
            post_delays = [(al - on) * 20 for al, on in zip(alarms, onsets, strict=True) if al is not None and al >= on]
            quiet_alarms = sum(row[arm]["alarm"] is not None for row in quiet)
            quiet_falls_caused = sum(row[arm]["fall"] and not row["carry_on"]["fall"] for row in quiet)
            costs = [row[arm]["tracking_cost_m_s"] for row in quiet if not row["carry_on"]["fall"] and row[arm]["tracking_cost_m_s"] is not None]
            cell.update(
                alarms=sum(al is not None for al in alarms),
                misses=sum(al is None for al in alarms),
                median_delay_ms=float(np.median(post_delays)) if post_delays else None,
                against_carry_on=compare(hit, falls["carry_on"], rng),
                against_gyro=compare(hit, falls["gyro"], rng) if arm != "gyro" else None,
                against_raw_velocity=compare(hit, falls["raw_velocity"], rng) if arm in ("imu_kinematics", "fused") else None,
                quiet_alarms=quiet_alarms,
                quiet_falls_caused=quiet_falls_caused,
                quiet_tracking_cost_m_s=float(np.mean(costs)) if costs else None,
            )
        out[arm] = cell
    return out


def run(root: Path, workers: int) -> dict[str, Any]:
    """Execute the fused-monitor holdout comparison across G1 and H1."""
    sf = read_json(ARCHIVE_SUMMARY)
    summary_out: dict[str, Any] = {}
    for robot in ("g1", "h1"):
        plan = sf["plan"][robot]
        cell = sf["results"][robot]["cells"]["both"]
        archived = read_json(ARCHIVE_RAW / f"holdout-{robot}-both.json")
        cal = calibrate_fused(robot, plan["contact_fit"], cell["calibration"])
        sig = runtime_signature(robot, Path(__file__), ARCHIVE_SUMMARY)
        cp = Checkpoint(root / f"fused-{robot}.checkpoint.json", {"runtime": sig, "cal": cal, "strength": plan["strength"], "n": plan["n"]})
        if "disturbed" not in cp.rows:
            chunks = [archived["disturbed"][i::workers] for i in range(workers)]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                parts = list(pool.map(_eval_chunk, [(robot, plan["strength"], plan["contact_fit"], cal, c) for c in chunks]))
            merged = sorted((row for part in parts for row in part), key=lambda r: r["seed"])
            cp.rows["disturbed"] = merged
            cp.save()
        if "quiet" not in cp.rows:
            cp.rows["quiet"] = _eval_chunk((robot, None, plan["contact_fit"], cal, archived["quiet"]))
            cp.save()
        if "noise_isolation" not in cp.rows:
            cp.rows["noise_isolation"] = [_monitor_noise_isolation(robot, plan["strength"], plan["contact_fit"], cal)]
            cp.save()
        summary_out[robot] = {
            "strength": plan["strength"],
            "calibration": cal,
            "summary": summarize_robot(cp.rows["disturbed"], cp.rows["quiet"]),
            "noise_isolation_64": cp.rows["noise_isolation"][0],
        }
        write_json(root / f"fused-{robot}.json", cp.rows)
        print(robot, {arm: summary_out[robot]["summary"][arm]["falls"] for arm in ARMS}, flush=True)
    write_json(OUT_JSON, summary_out)
    write_report(summary_out)
    return summary_out


def write_report(result: dict[str, Any]) -> None:
    """Write `report/fused-monitor.md` directly from `results/fused-monitor.json`."""
    g1, h1 = (result[robot]["summary"] for robot in ("g1", "h1"))
    lines = [
        "# Smoothed leg odometry and gyro fusion (exploratory)",
        "",
        "An exploratory follow-up, designed after the [sensor study](sensor-factorial.md) had reported its results and scored on the same 256 episodes of its `both` condition "
        "(estimated foot contact, full training sensor noise, frozen Stage I `self_found_0` response, 3/60 quiet false-alarm calibration). It was not planned before those episodes were seen.",
        "",
        "*Smoothed odometry* is the leg-kinematics velocity passed through a first-order low-pass filter (gain 0.35) and rotated by the gyro's yaw rate. The model has no accelerometer. "
        "*Fused* fires when the larger of that score and the gyro score, each divided by its median peak on the quiet calibration runs, crosses one calibrated threshold.",
        "",
        f"Fusion recovers most of what noise took from the raw velocity trigger ({g1['raw_velocity']['falls']} to {g1['fused']['falls']} falls on G1, "
        f"{h1['raw_velocity']['falls']} to {h1['fused']['falls']} on H1), but the plain gyro trigger still has the fewest falls on both robots "
        f"({g1['gyro']['falls']} and {h1['gyro']['falls']}). The fused trigger does not improve on gyro.",
        "",
        "| Robot | Carry on | Gyro | Raw velocity | Smoothed odometry | Fused (odometry + gyro) | Fused vs raw velocity (paired 95% CI, McNemar p) | Fused vs gyro (paired 95% CI, McNemar p) |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for robot in ("g1", "h1"):
        s = result[robot]["summary"]
        fv = s["fused"]["against_raw_velocity"]
        fg = s["fused"]["against_gyro"]
        lines.append(
            f"| {robot.upper()} | {s['carry_on']['falls']}/{s['runs']} | {s['gyro']['falls']}/{s['runs']} | "
            f"{s['raw_velocity']['falls']}/{s['runs']} | {s['imu_kinematics']['falls']}/{s['runs']} | {s['fused']['falls']}/{s['runs']} | "
            f"{100 * fv['difference_in_fall_rate']:+.1f} pts ({100 * fv['ci95'][0]:+.1f} to {100 * fv['ci95'][1]:+.1f}, p={fv['mcnemar_p']:.4g}) | "
            f"{100 * fg['difference_in_fall_rate']:+.1f} pts ({100 * fg['ci95'][0]:+.1f} to {100 * fg['ci95'][1]:+.1f}, p={fg['mcnemar_p']:.4g}) |"
        )
    lines += [
        "",
        "## Latency, misses, and quiet cost",
        "",
        "| Robot & trigger | Alarms / 256 | Median post-onset delay (ms) | Quiet alarms / 40 | Quiet falls caused | Quiet tracking cost (m/s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for robot in ("g1", "h1"):
        s = result[robot]["summary"]
        for arm in ("gyro", "raw_velocity", "imu_kinematics", "fused"):
            c = s[arm]
            delay = f"{c['median_delay_ms']:.0f}" if c["median_delay_ms"] is not None else "—"
            cost = f"{c['quiet_tracking_cost_m_s']:.4f}" if c["quiet_tracking_cost_m_s"] is not None else "—"
            label = {"raw_velocity": "raw velocity", "imu_kinematics": "smoothed odometry"}.get(arm, arm)
            lines.append(f"| {robot.upper()} {label} | {c['alarms']} / {s['runs']} | {delay} | {c['quiet_alarms']} / {s['quiet_runs']} | {c['quiet_falls_caused']} | {cost} |")
    lines += [
        "",
        "## Isolating monitor noise from policy noise (first 64 episodes)",
        "",
        "| Robot | Raw velocity (clean monitor -> noisy monitor, ms) | Smoothed odometry (noisy, ms) | Fused (noisy, ms) | Gyro (clean -> noisy, ms) |",
        "|---|---|---|---|---|",
    ]
    for robot in ("g1", "h1"):
        iso = result[robot]["noise_isolation_64"]
        mc, bn = iso["monitor_clean_policy_noisy_median_ms"], iso["both_noisy_median_ms"]
        lines.append(
            f"| {robot.upper()} | {mc['raw_velocity']:.0f} -> {bn['raw_velocity']:.0f} | "
            f"{bn['imu_kinematics']:.0f} | {bn['fused']:.0f} | {mc['gyro']:.0f} -> {bn['gyro']:.0f} |"
        )
    lines += ["", "Reproduce: `python -m robot.fused_monitor`.", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    require_run_directory(args.run_dir)
    with one_walker(args.run_dir):
        run(args.run_dir, args.workers)
