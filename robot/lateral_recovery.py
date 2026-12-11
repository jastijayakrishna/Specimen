"""Exploratory: lateral recovery challengers against `quicker` on the G1 0.8 m/s speed-transfer test cohorts."""

import argparse
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from robot.checkpoint import Checkpoint, read_json, write_json
from robot.learn import compare
from robot.levers import branch, lever, with_it
from robot.locks import one_walker
from robot.paths import REPORT, RESULTS
from robot.sensors import TriggerWatch, rollout_baseline
from robot.sideways import CANDIDATES
from robot.validation import HORIZON, RAW, build_episode, require_run_directory, runtime_signature, tracking_error
from robot.walker import CTRL_HZ, DECIMATION, Walker, fallen

ARCHIVE_VF = RESULTS / "validation-fresh.json"
ARCHIVE_ST = RESULTS / "speed-transfer.json"
ROOT = RAW / "lateral-recovery"
OUT_JSON = RESULTS / "lateral-recovery.json"
OUT_MD = REPORT / "lateral-recovery.md"
TARGET_SPEED = 0.8
FORCE_STRENGTH = 1.25

# Candidates screened on 108 development seeds; the one with fewest falls there is the challenger to `quicker`.
FIXED_CANDIDATES: dict[str, tuple[Any, ...]] = {
    "carry_on": lever(),
    "quicker": CANDIDATES["quicker"],
    "sideways_full_quicker": lever(with_it(np.array([0.5, 1.0])), tempo=2.0, stiffness=1.5),
    "eased_quicker": lever(with_it(0.5), tempo=2.0, stiffness=1.5, ease_s=0.5),
    "sideways_full_eased": lever(with_it(np.array([0.5, 1.0])), tempo=2.0, stiffness=1.5, ease_s=0.5),
}
DEV_SEEDS = list(range(400000, 400012)) + list(range(401000, 401032)) + list(range(402000, 402032)) + list(range(403000, 403032))


def capture_ema_steps(walker: Walker, run: Any, felt0: np.ndarray, grav0: np.ndarray, cmd0: np.ndarray, horizon: int) -> Iterator[dict[str, Any]]:
    """The run's next `horizon` rows under `lateral_capture_ema`: for 1 s, half the felt forward velocity and a sideways command of
    0.8 x the smoothed sideways velocity minus 0.6 x the smoothed sideways gravity reading, with the clock x 2 and torques x 1.5,
    then eased back over 0.5 s. A hand-tuned heuristic; despite its name it computes no capture point."""
    v_lp = felt0[:2].copy()
    g_lp = float(grav0[1])
    ease_rows = CTRL_HZ // 2
    for idx in range(horizon):
        if idx < CTRL_HZ + ease_rows:
            on = 1.0 if idx < CTRL_HZ else 1.0 - (idx - CTRL_HZ + 1) / ease_rows
            vx = float(np.clip(0.5 * felt0[0], -1.0, 1.0))
            vy = float(np.clip(0.8 * v_lp[1] - 0.6 * g_lp, -1.0, 1.0))
            target_cmd = np.array([vx, vy, 0.0], dtype=np.float32)
            walker.cmd = target_cmd if on == 1.0 else (cmd0 + on * (target_cmd - cmd0)).astype(np.float32)
            walker.tempo, walker.stiffness, walker.crouch = round(DECIMATION + on * DECIMATION), 1.0 + 0.5 * on, 0.0
        else:
            walker.cmd, walker.tempo, walker.stiffness, walker.crouch = cmd0, DECIMATION, 1.0, 0.0
        row = run.step()
        v_lp = 0.25 * row["felt_v"][:2] + 0.75 * v_lp
        g_lp = 0.25 * float(row["gravity"][1]) + 0.75 * g_lp
        yield row


def rollout_capture_ema(walker: Walker, run: Any, felt0: np.ndarray, grav0: np.ndarray, cmd0: np.ndarray) -> bool:
    """Whether the run falls before the episode clock ends under `lateral_capture_ema`."""
    return any(fallen(row["height"], row["tilt"], walker.fall_height) for row in capture_ema_steps(walker, run, felt0, grav0, cmd0, HORIZON - run.row))


def _sector(angle_deg: float) -> str:
    angle = angle_deg % 360.0
    if angle < 45.0 or angle >= 315.0:
        return "+X"
    if 45.0 <= angle < 135.0:
        return "+Y"
    if 135.0 <= angle < 225.0:
        return "-X"
    return "-Y"


def _eval_chunk(args: tuple[list[int], float | None, dict[str, Any], float]) -> list[dict[str, Any]]:
    seeds, strength, contact, gyro_thresh = args
    walker = Walker("g1", noise=1)
    walker.estimate_contact(contact["indices"], contact["thresholds"])
    names = tuple(FIXED_CANDIDATES)
    menu = [FIXED_CANDIDATES[n] for n in names]
    out: list[dict[str, Any]] = []
    for seed in seeds:
        run = build_episode(walker, seed, strength, True, forward_speed=TARGET_SPEED)
        cmd0 = walker.cmd.copy()
        watch = TriggerWatch(np.inf, gyro_thresh, None)
        track = strength is None
        caught, fall_idx, _, base_err, last_row = rollout_baseline(
            run,
            watch,
            HORIZON,
            stop_on_triggers=1,
            track_fn=(lambda cmd0=cmd0: tracking_error(walker, cmd0)) if track else None,
        )
        deg = float(np.degrees(run.angle) % 360.0)
        if fall_idx is not None:
            falls = {n: True for n in (*names, "lateral_capture_ema")}
            alarm = None
        elif "gyro" not in caught:
            falls = {n: False for n in (*names, "lateral_capture_ema")}
            alarm = None
        else:
            snap, felt, alarm = caught["gyro"]
            assert last_row is not None
            run.load(snap)
            times = branch(run, menu, felt, HORIZON - run.row)
            falls = dict(zip(names, np.isfinite(times).tolist(), strict=True))
            run.load(snap)
            falls["lateral_capture_ema"] = rollout_capture_ema(walker, run, felt, last_row["gravity"], cmd0)
        out.append({
            "seed": seed,
            "angle_deg": deg,
            "sector": _sector(deg),
            "alarm": alarm,
            "falls": falls,
        })
    return out


def summarize_cohort(rows: list[dict[str, Any]], challenger: str) -> dict[str, Any]:
    """Summarize total falls, `-Y` sector falls, and paired McNemar comparison vs `quicker`."""
    rng = np.random.default_rng(42)
    actions = ("carry_on", "quicker", challenger)
    falls = {a: np.array([r["falls"][a] for r in rows], dtype=bool) for a in actions}
    neg_y_mask = np.array([r["sector"] == "-Y" for r in rows], dtype=bool)
    sectors = {
        sec: {
            "runs": int(sum(r["sector"] == sec for r in rows)),
            **{a: int(sum(r["falls"][a] for r in rows if r["sector"] == sec)) for a in actions},
        }
        for sec in ("+X", "+Y", "-X", "-Y")
    }
    return {
        "runs": len(rows),
        "falls": {a: int(falls[a].sum()) for a in actions},
        "sectors": sectors,
        "challenger_vs_quicker": compare(falls[challenger], falls["quicker"], rng),
        "challenger_vs_carry_on": compare(falls[challenger], falls["carry_on"], rng),
        "neg_y_challenger_vs_quicker": compare(falls[challenger][neg_y_mask], falls["quicker"][neg_y_mask], rng),
    }


def run(root: Path, workers: int) -> dict[str, Any]:
    """Screen challengers on 108 dev seeds, freeze best, and evaluate on both 96-push holdouts."""
    vf = read_json(ARCHIVE_VF)["g1"]["both"]
    contact, gyro_thresh = vf["contact_fit"], vf["calibration"]["gyro"]
    sig = runtime_signature("g1", Path(__file__), ARCHIVE_VF, ARCHIVE_ST)
    cp = Checkpoint(root / "lateral.checkpoint.json", {"runtime": sig, "dev_n": len(DEV_SEEDS), "strength": FORCE_STRENGTH})

    def collect_seeds(label: str, seeds: list[int], strength: float | None) -> list[dict[str, Any]]:
        if label not in cp.rows:
            chunks = [seeds[i::workers] for i in range(workers)]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                parts = list(pool.map(_eval_chunk, [(c, strength, contact, gyro_thresh) for c in chunks]))
            cp.rows[label] = sorted((r for p in parts for r in p), key=lambda r: r["seed"])
            cp.save()
        return cp.rows[label]

    dev_rows = collect_seeds("dev", DEV_SEEDS, FORCE_STRENGTH)
    all_actions = (*FIXED_CANDIDATES, "lateral_capture_ema")
    dev_falls = {a: sum(r["falls"][a] for r in dev_rows) for a in all_actions}
    dev_neg_y = {a: sum(r["falls"][a] for r in dev_rows if r["sector"] == "-Y") for a in all_actions}
    challengers = [a for a in all_actions if a not in ("carry_on", "quicker")]
    best_challenger = min(challengers, key=lambda a: (dev_falls[a], dev_neg_y[a]))

    holdout_a = collect_seeds("holdout_410", list(range(410000, 410096)), FORCE_STRENGTH)
    holdout_b = collect_seeds("holdout_420", list(range(420000, 420096)), FORCE_STRENGTH)
    quiet_a = collect_seeds("quiet_411", list(range(411000, 411032)), None)
    quiet_b = collect_seeds("quiet_421", list(range(421000, 421032)), None)

    # Assert exact parity with archived speed-transfer.json holdout
    st = read_json(ARCHIVE_ST)["trials"]["holdout"]
    for arch, cur in zip(st, holdout_a, strict=True):
        if arch["falls"]["carry_on"] != cur["falls"]["carry_on"] or arch["falls"]["quicker"] != cur["falls"]["quicker"]:
            raise ValueError(f"Parity mismatch at seed {arch['seed']}")

    pooled = holdout_a + holdout_b
    quiet_all = quiet_a + quiet_b
    result = {
        "dev_runs": len(dev_rows),
        "dev_falls": dev_falls,
        "dev_neg_y_falls": dev_neg_y,
        "selected_challenger": best_challenger,
        "cohort_410": summarize_cohort(holdout_a, best_challenger),
        "cohort_420": summarize_cohort(holdout_b, best_challenger),
        "pooled_192": summarize_cohort(pooled, best_challenger),
        "quiet_64": {
            "runs": len(quiet_all),
            "alarms": sum(r["alarm"] is not None for r in quiet_all),
            "falls_caused": sum(r["falls"][best_challenger] and not r["falls"]["carry_on"] for r in quiet_all),
        },
    }
    write_json(OUT_JSON, result)
    write_report(result)
    print("Dev falls:", dev_falls, "Selected:", best_challenger, "Pooled 192:", result["pooled_192"]["falls"], flush=True)
    return result


def write_report(result: dict[str, Any]) -> None:
    """Write `report/lateral-recovery.md` from `results/lateral-recovery.json`."""
    ch = result["selected_challenger"]
    lines = [
        "# Lateral recovery on G1 at 0.8 m/s (exploratory)",
        "",
        f"Screened four challengers against open-loop `quicker` on {result['dev_runs']} development pushes (`400000`–`403031`), selected `{ch}`, and evaluated paired outcomes on two 96-push cohorts (`410000`–`410095` and `420000`–`420095`, 192 pushes total) plus 64 quiet walks.",
        "These cohorts are not untouched: `410000` was the speed-transfer pilot and `420000` its audit, so `quicker` had already been scored on both. Only the challenger was new to them.",
        "Despite its name, `lateral_capture_ema` computes no capture point: it is a hand-tuned sideways command from smoothed sideways velocity and roll.",
        "",
        f"Result: null. Pooled over 192 pushes, `quicker` {result['pooled_192']['falls']['quicker']} falls vs `{ch}` {result['pooled_192']['falls'][ch]} (McNemar p={result['pooled_192']['challenger_vs_quicker']['mcnemar_p']:.2g}).",
        "",
        "## Development selection (108 pushes)",
        "",
        "| Action | Total falls | `-Y` sector falls |",
        "|---|---:|---:|",
    ]
    for action, falls in result["dev_falls"].items():
        lines.append(f"| `{action}` | {falls} | {result['dev_neg_y_falls'][action]} |")
    lines += [
        "",
        "## Test cohorts (192 paired pushes, 1.25 m/s at 0.8 m/s)",
        "",
        f"| Cohort | Runs | Carry on | `quicker` | `{ch}` | `{ch}` vs `quicker` (prevented / caused, p) | `-Y` falls (`quicker` -> `{ch}`) |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for key, label in (("cohort_410", "Original pilot (`410000`)"), ("cohort_420", "Audit fresh (`420000`)"), ("pooled_192", "Pooled (192 pushes)")):
        c = result[key]
        f = c["falls"]
        comp = c["challenger_vs_quicker"]
        ny = c["sectors"]["-Y"]
        lines.append(
            f"| {label} | {c['runs']} | {f['carry_on']} | {f['quicker']} | {f[ch]} | "
            f"{comp['falls_prevented']} / {comp['falls_caused']} (p={comp['mcnemar_p']:.4g}) | "
            f"{ny['quicker']} -> {ny[ch]} (of {ny['runs']}) |"
        )
    q = result["quiet_64"]
    lines += [
        "",
        f"Quiet walks: {q['alarms']} alarms and {q['falls_caused']} falls caused across {q['runs']} episodes.",
        "",
        "Reproduce: `python -m robot.lateral_recovery`.",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    require_run_directory(args.run_dir)
    with one_walker(args.run_dir):
        run(args.run_dir, args.workers)
