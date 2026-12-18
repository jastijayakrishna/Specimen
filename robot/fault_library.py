"""Stage ST-L: each fault's push danger looked up from the simulated faults whose quiet walking looks most like it. Protocol in
report/notes.md. Reads Stage ST's saved runs; simulates nothing.

    python -m robot.fault_library
"""

from typing import Any

import numpy as np
from scipy.stats import spearmanr

from robot.checkpoint import read_json, write_json
from robot.paths import RESULTS
from robot.stethoscope import OUT as STAGE_ST
from robot.stethoscope import REFERENCE, ROOT, windows

OUT, K, SECONDS, LINE = RESULTS / "fault-library.json", 5, (32, 192), 0.05


def looked_up(z: np.ndarray, delta: np.ndarray, library: np.ndarray) -> np.ndarray:
    """Each condition's mean Δ over the K other library conditions nearest to it."""
    out = np.full(len(z), np.nan)
    for i in np.flatnonzero(~np.isnan(z).any(1)):
        others = np.flatnonzero(library[i] & ~np.isnan(z).any(1))
        out[i] = delta[others[np.argsort(np.linalg.norm(z[others] - z[i], axis=1))[:K]]].mean()
    return out


def scored(pred: np.ndarray, delta: np.ndarray, per: list[dict[str, Any]]) -> dict[str, Any]:
    silent, dangerous = (np.array([p[k] for p in per]) for k in ("silent", "dangerous"))
    healthy = np.array([p["group"] == "healthy" for p in per])
    m = silent & ~np.isnan(pred)
    rng, ids = np.random.default_rng(0), np.flatnonzero(m)
    boot = [spearmanr(pred[b], delta[b]).statistic for b in (rng.choice(ids, len(ids)) for _ in range(500))]
    flag = pred > LINE
    return {"spearman_silent": round(float(spearmanr(pred[m], delta[m]).statistic), 4), "ci95": np.quantile(boot, [0.025, 0.975]).round(4).tolist(),
            "mae_points": round(float(np.mean(np.abs(pred[m] - delta[m]))) * 100, 2),
            "silent_dangerous_found": round(float(flag[m & dangerous].mean()), 4), "silent_dangerous": int((m & dangerous).sum()),
            "harmless_faults_flagged": round(float(flag[m & ~dangerous & ~healthy].mean()), 4), "healthy_flagged": round(float(flag[m & healthy].mean()), 4)}


def analysed(robot: str, st: dict[str, Any]) -> dict[str, Any]:
    rows, reference = read_json(ROOT / f"{robot}.json")["rows"]["rows"], read_json(ROOT / f"{robot}-reference.json")["rows"]["rows"]
    per = st["conditions"]
    delta, group = np.array([p["delta"] for p in per]), np.array([p["group"] for p in per])
    ref = np.array([s for w in reference[: REFERENCE // 2] for s in w["seconds"]])
    mu, sd = ref.mean(0), ref.std(0) + 1e-9
    every = ~np.eye(len(per), dtype=bool)
    unseen = every & ((group[None, :] != group[:, None]) | (group[None, :] == "healthy") | (group[:, None] == "healthy"))
    out = {}
    for s in SECONDS:
        z = np.array([(w[0] - mu) / sd if (w := windows(r["walks"], s, limit=1)) else np.full(len(mu), np.nan) for r in rows])
        out[str(s)] = {"library": scored(looked_up(z, delta, every), delta, per), "unseen_joint_kind": scored(looked_up(z, delta, unseen), delta, per)}
    at = out["32"]["library"]
    return out | {"verdicts": {"l1": at["spearman_silent"] >= 0.5 and at["ci95"][0] > 0.3,
                               "l2": at["silent_dangerous_found"] >= 0.8 and at["healthy_flagged"] <= 0.10}}


def run() -> None:
    st = read_json(STAGE_ST)
    result = {robot: analysed(robot, st[robot]) for robot in ("g1", "h1") if robot in st}
    write_json(OUT, result)
    for robot, r in result.items():
        print(robot, r["32"]["library"], r["verdicts"])


if __name__ == "__main__":
    run()
