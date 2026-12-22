"""Stage ST-L: each fault's push danger looked up from the simulated faults whose quiet walking looks most like it. Protocol in
report/notes.md. Reads Stage ST's saved runs; simulates nothing.

    python -m robot.stages.fault_library
"""

from typing import Any

import numpy as np
from scipy.stats import spearmanr

from robot.checkpoint import read_json, write_json
from robot.paths import RESULTS
from robot.stats import above
from robot.stethoscope import OUT as STAGE_ST
from robot.stethoscope import REFERENCE, ROOT, joint_type, windows

OUT, K, SECONDS, LINE = RESULTS / "fault-library.json", 5, (32, 192), 0.05
GRID = np.linspace(0, 1.1, 111)                   # severities tried, as shares of the largest one in the library cell


def looked_up(z: np.ndarray, delta: np.ndarray, library: np.ndarray) -> np.ndarray:
    """Each condition's mean Δ over the K other library conditions nearest to it."""
    out = np.full(len(z), np.nan)
    for i in np.flatnonzero(~np.isnan(z).any(1)):
        others = np.flatnonzero(library[i] & ~np.isnan(z).any(1))
        out[i] = delta[others[np.argsort(np.linalg.norm(z[others] - z[i], axis=1))[:K]]].mean()
    return out


def severity(condition: dict[str, Any]) -> float:
    """0 healthy; larger is worse for both kinds: the share of motor strength lost, or the added friction."""
    if condition["joint"] is None:
        return 0.0
    return 1 - condition["level"] if condition["kind"] == "strength" else condition["level"]


def scale(reference: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The first healthy reference half's per-second mean and spread, and a whitening matrix from its scaled covariance (10% shrunk to its diagonal)."""
    ref = np.array([s for w in reference[: REFERENCE // 2] for s in w["seconds"]])
    mu, sd = ref.mean(0), ref.std(0) + 1e-9
    c = np.cov(((ref - mu) / sd).T)
    val, vec = np.linalg.eigh(0.9 * c + 0.1 * np.diag(np.diag(c)))
    return mu, sd, vec @ np.diag(val**-0.5) @ vec.T


def first_windows(rows: list[dict[str, Any]], seconds: int, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return np.array([(w[0] - mu) / sd if (w := windows(r["walks"], seconds, limit=1)) else np.full(len(mu), np.nan) for r in rows])


def nearest(z_lib: np.ndarray, delta_lib: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Each query's mean Δ over the K library conditions nearest to it."""
    ok = ~np.isnan(z_lib).any(1)
    zl, dl = z_lib[ok], delta_lib[ok]
    return np.array([np.nan if np.isnan(q).any() else dl[np.argsort(np.linalg.norm(zl - q, axis=1))[:K]].mean() for q in z])


def signatures(seen: tuple[np.ndarray, list[dict[str, Any]]], labelled: tuple[np.ndarray, list[dict[str, Any]]], names: list[str],
               z: np.ndarray, white: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Each query matched to the fault (joint, kind, severity) whose signature line, fit on the `seen` (readings, faults), explains it
    best against healthy noise; its danger read off that joint kind's severity-to-danger line, fit on the `labelled` (Δ, faults).
    Returns the danger and the fault found ("" = healthy)."""
    z_seen, seen_conds = seen
    ok = ~np.isnan(z_seen).any(1)
    sev, cell = np.array([severity(c) for c in seen_conds]), np.array([fault(c, names) for c in seen_conds])
    delta, lab_conds = labelled
    lab_sev, lab_kind = np.array([severity(c) for c in lab_conds]), np.array([fault(c, names, kind=True) for c in lab_conds])
    lines = {}
    for c in sorted(set(cell[ok]) - {""}):
        m = ok & (cell == c)
        if m.sum() < 3:
            continue
        top = GRID * sev[m].max()
        curve = top[:, None] * np.linalg.lstsq(sev[m][:, None], z_seen[m], rcond=None)[0]
        k = lab_kind == fault(seen_conds[int(np.flatnonzero(m)[0])], names, kind=True)
        lines[c] = (top, curve @ white.T, np.polyfit(lab_sev[k], delta[k], 1))
    healthy_delta = float(delta[lab_kind == ""].mean())
    pred, found = np.full(len(z), np.nan), [""] * len(z)
    for i, q in enumerate(z):
        if np.isnan(q).any():
            continue
        w = white @ q
        best = (float(np.sum(w**2)), "", 0.0)
        for c, (top, curve, _) in lines.items():
            r = np.sum((curve - w) ** 2, 1)
            if r.min() < best[0]:
                best = (float(r.min()), c, float(top[r.argmin()]))
        found[i] = best[1]
        pred[i] = healthy_delta if not best[1] else float(np.polyval(lines[best[1]][2], best[2]))
    return pred, found


def fault(condition: dict[str, Any], names: list[str], kind: bool = False) -> str:
    """"" healthy, else the joint (or with kind, the joint kind, left and right together) and the fault kind."""
    if condition["joint"] is None:
        return ""
    joint = names[condition["joint"]]
    return f"{joint_type(joint) if kind else joint} {condition['kind']}"


def scored(pred: np.ndarray, delta: np.ndarray, per: list[dict[str, Any]], line: float = LINE) -> dict[str, Any]:
    silent, dangerous = (np.array([p[k] for p in per]) for k in ("silent", "dangerous"))
    healthy = np.array([p["group"] == "healthy" for p in per])
    m = silent & ~np.isnan(pred)
    rng, ids = np.random.default_rng(0), np.flatnonzero(m)
    boot = [spearmanr(pred[b], delta[b]).statistic for b in (rng.choice(ids, len(ids)) for _ in range(500))]  # type: ignore[attr-defined]
    flag = above(pred, line)
    return {"spearman_silent": round(float(spearmanr(pred[m], delta[m]).statistic), 4), "ci95": np.quantile(boot, [0.025, 0.975]).round(4).tolist(),  # type: ignore[attr-defined]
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
