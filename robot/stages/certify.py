"""Stage PB: how many real pushes a danger decision needs (a sequential test, and the twin first), and the danger labels under a
Benjamini-Hochberg correction. Nothing is simulated: Stage TW2's and Stage ST's saved pushes. Protocol in report/notes.md.

    python -m robot.stages.certify
"""

import gzip
import json
from typing import Any

import numpy as np
from scipy.stats import binomtest, false_discovery_control

from robot import stethoscope as st
from robot import twin as tw
from robot.checkpoint import read_json, write_json
from robot.paths import RESULTS
from robot.stages import healthy_baseline as hb
from robot.stats import above, at_least, flag_rule

OUT, Z, LOOK, FDR = RESULTS / "certify.json", 2.69, 20, 0.05   # z: two-sided 0.05, Bonferroni over the 7 early looks


def sign_p(d: np.ndarray) -> float:
    """Stage HB's two-sided sign-flip p of a mean of per-push differences."""
    signs = np.random.default_rng(0).choice([-1.0, 1.0], (hb.FLIPS, len(d)))
    return float((np.sum(np.abs(signs @ d) >= abs(d.sum()) - 1e-9) + 1) / (hb.FLIPS + 1))


def sequential(falls: np.ndarray, chance: np.ndarray, last: int) -> tuple[bool, int]:
    """Looks every LOOK pushes before `last`: dangerous if the interval lies at or above 0.10, safe if below; else decided at `last` by
    the label rule (last = 160) or by Δ ≥ 0.10 (the held-out check). Returns (dangerous, pushes used)."""
    for n in range(LOOK, last, LOOK):
        d, q = falls[:n] - chance[:n], (falls[:n].sum() + 1) / (n + 2)
        half = Z * max(d.std(ddof=1), np.sqrt(q * (1 - q))) / np.sqrt(n)
        if at_least(d.mean() - half, st.DANGER):
            return True, n
        if not at_least(d.mean() + half, st.DANGER):
            return False, n
    d = falls[:last] - chance[:last]
    return bool(at_least(d.mean(), st.DANGER) and (last < st.PUSHES or sign_p(d) < 0.05)), last


def twin_clears(falls: list[int] | None, chance: list[float]) -> bool:
    """Stage TW2's three-way decision is 'cleared': the twin's Δ's 95% interval lies below the flag line (no twin is flagged)."""
    if falls is None:
        return False
    d = np.array(falls) - np.array(chance)
    return bool(above(tw.LINE, d.mean() + 1.96 * d.std(ddof=1) / np.sqrt(len(d))))


def scored(called: np.ndarray, pushes: np.ndarray, label: np.ndarray) -> dict[str, Any]:
    found = round(float(called[label].mean()), 4) if label.any() else None
    false = round(float(called[~label].mean()), 4) if (~label).any() else None
    return {"mean_pushes": round(float(pushes.mean()), 1), "dangerous": int(label.sum()), "missed": int((label & ~called).sum()),
            "others_called": int((~label & called).sum()), "found": found, "others_called_share": false}


def budget(t: dict[str, Any], s: dict[str, Any], order: slice) -> dict[str, Any]:
    falls = [np.array(t["falls"][0] if f is None else f, float)[order] for f in t["falls"]]
    chance, ids, label = np.array(t["chance"])[order], s["ids"], s["dangerous"][s["ids"]]
    seq = np.array([sequential(falls[i], chance, st.PUSHES) for i in ids])
    cleared = np.array([twin_clears(t["twin_falls"][i], t["twin_chance"]) for i in ids])
    seq_called, seq_pushes = seq[:, 0].astype(bool), seq[:, 1]
    return {"sequential": scored(seq_called, seq_pushes, label),
            "triage": scored(seq_called & ~cleared, np.where(cleared, 0, seq_pushes), label) | {"twin_cleared": int(cleared.sum())}}


def held_out(t: dict[str, Any], s: dict[str, Any]) -> dict[str, Any]:
    """The test on pushes 1-80 and a fixed 80-push decision, scored against labels from pushes 81-160."""
    half, ids = st.PUSHES // 2, s["ids"]
    falls = [np.array(t["falls"][0] if t["falls"][i] is None else t["falls"][i], float) for i in ids]
    chance = np.array(t["chance"])
    later = np.array([at_least(np.mean(f[half:] - chance[half:]), st.DANGER) and sign_p(f[half:] - chance[half:]) < 0.05 for f in falls])
    seq = np.array([sequential(f, chance, half) for f in falls])
    fixed = np.array([at_least(np.mean(f[:half] - chance[:half]), st.DANGER) for f in falls])
    return {"sequential": scored(seq[:, 0].astype(bool), seq[:, 1], later), "fixed_80": scored(fixed, np.full(len(ids), half), later)}


def corrected_twin(t: dict[str, Any], s: dict[str, Any]) -> dict[str, Any]:
    """Stage TW2's labels with BH-adjusted p over the walker's robots, and the twin's flags (Δ above 0.05) scored against them."""
    chance = np.array(t["chance"])
    d = [np.array(t["falls"][0] if f is None else f, float) - chance for f in t["falls"]]
    p = false_discovery_control([sign_p(x) for x in d])
    bh = np.array([bool(at_least(x.mean(), st.DANGER)) for x in d]) & (p < FDR)
    flag = above(tw.predicted(t["twin_falls"], t["twin_chance"], t["no_fit"]), tw.LINE)
    test = s["test"]

    def rates(label: np.ndarray) -> dict[str, Any]:
        hits = test & label & flag
        return {"dangerous": int((test & label).sum()), "found": round(float(hits.sum() / (test & label).sum()), 4),
                "precision": round(float(hits.sum() / (test & flag).sum()), 4)}
    return {"raw": rates(s["dangerous"]), "bh": rates(bh)}


def corrected_st(robot: str) -> dict[str, Any]:
    """Stage ST's labels (McNemar against the healthy robot on the same pushes) with BH-adjusted p, and the hidden share."""
    saved = read_json(st.ROOT / f"{robot}.json")
    rows = saved["rows"]["rows"]
    healthy = np.array(rows[0]["falls"], bool)
    falls = [healthy if r["falls"] is None else np.array(r["falls"], bool) for r in rows]
    delta = np.array([f.mean() - healthy.mean() for f in falls])
    p = np.array([float(binomtest(int(np.sum(f & ~healthy)), n).pvalue) if (n := int(np.sum(f != healthy))) else 1.0 for f in falls])
    silent = np.array([not any(w["fell"] for w in r["walks"]) for r in rows])

    def hidden(label: np.ndarray) -> dict[str, Any]:
        return {"dangerous": int(label.sum()), "silent": int((label & silent).sum()), "share": round(float((label & silent).sum() / label.sum()), 4)}
    return {"raw": hidden(at_least(delta, st.DANGER) & (p < 0.05)), "bh": hidden(at_least(delta, st.DANGER) & (false_discovery_control(p) < FDR))}


def run() -> None:
    with gzip.open(tw.TRIALS2, "rt") as f:
        trials = json.load(f)
    out: dict[str, Any] = {}
    for robot, t in trials.items():
        s = tw.sample(t)
        out[robot] = {"recorded_order": budget(t, s, slice(None)), "reverse_order": budget(t, s, slice(None, None, -1)),
                      "held_out": held_out(t, s), "corrected_twin": corrected_twin(t, s), "corrected_st": corrected_st(robot)}
    for r in out.values():
        seq, tri = r["recorded_order"]["sequential"], r["recorded_order"]["triage"]
        r["verdicts"] = {"pb1": seq["mean_pushes"] <= 80 and seq["found"] is not None and seq["found"] >= 0.95
                         and seq["others_called_share"] is not None and seq["others_called_share"] <= 0.05,
                         "pb2": tri["mean_pushes"] <= 40 and flag_rule(tri["found"], tri["others_called_share"])}
    write_json(OUT, out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    run()
