"""Keep all research report tables and headline claims synchronized with saved result JSONs."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from report import rebuild_safety_figure
from report.recovery import rebuild_recovery_figure, rebuild_speed_transfer_figure

ROOT = Path(__file__).parents[1]
REPORT_DIR = ROOT / "report" / "recovery"
RESULTS = ROOT / "results"

LEARNED_RECOVERY = (REPORT_DIR / "README.md").read_text(encoding="utf-8")
RECOVERY = json.loads((RESULTS / "self_found.json").read_text(encoding="utf-8"))
VALIDATION_PILOT = json.loads((RESULTS / "validation-pilot.json").read_text(encoding="utf-8"))
VALIDATION_FRESH = json.loads((RESULTS / "validation-fresh.json").read_text(encoding="utf-8"))
SEARCH_COMP = json.loads((RESULTS / "search-comparison.json").read_text(encoding="utf-8"))
SENSOR_FACTORIAL = json.loads((RESULTS / "sensor-factorial.json").read_text(encoding="utf-8"))
SPEED_TRANSFER = json.loads((RESULTS / "speed-transfer.json").read_text(encoding="utf-8"))
CLAIM = json.loads((RESULTS / "claim.json").read_text(encoding="utf-8"))
FUSED_MONITOR = json.loads((RESULTS / "fused-monitor.json").read_text(encoding="utf-8"))
UPLIFT_GATE = json.loads((RESULTS / "uplift-gate.json").read_text(encoding="utf-8"))
LATERAL_RECOVERY = json.loads((RESULTS / "lateral-recovery.json").read_text(encoding="utf-8"))


def pct(n: int) -> str:
    return f"{100 * n / 600:.1f}%"


@pytest.mark.parametrize(("robot", "hand"), [("g1", "quicker"), ("h1", "with_it_quick")])
def test_learned_recovery_report_matches_the_ten_second_results(robot: str, hand: str) -> None:
    watch = RECOVERY[robot]["watched_10_s"]
    assert watch["alarm_states"] == watch["runs"] == 600
    assert all(practice["adopted"] for practice in RECOVERY[robot]["practices"].values())
    before = watch["falls"]["carry_on"]
    falls = sorted(watch["falls"][name] for name in RECOVERY[robot]["practices"])
    row = (f"| 600 | {pct(before)} ({before}) | {pct(falls[0])[:-1]}–{pct(falls[-1])} ({falls[0]}–{falls[-1]}) | "
           f"| Met; hand-written best {pct(watch['falls'][hand])}")
    assert row in LEARNED_RECOVERY


def test_validation_report_matches_saved_pilot_fresh_and_search_results() -> None:
    text = (REPORT_DIR / "validation.md").read_text(encoding="utf-8")
    modes = (
        ("Exact contact, noise off", "exact"),
        ("Estimated contact, noise off", "contact"),
        ("Exact contact, full noise", "noise"),
        ("Estimated contact, full noise", "both"),
    )
    for label, key in modes:
        g1 = VALIDATION_PILOT["g1"][key]["disturbed"]
        h1 = VALIDATION_PILOT["h1"][key]["disturbed"]
        g1_cell = f"{g1['carry_on']['falls']} / {g1['gyro']['falls']} / {g1['velocity']['falls']}"
        h1_cell = f"{h1['carry_on']['falls']} / {h1['gyro']['falls']} / {h1['velocity']['falls']}"
        assert f"| {label} | {g1_cell} | {h1_cell} |" in text

    for robot in ("g1", "h1"):
        cell = VALIDATION_FRESH[robot]["both"]
        assert cell["meets_rule"] is False
        dist = cell["disturbed"]
        assert f"| {robot.upper()} | {dist['carry_on']['falls']} ({dist['carry_on']['falls_per_100']:.1f} per 100) | {dist['gyro']['falls']} ({dist['gyro']['falls_per_100']:.1f}) | {dist['velocity']['falls']} ({dist['velocity']['falls_per_100']:.1f}) |" in text

    for method, label in (("thompson", "Thompson"), ("static", "Static"), ("contextual", "Contextual")):
        blocks = [row for row in SEARCH_COMP if row["method"] == method]
        assert len(blocks) == 2
        assert all(not b["adopted"] for b in blocks)
        b0, b1 = blocks
        row_str = (
            f"| {label} | {b0['total_practice_falls']} / {b1['total_practice_falls']} | "
            f"{b0['finalist_confirmation_falls']} / {b0['carry_on_confirmation_falls']} and "
            f"{b1['finalist_confirmation_falls']} / {b1['carry_on_confirmation_falls']} | "
            f"0 / 2 | {b0['held_out_falls']} / {b1['held_out_falls']} |"
        )
        assert row_str in text
        assert f"{b0['finalist_held_out_falls']} and {b1['finalist_held_out_falls']}" in text


def test_sensor_factorial_report_matches_saved_results() -> None:
    text = (REPORT_DIR / "sensor-factorial.md").read_text(encoding="utf-8")
    for robot in ("g1", "h1"):
        res = SENSOR_FACTORIAL["results"][robot]
        assert res["meets_rule"] is False
        both = res["cells"]["both"]["disturbed"]
        comp = both["velocity_against_gyro"]
        assert (
            f"| {robot.upper()} | {both['carry_on']['falls']}/{both['runs']} | "
            f"{both['gyro']['falls']}/{both['runs']} | {both['velocity']['falls']}/{both['runs']} | "
            f"+{100 * comp['difference_in_fall_rate']:.1f}" in text
        )
        assert f" {comp['falls_prevented']} / {comp['falls_caused']} |" in text
    for label, mode in (
        ("Exact, noise off", "exact"),
        ("Estimated, noise off", "contact"),
        ("Exact, noise on", "noise"),
        ("Estimated, noise on", "both"),
    ):
        g1 = SENSOR_FACTORIAL["results"]["g1"]["cells"][mode]["matched_64"]
        h1 = SENSOR_FACTORIAL["results"]["h1"]["cells"][mode]["matched_64"]
        assert f"| {label} | {g1['gyro']['falls']} / {g1['velocity']['falls']} | {h1['gyro']['falls']} / {h1['velocity']['falls']} |" in text


def test_speed_transfer_report_matches_saved_results() -> None:
    text = (REPORT_DIR / "speed-transfer.md").read_text(encoding="utf-8")
    res = SPEED_TRANSFER["result"]
    assert res["passes_pilot_rule"] is True
    assert f"**{res['gain_at_five_per_100']:.1f} fewer falls per 100 pushes**" in text
    for idx, tries in enumerate(SPEED_TRANSFER["plan"]["checkpoints"]):
        means = {
            method: float(np.mean([block[method][idx]["test_falls"] for block in res["blocks"]]))
            for method in ("reuse", "memory", "fresh")
        }
        assert f"| {tries} | {means['reuse']:.2f} | {means['memory']:.2f} | {means['fresh']:.2f} |" in text


def test_claim_report_matches_saved_results() -> None:
    text = (REPORT_DIR / "claim.md").read_text(encoding="utf-8")
    for robot in ("g1", "h1"):
        part = CLAIM[robot]
        for trigger in ("velocity", "gyro", "blind"):
            t = part["triggers"][trigger]
            falls = t["falls_all_episodes"]
            paired = t["all_episodes"]
            assert (
                f"| {trigger} | {t['alarms']} / {t['runs']} | {falls['response']} | "
                f"{falls['carry_on']} | {paired['falls_prevented']} | {paired['falls_caused']} | {t['falls_on_misses']} |" in text
            )
        knob_vals = " | ".join(str(v) for v in part["knobs"]["falls"].values())
        assert f"| Falls | {knob_vals} |" in text
        contact = part["contact"]
        assert f"carry on fell {contact['falls']['carry_on']} times and the frozen response {contact['falls']['response']} times." in text


def test_fused_monitor_report_matches_saved_results() -> None:
    text = (REPORT_DIR / "fused-monitor.md").read_text(encoding="utf-8")
    for robot in ("g1", "h1"):
        s = FUSED_MONITOR[robot]["summary"]
        assert (
            f"| {robot.upper()} | {s['carry_on']['falls']}/{s['runs']} | {s['gyro']['falls']}/{s['runs']} | "
            f"{s['raw_velocity']['falls']}/{s['runs']} | {s['imu_kinematics']['falls']}/{s['runs']} | "
            f"{s['fused']['falls']}/{s['runs']} |" in text
        )


def test_uplift_gate_report_matches_saved_results() -> None:
    text = (REPORT_DIR / "uplift-gate.md").read_text(encoding="utf-8")
    for robot in ("g1", "h1"):
        r = UPLIFT_GATE[robot]
        f = r["falls"]
        assert (
            f"| {robot.upper()} | {f['carry_on']}/{r['holdout_runs']} | {f['always_act_gyro']}/{r['holdout_runs']} | "
            f"{f['capture_point_gate']}/{r['holdout_runs']} | {f['tlearner_tau0']}/{r['holdout_runs']} | "
            f"{f['uplift_gate']}/{r['holdout_runs']} | {f['oracle_carry_gyro']}/{r['holdout_runs']} | "
            f"{f['oracle_three_options']}/{r['holdout_runs']} | {r['acted_episodes']} |" in text
        )
    st = UPLIFT_GATE["speed_transfer"]
    for key, label in (("cohort_410", "Pilot holdout (`410000`)"), ("cohort_420", "Audit holdout (`420000`)")):
        c = st[key]
        f = c["falls"]
        assert (
            f"| {label} | {c['runs']} ({c['choice_sensitive_cases']}) | {f['carry_on']} | {f['quicker']} | "
            f"{f['binary_uplift_raw']} | {f['multi_action_argmin_raw']} | {f['cv_gated_selector']} | {f['oracle_4_action']} |" in text
        )


def test_lateral_recovery_report_matches_saved_results() -> None:
    text = (REPORT_DIR / "lateral-recovery.md").read_text(encoding="utf-8")
    ch = LATERAL_RECOVERY["selected_challenger"]
    p = LATERAL_RECOVERY["pooled_192"]
    f = p["falls"]
    assert f"| Pooled (192 pushes) | {p['runs']} | {f['carry_on']} | {f['quicker']} | {f[ch]} |" in text


def test_figure_rebuild_scripts_respect_output_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for mod, filename in (
        (rebuild_safety_figure, "safety.png"),
        (rebuild_recovery_figure, "recovery.png"),
        (rebuild_speed_transfer_figure, "speed.png"),
    ):
        out = tmp_path / filename
        monkeypatch.setattr(sys, "argv", ["prog", "--output", str(out)])
        mod.main()
        assert out.is_file() and out.stat().st_size > 1000


def anchors(path: Path) -> set[str]:
    """GitHub's heading anchors: lower case, punctuation dropped, spaces to hyphens, repeats numbered."""
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
    seen: dict[str, int] = {}
    out = set()
    for heading in re.findall(r"^#{1,6} (.+)$", text, flags=re.M):
        slug = re.sub(r"[^\w\- ]", "", heading.replace("`", "").replace("*", "").strip().lower()).replace(" ", "-")
        n = seen[slug] = seen.get(slug, -1) + 1
        out.add(f"{slug}-{n}" if n else slug)
    return out


@pytest.mark.parametrize("doc", [ROOT / "README.md", *sorted((ROOT / "report").rglob("*.md"))], ids=lambda p: p.relative_to(ROOT).as_posix())
def test_every_relative_link_and_anchor_resolves(doc: Path) -> None:
    text = re.sub(r"```.*?```", "", doc.read_text(encoding="utf-8"), flags=re.S)
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        path, _, anchor = target.partition("#")
        linked = (doc.parent / path).resolve() if path else doc
        assert linked.exists(), f"{doc.name}: {target}"
        if anchor and linked.suffix == ".md":
            assert anchor in anchors(linked), f"{doc.name}: {target}"
