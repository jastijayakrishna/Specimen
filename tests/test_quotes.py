"""The numbers written by hand in the README and the paper are those of the saved results."""

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from report import render_video
from robot import (
    ageing,
    ageing_calendar,
    ageing_everyday,
    ageing_motors,
    ageing_rivals,
    ageing_stronger,
    ageing_worlds,
    brains,
    gearbox,
    informed,
    layer,
    real_g1,
    real_g1_loads,
    repeated,
    retrained,
    simulated,
    stop,
)
from robot.checkpoint import read_json, read_trials
from robot.paths import ROOT
from robot.stats import at_least


def text(path: Path) -> str:
    """A document in plain words; the README together with the page that holds all its results."""
    return " ".join(" ".join(p.read_text(encoding="utf-8") for p in ([path, ROOT / "report" / "results.md"] if path.name == "README.md" else [path])).replace("*", "").split())


def pc(x: float) -> int:
    return int(100 * x + 0.5 + 1e-9)


def kept_though_dangerous(t: dict[str, Any]) -> tuple[int, int]:
    """Robot-ages the twin keeps in service, and how many of them fall at least DANGER more often than new robots."""
    twins, falls = np.array(t["twins"]["self"], float).mean(2) - np.mean(t["twin_new"]), np.array(t["falls"]["self"], float).mean(2)
    serving = np.cumprod(~at_least(twins, simulated.DANGER), axis=1).astype(bool)
    return int(at_least(falls[:, 1:] - np.mean([f[0] for f in t["falls"]["reflex"]]), simulated.DANGER)[serving].sum()), int(serving.sum())


def test_the_readme_and_the_paper_quote_the_results() -> None:
    ag, ar, ah, cap, rg = (read_json(p) for p in (ageing.OUT, ageing_rivals.OUT, ageing_worlds.OUT, ageing_worlds.OUT2, real_g1.OUT))
    g, h, back = ag["g1"], ag["h1"], rg["rg3"]["read_back"]
    rate = {arm: [[pc(x) for x in r["fall_rate"][arm]] for r in (g, h)] for arm in g["fall_rate"]}
    kept = kept_though_dangerous(read_trials(ageing.TRIALS)["g1"])
    readme, paper = text(ROOT / "README.md"), text(ROOT / "report" / "paper.typ")
    stiff, integral = ([pc(ar[r]["removed"][arm]["value"]) for r in ("g1", "h1")] for arm in ("stiffer", "integral"))
    stiff_new = pc(ar["g1"]["fall_rate"]["stiffer"][0])
    self, none, fleets = rate["self"], rate["reflex"], rate["fleet"]
    assert none[0][2] == none[1][2]
    for quote in (f"robots fall on {self[0][2]}% (G1) and {self[1][2]}% (H1) of hard pushes instead of {none[0][2]}%",
                  f"without correction they climb to {none[0][3]} and {none[1][3]}, with each robot correcting its own wear to {self[0][3]} and {self[1][3]}",
                  f"a correlation of {back['hips_knees']['friction']['corr']:.2f} at the hips and knees and {back['ankles']['friction']['corr']:.2f} at the ankles",
                  f"({pc(rg['rg3']['removed']['all joints']['value'])}%), against {pc(g['removed']['self']['value'])}% with simulated sensors",
                  f"making every joint stiffer removes {stiff[0]}% (G1) and {stiff[1]}% (H1)", f"The textbook integral term removes {integral[0]}% on the G1 and adds falls on the H1",
                  f"Reading its own wear removes {pc(g['removed']['self']['value'])}% and {pc(h['removed']['self']['value'])}%", f"In {kept[0]} of the {kept[1]} cases"):
        assert quote in readme, quote
    assert f"carries {g['wear_carried']['value']:.1f} times (G1) or {h['wear_carried']['value']:.1f} times (H1) the wear" in readme
    wr = read_json(retrained.OUT)["g1"]["physx"]
    old = {arm: [pc(x) for x in wr["fall_rate"][arm]] for arm in ("trained", "both")}
    assert f"Trained on worn robots: {old['trained'][0]} when new, {old['trained'][3]} at the end. Correcting its own wear: {self[0][0]} and {self[0][3]}. Both: {old['both'][0]} and {old['both'][3]}" in readme
    assert [t < s for t, s in zip(old["trained"], self[0], strict=True)] == [True, True, False, False]        # "better on new and half-worn G1s"; from the design life on the reading
    assert stiff_new > 2 * none[0][0] and ar["h1"]["removed"]["integral"]["ci95_with_pushes"][1] < 0       # "more than twice as often", "adds falls on the H1"
    walks = [[r[k][-1]["walks_fell"] for r in (g, h)] for k in ("checks_never", "checks_self")]
    for quote in (f"drop by {pc(g['removed']['self']['value'])}% (Unitree G1) and {pc(h['removed']['self']['value'])}% (H1)",
                  f"from {none[0][0]} to {none[0][2]} in 100 (G1) and from {none[1][0]} to {none[1][2]} (H1)", f"fall on {self[0][2]} and {self[1][2]}.", f"it leaves {fleets[0][2]} and {fleets[1][2]}.",
                  f"fell in {walks[0][0]} and {walks[0][1]} of {ageing.ROBOTS * ageing.EACH} walks, corrected ones in {walks[1][0]} and {walks[1][1]}",
                  f"({pc(ah['g1']['one bad joint']['removed']['fleet']['value'])}% of wear's falls removed on the G1)",
                  f"removes {pc(ah['h1']['one bad joint']['removed']['self']['value'])}% on the H1 but {pc(ah['g1']['one bad joint']['removed']['self']['value'])}% on the G1",
                  f"readings remove {pc(g['removed']['self']['value'])}% on the same robots.", f"in {kept[0]} of {kept[1]} cases",
                  f"take a new G1 from {none[0][0]} to {stiff_new} falls in 100", f"one G1 knee got {ah['g1']['heat']['dose']['self']['most']:.0f}"):
        assert quote in paper, quote
    assert pc(g["removed"]["bare"]["value"]) == pc(h["removed"]["bare"]["value"])                      # "on both robots"
    assert all(r[w][k]["ci95"][1] < 0 for r in (ah["g1"], ah["h1"]) for w in ageing_worlds.WORLDS for k in ("self_minus_none", "self_minus_fleet"))      # "in all twelve cases"
    assert max(abs(r["capped_minus_self"]["value"]) for r in cap.values()) < 0.02                      # the cap "cost nothing in falls"
    for robot in ("g1", "h1"):                                                                         # "in all 32 robots the reader named the bad joint at the first check"
        t = read_trials(ageing_worlds.TRIALS)[robot]["one bad joint"]
        for body, life in zip(t["bodies"], t["lives"], strict=True):
            first, bad = life["self"][0], int(np.argmax(body["wear"]["strength"]))
            assert int(np.argmax(first["loss"])) == bad == int(np.argmax(np.array(first["friction"]) / simulated.quiet_torques(robot)))


def test_the_limits_beside_the_results_are_quoted_right() -> None:
    readme, paper = text(ROOT / "README.md"), text(ROOT / "report" / "paper.typ")
    counts, back = read_json(gearbox.OUT)["counts"], read_json(real_g1.OUT)["rg3"]["read_back"]
    hips = back["hips_knees"]
    assert f"with a correlation of {hips['friction']['corr']:.2f} for friction and {hips['loss']['corr']:.2f} for lost strength" in paper
    assert "#gb.named of 15 motions (our target: 12) and gave false alarms in #gb.false_alarm (at most 3 allowed)" in paper and len(gearbox.TEST) == 15
    timed = sum(read_json(gearbox.OUT)[op]["slower_checks_before_the_end"] is not None for op in gearbox.TEST)
    assert f"named the right joint in {counts['named']} of 15 motions and gave false alarms in {counts['false_alarm']}." in paper and f"timing the arm's cycle alone showed the failure in {timed}." in paper
    home = read_trials(retrained.TRIALS)["g1"]["home"]
    gap = ageing.intervals({arm: home[arm] for arm in ("self", "trained")})(lambda r, p: (r["self"][p, 2] - r["trained"][p, 2]).mean())
    points, low, high = (f"{100 * x:.1f}".replace("-", "−") for x in (gap["value"], *gap["ci95_with_pushes"]))
    for quote in (f"in {counts['named']} of {len(gearbox.TEST)} motions (12 were needed) and gave false alarms in {counts['false_alarm']}",
                  f"{pc(1 - back['hips_knees']['friction']['slope'])}% too small and {pc(back['ankles']['friction']['slope'] - 1)}% too large", f"({points} points, {low} to {high})"):
        assert quote in readme, quote
    worn = read_trials(ageing_worlds.TRIALS)["g1"]["one bad joint"]
    ankle = np.array([int(np.argmax(body["wear"]["strength"])) % 6 >= 4 for body in worn["bodies"]])
    new, none, own = (np.array(worn["falls"][arm], float).mean(1) for arm in ("new", "none", "self"))
    share = [pc(1 - (own[m] - new[m]).mean() / (none[m] - new[m]).mean()) for m in (ankle, ~ankle)]
    assert f"{ankle.sum()} of 16 G1s, but no H1, drew a bad ankle, where it removes {share[0]}%, against {share[1]}% at the G1's hips and knees" in paper


def test_realistic_motors_are_quoted_right() -> None:
    rm, ag = read_json(ageing_motors.OUT), read_json(ageing.OUT)
    readme, paper, notes = (text(ROOT / p) for p in ("README.md", "report/paper.typ", "report/notes.md"))
    rate = {arm: [[pc(x) for x in rm[r]["fall_rate"][arm]] for r in ("g1", "h1")] for arm in ageing_motors.ARMS}
    gone, ideal = ([pc(d[r]["removed"][arm]["value"]) for r in ("g1", "h1")] for d, arm in ((rm, "repaired"), (ag, "self")))
    own, none = ([x[2] for x in rate[arm]] for arm in ("repaired", "reflex"))
    spans = [f"{pc(x['value'])}% ({pc(x['ci95_with_pushes'][0])} to {pc(x['ci95_with_pushes'][1])})" for x in (rm[r]["removed"]["repaired"] for r in ("g1", "h1"))]
    assert f"falls on {own[0]}% (G1) and {own[1]}% (H1) of the pushes instead of {none[0]}% and {none[1]}%. Over the worn ages it loses {spans[0]} and {spans[1]} of the falls" in readme
    assert f"removes {ideal[0]}% (G1) and {ideal[1]}% (H1) of the falls that wear adds; with realistic ones {gone[0]}% and {gone[1]}%" in readme
    assert f"{gone[0]}% and {gone[1]}% of wear's falls still go away" in paper
    assert f"{own[0]} in 100 instead of {none[0]} (G1) and {own[1]} instead of {none[1]} (H1)" in paper
    assert rm["verdicts"] == {"rm1": True, "rm2": True, "rm3": True, "rm4": False} and rm["g1"]["verdicts"]["rm4"]
    for name, arm in (("Uncorrected", "reflex"), ("Published reader and correction", "self"), ("Repaired", "repaired")):
        assert f"| {name} | {' | '.join(', '.join(map(str, x)) for x in rate[arm])} |" in notes, name
    for r in ("g1", "h1"):
        for gap in ("repaired_minus_reflex", "repaired_minus_self", "self_minus_reflex"):
            value, low, high = (f"{100 * x:.1f}".replace("-", "−") for x in (rm[r][gap]["value"], *rm[r][gap]["ci95_with_pushes"]))
            assert f"{value} ({low} to {high})" in notes, (r, gap)
    falls = {r: {arm: np.array(f)[:, 1:] for arm, f in t["falls"].items()} for r, t in read_trials(ageing_motors.TRIALS).items()}
    saved, caused = zip(*(((f["reflex"] > f["repaired"]).sum(), (f["reflex"] < f["repaired"]).sum()) for f in (falls["g1"], falls["h1"])), strict=True)
    assert f"prevented {saved[0]:,} falls and caused {caused[0]} on the G1, {saved[1]:,} and {caused[1]} on the H1" in notes
    assert all((f["repaired"].mean((1, 2)) <= f["reflex"].mean((1, 2))).all() for f in falls.values())       # "no robot of the 48 fell more"
    worse = {r: 100 * (f["repaired"].mean(2) - f["reflex"].mean(2)) for r, f in falls.items()}
    assert f"at single ages {(worse['h1'] > 0).sum()} of the H1s' 72 cases were worse, by at most {worse['h1'].max():.1f} falls per 100, and none of the G1s'" in notes and (worse["g1"] <= 0).all()


def test_everyday_life_is_quoted_right() -> None:
    el, trials = read_json(ageing_everyday.OUT), read_trials(ageing_everyday.TRIALS)
    readme, notes = text(ROOT / "README.md"), text(ROOT / "report" / "notes.md")
    rate = {arm: [[pc(x) for x in el[r]["fall_rate"][arm]] for r in ("g1", "h1")] for arm in ageing_everyday.ARMS}
    own, none = ([x[2] for x in rate[arm]] for arm in ("everyday", "reflex"))
    wrong = {arm: [100 * el[r][f"checks_{arm}"]["badly_wrong"] for r in ("g1", "h1")] for arm in ("everyday", "repaired")}
    assert f"robots fall on {own[0]}% (G1) and {own[1]}% (H1) of the pushes instead of {none[0]}% and {none[1]}%" in readme
    assert f"{wrong['everyday'][0]:.1f}% and {wrong['everyday'][1]:.1f}% of its joint readings are badly wrong, against {wrong['repaired'][0]:.0f}% and {wrong['repaired'][1]:.0f}% before" in readme
    assert f"the old, wrong reader does better ({rate['repaired'][0][2]}%)" in readme
    assert el["verdicts"] == {"el1": True, "el2": True, "el3": True, "el4": False, "el5": False, "el6": True}
    spans = [f"{pc(x['value'])}% ({pc(x['ci95_with_pushes'][0])} to {pc(x['ci95_with_pushes'][1])})" for x in (el[r]["removed"]["everyday"] for r in ("g1", "h1"))]
    assert f"they lose {spans[0]} and {spans[1]} of the falls that wear adds" in readme and f"{spans[0]} of wear's falls on the G1, {spans[1]} on the H1" in notes
    assert f"falls {100 * el['h1']['everyday_minus_perfect']['value']:.0f} per 100 more often than a robot told its true wear" in readme
    truth = [ageing.intervals(trials[r]["falls"], 8)(lambda v, p: (v["repaired"][p][:, 1:] - v["perfect"][p][:, 1:]).mean()) for r in ("g1", "h1")]
    old = [f"{100 * x['value']:+.1f} falls per 100, {100 * x['ci95_with_pushes'][0]:.1f} to {100 * x['ci95_with_pushes'][1]:.1f}".replace("-", "−") for x in truth]
    assert old[0] in notes and old[1].replace(" falls per 100", "") in notes
    fell = [el[r]["checks_everyday"]["walks_fell"] for r in ("g1", "h1")]
    assert f"in {fell[0][5]} of 96 check walks at 1.25 design lives on the G1 and in {fell[1][5]} on the H1, at 1.0 in {fell[0][4]} and {fell[1][4]}" in notes and f"fell in {fell[1][5]} of 96 walks without any push" in readme
    unread = [el[r]["unread"] for r in ("g1", "h1")]
    assert f"{sum(x['joints'] for x in unread)} of {sum(x['of_joints'] for x in unread):,} joint readings were marked unread, and {sum(x['whole_checks'] for x in unread)} whole checks" in notes
    worse = [int((np.mean(trials[r]["falls"]["everyday"], 2)[:, 1:] > np.mean(trials[r]["falls"]["reflex"], 2)[:, 1:]).sum()) for r in ("g1", "h1")]
    assert f"at single ages {worse[0]} of the G1s' 72 cases were worse and {worse[1]} of the H1s'" in notes
    for name, arm in (("Uncorrected", "reflex"), ("Stage RM's reader", "repaired"), ("New reader", "everyday"), ("Told its true wear", "perfect")):
        assert f"| {name} | {' | '.join(', '.join(map(str, x)) for x in rate[arm])} |" in notes, name
    read: dict[str, list[float]] = {}
    for r in ("g1", "h1"):
        for gap in ("everyday_minus_reflex", "everyday_minus_repaired", "everyday_minus_perfect", "everyday_minus_reflex_new"):
            value, low, high = (f"{100 * x:.1f}".replace("-", "−") for x in (el[r][gap]["value"], *el[r][gap]["ci95_with_pushes"]))
            assert f"{value} ({low} to {high})" in notes, (r, gap)
        t, ages = trials[r], np.array(ageing_everyday.CHECKS)[:, None]
        true = ages * np.array([b["wear"]["friction"] for b in t["bodies"]])[:, None]
        read[r] = [true[true >= 1.5].mean(), *((np.array([[x["friction"] for x in life] for life in t["lives"][arm]]) / t["torque"])[true >= 1.5].mean() for arm in ("everyday", "repaired"))]
        bad = [(np.abs(np.array([x[k]["loss"] for x in t["lives"]["everyday"]]) - age * np.array([b["wear"]["strength"] for b in t["bodies"]])) > 0.2)
               | (np.abs(np.array([x[k]["friction"] for x in t["lives"]["everyday"]]) / t["torque"] - age * np.array([b["wear"]["friction"] for b in t["bodies"]])) > 0.75) for k, age in enumerate(ageing_everyday.CHECKS)]
        assert f"{', '.join(f'{100 * x.mean():.1f}'.replace('0.0', '0') for x in bad)}% on the {r.upper()}" in notes
        assert (np.mean(t["falls"]["everyday"], 2)[:, 1:].mean(1) <= np.mean(t["falls"]["reflex"], 2)[:, 1:].mean(1)).all()

    (a, b, c), (d, e, f) = ([f"{x:.2f}" for x in read[r]] for r in ("g1", "h1"))
    assert f"{a} on average on the G1 and {d} on the H1, were read as {b} and {e}; Stage RM's reader read {c} and {f}" in notes


def test_the_stronger_correction_is_quoted_right() -> None:
    sc, trials = read_json(ageing_stronger.OUT), read_trials(ageing_stronger.TRIALS)
    notes = text(ROOT / "report" / "notes.md")
    for name, arm in (("Uncorrected", "reflex"), ("Stage RM's reader", "repaired"), ("New reader, present correction", "everyday"),
                      ("New reader, stronger correction", "stronger"), ("Stiffer by 1.5, no reading", "stiffer")):
        assert f"| {name} | {' | '.join(', '.join(str(pc(x)) for x in sc[r]['fall_rate'][arm]) for r in ('g1', 'h1'))} |" in notes, name
    for r in ("g1", "h1"):
        exact = ageing.intervals(trials[r]["falls"], 8)
        for other, ages in (("everyday", slice(1, None)), ("stiffer", slice(1, None)), ("repaired", slice(1, None)), ("reflex", slice(0, 1))):
            x = exact(lambda v, p, other=other, ages=ages: (v["stronger"][p][:, ages] - v[other][p][:, ages]).mean())
            value, low, high = (f"{100 * y:.1f}".replace("-", "−") for y in (x["value"], *x["ci95_with_pushes"]))
            assert f"{'' if value[0] == '−' else '+'}{value} ({low} to {high})" in notes, (r, other)
        new, old = (f"{pc(x['value'])}% ({pc(x['ci95_with_pushes'][0])} to {pc(x['ci95_with_pushes'][1])})" for x in (exact(ageing.removed(arm)) for arm in ("stronger", "everyday")))
        assert f"{new.split(' (')[0]} {'of wear' + chr(39) + 's falls ' if r == 'g1' else ''}({new.split(' (')[1]}, the present correction {old}" in notes, r
    heat = [np.median(ageing_stronger.hottest(trials[r], "stronger")) / np.median(ageing_stronger.hottest(trials[r], "everyday")) for r in ("g1", "h1")]
    assert f"carries {heat[0]:.2f} times what it carries with the present correction on the G1 and {heat[1]:.2f} times on the H1" in notes
    rate = {r: {arm: np.array(f, float)[:, 1:].mean((1, 2)) for arm, f in t["falls"].items()} for r, t in trials.items()}
    worse = 100 * (rate["h1"]["stronger"] - rate["h1"]["everyday"])
    assert f"Of the H1s {(worse > 0).sum()} of 24 fell more, by at most {worse.max():.1f} per 100" in notes and (rate["g1"]["stronger"] < rate["g1"]["everyday"]).all()
    assert all((x["stronger"] <= x["reflex"]).all() for x in rate.values())


def test_the_average_reading_as_a_rival_is_quoted_right() -> None:
    sc, aged, own, rival = read_json(ageing_stronger.OUT), read_trials(ageing.TRIALS), read_trials(ageing_stronger.TRIALS), read_trials(ageing_calendar.TRIALS)
    readme, paper, notes, wrong = (text(ROOT / p) for p in ("README.md", "report/paper.typ", "report/notes.md", "ERRATUM.md"))
    both = ("g1", "h1")
    rate = {arm: [pc(sc[r]["fall_rate"][arm][2]) for r in both] for arm in ("stronger", "everyday", "reflex")}
    assert f"G1s fall on {rate['stronger'][0]}% of the pushes instead of {rate['everyday'][0]}% with the correction of result 3 and {rate['reflex'][0]}% without one" in readme
    gone = [sc[r]["removed"]["stronger"] for r in both]
    assert f"it removes {pc(gone[0]['value'])}% ({pc(gone[0]['ci95_with_pushes'][0])} to {pc(gone[0]['ci95_with_pushes'][1])}) of the falls" in readme
    assert f"loses {pc(gone[0]['value'])}% (G1) and {pc(gone[1]['value'])}% (H1) of wear's falls" in paper
    assert f"carries {sc['h1']['hottest_motor']['stronger'] / sc['h1']['hottest_motor']['everyday']:.2f} times the load" in readme
    assert "(by {:.1f} and {:.1f} per 100), but the stiffer robot".format(*(-100 * sc[r]["stronger_minus_stiffer"]["value"] for r in both)) in readme
    assert "(by {:.1f} and {:.1f} falls per 100)".format(*(100 * np.mean(np.subtract(aged[r]["falls"]["fleet"], aged[r]["falls"]["self"], dtype=float)[:, 1:]) for r in both)) in readme
    met, best = {}, {}
    for r in both:
        falls = own[r]["falls"] | {f"average {arm}": f for arm, f in rival[r]["falls"].items()}
        exact = ageing.intervals(falls, 8)
        new = exact(lambda v, p: (v["stiffer"][p][:, 0] - v["reflex"][p][:, 0]).mean())
        assert "{:+.1f} ({:.1f} to {:.1f})".format(*(100 * y for y in (new["value"], *new["ci95_with_pushes"]))).replace("-", "−") in notes
        if r == "g1":
            half, gone_too = exact(lambda v, p: (v["everyday"][p][:, 1] - v["stiffer"][p][:, 1]).mean()), exact(ageing.removed("stiffer"))
            assert "at half a life clearly worse, +{:.1f} ({:.1f} to {:.1f})".format(*(100 * y for y in (half["value"], *half["ci95_with_pushes"]))) in notes
            assert "The stiffer G1 loses {}% ({} to {}) of wear's falls".format(*map(pc, (gone_too["value"], *gone_too["ci95_with_pushes"]))) in notes
        for a, b in (("stronger", "average stronger"), ("everyday", "average everyday"), ("average stronger", "stiffer"), ("average stronger", "everyday"), ("everyday", "stiffer")):
            x = exact(lambda v, p, a=a, b=b: (v[a][p][:, 1:] - v[b][p][:, 1:]).mean())
            value, low, high = (f"{100 * y:.1f}".replace("-", "−") for y in (x["value"], *x["ci95_with_pushes"]))
            assert f"{value} ({low} to {high})" in notes, (r, a)
            met[r, a, b], best[r, a, b] = x["ci95_with_pushes"][1] < 0, [value, low, high]
    clear = {("g1", "stronger", "average stronger"), ("g1", "average stronger", "stiffer"), ("h1", "average stronger", "stiffer"), ("g1", "average stronger", "everyday"), ("h1", "everyday", "stiffer")}
    assert {k for k, v in met.items() if v} == clear
    more, less, most = best["g1", "everyday", "stiffer"]
    assert f"({more} falls per 100 more, {less} to {most})" in readme and f"(+{more}, {less} to {most})" in paper
    (value, high, low), other = ([x[1:] for x in best[r, "stronger", "average stronger"]] for r in both)
    assert f"the gap shrinks to {value} on the G1 and {other[0]} on the H1" in readme
    assert f"{value} falls per 100 ({low} to {high}) on the G1, and by an unclear {other[0]} on the H1" in paper and f"({value} falls per 100, {low} to {high})" in wrong
    for name, arm in (("Stronger", "stronger"), ("Present", "everyday")):
        assert f"| {name} correction, average reading | {' | '.join(', '.join(str(pc(y)) for y in np.array(rival[r]['falls'][arm], float).mean((0, 2))) for r in both)} |" in notes
    def hot(r: str, x: Any) -> float:
        return float(np.median((np.array(x) / np.array(own[r]["torque"]) ** 2).max(1)))
    heat = {arm: [hot(r, rival[r]["heat"][arm]) for r in both] for arm in ageing_calendar.HEATED}
    mine = {arm: [float(np.median(ageing_stronger.hottest(own[r], arm))) for r in both] for arm in ageing_calendar.ARMS}
    assert ("own reading: present {:.1f} and {:.1f}, stronger {:.1f} and {:.1f}): uncorrected {:.1f} and {:.1f}, stiffer {:.1f} and {:.1f}, average reading with the present correction {:.1f} and {:.1f}, "
            "with the stronger one {:.1f} and {:.1f}.").format(*mine["everyday"], *mine["stronger"], *heat["reflex"], *heat["stiffer"], *heat["everyday"], *heat["stronger"]) in notes


def test_telling_the_controller_its_wear_is_quoted_right() -> None:
    saved, t = read_json(informed.OUT), read_trials(informed.TRIALS)
    readme, paper, notes = (text(ROOT / p) for p in ("README.md", "report/paper.typ", "report/notes.md"))
    results = notes.split("## Stage TL results")[1]
    falls = {arm: np.array(f, float) for arm, f in t["falls"].items()}
    rate = {arm: [pc(x) for x in f.mean((0, 2))] for arm, f in falls.items()}
    for arm, x in rate.items():
        assert f"| {arm} | {', '.join(map(str, x))} |" in results, arm
    exact, worn, new = ageing.intervals(t["falls"], 8), slice(1, None), slice(0, 1)

    def gap(a: str, b: str, ages: slice = worn) -> str:
        x = exact(lambda v, p: (v[a][p][:, ages] - v[b][p][:, ages]).mean())
        value, low, high = (f"{100 * y:.1f}".replace("-", "−") for y in (x["value"], *x["ci95_with_pushes"]))
        return f"{'' if value[0] == '−' else '+'}{value} ({low} to {high})"

    for name, quote in (("Untold less today: ", gap("untold", "today")), ("Own less untold: ", gap("own", "untold")), ("Own less average: ", gap("own", "average")), ("Own less untold average: ", gap("own", "untold average")),
                        ("Own less wrong leg: ", gap("own", "wrong leg")), ("met. Own less today: ", gap("own", "today")), ("when new: met. Own less today: ", gap("own", "today", new)), ("Untold less untold average: ", gap("untold", "untold average"))):
        assert name + quote in results, name
    assert f"*untold none* falls {gap('untold none', 'today')[1:]} per 100 more often".replace("*", "") in results
    assert "carries {own:.2f} with own and {today:.2f} with today (squares of the quiet torque); {untold:.2f} with untold".format(**saved["hottest_motor"]) in results
    assert f"with the wrong leg's wear {pc((falls['own'] != falls['wrong leg']).mean())}% of the pushes ended differently" in results
    assert all((falls[arm].mean((0, 2)) < falls["today"].mean((0, 2))).all() for arm in ("own", "untold"))
    for name, share, following in (("told", "19.75", "0.102"), ("untold", "19.0", "0.097")):
        course = {i: (score, fell) for i, score, fell in saved["training"][name]["validation"]}
        kept = saved["training"][name]["kept"]
        assert kept == max(course, key=lambda i: course[i][0]) and course[kept][1] == float(share) / 100 and f"{saved['quiet_walks'][name]['error']:.3f}" == following
        assert f"{'Round ' if name == 'told' else 'round '}{kept + 1} " in results and f"({share}%)" in results and f"{following} ({name})" in results
        practice = [np.mean([x["return"] for x in t["brains"][name]["history"] if "return" in x and a <= x["iteration"] + 1 < a + 20]) for a in (81, 101)]
        assert f"from {practice[0]:.3f} to {practice[1]:.3f}" in results and course[-1][1] == 0.29 and "29% fell at the start" in results
    step = [np.mean([x["rate"] for x in b["history"] if "rate" in x and x["iteration"] <= b["iteration"]]) for b in t["brains"].values()]
    assert "({:.6f} against {:.6f} on average".format(*step) in results
    network = informed.Told(np.array(t["brains"]["told"]["weights"], np.float32), 12).net.state_dict()["memory.weight_ih_l0"].numpy()
    assert "reached {1:.3f}, against {0:.2f} for".format(*(np.sqrt((network[:, x] ** 2).mean()) for x in (slice(47), slice(47, None)))) in results
    at_life = [rate[arm][2] for arm in ("untold", "today", "untold none")]
    assert "falls on {}% of the pushes at the design life, against {}% for Unitree's with the same correction. Without the correction the trained one falls on {}%, but".format(*at_life) in readme
    assert "the untold one falls on {}% of 24 new robots' pushes (Unitree's: {}%)".format(*at_life) in paper
    value, rest = gap("own", "average").split(" (")
    assert f"({value}, {rest}" in readme
    own = exact(lambda v, p: (v["untold average"][p][:, worn] - v["untold"][p][:, worn]).mean())
    assert "({:.1f}, {:.1f} to {:.1f}; worked out".format(*(100 * y for y in (own["value"], *own["ci95_with_pushes"]))).replace("-", "−") in readme
    value, rest = gap("own", "untold").split(" (")
    assert f"{value} falls per 100, {rest}" in readme and f"{value} falls per 100 ({rest}" in paper


def test_the_heavy_knee_friction_the_reader_misses_is_quoted_right() -> None:
    t = read_trials(ageing.TRIALS)["h1"]
    knees = np.array([(r["age"] * body["wear"]["friction"][j] * t["torque"][j], r["friction"][j])
                      for body, life in zip(t["bodies"], t["lives"], strict=True) for r in life["self"] if r["age"] in ageing.PUSHED for j in (3, 8)])
    heavy = knees[knees[:, 0] >= 30]
    true, seen = heavy.mean(0)
    assert f"30 N m or more to an H1's knee ({true:.0f} on average), the robot read {seen:.0f} on average" in text(ROOT / "README.md")
    assert f"at least 30 N m to an H1's knee, {true:.0f} on average, the robot read {seen:.0f}." in text(ROOT / "report" / "paper.typ")
    assert f"In the {len(heavy)} readings of H1 knees to which wear had added 30 N m or more, it had added {true:.1f} N m on average and the robot read {seen:.1f}" in text(ROOT / "report" / "notes.md")


def test_no_number_the_paper_prints_was_rounded_to_a_tie_when_saved() -> None:
    """The paper rounds saved numbers again: 0.73496, saved as 0.7350, would print as 0.74."""
    source = (ROOT / "report" / "paper.typ").read_text(encoding="utf-8")
    saved = {name: read_json(ROOT / "results" / file) for name, file in re.findall(r'#let (\w+) = json\("../results/([^"]+)"\)', source)}
    printed, ties = 0, set()
    for f, name, keys in re.findall(r'\b(pc|two|pts|share|lives)\((\w+)((?:\.at\([^)]+\)|\.\w+)+)\)', re.sub(r'\.at\("([^"]+)"\)', lambda m: "." + m[1].replace(" ", "0"), source)):
        if name not in saved:
            continue
        x = saved[name]
        for key in re.findall(r"\.at\((\d)\)|\.(\w+)", keys):
            x = x[int(key[0])] if key[0] else {k.replace(" ", "0"): v for k, v in x.items()}[key[1]]
        for y in [x["value"], *x["ci95" if f == "lives" else "ci95_with_pushes"]] if isinstance(x, dict) else [x]:
            printed += 1
            if abs(abs(y) * (1000 if f == "pts" else 100) % 1 - 0.5) < 1e-6:
                ties.add(name + keys)
    assert printed > 80
    assert ties == {"ag.g1.self_minus_fleet"}                          # -125 of 1,152 pushes, -0.108507: -10.9 points is right


def test_the_second_training_is_quoted_right() -> None:
    saved, t, before = read_json(repeated.OUT), read_trials(repeated.TRIALS), read_trials(informed.TRIALS)
    readme, paper, notes = (text(ROOT / p) for p in ("README.md", "report/paper.typ", "report/notes.md"))
    results = notes.split("## Stage TR results")[1]
    falls = {arm: np.array(f, float) for arm, f in t["falls"].items()}
    for arm, f in falls.items():
        assert f"| {arm} | {', '.join(str(pc(x)) for x in f.mean((0, 2)))} |" in results, arm
    exact, worn, new = ageing.intervals(t["falls"], 8), slice(1, None), slice(0, 1)

    def gap(a: str, b: str, ages: slice = worn) -> list[str]:
        x = exact(lambda v, p: (v[a][p][:, ages] - v[b][p][:, ages]).mean())
        return [f"{100 * y:+.1f}".replace("-", "−") for y in (x["value"], *x["ci95_with_pushes"])]

    second, first = gap("second", "today"), gap("first", "today")
    for name, (value, low, high) in (("met. Second less today: ", second), ("met. First less today: ", first), ("Second less today when new: ", gap("second", "today", new)), ("Second less first: ", gap("second", "first"))):
        assert f"{name}{value} ({low} to {high.lstrip('+')})" in results, name
    (a, b, c), (d, e, f) = ([x.lstrip("−") for x in (v, high, low)] for v, low, high in (second, first))
    assert f"it falls {a} per 100 less often than Unitree's ({b} to {c}) over the worn ages, and the first one {d} ({e} to {f})" in readme
    assert f"{a} falls per 100 fewer than Unitree's over the worn ages ({b} to {c})" in paper
    was = {arm: np.array(before["falls"][arm], float)[:, worn].mean() for arm in ("untold", "today")}
    assert f"In Stage TL it was {100 * (was['untold'] - was['today']):.1f}.".replace("-", "−") in results
    better = [int((falls[arm][:, worn].mean((1, 2)) < falls["today"][:, worn].mean((1, 2))).sum()) for arm in ("first", "second")]
    assert "on {} of 24 robots with the first network and on {} with the second".format(*better) in results
    assert f"{pc((falls['first'] != falls['second']).mean())}% of the pushes ended differently" in results
    def added(f: dict[str, Any], arm: str) -> str:
        x = ageing.intervals(f, 8)(lambda v, p: sum(s * (v[k][p][:, worn].mean() - v[k][p][:, new].mean()) for k, s in ((arm, 1), ("today", -1))))
        value, low, high = (f"{100 * y:+.1f}".replace("-", "−") for y in (x["value"], *x["ci95_with_pushes"]))
        return f"{value} ({low} to {high.lstrip('+')})"

    assert f"Less today that is {added(t['falls'], 'first')} and {added(t['falls'], 'second')}, and {added(before['falls'], 'untold')} for Stage TL's untold" in results
    assert "are {:.1f} per 100 for today, {:.1f} for first and {:.1f} for second".format(*(100 * (falls[arm][:, worn].mean() - falls[arm][:, new].mean()) for arm in repeated.ARMS)) in results
    assert "carries {:.2f} with today, {:.2f} with first and {:.2f} with second".format(*(np.median(ageing_stronger.hottest(t, arm)) for arm in repeated.ARMS)) in results
    practice = [np.mean([x["return"] for x in t["brain"]["history"] if "return" in x and a <= x["iteration"] + 1 < a + 20]) for a in (81, 101)]
    assert f"from {practice[0]:.3f} to {practice[1]:.3f} between" in results
    course, kept = saved["training"]["validation"], saved["training"]["kept"]
    assert "flat, at {} to {}% falls".format(*(f(pc(x[2]) for x in course[-4:-1]) for f in (min, max))) in results
    assert kept == max(course, key=lambda r: r[1])[0] == course[-1][0] and f"The last round, {kept + 1}," in results
    assert f"{pc(course[0][2])}% fell at the start and {100 * course[-1][2]:.1f}% at the end" in results
    assert saved["quiet_walks"]["fell"] == 0 and f"the command is {saved['quiet_walks']['error']:.3f}." in results


def test_the_videos_caption_is_right() -> None:
    _, _, push, days = render_video.played(read_trials(ageing_stronger.TRIALS)["g1"])
    caption = f"at most {max(d['carried'][0] for d in days):.1f} kg). It is one of the softer pushes: {push:.2f} m/s, where the test goes from {ageing_everyday.PUSH[0]} to {ageing_everyday.PUSH[1]}."
    assert caption in text(ROOT / "README.md") and push < np.quantile(ageing_everyday.PUSH, 0.3)


def test_the_short_readme_is_quoted_right() -> None:
    sc, rivals, ag = read_json(ageing_stronger.OUT), read_trials(ageing_calendar.TRIALS), read_json(ageing.OUT)
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").replace("*", "").split())
    none, own = ([[pc(x) for x in sc[r]["fall_rate"][arm]] for r in ("g1", "h1")] for arm in ("reflex", "stronger"))
    average = [pc(float(np.mean(np.array(rivals[r]["falls"]["stronger"], float)[:, 3]))) for r in ("g1", "h1")]
    ideal = {arm: [pc(ag[r]["fall_rate"][arm][2]) for r in ("g1", "h1")] for arm in ("self", "reflex")}
    gearbox_counts = read_json(gearbox.OUT)["counts"]
    for quote in (f"climb to {none[0][3]} and {none[1][3]}, with the average correction to {average[0]} and {average[1]}, with each robot correcting its own wear to {own[0][3]} and {own[1][3]}",
                  f"the G1 falls on {own[0][2]}% of the pushes instead of {none[0][2]}%, the H1 on {own[1][2]}% instead of {none[1][2]}%",
                  f"{ideal['self'][0]}% and {ideal['self'][1]}% instead of {ideal['reflex'][0]}%",
                  "at the hips and knees at a correlation of {:.2f} and {:.2f}".format(*(read_json(real_g1.OUT)["rg3"]["read_back"]["hips_knees"][k]["corr"] for k in ("friction", "loss"))),
                  f"the right joint in {gearbox_counts['named']} of {len(gearbox.TEST)} motions and gave false alarms in {gearbox_counts['false_alarm']}"):
        assert quote in readme, quote


def test_the_everyday_reader_on_a_real_robot_is_quoted_right() -> None:
    saved, results = read_json(real_g1_loads.OUT), text(ROOT / "report" / "notes.md").split("## Stage RL results")[1]
    readme, paper = text(ROOT / "README.md"), text(ROOT / "report" / "paper.typ")

    def row(name: str, cells: list[str]) -> str:
        return f"| {name} | {' | '.join(cells)} |"

    for table, robots in zip(results.split("Repair, after the test"), saved.values(), strict=True):
        x = robots["10871"]
        quiet, both = ([x[case][r] for r in real_g1_loads.READERS] for case in ("nothing", "wear and load"))
        for line in (row("Nothing added: false wear", ["{:.2f} / {:.2f}".format(*r["rmse"]) for r in quiet]), row("Nothing added: load read", ["–", *(f"{r['load_read']:+.1f} kg".replace("-", "−") for r in quiet[1:])]),
                     row("Wear and load: correlation with what was added", ["{:.2f} / {:.2f}".format(*r["corr"]) for r in both]), row("Wear and load: readings badly wrong", [f"{100 * r['badly_wrong']:.1f}%" for r in both])):
            assert line in table, line
    before, after = (saved[pas]["10871"] for pas in real_g1_loads.PASSES)
    wrong = [f"({100 * x['wear and load']['repaired']['badly_wrong']:.1f}% against {100 * x['wear and load']['first']['badly_wrong']:.1f}%" for x in (before,)]
    assert wrong[0] in readme and wrong[0] in paper and 0.45 < before["nothing"]["everyday"]["badly_wrong"] < 0.55
    first, repaired = (100 * after["wear and load"][r]["badly_wrong"] for r in ("first", "repaired"))
    assert f"({first:.1f}% against {repaired:.1f}%; worked out" in readme
    fewer = [100 * x["load"][r]["badly_wrong"] for x in (before, after) for r in ("repaired", "first")]
    assert "({:.1f}% against {:.1f}%; worked out".format(*fewer[:2]) in readme and "{:.1f}% against {:.1f}% as registered, {:.1f}% against {:.1f}% without".format(*fewer) in results
    load = f"{before['nothing']['everyday']['load_read']:.1f} kg".replace("-", "−")
    assert load in readme and load in paper
    more = [x[a]["repaired"]["load_read"] - x[b]["repaired"]["load_read"] for x in saved["possible only"].values() for a, b in (("load", "nothing"), ("wear and load", "wear"))]
    assert f"it read {min(more):.1f} to {max(more):.1f} kg more" in results
    assert "off by {1:.2f} against {0:.2f}".format(*(after["wear and load"][r]["rmse"][1] for r in ("first", "repaired"))) in results


def falls(r: dict[str, Any], arm: str, kinds: tuple[str, ...] = ("even", "two"), ages: slice = slice(1, None)) -> int:
    return sum(sum(r["falls by age"][k][arm][ages]) for k in kinds)


def test_the_notes_quote_the_first_test_of_the_layer() -> None:
    r, notes, me, early = read_json(layer.FIRST[0]), text(ROOT / "report" / "notes.md"), "self, stiffer", slice(0, 2)
    deep = r["comparisons"]["UL2"]["DeepMind"]
    for quote in (f"fell {falls(r, 'none'):,} times in 4,608 walks with no correction and {falls(r, me)} times", f"{falls(r, me)} against {falls(r, 'stiffest')} for stiffest",
                  f"from {falls(r, 'none'):,} to {falls(r, 'stiffer')}; the reading alone to {falls(r, 'self')}; both to {falls(r, me)}; the true wear, told, to {falls(r, 'true, stiffer')}",
                  f"in {sum(r['falls in check walks'].values())} of their 3,584 check walks", f"{falls(r, me, ages=early)} falls against {falls(r, 'one for all', ages=early)} for one for all",
                  f"at one design life {falls(r, me, ages=slice(2, 3))} against {falls(r, 'one for all', ages=slice(2, 3))}, at one and a half {falls(r, me, ages=slice(3, 4))} against {falls(r, 'one for all', ages=slice(3, 4))}",
                  f"({deep['stiffest']} against {deep[me]})"):
        assert quote in notes, quote


def test_the_readme_and_the_notes_quote_the_layer_under_other_controllers(monkeypatch: pytest.MonkeyPatch) -> None:
    saved, readme, notes, me = read_json(layer.OUT), text(ROOT / "README.md"), text(ROOT / "report" / "notes.md"), "self, stiffer"
    r, ideal, late = (saved[w] for w in ("slow", "ideal", "4 ms late"))
    c, every, new = r["comparisons"], slice(None), slice(0, 1)
    shown = ("none", "stiffest", "one for all", "average", "self", me, "true, stiffer")
    for x in [*c["UL2"].values(), {a: falls(r, a) for a in shown}]:
        assert "| " + " | ".join(str(x[a]) for a in shown) + " |" in readme

    robots, trials = {n: b.robot for n, b in brains.BRAINS.items()}, [t for t in read_trials(layer.TRIALS) if t["motors"] == "slow"]

    def under(names: list[str]) -> dict[str, Any]:
        monkeypatch.setattr(brains, "BRAINS", dict.fromkeys(names))
        return layer.analysed([t for t in trials if t["task"][0] in names])

    rest, g1, t1 = (under([n for n in robots if keep(n)]) for keep in (lambda n: n != "DeepMind", lambda n: robots[n] == "g1", lambda n: robots[n] == "t1"))
    low, high = (pc(x) for x in c["UL1"]["interval"])
    less = [pc(x["comparisons"]["UL1"]["value"]) for x in (r, rest, g1, t1)]
    span = [[pc(q) for q in x["comparisons"]["UL1"]["interval"]] for x in (rest, g1)]
    worse, better = t1["comparisons"]["UL1"]["interval"]
    falcon, check, by = c["UL2"]["Falcon"], r["falls in check walks"], late["comparisons"]["UL2"]
    deep, saves = c["UL2"]["DeepMind"], falls(r, "none") - falls(r, me)
    assert 0.45 < (deep["none"] - deep[me]) / saves < 0.55
    walks = {k: [float(np.mean([t["heat"][0][0][layer.ARMS.index(a)] for t in read_trials(layer.TRIALS) if t["motors"] == k])) for a in (me, "none")] for k in ("4 ms late", "slow")}
    warm = {k: pc(a / b - 1) for k, (a, b) in walks.items()}
    hot = pc(r["heat over no correction, worn"][me] - 1)
    assert f"{falls(r, 'none'):,} in all without a correction, {falls(r, 'average')} with an average correction and {falls(r, me)} when each robot reads its own wear" in readme
    top = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split("## The problem")[0].split())
    assert f"cut worn robots' falls by {less[0]}%: from {falls(r, 'none'):,} to {falls(r, me)}.** This is in simulation and shown on the Unitree G1 only; without Google DeepMind's controller it is {less[1]}%" in top
    for quote in (f"fell {less[0]}% less often (95% interval {low} to {high}, for these eight controllers), and {less[1]}% less often without DeepMind's", f"{falls(r, 'none'):,} falls down to {falls(r, me)}", f"there it is {less[2]}%; on the T1", f"it is {less[3]}% and may be chance",
                  f"{falls(r, me, ages=every)} falls against {falls(r, 'one for all', ages=every)} in {8 * r['walks per number']:,} walks", f"({falls(r, me, ('two',))} against {falls(r, 'average', ('two',))})",
                  f"({falls(r, me, ('even',))} falls against {falls(r, 'average', ('even',))})", f"{falls(r, me, ages=new)} falls with it and {falls(r, 'none', ages=new)} without",
                  f"worn ones fell {falls(late, me)} times instead of {falls(late, 'none')} ({falls(late, 'stiffer')} with joints only 1.5 times as stiff), and new ones {falls(late, me, ages=new)} times with it and {falls(late, 'none', ages=new)} without",
                  f"new robots fell {falls(late, 'stiffest', ages=new)} times", f"under FALCON ({by['Falcon'][me]} against {by['Falcon']['none']}) and one T1 controller ({by['BoosterSAC'][me]} against {by['BoosterSAC']['none']})", f"it was {falls(ideal, me)} instead of {falls(ideal, 'none')}", f"({falls(rest, 'self')} falls against {falls(rest, me)})",
                  f"({falcon['self']} against {falcon[me]})", f"fell in {check['DeepMind']} of their 448 check walks", f"ran {hot}% hotter"):
        assert quote in readme, quote
    for quote in (f"fell {falls(r, 'none'):,} times in 4,608 walks with no correction and {falls(r, me)} times", f"{falls(r, me)} against {falls(r, 'stiffest')} for stiffest", f"{falls(r, me, ages=every)} falls against {falls(r, 'one for all', ages=every)} for one for all",
                  f"from {falls(r, 'none'):,} to {falls(r, 'stiffer')}; the reading alone to {falls(r, 'self')}; both to {falls(r, me)}; the true wear, told, to {falls(r, 'true, stiffer')}", f"ran {hot}% hotter, and {pc(r['heat over no correction, worn']['stiffest'] - 1)}% with",
                  f"in {sum(check.values())} of their 3,584 check walks, {check['DeepMind']} of them", f"by {less[1]}% ({span[0][0]} to {span[0][1]})", f"by {less[2]}% ({span[1][0]} to {span[1][1]})",
                  f"it is {c['UL2']['BoosterPPO']['none']} against {c['UL2']['BoosterPPO'][me]} and {c['UL2']['BoosterSAC']['none']} against {c['UL2']['BoosterSAC'][me]}",
                  *(f"{100 * (falls(r, rival, kinds, ages) - falls(r, me, kinds, ages)) / walked:.1f} fewer per 100 ({100 * c[g]['interval'][0]:.1f} to {100 * c[g]['interval'][1]:.1f})"
                    for g, rival, kinds, ages, walked in (("UL3", "one for all", ("even", "two"), every, 6144), ("UL4", "average", ("two",), slice(1, None), 2304), ("UL6", "stiffest", ("even", "two"), slice(1, None), 4608))),
                  f"ran {warm['4 ms late']}% hotter with it than without, and {warm['slow']}% with slow", f"{falls(r, 'stiffest', ages=new)} falls against {falls(r, 'none', ages=new)} with no correction", f"does not ({falls(r, 'stiffer', ages=new)})",
                  f"{falls(r, me)} against {falls(r, 'stiffer')} on worn", f"({c['UL2']['AmazonSAC']['self']} against {c['UL2']['AmazonSAC'][me]})",
                  f"by {less[3]}% ({pc(-worse)}% more to {pc(better)}% fewer)", f"told its true wear it falls as often ({falls(t1, 'true, stiffer')})",
                  *(f"| {name} | " + " | ".join(f"{falls(x, a)} / {falls(x, a, ages=new)}" for a in ("none", "stiffer", "stiffest", "one for all", "average", "self", me)) + " |" for name, x in (("ideal motors", ideal), ("torque 4 ms late", late)))):
        assert quote in notes, quote


def test_the_notes_and_the_results_page_quote_the_check(monkeypatch: pytest.MonkeyPatch) -> None:
    r, notes, page = read_json(stop.OUT), text(ROOT / "report" / "notes.md"), text(ROOT / "report" / "results.md")
    c, table, trials = r["comparisons"], r["falls by age"], read_trials(stop.TRIALS)
    robots = {n: b.robot for n, b in brains.BRAINS.items()}

    def under(keep: Any) -> dict[str, Any]:
        names = [n for n in robots if keep(n)]
        monkeypatch.setattr(brains, "BRAINS", dict.fromkeys(names))
        return stop.analysed([t for t in trials if t["task"][0] in names])

    def span(name: str, of: dict[str, Any] = c, by: str = "") -> tuple[str, str]:
        x = of[name][by] if by else of[name]
        value, low, high = 100 * (x["falls"][0] - x["falls"][1]) / x["walks"], *x["interval"]
        if value < 0 and high < 0:
            value, low, high = -value, -high, -low
        return f"{value:.1f}", f"{low:.1f} to {high:.1f}".replace("-", "−")

    for life in table.values():
        all_arms, shown = ([str(sum(life[a])) for a in arms] for arms in (stop.ARMS, ("none", "stiffer", "unchecked", "checked")))
        assert "| " + " | ".join(all_arms) + " |" in notes and "| " + " | ".join(shown) + " |" in page
    rest, t1, faults = under(lambda n: n != "DeepMind"), under(lambda n: robots[n] == "t1"), list(stop.WORLDS)[1:]
    worn, new = {a: sum(t1["falls by age"]["right"][a][1:]) for a in stop.ARMS}, {a: sum(table[w][a][0] for w in faults) for a in stop.ARMS}
    fell = {a: sum(sum(table[w][a]) for w in faults) for a in stop.ARMS}
    deep = [sum(table["right"][a][1:]) - sum(rest["falls by age"]["right"][a][1:]) for a in ("stiffer", "checked")]
    (kept, plain), other = (c["SS3"][a]["value"] for a in ("checked", "unchecked")), [pc(x) for x in c["SS4"]["interval"]]
    sums = {k: span(k) for k in ("SS1", "SS2", "SS5", "SS6", "SS7")}
    by = {w: span("unchecked against checked by fault", by=w) for w in faults}
    blind, trust, read = (np.array([t[k] for t in trials])[:, :, 1:] for k in ("explained", "trust", "read"))
    blind = blind == 1
    whole, swapped = blind.all(-1), list(stop.WORLDS).index("mixed up")
    assert {(trials[i]["task"][0], list(stop.WORLDS)[w]) for i, w, _ in np.argwhere(whole)} == {("DeepMind", "load")}
    true = np.array([[np.outer(layer.TESTED[1:], x) for x in layer.drawn(t["task"][1], np.random.default_rng([t["task"][2], 0]))] for t in trials])
    (ls, lf), (rs, rf) = ([float(np.sqrt(np.mean((read[:, list(stop.WORLDS).index(w), :, k] - true[:, k]) ** 2))) for k in (0, 1)] for w in ("late", "right"))
    warm, before = read_json(layer.OUT)["slow"]["heat over no correction, worn"], read_json(layer.OUT)["slow"]
    hot = f"{pc(warm['self, stiffer'] - 1)}% hotter with the {{}} and {pc(warm['stiffer'] - 1)}% with"
    assert f"{100 * blind.mean():.1f}% of the readings of worn" in page
    for quote in (f"{blind.sum():,} of the {blind.size:,} readings of worn robots' joints ({100 * blind.mean():.1f}%)", f"{blind.sum() - 12 * whole.sum():,} are single joints", f"other {12 * whole.sum()} are {whole.sum()} whole readings",
                  f"hold {pc(trust[:, swapped][blind[:, swapped]].sum() / trust[:, swapped].sum())}% of all the trust", f"{ls:.2f} in strength and {lf:.2f} in friction, against {rs:.2f} and {rf:.2f} with right", hot.format("method"),
                  f"({c['SS5']['falls'][0]:,} against {sum(sum(x['stiffer']) for x in table.values()):,})", f"{falls(before, 'stiffer')} falls at 1.5 times and {falls(before, 'stiffest')} at 2", f"reading alone has {falls(before, 'self')} and", f"both together have {falls(before, 'self, stiffer')},", "fell {} times less per 100 walks than no correction ({})".format(*sums["SS1"]), "{:,} falls against {:,} for unchecked in 12,288 walks: {} fewer per 100 ({})".format(fell["checked"], fell["unchecked"], *sums["SS2"]),
                  f"removes {100 * kept:.1f}% of worn robots' falls and unchecked {100 * plain:.1f}%", f"{pc(c['SS4']['value'])}% fewer falls of worn robots ({other[0]} to {other[1]})",
                  "{:,} falls against {:,} for half in {:,} walks: {} fewer per 100 ({})".format(*c["SS5"]["falls"][::-1], c["SS5"]["walks"], *sums["SS5"]),
                  "fell {1} times with checked and {0} with stiffer in {2:,} walks: {3} fewer per 100 ({4})".format(*c["SS6"]["falls"], c["SS6"]["walks"], *sums["SS6"]),
                  "{:,} falls against {:,} for stiffer: {} fewer per 100 ({})".format(*c["SS7"]["falls"], *sums["SS7"]), f"fell {fell['unchecked']:,} times over the faults and no correction {fell['none']:,}",
                  "10 kg ({} fewer per 100, {})".format(*by["load"]), "exchanged readings ({}, {})".format(*by["mixed up"]), "wrong model ({}, {})".format(*by["model"]), "late torque ({}, {})".format(*by["late"]),
                  f"{new['checked']} falls against {new['stiffer']} in 3,072 walks, {100 * (new['checked'] - new['stiffer']) / 3072:.1f} more per 100", f"No correction fell {new['none']} times and unchecked {new['unchecked']}",
                  f"{deep[0] - deep[1]} of the {c['SS6']['falls'][0] - c['SS6']['falls'][1]} falls saved", "over the faults ({} per 100, {})".format(*span("SS2", rest["comparisons"])), "with right readings ({}, {})".format(*span("SS6", rest["comparisons"])),
                  f"fell {worn['stiffer']} times with stiffer and {worn['checked']} with checked, {worn['none']} with no correction"):
        assert quote in notes, quote
    for quote in (f"fell {pc(kept)}% less often with it and without it", "{} fewer falls per 100 walks ({})".format(*sums["SS2"]), f"{new['checked']} falls against {new['stiffer']} in 3,072 walks", f"{worn['checked']} falls of worn robots with both"):
        assert quote in page, quote
    assert pc(kept) == pc(plain) and worn["checked"] == worn["stiffer"] and all(r["met"].values())


def test_the_notes_and_the_results_page_quote_the_fair_test(monkeypatch: pytest.MonkeyPatch) -> None:
    r, trials = read_json(stop.FAIR), read_trials(stop.FAIR_TRIALS)
    notes, page = text(ROOT / "report" / "notes.md").split("Stage FH: results")[1], text(ROOT / "report" / "results.md")
    c, table, cost = r["comparisons"], r["falls by age"], r["times no correction"]
    monkeypatch.setattr(brains, "BRAINS", {n: b for n, b in brains.BRAINS.items() if n != "Unitree"})
    rest = stop.fair([t for t in trials if t["task"][0] != "Unitree"])["comparisons"]["half against checked"]

    def span(x: dict[str, Any], sign: int = 1) -> tuple[str, str]:
        low, high = sorted(sign * q for q in x["interval"])
        return f"{100 * sign * (x['falls'][0] - x['falls'][1]) / x['walks']:.1f}", f"{low:.1f} to {high:.1f}".replace("-", "−")

    for life in table.values():
        assert "| " + " | ".join(str(sum(life[a])) for a in stop.ARMS) + " |" in notes
    half, checked = (sum(sum(x[a]) for x in table.values()) for a in ("half", "checked"))
    new, worn = {a: sum(x[a][0] for x in table.values()) for a in stop.ARMS}, {a: sum(table["right"][a][1:]) for a in stop.ARMS}
    gain = half - checked - (rest["falls"][0] - rest["falls"][1])
    assert 0.4 < gain / (half - checked) < 0.5 and 0 < rest["interval"][0] < 0.2 and round(15360 / (half - checked), -1) == 130 and r["use"] == "checked" and all(r["met"].values())
    rows = [[f"+{pc(cost[what]['right'][when][a]['value'] - 1)}%" for a in list(stop.ARMS)[1:]] for what, when in (("heat", "worn"), ("heat", "new"), ("shaking", "worn"))]
    rows += [[f"{cost['shaking'][w]['worn'][a]['value']:.1f} times" for a in list(stop.ARMS)[1:]] for w in ("load", "mixed up")]
    for row in rows:
        assert "| " + " | ".join(row) + " |" in notes, row
    for quote in ("Checked fell {1:,} times and the fair half {0:,} in {2:,} walks: {3} fewer per 100 ({4})".format(*c["half against checked"]["falls"], c["half against checked"]["walks"], *span(c["half against checked"])),
                  "{1:,} falls against {0:,} for unchecked over the faults: {2} fewer per 100 ({3})".format(*c["SS2"]["falls"], *span(c["SS2"])), "{:,} against {:,} for stiffer: {} fewer per 100 ({})".format(*c["SS7"]["falls"], *span(c["SS7"], -1)),
                  "unchecked either ({} per 100, {})".format(*span(c["unchecked against half"])), f"fell {worn['none']} times with no correction, {worn['stiffer']} with stiffer and {worn['checked']} with checked, {pc(1 - worn['checked'] / worn['none'])}% fewer",
                  f"{gain} of the {half - checked} falls saved", f"the gain is {span(rest)[0]} per 100", f"({sum(table['mixed up']['checked'])} and {sum(table['mixed up']['half'])})", f"new robots fell {new['checked']} times with checked and {new['half']} with half",
                  f"runs {pc(1 - cost['heat']['right']['worn']['half over checked']['value'])}% cooler"):
        assert quote in notes, quote
    heat, shakes = cost["heat"]["right"]["worn"], cost["shaking"]["load"]["worn"]
    for quote in ("fell {:,} times and the check {:,} in {:,} walks: {} fewer per 100 ({})".format(half, checked, c["half against checked"]["walks"], *span(c["half against checked"])),
                  f"shook {shakes['checked']['value']:.1f} times as much as with no correction, {shakes['unchecked']['value']:.1f} times without the check, {shakes['half']['value']:.1f} times with half of the correction and {shakes['stiffer']['value']:.1f} times with the stiffness",
                  "ran {}% hotter than with no correction, {}% with half of it and {}% with the stiffness".format(*(pc(heat[a]["value"] - 1) for a in ("checked", "half", "stiffer")))):
        assert quote in page, quote

    worlds, arms, by = list(stop.WORLDS), list(stop.ARMS), {n: [t for t in trials if t["task"][0] == n] for n in [*brains.BRAINS, "Unitree"]}

    def shaken(name: str, world: str, a: str, b: str) -> float | None:
        """How many times as much a worn robot's joints shake with a as with b, under this controller, where neither fell."""
        pairs = [(x[arms.index(a)][1], x[arms.index(b)][1]) for t in by[name] for x in t["cost"][worlds.index(world)][1:] if x[arms.index(a)] and x[arms.index(b)]]
        return sum(x for x, _ in pairs) / sum(y for _, y in pairs) if pairs else None

    assert all((shaken(n, w, "unchecked", "checked") or 0) > 1 for n in by for w in ("load", "mixed up"))
    assert sum((shaken(n, "load", "half", "checked") or 0) > 1 for n in by) == 4 and all((shaken(n, "load", a, "stiffer") or 0) > 1 for n in by for a in ("half", "checked"))
    assert {n for n in by if shaken(n, "load", "checked", "none") is None} == {"DeepMind", "Falcon"}
    faulty, blind, trust = {a: sum(table[w][a][0] for w in worlds[1:]) for a in arms}, np.array([t["explained"] for t in trials])[:, :, 1:] == 1, np.array([t["trust"] for t in trials])[:, :, 1:]
    for quote in (f"fell {faulty['checked']} times with checked and {faulty['stiffer']} with stiffer", f"{blind.sum():,} of the {blind.size:,} readings", f"{pc(trust[:, 4][blind[:, 4]].sum() / trust[:, 4].sum())}% of all the trust"):
        assert quote in notes, quote
