"""The numbers written by hand in the README and the paper are those of the saved results."""

import re
from pathlib import Path
from typing import Any

import numpy as np

from robot import ageing, ageing_rivals, ageing_worlds, arms, fleet, gearbox, real_g1, retrained, twin, twin_baselines
from robot import stethoscope as st
from robot.checkpoint import read_json, read_trials
from robot.paths import ROOT
from robot.stages import healthy_baseline, twin_calibrate
from robot.stats import at_least


def text(path: Path) -> str:
    return " ".join(path.read_text(encoding="utf-8").replace("*", "").split())


def pc(x: float) -> int:
    return int(100 * x + 0.5 + 1e-9)


def kept_though_dangerous(t: dict[str, Any]) -> tuple[int, int]:
    """Robot-ages the twin keeps in service, and how many of them fall at least DANGER more often than new robots."""
    twins, falls = np.array(t["twins"]["self"], float).mean(2) - np.mean(t["twin_new"]), np.array(t["falls"]["self"], float).mean(2)
    serving = np.cumprod(~at_least(twins, st.DANGER), axis=1).astype(bool)
    return int(at_least(falls[:, 1:] - np.mean([f[0] for f in t["falls"]["reflex"]]), st.DANGER)[serving].sum()), int(serving.sum())


def ranked(t: dict[str, Any]) -> float:
    """The twin's Spearman with danger, unrounded: 0.83498 saved as 0.835 was once quoted as 0.84."""
    s = twin.sample(t)
    return twin.rho(twin.predicted(t["twin_falls"], t["twin_chance"], t["no_fit"])[s["ids"]], s["delta"][s["ids"]])


def test_the_readme_and_the_paper_quote_the_results() -> None:
    ag, ar, ah, cap, rg, xf = (read_json(p) for p in (ageing.OUT, ageing_rivals.OUT, ageing_worlds.OUT, ageing_worlds.OUT2, real_g1.OUT, fleet.OUT))
    ranks = {robot: ranked(t) for robot, t in read_trials(twin.TRIALS2).items()}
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
                  f"at {ranks['h1']:.2f} (H1) and {ranks['g1']:.2f} (G1)", f"it still reaches {xf['h1']['known']['spearman']['twin']['rho']:.2f} and {xf['g1']['known']['spearman']['twin']['rho']:.2f}",
                  f"Making every joint stiffer removes {stiff[0]}% (G1) and {stiff[1]}% (H1)", f"The textbook integral term removes {integral[0]}% on the G1 and adds falls on the H1",
                  f"Reading its own wear removes {pc(g['removed']['self']['value'])}% and {pc(h['removed']['self']['value'])}%", f"In {kept[0]} of the {kept[1]} cases"):
        assert quote in readme, quote
    am = {k: pc(v["value"]) for k, v in read_json(arms.OUT)["removed"].items()}
    for quote in (f"carries {g['wear_carried']['value']:.1f} times (G1) or {h['wear_carried']['value']:.1f} times (H1) the wear",
                  f"alone removed {am['worn, trained']}% of the falls that wear adds, correcting the legs {am['corrected, still']}%, and both together {am['corrected, trained']}%"):
        assert quote in readme, quote
    wr = read_json(retrained.OUT)["g1"]["physx"]
    old = {arm: [pc(x) for x in wr["fall_rate"][arm]] for arm in ("trained", "both")}
    assert f"Trained on worn robots: {old['trained'][0]} when new, {old['trained'][3]} at the end. Correcting its own wear: {self[0][0]} and {self[0][3]}. Both: {old['both'][0]} and {old['both'][3]}" in readme
    assert [t < s for t, s in zip(old["trained"], self[0], strict=True)] == [True, True, False, False]        # "better on new and half-worn G1s"; from the design life on the reading
    assert stiff_new > 2 * none[0][0] and ar["h1"]["removed"]["integral"]["ci95_with_pushes"][1] < 0       # "more than twice as often", "adds falls on the H1"
    walks = [[r[k][-1]["walks_fell"] for r in (g, h)] for k in ("checks_never", "checks_self")]
    for quote in (f"drop by {pc(g['removed']['self']['value'])}% (Unitree G1) and {pc(h['removed']['self']['value'])}% (H1)",
                  f"a correlation of {back['hips_knees']['friction']['corr']:.2f} at hips and knees and {back['ankles']['friction']['corr']:.2f} at the ankles",
                  f"from {none[0][0]} to {none[0][2]} in 100 (G1) and from {none[1][0]} to {none[1][2]} (H1)", f"fall on {self[0][2]} and {self[1][2]}.", f"it leaves {fleets[0][2]} and {fleets[1][2]}.",
                  f"fell in {walks[0][0]} and {walks[0][1]} of {ageing.ROBOTS * ageing.EACH} walks, corrected ones in {walks[1][0]} and {walks[1][1]}",
                  f"({pc(ah['g1']['one bad joint']['removed']['fleet']['value'])}% of wear's falls removed on the G1)",
                  f"removes {pc(ah['h1']['one bad joint']['removed']['self']['value'])}% on the H1 but {pc(ah['g1']['one bad joint']['removed']['self']['value'])}% on the G1",
                  f"readings remove {pc(g['removed']['self']['value'])}% on the same robots.", f"in {kept[0]} of {kept[1]} cases", f"(Spearman {ranks['h1']:.2f} and {ranks['g1']:.2f},",
                  f"take a new G1 from {none[0][0]} to {stiff_new} falls in 100", f"one G1 knee got {ah['g1']['heat']['dose']['self']['most']:.0f}"):
        assert quote in paper, quote
    assert pc(g["removed"]["bare"]["value"]) == pc(h["removed"]["bare"]["value"])                      # "on both robots"
    assert all(r[w][k]["ci95"][1] < 0 for r in (ah["g1"], ah["h1"]) for w in ageing_worlds.WORLDS for k in ("self_minus_none", "self_minus_fleet"))      # "in all twelve cases"
    assert max(abs(r["capped_minus_self"]["value"]) for r in cap.values()) < 0.02                      # the cap "cost nothing in falls"
    for robot in ("g1", "h1"):                                                                         # "in all 32 robots the reader named the bad joint at the first check"
        t = read_trials(ageing_worlds.TRIALS)[robot]["one bad joint"]
        for body, life in zip(t["bodies"], t["lives"], strict=True):
            first, bad = life["self"][0], int(np.argmax(body["wear"]["strength"]))
            assert int(np.argmax(first["loss"])) == bad == int(np.argmax(np.array(first["friction"]) / st.quiet_torques(robot)))


def test_the_limits_beside_the_results_are_quoted_right() -> None:
    readme, paper = text(ROOT / "README.md"), text(ROOT / "report" / "paper.typ")
    counts, back = read_json(gearbox.OUT)["counts"], read_json(real_g1.OUT)["rg3"]["read_back"]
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


def test_the_write_up_quotes_the_twin_its_rivals_and_the_hidden_danger_right() -> None:
    readme, write_up = text(ROOT / "README.md"), text(ROOT / "report" / "is-this-robot-still-safe.md")
    (h, g), (ch, cg) = ([read_json(out)[r] for r in ("h1", "g1")] for out in (twin_baselines.OUT, twin_calibrate.OUT))
    ch, cg = ch["same_noise"], cg["same_noise"]
    faults = [r["without_payload"]["spearman"] for r in (h, g)]

    def rate(r: dict[str, Any], name: str) -> str:
        x = r["rates"][name]
        return f"({pc(x['ci95'][0])}–{pc(x['ci95'][1])}%)"

    def pt(x: float) -> str:
        return f"{100 * x:.1f}".replace("-", "−")

    def shift(x: dict[str, Any], unit: str = "", robot: str = "") -> str:
        return f"{pt(x['shift'])} {unit}({pt(x['shift_ci95'][0])} to {pt(x['shift_ci95'][1])}{robot})"

    def lead(r: dict[str, Any], name: str) -> str:
        x = r[name]["twin_minus"]
        return f"{x['rho']:.2f} ({x['ci95'][0]:.2f}–{x['ci95'][1]:.2f})"
    spread, ground = "–".join(str(pc(x)) for x in cg["tp2"]["healthy"]["flagged_ci95"]) + "%", {k: x["floor_and_slope"]["danger"] for k, x in ch.items()}
    notes, erratum = text(ROOT / "report" / "notes.md"), text(ROOT / "ERRATUM.md")
    for name, r in (("H1", ch), ("G1", cg)):
        for label, group in (("floor and slope", "floor_and_slope"), ("healthy", "healthy")):
            row = [f"{100 * r[k][group]['danger']:+.1f} ({r[k][group]['flagged']})".replace("-", "−") for k in ("tw2", "tp2", "tx-fit", "tx-sim")]
            assert f"| {name} | {label} | " + " | ".join(row) + " |" in notes, row
    assert f"give {spread} of the healthy ones" in erratum and f"gives {spread} of them" in notes
    known, best = "linear_own_kind_left_out", "linear_own_kind_left_out_best"
    for quote in (f"| 28 of 33 {rate(h, 'dangerous_found')} | 40 of 40 {rate(g, 'dangerous_found')} |", f"| 0 of 24 {rate(h, 'healthy_flagged')} | 0 of 24 {rate(g, 'healthy_flagged')} |",
                  f"| 2 of 48 {rate(h, 'safe_changed_flagged')} | 2 of 48 {rate(g, 'safe_changed_flagged')} |",
                  f"| 28 of 51, 55% {rate(h, 'flagged_dangerous')} | 40 of 77, 52% {rate(g, 'flagged_dangerous')} |",
                  f"falls {pt(cg['tw2']['luck'])} points more (G1) and {pt(-ch['tw2']['luck'])} points less (H1) than its mean",
                  f"fall {shift(cg['tw2'], 'points ', '; G1')} and {shift(ch['tw2'], 'points ', '; H1')} more often than the healthy robot",
                  f"finds {cg['tw2']['confusion']['dangerous_flagged']} of the 40 dangerous robots and {pc(cg['tw2']['confusion']['precision'])}% of its flags are dangerous, not 52%",
                  f"the H1's finds {ch['tw2']['confusion']['dangerous_flagged']} of 33 with {pc(ch['tw2']['confusion']['precision'])}%, not 55%",
                  f"falls {pt(-cg['tp2']['luck'])} points less often than its mean", f"fall {shift(cg['tp2'], 'points ')} more often than the healthy robot, and on the H1 {shift(ch['tp2'])}",
                  f"flagged {cg['tp2']['healthy']['flagged']} of 24 healthy and {round(48 * cg['tp2']['safe_changed_flagged'])} of 48 safe changed robots, not 0", f"give {spread} of the healthy ones",
                  f"on equal sensor noise it is {pc(ch['tx-fit']['healthy_flagged'])}% and {pc(cg['tx-fit']['healthy_flagged'])}%",
                  f"it reads +{ground['tw2']:.3f} and the wrong physics +{ground['tp2']:.3f}", f"(+{ground['tx-fit']:.3f} with only it wrong, +{ground['tx-sim']:.3f} with only the simulator wrong)",
                  "| Twin | " + " | ".join(f"{f['twin']['rho']:.2f} ({f['twin']['ci95'][0]:.2f}–{f['twin']['ci95'][1]:.2f})" for f in faults) + " |",
                  "kind seen / unseen | " + " | ".join(f"{f['lookup_seen']['rho']:.2f} / {f['lookup_unseen']['rho']:.2f}" for f in faults) + " |",
                  "on other robots' pushes | " + " | ".join(f"{f['linear_on_pushed_robots']['rho']:.2f}" for f in faults) + " |",
                  "sharing a kind of change | " + " | ".join(f"{f[known]['rho']:.2f}" for f in faults).replace("-", "−") + " |",
                  f"sharing a kind of change | {h[known]['spearman']:.2f} | {g[known]['spearman']:.2f} |", f"on these same robots | {h[best]['spearman']:.2f} | {g[best]['spearman']:.2f} |",
                  f"by {lead(h, known)} on the H1 and {lead(g, known)} on the G1, and beats its best setting by {lead(h, best)} and {lead(g, best)}"):
        assert quote in write_up, quote
    assert f"no payload it is {faults[0]['twin']['rho']:.2f} and {faults[1]['twin']['rho']:.2f}" in readme and "was partly such luck, so the twin should first be calibrated" in readme
    assert all((r["rates"][k]["k"], r["rates"][k]["n"]) == x for r, k, x in ((h, "dangerous_found", (28, 33)), (g, "dangerous_found", (40, 40)), (h, "flagged_dangerous", (28, 51)), (g, "flagged_dangerous", (40, 77)),
                                                                              (h, "healthy_flagged", (0, 24)), (g, "healthy_flagged", (0, 24)), (h, "safe_changed_flagged", (2, 48)), (g, "safe_changed_flagged", (2, 48))))
    hidden = [read_json(healthy_baseline.OUT)[r]["hidden"] for r in ("h1", "g1")]
    first = [pc(x["stethoscope"]["single_run"]["silent"] / x["stethoscope"]["single_run"]["dangerous"]) for x in hidden]
    assert f"({first[0]}% on the H1, {first[1]}% on the G1)" in readme and f"{first[0]}% (H1) and {first[1]}% (G1) of the faults" in write_up
    spans = [[pc(f(s["averaged"]["silent"] / s["averaged"]["dangerous"] for s in x.values())) for f in (min, max)] for x in hidden]
    assert f"{spans[0][0]}–{spans[0][1]}% (H1) and {spans[1][0]}–{spans[1][1]}% (G1) when the healthy reference" in write_up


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
