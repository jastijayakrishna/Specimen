"""The report quotes numbers; each one must be the number in its result file. A changed result or an edited sentence fails here."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
REPORT = (ROOT / "docs/report.md").read_text(encoding="utf-8")
ARM, HUMANOID = "experiments/step2_recover/results/", "experiments/step7_humanoid/results/"
# (a sentence or table row of the report, the result file, {place in the file: the number quoted})
CLAIMS = [
    ("Of 164 runs where a bump landed, the policy alone succeeded in 102. Lifting on the alarm gave 148", ARM + "PickCube-v1.json",
     {"bump/counted": 164, "bump/none/succeeded": 102, "bump/lift/succeeded": 148}),
    ("(132 against 110)", ARM + "PickCube-v1.json", {"bump/home/succeeded": 132, "bump/timer/succeeded": 110}),
    ("(294 to 296 of 300)", ARM + "PickCube-v1.json", {"clean/none/succeeded": 294, "clean/lift/succeeded": 296, "clean/counted": 300}),
    ("lifting lost 5 of 261 runs", ARM + "PickCube-v1.json", {"drop/lift/successes_lost": 5, "drop/counted": 261}),
    ("| Humanoid G1, false alarms in 150 mishap-free runs | 7 |", HUMANOID + "results.json",
     {"false_alarms_fresh_mishap_free/velocity/count": 7, "false_alarms_fresh_mishap_free/velocity/of": 150}),
    ("falls went from 625 to 519; after pushes from 211 to 127 (97 saved, 13 caused)", HUMANOID + "decided.json",
     {"all_three/falls/never": 625, "all_three/falls/proven_lever_practised": 519, "push/falls/never": 211, "push/falls/proven_lever_practised": 127,
      "push/against_never/proven_lever_practised/falls_prevented": 97, "push/against_never/proven_lever_practised/falls_caused": 13}),
    ("A dummy response changed nothing (629)", HUMANOID + "decided.json", {"all_three/falls/dummy": 629}),
    ("(541 falls against 519)", HUMANOID + "decided.json", {"all_three/falls/learned_practised": 541, "all_three/falls/proven_lever_practised": 519}),
    ("(221 falls against 246 doing nothing)", HUMANOID + "decided.json", {"slip/falls/learned_practised": 221, "slip/falls/never": 246}),
    ("falls after a push went from 133 to 85, 133 to 85, 132 to 85, and 126 to 97 (300 fresh pushes per level)", HUMANOID + "noise.json",
     {"0.0/push/falls/carry_on": 133, "0.0/push/falls/with_it_half_stiff": 85, "0.25/push/falls/carry_on": 133, "0.25/push/falls/with_it_half_stiff": 85,
      "0.5/push/falls/carry_on": 132, "0.5/push/falls/with_it_half_stiff": 85, "1.0/push/falls/carry_on": 126, "1.0/push/falls/with_it_half_stiff": 97,
      "1.0/push/runs": 300}),
    ("| Humanoid G1 at the policy's full training noise | 287 of 300 pushes alarmed, median 0.12 s |", HUMANOID + "noise.json",
     {"1.0/push/alarm_states": 287, "1.0/push/runs": 300, "1.0/push/alarm_s_after_the_mishap/2": 0.12}),
    ("| Humanoid H1, untuned: delay; false alarms | 0.06 s; 7 of 150 |", HUMANOID + "h1.json",
     {"pooled/alarm_s_after_the_mishap/2": 0.06, "false_alarms_fresh_mishap_free/count": 7, "false_alarms_fresh_mishap_free/of": 150}),
    ("(190 falls became 236 of 450)", HUMANOID + "h1.json",
     {"pooled/falls/carry_on": 190, "pooled/falls/with_it_half_stiff": 236, "pooled/alarm_states": 450}),
    ("| Falls doing nothing | 184 | 180 |", HUMANOID + "practice.json", {"g1/pooled/falls/carry_on": 184, "h1/pooled/falls/carry_on": 180}),
    ("| Falls with a dummy response | 183 | 181 |", HUMANOID + "practice.json", {"g1/pooled/falls/dummy_0": 183, "h1/pooled/falls/dummy_0": 181}),
    ("| Falls with the robot's own proven response | **122** (76 saved, 14 caused) | **125** (73 saved, 18 caused) |", HUMANOID + "practice.json",
     {"g1/pooled/falls/with_it_half_stiff": 122, "g1/pooled/against_carry_on/with_it_half_stiff/falls_prevented": 76,
      "g1/pooled/against_carry_on/with_it_half_stiff/falls_caused": 14, "h1/pooled/falls/with_it_quick": 125,
      "h1/pooled/against_carry_on/with_it_quick/falls_prevented": 73, "h1/pooled/against_carry_on/with_it_quick/falls_caused": 18}),
    ("| Falls with the other robot's response | 159 | 233 |", HUMANOID + "practice.json",
     {"g1/pooled/falls/with_it_quick": 159, "h1/pooled/falls/with_it_half_stiff": 233}),
    ("(184 to 122, and 180 to 125, of 450)", HUMANOID + "practice.json", {"g1/pooled/alarm_states": 450, "h1/pooled/alarm_states": 450}),
    ("| Falls doing nothing | 275 | 176 | 99 |", HUMANOID + "sideways.json",
     {"test/all/falls/carry_on": 275, "test/sideways/falls/carry_on": 176, "test/fore_and_aft/falls/carry_on": 99}),
    ("| Falls with the earlier proven response | 157 | 110 | 47 |", HUMANOID + "sideways.json",
     {"test/all/falls/baseline": 157, "test/sideways/falls/baseline": 110, "test/fore_and_aft/falls/baseline": 47}),
    ("| Falls with quicker steps added | **125** | **84** | 41 |", HUMANOID + "sideways.json",
     {"test/all/falls/rule_one": 125, "test/sideways/falls/rule_one": 84, "test/fore_and_aft/falls/rule_one": 41}),
    ("(66 falls saved, 34 caused, p 0.002)", HUMANOID + "sideways.json",
     {"test/all/against_baseline/rule_one/falls_prevented": 66, "test/all/against_baseline/rule_one/falls_caused": 34}),
    ("(339 successes against 330 of 600, p 0.23)", ARM + "PickCube-v1_placebo.json",
     {"succeeded/catch/all": 339, "succeeded/none/all": 330, "runs/all": 600}),
    ("made equally often, did harm (304)", ARM + "PickCube-v1_placebo.json", {"succeeded/random_time_matched/all": 304}),
    ("False alarms rose to 55 of 330 successful runs", ARM + "PickCube-v1_placebo.json",
     {"false_alarms/thresholds_of_the_normal_world/all/alarms": 55, "false_alarms/thresholds_of_the_normal_world/all/runs": 330}),
    ("(110 to 141 successes against 102)", "experiments/step3_learn/results/PickCube-v1_learner2.json", {"test/bump/learned": 110, "test/bump/none": 102}),
    ("(110 to 141 successes against 102)", "experiments/step3_learn/results/PickCube-v1_learner1.json", {"test/bump/learned": 141, "test/bump/none": 102}),
    ("stayed below the hand-picked best response (148)", "experiments/step3_learn/results/PickCube-v1_learner0.json", {"test/bump/lift": 148}),
]


@pytest.mark.parametrize("sentence, file, numbers", CLAIMS, ids=[c[0][:60] for c in CLAIMS])
def test_a_number_in_the_report_is_the_number_in_its_result_file(sentence, file, numbers):
    assert sentence in REPORT
    result = json.loads((ROOT / file).read_text(encoding="utf-8"))
    for place, quoted in numbers.items():
        found = result
        for key in place.split("/"):
            found = found[int(key)] if isinstance(found, list) else found[key]
        assert found == pytest.approx(quoted), place
        assert f"{quoted:g}" in sentence, f"{quoted} is not in the sentence it is listed under"
