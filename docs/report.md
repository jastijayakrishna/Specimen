# Catch · Detecting disturbances and learning recovery responses

Jaya Krishna J · Independent robotics research · November 2026

**Research question.** Can a robot use its own body signals to notice trouble, then learn a recovery response while keeping its original controller frozen? I started with an arm that could lose a grasp. I then used two humanoids to ask which parts of the system transfer between bodies and which need to be learned again.

**Main result.** In MuJoCo, three independent searches per humanoid each found a recovery response that improved on the unchanged walking policy. Across 600 paired test pushes per robot, the responses reduced falls from **275 to 92–115 on Unitree G1** and from **253 to 98–120 on Unitree H1**, measured for 10 seconds after the alarm. The recovery policies were evaluated in simulation. The Franka experiment used recordings from a physical robot to test a subset of the sensing pipeline.

![Ten-second fall counts out of 600 pushes per robot. G1: unchanged 275, hand-written 125, practice runs 102, 115 and 92. H1: unchanged 253, hand-written 182, practice runs 102, 120 and 98.](humanoid_recovery.png)

[Rebuild the figure](#reproduce-the-main-result) · [Humanoid experiment log](../experiments/step7_humanoid/NOTES.md)

## The same push with and without recovery

![Side-by-side simulation replay. The G1 falls on the left with the unchanged walking policy and stays upright on the right when the recovery response runs.](push_pair.gif)

Both replays start from the same simulated G1 state at the alarm. The left continues with the original walking policy. The right uses the response selected during Stage G practice. The figure above shows the later Stage I experiment, which searched over response settings and measured falls for 10 seconds.

[Watch the 66-second video](push_pairs.mp4) for both robots, including cases where recovery helped, changed nothing, or caused a fall. [How clips were selected](../experiments/step7_humanoid/NOTES.md#video-videopy-docspush_pairsmp4-the-rule-fixed-before-any-picture-was-seen)

## Why I ran these experiments

| Question | What I did and why | What I learned |
|---|---|---|
| Can body signals give a useful warning? | I trained separate models of expected and sensed contact on successful arm runs and calibrated the alarm on held-out successful runs. I compared it with physics checks and a generic anomaly detector so that a useful signal would not automatically count as evidence for my model. | The fused detector caught 87–92% of bump failures in time at about 4% false alarms in the closed-loop PickCube pilot. A generic detector given torque signals matched it on bumps and caught more drops. [Arm pilot](../experiments/step1_detect/results/policy/REPORT.md) · [Anomaly baseline](../experiments/step5_baseline/results/anomaly_baseline.json) |
| Does an alarm give the controller a chance to help? | I compared recovery at the alarm with carrying on and with timing controls. I also ran the unmodified arm policy in changed conditions without injecting a mishap. | Recovery helped after injected bumps. In changed conditions the alarm-triggered response achieved 339 successes versus 330 of 600 for carrying on (p = 0.23). The same move at blind timing achieved 304. [Arm recovery](../experiments/step2_recover/results/PickCube-v1.json) · [Timing controls](../experiments/step2_recover/results/PickCube-v1_placebo.json) |
| What transfers between bodies? | I moved the humanoid alarm rule from G1 to H1, recalibrated its threshold on normal H1 walking, and tried the same recovery on both. | The median alarm delay after a push was 60 ms on both robots in the transfer tests. The G1 recovery increased H1 falls in the cross-robot comparison. That motivated giving each robot its own search. [Transfer experiment](../experiments/step7_humanoid/NOTES.md#stage-f-results-resultsh1json-fresh-seeds-read-once) |
| Can a robot find a response through practice? | I replaced a short list of hand-written responses with a bounded search over how the robot moves and when it hands control back. I reserved fresh practice trials to confirm the finalist and separate test pushes to measure it. | All six searches produced responses that passed confirmation and reduced falls versus the unchanged policy on the corresponding robot's test pushes. [Search plan and results](../experiments/step7_humanoid/NOTES.md#stage-i-the-robot-finds-its-own-response-self_foundpy-fixed-before-any-outcome-was-seen) |

## How the humanoid experiment works

1. **Detect a disturbance.** The first alarm used expected foot contact and fired too late for many pushes. The replacement estimates pelvis velocity from joint angles, joint velocities, the gyro, and normal foot forces from MuJoCo. It assumes that a loaded foot is stationary and compares the estimated velocity with its value one gait cycle earlier. Each robot's threshold is set from its own mishap-free runs. An alarm detects a disturbance. Many disturbances would resolve without intervention.
2. **Search without rewinding.** Each robot starts with a released walking policy. I defined six adjustable parameters for a temporary intervention: forward and sideways velocity gains, gait-clock speed, joint-torque scaling, hold time, and return time. Each practice uses 1,500 simulated pushes with one response per push. Thompson sampling and periodic mutations explore the parameter box. Every fifth trial is reserved for the unchanged policy so it continues to generate control data.
3. **Confirm, then measure.** A single finalist is tested on 250 fresh pushes against 250 fresh control pushes and adopted if a one-sided Fisher exact test gives p < 0.05. Trials that selected the finalist are excluded from that test. Evaluation rewinds to the same state at the alarm for every competing response. The G1 test episodes were reused from the earlier side-push study and were held out from the new searches. The H1 test episodes were fresh. The 10-second evaluation was a follow-up on the same test episodes, prompted by late H1 falls in the five-second results.

| Falls out of 600 paired pushes per robot | G1 | H1 |
|---|---:|---:|
| Unchanged walking policy | 275 | 253 |
| Dummy intervention | 279 | 250 |
| Best previously evaluated hand-written response on these episodes | 125 | 182 |
| Practice 1 | 102 | 102 |
| Practice 2 | 115 | 120 |
| Practice 3 | 92 | 98 |

Across the three responses, G1's fall rate dropped by **26.7–30.5 percentage points** and H1's by **22.2–25.8 points**. Compared with carrying on, the responses prevented 147–187 falls and caused 4–15, depending on the robot and practice. The fixed hand-written comparator was chosen by its performance on these test states. One of the three G1 responses had a paired difference against that comparator whose interval included zero. The three practices per robot assess repeatability of the search. They share the same 600 test cases per robot and I report them separately. [Paired estimates and test statistics](../experiments/step7_humanoid/results/self_found.json)

## Findings that changed my interpretation

- **Sensing transfer and recovery transfer are separate.** I reused the alarm rule across robots with calibration to each body. One recovery that helped G1 harmed H1. The successful searches used push disturbances only. Recovery experiments on other mishaps, including slips and weakened joints, yielded weaker results. [Humanoid experiment log](../experiments/step7_humanoid/NOTES.md)
- **Memory accelerated search. Recognition by feel remains unconfirmed.** A fourth grasping run suggested that the object’s felt signature helped guide search. On a fifth run with new simulated objects and seeds, memory saved **5.11 search tries** on late hard-object meetings versus no memory. Memory with shuffled signatures saved **5.29 tries**. The direct comparison was **+0.17 tries** (reported paired 95% interval **−2.97 to +3.43**), which failed the predeclared test for recognition by feel. [Grasp experiment and replication](../experiments/step8_pick/NOTES.md#fifth-run-replication-of-the-fourth-version-fixed-before-any-outcome)
- **The recorded Franka data set provided a partial check.** It has no commands, so I evaluated the arm model and physics checks. The checks flagged **16 of 133 failed segments** and **19 of 978 successful segments**. This was an offline segment-level test. [Real-robot analysis](../experiments/step6_real_robot/NOTES.md)

## What I would test next

**Does Catch's humanoid alarm improve recovery relative to a simple trigger?** The headline result estimates the effect of changing the response at the same alarm state. To isolate trigger choice, I would hold the response fixed and compare Catch’s trigger with a gyro threshold at the same nominal false-alarm rate and a rate-matched blind trigger. I would measure falls prevented and caused across all runs, plus disruptions from unnecessary interventions during normal walking.

The main experiment uses one walking policy per robot, velocity kicks in one simulator, exact simulator foot forces, and no additional sensor noise during practice or evaluation. Earlier noise tests used a different, hand-written response. Practice itself incurred **585–829 simulated falls per 2,000 pushes**. The next step after the trigger comparison is to measure how contact estimation errors change those conclusions. [Protocol and limits](../experiments/step7_humanoid/NOTES.md#stage-i-results-resultsself_foundjson-fresh-seeds-read-once)

## Reproduce the main result

[Download the 1,200 paired test outcomes](humanoid_recovery_trials.csv). With Python 3.11 and Matplotlib, run from the repository root:

```bash
python -m pip install matplotlib
python docs/rebuild_recovery_figure.py
```

The script recomputes the fall counts and paired prevented/caused counts, checks them against the experiment JSON, and regenerates the figure. It needs only the bundled outcomes and summary. See [data provenance and column definitions](humanoid_recovery_data.md) for the simulation entry point and the exact source files. [Repository guide](../README.md) · [Arm design](design.md) · [Related work](research-review.md)
