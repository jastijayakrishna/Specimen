# Specimen · Detecting disturbances and learning recovery responses

Jaya Krishna J · Independent robotics research · November 2026

**Research question.** Can a robot use its own body signals to notice trouble, then learn a recovery response while keeping its original controller frozen? I used two humanoids to ask which parts of the system transfer between bodies and which need to be learned again.

**What the humanoids learn.** Specimen starts with released, pretrained walking policies for G1 and H1. The recovery search uses no human demonstrations or pre-collected recovery data. Its evidence comes from simulated pushes and whether each trial ends in a fall. I defined the available adjustments and their ranges. The search chooses the settings, and the walking policy weights stay fixed throughout practice and evaluation.

**Main result.** In MuJoCo, three independent searches per humanoid each found a recovery response that improved on the unchanged walking policy. Across 600 paired test pushes per robot, the responses reduced falls from **275 to 92–115 on Unitree G1** and from **253 to 98–120 on Unitree H1**, measured for 10 seconds after the alarm. The recovery policies were evaluated in simulation.

![Ten-second fall counts out of 600 pushes per robot. G1: unchanged 275, hand-written 125, practice runs 102, 115 and 92. H1: unchanged 253, hand-written 182, practice runs 102, 120 and 98.](humanoid_recovery.png)

[Rebuild the figure](#reproduce-the-main-result) · [Humanoid experiment log](notes.md)

## The same push with and without recovery

![Side-by-side simulation replay. The G1 falls on the left with the unchanged walking policy and stays upright on the right when the recovery response runs.](push_pair.gif)

Both replays start from the same simulated G1 state at the alarm. The left continues with the original walking policy. The right uses the response selected during Stage G practice. The figure above shows the later Stage I experiment, which searched over response settings and measured falls for 10 seconds.

[Watch the 66-second video](push_pairs.mp4) for both robots, including cases where recovery helped, changed nothing, or caused a fall. [How clips were selected](notes.md#video-videopy-reportpush_pairsmp4-the-rule-fixed-before-any-picture-was-seen)

## Why I ran these experiments

| Question | What I did and why | What I learned |
|---|---|---|
| What transfers between bodies? | I moved the humanoid alarm rule from G1 to H1, recalibrated its threshold on normal H1 walking, and tried the same recovery on both. | The median alarm delay after a push was 60 ms on both robots in the transfer tests. The G1 recovery increased H1 falls in the cross-robot comparison. That motivated giving each robot its own search. [Transfer experiment](notes.md#stage-f-results-resultsh1json-fresh-seeds-read-once) |
| Can a robot find a response through practice? | I replaced a short list of hand-written responses with a bounded search over how the robot moves and when it hands control back. I reserved fresh practice trials to confirm the finalist and separate test pushes to measure it. | All six searches produced responses that passed confirmation and reduced falls versus the unchanged policy on the corresponding robot's test pushes. [Search plan and results](notes.md#stage-i-the-robot-finds-its-own-response-self_foundpy-fixed-before-any-outcome-was-seen) |

## How the humanoid experiment works

1. **Detect a disturbance.** The first alarm used expected foot contact and fired too late for many pushes. The replacement estimates pelvis velocity from joint angles, joint velocities, the gyro, and normal foot forces from MuJoCo. It assumes that a loaded foot is stationary and compares the estimated velocity with its value one gait cycle earlier. Each robot's threshold is set from its own mishap-free runs. An alarm detects a disturbance. Many disturbances would resolve without intervention.
2. **Search without rewinding.** The temporary intervention has six parameters covering forward and sideways velocity gains, gait-clock speed, joint-torque scaling, hold time, and return time. Each practice uses 1,500 simulated pushes with one response per push. Thompson sampling uses the observed outcomes (whether the robot stays upright for five seconds after the alarm), and periodic mutations propose new settings within the specified ranges. Every fifth trial is reserved for the unchanged policy so it continues to generate control data.
3. **Confirm, then measure.** A single finalist is tested on 250 fresh pushes against 250 fresh control pushes and adopted if a one-sided Fisher exact test gives p < 0.05. Trials that selected the finalist are excluded from that test. Each adopted response uses fixed settings in evaluation and hands control back to the original policy after the intervention. Evaluation rewinds to the same state at the alarm for every competing response. The G1 test episodes were reused from the earlier side-push study and were held out from the new searches. The H1 test episodes were fresh. The 10-second evaluation was a follow-up on the same test episodes, prompted by late H1 falls in the five-second results.

| Falls out of 600 paired pushes per robot | G1 | H1 |
|---|---:|---:|
| Unchanged walking policy | 275 | 253 |
| Dummy intervention | 279 | 250 |
| Best previously evaluated hand-written response on these episodes | 125 | 182 |
| Practice 1 | 102 | 102 |
| Practice 2 | 115 | 120 |
| Practice 3 | 92 | 98 |

Across the three responses, G1's fall rate dropped by **26.7–30.5 percentage points** and H1's by **22.2–25.8 points**. Compared with carrying on, the responses prevented 147–187 falls and caused 4–15, depending on the robot and practice. The fixed hand-written comparator was chosen by its performance on these test states. One of the three G1 responses had a paired difference against that comparator whose interval included zero. The three practices per robot assess repeatability of the search. They share the same 600 test cases per robot and I report them separately. [Paired estimates and test statistics](../results/self_found.json)

## How this fits with prior work

Ferigo et al. trained a whole-body push-recovery policy in simulation with model-free reinforcement learning. Seo et al. trained humanoid walking policies end to end in simulation, including push perturbations, and deployed them on hardware. Xu et al. combined sparse human demonstrations with reinforcement learning to learn fall prevention, impact mitigation, and get-up behavior, with physical G1 tests. There is also precedent for autonomous practice on hardware, such as Smith et al.'s work on fine-tuning quadruped locomotion policies in the real world. [Ferigo et al.](https://arxiv.org/abs/2104.14534) · [Seo et al.](https://arxiv.org/abs/2512.01996) · [Xu et al.](https://arxiv.org/abs/2511.07407) · [Smith et al.](https://arxiv.org/abs/2110.05457)

Specimen tests how much push recovery can be added through six adjustable settings around a frozen walker. The transfer experiment motivated that design: the same alarm rule worked on both humanoids after calibration, while the G1 response increased falls on H1. The paired tests measure the benefit of learning a separate response on each body at a shared alarm state. The evidence is limited to fall prevention on these simulated pushes. Comparing training efficiency with other approaches would require a matched task, trial budget, and evaluation.

## Findings that changed my interpretation

- **Sensing transfer and recovery transfer are separate.** I reused the alarm rule across robots with calibration to each body. One recovery that helped G1 harmed H1. The successful searches used push disturbances only. Recovery experiments on other mishaps, including slips and weakened joints, yielded weaker results. [Humanoid experiment log](notes.md)

## Follow-up with estimated contact and finite-duration forces

Holding the response fixed, I compared Specimen’s velocity trigger with a calibrated gyro threshold and with carrying on. On 60 fresh simulated episodes per robot, with estimated contact, sensor noise, and a 200 ms force, falls were 56 / 46 / 47 for G1 and 39 / 31 / 33 for H1 in carry-on / gyro / Specimen order. Neither robot met the predeclared improvement over gyro. The study counted misses on the same episode clock and measured tracking cost in independent quiet episodes. [Protocol, pilot, and results](validation.md)

The next study selected informative force levels on independent feasibility seeds and held the force model constant across four sensor conditions. In the full-noise, estimated-contact condition, Specimen had 39 more falls than gyro on G1 and 42 more on H1, out of 256 paired tests per robot. The crossed conditions make it possible to compare changes due to contact estimation and noise within the same disturbance. [Crossed sensor study](sensor-factorial.md)

The headline experiment uses one walking policy per robot, velocity kicks in one simulator, exact simulator foot forces, and no additional sensor noise during practice or evaluation. Practice incurred **585–829 simulated falls per 2,000 pushes**, including its control trials. [Stage I protocol and limits](notes.md#stage-i-results-resultsself_foundjson-fresh-seeds-read-once)

## Reproduce the main result

[Download the 1,200 paired test outcomes](../results/humanoid_recovery_trials.csv). With Python 3.11 and Matplotlib, run from the repository root:

```bash
python -m pip install matplotlib
python report/rebuild_recovery_figure.py
```

The script recomputes the fall counts and paired prevented/caused counts, checks them against the experiment JSON, and regenerates the figure. It needs only the bundled outcomes and summary. See [data provenance and column definitions](humanoid_recovery_data.md) for the simulation entry point and the exact source files. [Repository guide](../README.md) · [Reproduction guide](reproduce.md)
