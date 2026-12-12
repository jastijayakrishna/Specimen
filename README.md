# Specimen

**Jaya Krishna J** · Independent robotics research

**Question.** Can a humanoid keep its frozen pretrained locomotion policy and learn, from simulated pushes alone, a short intervention that prevents falls? And which parts of that recovery carry over to a different body?

The Unitree G1 and H1 policies (LSTM walkers from `unitree_rl_gym`) were trained in Isaac Gym; every experiment here runs them in MuJoCo on CPU, so each result is sim-to-sim. No human demonstrations or recovery datasets are used.

[![The same simulated push, shown twice. The Unitree G1 falls with its original walking policy and stays upright with a temporary recovery response.](report/push_pair.gif)](report/push_pairs.mp4)

*Same G1 push and same saved state at the alarm. Left: the original policy. Right: a temporary intervention. The [full video](report/push_pairs.mp4) also shows cases where intervening caused a fall.*

## Method

```mermaid
flowchart LR
    P[Frozen pretrained<br>locomotion policy] --> S[MuJoCo G1 / H1]
    S --> E[Leg-odometry velocity estimate<br>encoders + gyro + foot contact]
    E --> D{Change detector<br>vs one gait cycle earlier}
    D -- alarm --> I[Temporary intervention<br>command gains, gait clock,<br>PD gain scale, hold, ease]
    I --> S
    I -- after hold + ease --> P
    T[Thompson sampling<br>1,500 practice pushes] --> I
    T --> C[Held-out confirmation<br>500 fresh pushes, Fisher's exact test]
```

- **Detector.** Pelvis velocity estimated by leg odometry is compared with its value one gait cycle earlier; the threshold is calibrated per robot on quiet walking.
- **Intervention.** Six numbers: forward and sideways command gain, gait-clock rate, PD gain scale, hold time and ease-out time. Then control returns to the unchanged policy.
- **Search.** Thompson sampling with evolutionary copies over those six numbers, scored by a binary outcome (upright five seconds later). The finalist must beat the original policy on 500 fresh pushes (Fisher's exact test) before it is adopted.
- **Evaluation.** Paired counterfactual evaluation from saved simulator states: every response is replayed from the same state at the same alarm, 600 pushes per robot, with McNemar tests and bootstrap intervals. [Search and evaluation code](robot/self_found.py)

## Result

![Ten-second fall counts out of 600 pushes per robot. G1: unchanged 275, hand-written 125, practice runs 102, 115 and 92. H1: unchanged 253, hand-written 182, practice runs 102, 120 and 98.](report/humanoid_recovery.png)

| Falls within 10 s of the alarm, of 600 paired pushes | G1 | H1 |
|---|---:|---:|
| Original policy | 275 | 253 |
| Best hand-written response (picked on these pushes) | 125 | 182 |
| Three independent searches | **102 / 115 / 92** | **102 / 120 / 98** |

[Paired comparisons](report/README.md) · [Experiment log](report/notes.md#stage-i-results-resultsself_foundjson-fresh-seeds-read-once)

## Findings

1. **A searched intervention halves falls on both robots without touching the policy.** All six searches beat the original policy and the best hand-written response. Turning off one knob at a time shows the gait clock and the PD gain scale do most of the work (G1 falls 102 → 225 with either off; H1 97 → 287 with the clock off, 118 with the PD scale off). A linear REINFORCE residual with the same 2,000-push budget did no better (G1 126 / 123 / 156, H1 137 / 150 / 98). [Ablation and baselines](report/claim.md)
2. **The detector transfers across bodies; the intervention does not.** The same detector worked on the H1 after recalibrating its threshold, but the G1's best intervention raised H1 falls from 190 to 236. Each body needs its own search. [Cross-body test](report/notes.md)
3. **Negative: under realistic sensing, the velocity detector loses to a plain gyro threshold.** With exact foot forces it beats the gyro (G1 102 vs 128 falls, H1 97 vs 147). With estimated contact and the policy's training sensor noise, a preregistered validation missed its target, and a paired four-condition study found the gyro better (G1 32 vs 71, H1 78 vs 120 of 256). Noise is the cause: it delays the H1 alarm from 60 to 360 ms. [Validation](report/validation.md#results) · [Sensor study](report/sensor-factorial.md)
4. **With the gyro trigger, the search still works under realistic sensing, and it can stay in the easy simulator.** Rerun unchanged with estimated contact, full training noise, 200 ms forces and the gyro alarm (pre-registered), all six searches adopted a response, and on 256 fresh pushes each cut falls from 106 to 23–29 (G1) and from 189 to 81–117 (H1), below the best hand-written response (46, 145). A pre-registered sweep at two other force levels qualifies this: on the G1 the searched responses only tie the hand-written one there; on the H1 they stay ahead. Searching again in the realistic setting did not reliably beat the responses found with exact sensing, and those, merely confirmed on 500 realistic pushes, were all adopted at 135–179 falls each, against 437–634 for a new search. [Stage K and L results](report/realistic-search.md) · [Protocol and reading](report/notes.md#stage-k-results-resultsrealistic-searchjson-fresh-seeds-read-once)
5. **The robot learned joint-level moves outside the six knobs, and they halve its remaining falls.** A small network that adds up to ±0.25 rad to each H1 leg joint's target for 1.5 s after the alarm, trained by evolution strategies on 800 practice pushes from the best knob response, cut falls on 512 fresh pushes from 150 to 70 (94 prevented, 14 caused, McNemar p 1 × 10⁻¹⁵; pre-registered). Hip roll and the knees move most. [Stage P](report/notes.md#stage-p-results-resultsnew-movesjson-fresh-seeds-read-once)
6. **With enough practice, the robot learns which response to use for each push.** A network reads the alarm-time sensors and picks one of eight responses. Trained on 2,000 practice pushes it was not significantly better than the best single response (H1, 139 vs 151 of 512, p 0.20). The pre-registered rerun with 8,000 practice pushes cut falls on 2,048 fresh pushes from 645 to 518 (219 prevented, 92 caused, p 4 × 10⁻¹³), using six of the eight responses. Hindsight would allow 242. [Stage N2](report/notes.md#stage-n2-results-resultsselector-n2json-fresh-seeds-read-once)
7. **Not yet shown: noticing a hidden change.** On the G1 with a hidden load, slippery floor or weak knee, a choice of gain correction and response made from 1 s of walking had 267 falls against 281 (p 0.15). It changed its correction with the load, and did as well as a policy told the hidden condition (273). The effect matched its practice estimate (5%) and the test was too small; a larger pre-registered rerun is in the [experiment log](report/notes.md#stage-o-results-resultsnoticejson-fresh-seeds-read-once).

## Limits

- Simulation only, one pretrained policy per robot, Isaac Gym-trained policies evaluated in MuJoCo. The "realistic" setting adds only what could be modelled: estimated contact, the policies' training noise and finite forces.
- The figure above uses exact simulated foot contact. Finding 4 is the realistic-sensing counterpart.
- Disturbances are scripted velocity kicks and finite forces; no terrain, no hardware.
- Findings 1–4 search a six-number space chosen by hand and apply one fixed response whatever the push. The joint-level moves (Finding 5) were trained on the H1 only, with about 230,000 simulated recoveries. Learning costs hundreds of falls; even a confirmation costs about 150.

## Exploratory follow-ups

Designed after the main results were seen, and either scored on cohorts already used or not pre-registered in the experiment log, so none of these is confirmatory.

- [Smoothed odometry + gyro fusion](report/fused-monitor.md): recovers most of what noise took from the velocity detector (G1 71 → 37, H1 120 → 84 falls of 256), but the plain gyro is still best (32, 78).
- [Uplift gate](report/uplift-gate.md): learned when not to intervene. Null: cross-validation chose to always act, and the H1 harm AUROC was 0.35, below chance.
- [Lateral recovery](report/lateral-recovery.md): a hand-tuned sideways command (not a capture-point controller) against the `quicker` gait at 0.8 m/s. Null: 24 vs 26 falls of 192 (p = 0.77).
- [Per-push choice headroom](report/notes.md#stage-l-results-resultsrealistic-searchjson-under-carry_over-fresh-seeds-read-once): with hindsight, picking the best response per push would cut realistic-sensing falls from 23 to 16 (G1) and 81 to 37 (H1) of 256. An upper bound, not a method: the uplift gate above could not find which pushes to treat differently.
- [Frame adaptation](report/adaptation.md): with velocity readings in a rotated frame, the G1 inferred the correction from one straight walk. Mean falls per 48 pushes went 17.5 → 12 (180° error) and 13.5 → 7 (90°); only the 90° case met its comparison rule.
- [Unknown payload](report/payload.md): adjusting joint gains from knee angles on five walks, without seeing the mass, cut falls at 6 and 14 kg from 82 to 17 of 208, but a fixed 25% gain increase did as well.
- [Unannounced changes](report/continuous.md): a joint gain carried across load and floor changes fell on 85 of 298 pushes against 108 for a fixed 1.25 gain. Two confounds: the shared alarm, calibrated at the original gain, fired before the push on 144 fixed-gain runs (on pushes where no alarm fired early: 45 vs 47), and no fixed 1.0 arm was run. Under load the two were level (32 vs 33). The pre-registered rerun that fixes both ([Stage M](report/notes.md#stage-m-results-resultscontinuous-mjson-fresh-seeds-read-once), 588 fresh pushes) found the adapted gain beats the original gains (189 vs 240 falls, 11 of 12 sequences) but not a fixed 1.25 gain with its own alarm (189 vs 184). Its alarm, calibrated at 1.0, now fires early when it still carries a raised gain after a load comes off.
- [Speed transfer](report/speed-transfer.md): the G1 response chosen at 0.4 m/s from a four-action menu already worked at 0.8 m/s (12.5 of 96 falls vs 39 starting fresh); further practice picked the same actions, so this is reuse, not new learning.

## Run one replay

From the repository root with the project's Python environment active ([setup](report/reproduce.md#replay-one-published-pair-on-a-cpu)):

```bash
python replay.py               # G1; add h1 for the H1 trial
python replay.py --watch       # open the live 3D MuJoCo viewer
python -m robot.watch --robot g1 --mishap force --trigger gyro --action self_found_0
```

Each replay checks the alarm timing and both outcomes against the published trial. `python report/rebuild_recovery_figure.py` rebuilds the figure from the [1,200 bundled test cases](results/humanoid_recovery_trials.csv) and checks it against the saved summary, with no simulator needed. [Full setup and run commands](report/reproduce.md)

| Path | Contents |
|---|---|
| [`robot/`](robot/) | Simulator, detector, intervention and search code |
| [`results/`](results/) | Saved outcomes and trial data |
| [`report/`](report/) | Write-ups, figures, video and experiment log |
| [`tests/`](tests/) | Tests |
