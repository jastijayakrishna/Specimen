# Specimen: a frozen humanoid walker that learns to recover from its own falls

**Jaya Krishna J** · Independent robotics research

A pretrained walking policy is often a fixed asset, trained elsewhere at a scale its user cannot repeat. Can a humanoid keep that policy frozen and learn, only from its own simulated falls, to stop falling when pushed? Here the robot learns three things, each judged by a test written down and committed before it ran:

1. **A recovery.** At a push alarm it briefly changes its command, gait clock and joint stiffness, a response found by trial and error. Falls roughly halve on both robots (G1 275 → 92–115, H1 253 → 98–120 of 600 pushes).
2. **Which recovery fits each push.** A network reads the sensors at the alarm and picks one of eight recoveries: 518 falls of 2,048 fresh H1 pushes against 645 for the best single one.
3. **New joint-level moves.** A small network adds its own offset to every leg joint for 1.5 s: 70 falls of 512 fresh H1 pushes against 150 for the best recovery alone.

Failures are reported. When a test failed, its cause was diagnosed on practice data only and a fix pre-registered on fresh seeds: per-push choice passed only with four times the practice. Noticing a hidden change (a load, a slippery floor, a weak motor) and choosing a correction has not passed yet ([Finding 7](#findings)).

Everything runs in MuJoCo on a laptop CPU, with the Unitree G1 and H1 LSTM walkers from `unitree_rl_gym`, which were trained in Isaac Gym, so every result is sim-to-sim. No demonstrations or recovery datasets are used.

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
    N[Learned choice<br>per push] --> I
    J[Learned joint offsets<br>for 1.5 s] --> S
```

- **Detector.** Pelvis velocity estimated by leg odometry is compared with its value one gait cycle earlier; the threshold is calibrated per robot on quiet walking.
- **Intervention.** Six numbers: forward and sideways command gain, gait-clock rate, PD gain scale, hold time and ease-out time. Then control returns to the unchanged policy.
- **Search.** Thompson sampling with evolutionary copies over those six numbers, scored by a binary outcome (upright five seconds later). The finalist must beat the original policy on 500 fresh pushes (Fisher's exact test) before it is adopted.
- **Choice and new moves.** A network trained on practice outcomes predicts which recovery each push needs ([`selector.py`](robot/selector.py)); another, trained by evolution strategies, adds up to ±0.25 rad to each leg joint's target after the alarm ([`new_moves.py`](robot/new_moves.py)).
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

## Why keep the walker frozen

- **It is the asset one is given.** Only the exported policy exists here; its training environment, reward and scale belong to Isaac Gym. A lab running a vendor's or a certified controller is in the same position.
- **Normal walking is untouched by construction.** The add-on acts only after an alarm; retraining changes every step of every walk.
- **It carries across bodies in part.** The detector transferred from the G1 to the H1 (Finding 2).

## Prior work

None of the parts is new. What this project adds is putting them together on one frozen walker under pre-registered, paired tests, and reporting what failed.

- Push recovery by stepping (capture point, Pratt et al., 2006) and learned whole-body recovery (Yang et al., 2018).
- Learned corrections on top of a fixed controller: residual policy learning (Silver et al., 2018; Johannink et al., 2019).
- Fall prediction (Kalyanakrishnan and Goswami, 2011).
- Walkers made robust by training with pushes and randomised dynamics (Rudin et al., 2022, the source of these policies), and adapting to hidden changes from recent sensing (rapid motor adaptation, Kumar et al., 2021).
- Evolution strategies (Salimans et al., 2017).

## Limits, and what I would do on a real robot

- **Simulation only, sim-to-sim.** Isaac Gym-trained policies run in MuJoCo; the realistic setting adds only estimated contact, the policies' training noise and finite forces. On hardware, the first step is cheap and safe: calibrate the gyro alarm on quiet walks, which needs no falls. Then carry the recoveries learned in simulation over and only confirm them on the robot in a harness. In simulation that cost about 150 falls per response, against 437–634 to search afresh ([Stage L](report/notes.md#stage-l-results-resultsrealistic-searchjson-under-carry_over-fresh-seeds-read-once)).
- **Practice cost.** The joint moves used 230,400 simulated recoveries. They reached 60% of their validation gain after 28,800 and 94% after 115,200; no real robot practises that much. The plan is to learn in simulation with randomised dynamics, then measure how few hardware trials keep the gain.
- **Scripted disturbances, one walker per robot.** Pushes are 200 ms forces or velocity kicks on flat ground. Next: measured pushes from an instrumented stick, terrain, and a second walker.
- **Noticing hidden changes is limited by the available corrections.** Even a policy told the condition gained little. Next: joint moves that read the walk before the push.
- Findings 1–4 search a six-number space chosen by hand. The figure above uses exact simulated foot contact; Finding 4 is its realistic-sensing counterpart.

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
