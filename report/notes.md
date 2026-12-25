# Specimen on a humanoid: feasibility notes (2026-11-11)

This notebook covers both studies in date order. Files it names that are not in this checkout belong to the push-recovery study and are on the [`recovery-study` branch](https://github.com/jastijayakrishna/Specimen/tree/recovery-study).

## Corrections and branching: fixed before any outcome was seen

Written before the first branch was run. Results follow in the later sections.

**Command interface.** The policy reads a velocity command (forward m/s, sideways m/s, turn rad/s) in its observation. Training drew each of the three from −1 to 1 (`legged_gym/envs/base/legged_robot_config.py`, not overridden for the G1).

**Corrections.** Each replaces the command for 1.0 s from the control step after the alarm, then the original command returns. `v` is the pelvis velocity in the body frame at the alarm.

| Correction | Command held for 1.0 s |
|---|---|
| carry on | the original command |
| stop | (0, 0, 0) |
| go with it | (v forward, v sideways, 0), each clipped to ±1 |
| turn into it | original forward and sideways, turn rate = angle of `v` from straight ahead ÷ 1.0 s, clipped to ±1 |

`v` is simulator truth here. A real robot would need a base-velocity estimate.

**Alarm.** The run's first contact-mismatch alarm from 2 s on, with the stage 3 threshold (0.2114, 60 ms above it). This includes the rare alarm before the mishap. Whether the tilt-rate alarm (threshold 0.6539) had fired by then is logged.

**Branching.** At the alarm the physics state (MuJoCo's integration state, which includes the solver's warm start), the policy's LSTM memory, its last action, the joint targets, the clock and the run's row are saved. The mishap's schedule is a function of the seed and the row, so it resumes with the row. Each correction runs from that state for 5.0 s (mishap-to-fall times in stage 2: 75% within 2 s, longest 4.8 s). The outcome is whether the fall rule fires in those 5 s. A branch ends at its fall.

**Stage A sets** (fresh seeds from 2000): push 1.5, 2.0, 2.5 m/s, 70 runs each; slip friction 0.1, 0.05, 0.02, 70 runs each; weak joint scale 0.1, 0.0, 150 runs each. These are the strengths where falls and recoveries mixed in stage 2.

**Stop rule.** If no correction changes the outcome in more than about 5% of alarm states for any mishap kind, stage B is not run.

**Stage B, also fixed now.**
- Practice: 400 push runs, seeds from 5000, strength uniform 1.0–3.0 m/s, seeded direction. The first two thirds of their alarm states fit the learner, the last third chooses the margin.
- The stage A alarm states are the stage B test sets. Nothing in stage B is chosen from them.
- Inputs at the alarm (51 numbers): gravity direction in the body frame (2), gyro (3), joint positions relative to default (12), joint velocities (12), joint torques (12), command (3), sine and cosine of the gait clock (2), mismatch score (1), each foot's expected share of contact and felt contact (4).
- Learner: `robot.support.ensemble.Ensemble` with four outputs, fitted on every correction's outcome for every fitting state. Value = the lowest of the five networks' chances of not falling.
- Learned rule: use the correction (other than carry on) of highest value if it exceeds carry on's value by more than a margin, else carry on. Margin: the smallest of 0, 0.05, …, 1 for which at most 5% of the margin states get a choice that falls where carry on does not.
- Hand rule: the single correction with fewest falls on the practice states, used when torso tilt at the alarm exceeds a threshold. Threshold: the one with fewest falls on the practice states, the largest on ties.
- "Best fixed rule" in the comparisons means the best of never and always-each-correction on that test set, chosen with hindsight, which favours it.

## What was installed and downloaded

- Nothing was installed. `.venv` already had Python 3.11.9, mujoco 3.3.7, torch 2.15.0+cpu, numpy 2.4.6, scipy 1.17.1, PyYAML 6.0.3, pytest 9.2.0.
- `data/humanoid/unitree_rl_gym`: a shallow clone of github.com/unitreerobotics/unitree_rl_gym at commit 276801e (2025-07-25), BSD-3-Clause, 195 MB. Used from it: `deploy/pre_train/g1/motion.pt` (sha256 cf668f75…c1759d), `deploy/deploy_mujoco/configs/g1.yaml`, `resources/robots/g1_description/scene.xml` with `g1_12dof.xml` and its meshes. None of its scripts were run. The policy is loaded with `torch.jit.load` on the CPU and the config with `yaml.safe_load`.
- The policy is an LSTM (47 inputs, 64 units) with a 32-unit layer to 12 actions. That matches the repo's G1 training config, which trains with pushes up to 1.5 m/s every 5 s and friction 0.1–1.25. It is not stated that the shipped file came from that config.

## Stage 1: the walker runs headless (`results/alarms.json`, key `walk`)

At the config's command (0.5 m/s forward) for 20 s: no fall, 0.46 m/s forward, pelvis height 0.763–0.775 m, tilt at most 0.064 rad. Speed on this laptop varied with the other load between 1.5 and 9 simulated seconds per wall second.

The loop differs from the deploy script in two ways that change no number: the policy's memory is zeroed at each reset, and the floor's friction is given priority over the foot's (the 20 s walk ends at the same position to the last digit).

## Stage 2: mishaps (10 s runs, one mishap at a seeded time between 2 and 6 s, 30 seeds per cell)

Fall rule, fixed after stage 1 and before any mishap run: pelvis below 0.5 m or tilt above 0.8 rad. All 147 runs where it fired were still down at 10 s. None of the 350 mishap-free runs fell. The command of each run is seeded: forward 0–1 m/s, sideways ±0.3 m/s, turn ±0.5 rad/s.

| Push (m/s) | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|---|---|
| Falls of 30 | 0 | 1 | 7 | 9 | 22 | 28 |

| Floor friction for 2 s | 0.2 | 0.1 | 0.05 | 0.02 |
|---|---|---|---|---|
| Falls of 30 | 0 | 7 | 18 | 25 |

| One joint's torque limit scaled by | 0.3 | 0.2 | 0.1 | 0.0 |
|---|---|---|---|---|
| Falls of 30 | 0 | 0 | 9 | 21 |

Every mishap has a range where the robot sometimes recovers and sometimes falls.

## Stage 3: expected versus felt contact

- **Expected contact.** Read from 50 mishap-free runs: how often each of the four contact states (none, left, right, both) occurs at each of the 40 values of the gait clock. The left foot is down from clock 0.05 to 0.55 and the right from 0.55 to 1.05, with both down for about two steps at each change. This agrees with the training reward (a foot is in stance while its phase is below 0.55, the right foot half a cycle later).
- **Felt contact.** Each foot's normal force from the floor, above 1 N.
- **Mismatch score.** 1 minus the share of mishap-free walking in the felt state at that clock value, averaged over 0.2 s. The baselines get the same average: tilt rate (the gyro's roll and pitch rates) and tilt angle.
- **Thresholds.** `conformal_threshold` at 5% per 10 s run on the held maxima of 150 other mishap-free runs. An alarm needs 3 rows (60 ms) above. Scores start at 2 s.

| | Mismatch | Tilt rate | Tilt angle |
|---|---|---|---|
| False alarms, 150 fresh mishap-free runs | 1 (0–3.7%) | 4 (0.7–6.7%) | 13 (4.7–14.4%) |
| Push: falls with an alarm before (67) | 63 | 67 | 67 |
| Push: median lead | 0.42 s | 0.42 s | 0.30 s |
| Push: recoveries with an alarm (113) | 110 | 85 | 82 |
| Slip: falls with an alarm before (50) | 50 | 50 | 50 |
| Slip: median lead | 0.80 s | 0.70 s | 0.47 s |
| Slip: recoveries with an alarm (70) | 54 | 43 | 35 |
| Weak joint: falls with an alarm before (30) | 30 | 29 | 30 |
| Weak joint: median lead | 0.64 s | 0.76 s | 0.66 s |
| Weak joint: recoveries with an alarm (90) | 17 | 5 | 9 |

The mismatch score is no better than the gyro's tilt rate at warning of a fall. It has fewer false alarms, and it fires on more of the disturbances the robot survives. The tilt-angle baseline is partly circular, because tilt is half of the fall rule.

Limits: the simulator has no sensor noise, so mishap-free runs differ only by their command. Falls later than the end of the 10 s are not seen.

## Stage A results (`results/branching.json`)

Restoring a saved state and carrying on reproduces the rest of the original run exactly, for a push, a slip and a weak joint, saved before and after the mishap (test in `test_walker.py`).

Counts are of alarm states. Help: carry on falls and the correction does not. Harm: the reverse.

| Set | Alarm states | Falls: carry on | stop | go with it | turn into it | Oracle | A correction changes the outcome | Best is not carry on |
|---|---|---|---|---|---|---|---|---|
| Push 1.5 | 70 | 9 | 5 | 5 | 10 | 4 | 6 | 5 |
| Push 2.0 | 70 | 24 | 25 | 19 | 29 | 15 | 20 | 9 |
| Push 2.5 | 70 | 53 | 54 | 52 | 53 | 46 | 14 | 7 |
| Push, all | 210 | 86 | 84 | 76 | 92 | 65 | 40 (14–25%) | 21 (6–15%) |
| Slip 0.1 | 70 | 13 | 13 | 15 | 14 | 5 | 18 | 8 |
| Slip 0.05 | 70 | 40 | 38 | 43 | 48 | 30 | 27 | 10 |
| Slip 0.02 | 70 | 59 | 47 | 58 | 64 | 42 | 27 | 17 |
| Slip, all | 210 | 112 | 98 | 116 | 126 | 77 | 72 (28–41%) | 35 (12–22%) |
| Weak 0.1 | 111 of 150 runs | 46 | 45 | 47 | 53 | 39 | 20 | 7 |
| Weak 0.0 | 127 of 150 runs | 113 | 116 | 116 | 115 | 109 | 10 | 4 |
| Weak, all | 238 | 159 | 161 | 163 | 168 | 148 | 30 (9–18%) | 11 (2–8%) |

| Set | stop: help / harm | go with it: help / harm | turn into it: help / harm |
|---|---|---|---|
| Push, all (210) | 10 / 8 | 18 / 8 | 6 / 12 |
| Slip, all (210) | 31 / 17 | 12 / 16 | 13 / 27 |
| Weak, all (238) | 7 / 9 | 6 / 10 | 3 / 12 |

- The stop rule did not fire: a correction changes the outcome in 19%, 34% and 13% of alarm states.
- Help and harm are close to equal for most corrections. Two stand out: "go with it" on pushes (18 against 8) and "stop" on the slippery floor (31 against 17, most of it at friction 0.02).
- 3 alarm states of each kind came before the mishap. The tilt-rate alarm had also fired by the mismatch alarm in 71% of push states, 30% of slip states and 62% of weak-joint states.
- Not tested: how much of the changed outcomes is only the sensitivity of a near-fall to any change at all. A placebo correction (a tiny change of command) would measure that.

## Stage B results (`results/learned.json`)

Practice: 400 push runs gave 400 alarm states (266 to fit, 134 for the margin). Falls there: carry on 192, stop 188, go with it 162, turn into it 207. This is full-information practice: every correction's outcome is known for every state because the simulator can be rewound. A real robot could not do it.

- **Margin chosen: 0.** At margin 0 the learned choice was worse than carry on in 2 of the 134 margin states (0.2–5.3%), inside the 5% allowed. So the rule intervenes whenever any correction's value is above carry on's.
- **Hand rule chosen:** "go with it" when tilt at the alarm exceeds 0.080 rad.

Falls out of the alarm states, every rule on the same states:

| Rule | Push (210) | Slip (210), never practised | Weak joint (238), never practised |
|---|---|---|---|
| never intervene | 86 | 112 | 159 |
| always stop | 84 | 98 | 161 |
| always go with it | 76 | 116 | 163 |
| always turn into it | 92 | 126 | 168 |
| hand rule | 76 | 113 | 160 |
| learned rule | 80 | 110 | 159 |
| oracle | 65 | 77 | 148 |

| Learned rule against | Push | Slip | Weak joint |
|---|---|---|---|
| never intervene: fall rate | −2.9 points (−6.7 to +1.4), p = 0.24 | −1.0 (−6.2 to +4.3), p = 0.86 | 0.0 (−2.5 to +2.5), p = 1.0 |
| falls prevented / caused | 12 / 6 | 16 / 14 | 5 / 5 |
| best fixed rule on that set | go with it: +1.9 (−1.0 to +5.2), p = 0.39 | stop: +5.7 (+0.5 to +11.0), p = 0.043 | never: 0.0, p = 1.0 |
| hand rule | +1.9 (−1.4 to +5.2), p = 0.39 | −1.4 (−5.7 to +2.4), p = 0.66 | −0.4 (−2.9 to +2.1), p = 1.0 |
| left alone (and no correction was better) | 29 (25) | 45 (42) | 53 (53) |
| choice worse than carry on | 6 (1.1–6.1%) | 14 (3.7–10.9%) | 5 (0.7–4.8%) |

Intervals are paired bootstrap, p-values exact McNemar. The learned rule chose "go with it" most often on every set (113, 92 and 94 states).

**Reading.** The learned rule does not beat never intervening on any set, does not beat the hand rule or the best fixed rule on pushes, and is worse than always stopping on the slippery floor. It left the robot alone in only 14–22% of alarm states, so it did not learn when to leave itself alone; it learned roughly "go with it", which is what the practice pushes reward on average. That habit does not carry to the slippery floor, where stopping is the better fixed choice. The oracle shows room (21, 35 and 11 falls fewer than carry on), but with these inputs, this learner and 266 practice states none of that room was reached, and part of it may be chance sensitivity rather than anything a rule could know in advance.

## Stage C: why so few falls change (`robot/recovery/levers.py`), fixed before any outcome was seen

Read from the saved stage A and B states first, with no new simulation:

- **Most falls happen whatever is chosen.** Under all four choices: 65 of 86 push falls (76%), 77 of 112 slip falls (69%), 148 of 159 weak-joint falls (93%).
- **Those falls are fast.** Push: the alarm comes a median 0.24 s after the push, and a fall that nothing changed follows a median 0.32 s after the alarm. 11 of those 65 push falls (and 8 of the weak-joint ones) were robots already down at the alarm: a late alarm, not a weak lever. A fall that some correction prevented came a median 1.14 s after it. The robot takes a step every 0.4 s.
- **The network can tell danger, not what helps.** "Will it fall if left alone" from the 51 inputs: AUC 0.86 on pushes, 0.64 on the slippery floor, 0.50 on the weak joint (gyro size alone: 0.78, 0.64, 0.83). "Where does this correction help": AUC 0.44–0.56 on the push test states.
- **No signal in the logs fires sooner at 5% false alarms.** Of mismatch, tilt rate and step-to-step jumps of gyro, joint speed and torque, with means over 1 to 10 rows, the fastest fires a median 0.16–0.20 s after a push.

Stage C runs the stage A seeds again, so the alarm states are the same, and must reproduce stage A's outcomes for carry on, stop and go with it exactly (checked when the table is made).

| Question | What is run |
|---|---|
| Is a changed outcome only the luck of a near-fall? | Three dummies: the command moved by 0.001 along one axis for 1 s |
| Is the lever too weak? | Command = pelvis velocity × −0.5, 0.5, 1 (clipped at ±1), and × 1 clipped at ±2; × 1 held 0.5 s and 2 s; gait clock × 1.5 and × 0.5; joint torques × 1.5; a crouch (hip −0.2, knee +0.4, ankle −0.2 rad on the targets); and "with it" joined with clock × 1.5, clock × 2, torques × 1.5, crouch |
| Does the alarm come too late? | Carry on, one dummy, stop, with it, clock × 1.5 and with it joined with clock × 1.5, torques × 1.5 and crouch, started 0.02 s and 0.1 s after the mishap strikes |

All levers are held 1 s unless stated, then let go. The clock, torque and crouch levers are outside what the policy was trained on. The early starts use the simulator's knowledge of when the mishap struck. Counts on these seeds are a second look at the stage A states, so any lever that looks good here needs fresh seeds before it is believed.

## A faster alarm: the velocity the legs feel (`walker.felt_velocity`, `run.surprise`; `results.json`, key `velocity`)

- **Felt velocity.** A foot that presses on the floor is taken to stand still, so the pelvis moves against that foot's velocity relative to it. This needs joint angles, joint speeds, the gyro and which feet press; it is computed from the logged row, never from the simulator's state. While walking it is within 0.02 m/s of the true pelvis velocity (median, per axis), and a 2 m/s push shows in it in the control step the push lands in (tests in `test_walker.py`).
- **Score.** How far the felt velocity (forward, sideways) is from what the legs felt one gait cycle (0.8 s) earlier, a mean over 3 rows. Threshold and alarm as for the other scores (from 2 s on, 5% per 10 s run, 3 rows above). Threshold: 0.190 m/s.
- **How it was chosen.** On the stage 2 logs, four definitions (step-to-step jump, against one cycle earlier, against the last cycle's mean, against the command) and four smoothings were compared. So the numbers below are on logs that helped choose it; stage D measures it on fresh seeds.
- **The threshold is set by the start.** The robot is dropped in and is still settling at 2 s: in mishap-free runs the score's largest value is 0.13 (median over runs) between 2 and 2.8 s and 0.017 after 3.8 s, and all 7 false alarms came before 2.5 s. A monitor started at 3.8 s would get a threshold of 0.10 by the same rule.
- **Delays count from the instant the mishap strikes** to the end of the alarm's row, so an alarm in the mishap's own row is 0.02 s late. With 3 rows above the threshold the shortest possible delay is 0.06 s.

| | Mismatch | Velocity | Tilt rate |
|---|---|---|---|
| False alarms, 150 fresh mishap-free runs | 1 | 7 (1.9–9.4%) | 4 |
| Push: median delay after the push | 0.24 s | 0.06 s (longest 0.08 s) | 0.20 s |
| Push: falls with an alarm before (67) | 63 | 67 | 67 |
| Push: lead before the fall, median (shortest) | 0.42 s (0.02 s) | 0.56 s (0.20 s) | 0.42 s (0.10 s) |
| Push: recoveries with an alarm (113) | 110 | 113 | 85 |
| Slip: median delay after the floor turns slippery | 0.38 s | 0.16 s | 0.66 s |
| Slip: falls with an alarm before (50) | 50 | 50 | 50 |
| Slip: median lead | 0.80 s | 1.05 s | 0.70 s |
| Slip: recoveries with an alarm (70) | 54 | 57 | 43 |
| Weak joint: median delay after the joint weakens | 0.66 s | 0.45 s | 0.42 s |
| Weak joint: falls with an alarm before (30) | 30 | 30 | 29 |
| Weak joint: median lead | 0.64 s | 0.79 s | 0.76 s |
| Weak joint: recoveries with an alarm (90) | 17 | 10 | 5 |

A push fall comes a median 0.6 s after the push, so this lead is nearly all there is. Like the others, the alarm fires on pushes and slips the robot survives; it says "something hit me", not "I will fall". The delays and leads count alarms from the mishap on; in 6 of the 420 mishap runs the run's first velocity alarm came before the mishap.

Limits: no sensor noise; each run has one constant command (a commanded change of speed would also raise the score); foot contact is taken as known.

## Stage C results (`results/levers.json`)

All 658 alarm states and their outcomes under carry on, stop and "with it" are those of stage A to the row (asserted when the table is made). That check caught one fault in the first version of `levers.py`: when the alarm fell on the row of an early start, the levers read a stale pelvis orientation. One state (seed 2289) was affected; the code is fixed, a test holds it, and that state was recorded again.

Falls out of the alarm states, levers started at the stage A alarm. Saved / caused are against carry on; p is the exact McNemar test.

| Lever (held 1 s) | Push (210) | Slip (210) | Weak joint (238) |
|---|---|---|---|
| carry on | 86 | 112 | 159 |
| dummy (three of them) | 86, 88, 86 | 113, 114, 115 | 159, 162, 157 |
| stop | 84 (10 / 8) | 98 (31 / 17, p 0.06) | 161 (7 / 9) |
| against the push, half | 112 (2 / 28) | 120 | 168 |
| with it, half | 70 (21 / 5, p 0.002) | 102 (27 / 17) | 167 |
| with it | 76 (18 / 8) | 116 | 163 |
| with it, clipped at 2 not 1 | 91 (17 / 22) | 116 | 163 |
| with it, 0.5 s / 2 s | 76 / 73 | 117 / 116 | 165 / 162 |
| clock × 1.5 / × 0.5 | 86 / 90 | 115 / 111 | 163 / 173 |
| with it, clock × 1.5 / × 2 | 71 (21 / 6, p 0.006) / 72 | 124 / 116 | 165 / 163 |
| torques × 1.5 ("stiff") | 60 (28 / 2, p < 0.001) | 117 (13 / 18) | 161 |
| with it, torques × 1.5 | 62 (34 / 10, p < 0.001) | 113 | 158 |
| crouch | 195 (1 / 110) | 198 | 191 |
| best lever for each state | 41 | 55 | 130 |
| best of the three dummies for each state | 85 | 105 | 154 |
| a dummy changes the outcome in | 4 states | 16 states | 12 states |

Levers started 0.02 s after the mishap (in brackets: the same lever at the stage A alarm, on the same states):

| Lever | Push (207, carry on 84) | Slip (207, carry on 109) | Weak joint (235, carry on 153) |
|---|---|---|---|
| dummy | 84 (84) | 111 (111) | 158 (157) |
| stop | 77 (83) | 129 (95) | 154 (159) |
| with it | 72 (75) | 110 (115) | 160 (160) |
| clock × 1.5 | 78 (84) | 134 (113) | 162 (160) |
| with it, clock × 1.5 | 61 (70) | 132 (123) | 163 (162) |
| with it, torques × 1.5 | 65 (61) | 124 (112) | 147 (155) |
| best lever for each state | 37 | 67 | 128 |

What this answers:

- **Luck?** A single lever's saved-against-caused count is sound, and on pushes a dummy changes only 4 of 210 outcomes. The "best lever for each state" rows are not sound as a measure of room: a large lever flips near-falls both ways, and picking the best afterwards keeps only the lucky flips. The best of three levers that are no better than carry on (against the push, clock × 1.5, command clipped at 2) still leaves only 64 of the 86 push falls; on the slippery floor three such levers leave 76 of 112, where the three best leave 69. So most of the slip "room", and part of the push room, is hindsight. A 0.001 dummy does not measure this, because it flips far fewer outcomes than a real lever.
- **Lever too weak?** Yes, that was the main fault. Stage B had no lever that cut push falls by more than 12%. Stiffer joints cut them by 30% (86 to 60) and cause 2 falls. With hindsight, the best of three levers (stiff, with it and stiff, with it at half) and carry on leaves 41 falls; see "Luck?" for how little that proves. 41 push falls, 55 slip falls and 130 weak-joint falls happen under every lever tried.
- **Alarm too late?** Partly. Starting at 0.02 s helps "with it" with a faster clock on pushes (70 to 61) and not the stiff lever. On the slippery floor acting at once is harmful (stop: 95 to 129 falls): there, waiting is better. The early and the alarm branches each run 5 s from their own start; for the weak joint that alone moves carry on from 153 to 157 falls, so its bracketed pairs differ by up to 4 for that reason.
- The crouch, going against the push, a slower clock and a command beyond the trained range do harm and are dropped. For a joint with no torque nothing tried helps.

These are a second look at the stage A states. Stage D tests what was learned here on fresh seeds.

## Stage D: the pipeline with its faults fixed (`robot/recovery/decide.py`), fixed before any outcome was seen

- **Alarm:** the velocity alarm, threshold 0.190 m/s from the stage 2 mishap-free runs.
- **Levers at every alarm state:** carry on; one dummy; stop; with it at half; with it with clock × 1.5; torques × 1.5; torques × 2; with it with torques × 1.5; with it at half with torques × 1.5. All held 1 s. The levers read the velocity the legs feel, not the simulator's.
- **Practice:** 400 runs per mishap on seeds from 10,000: pushes of 1–3 m/s, friction 0.02–0.1 (log scale), a joint at 0–15% strength. Every lever's outcome is known for every practice state (the simulator is rewound), which a real robot could not do.
- **Test:** 150 fresh runs for each stage A strength (450 push, 450 slip, 300 weak joint).
- **Inputs (57):** the 51 of stage B, the felt velocity (3), its change over one gait cycle (2), the velocity score.
- **Learned rule:** An ensemble fitted on a random two thirds of the practice states. On the other third, the margin with the most proven gain is chosen, where proven gain is a low percentile (bootstrap) of falls under carry on minus falls under the rule. If no margin has a proven gain above 0 the rule never acts.
- **Changed after an independent review and before the table was first built:** the percentile was the 5th; with 21 margins or 7 levers to pick from, that called luck a gain in 17–19% of trials on made-up levers with no effect. It is now the (5 / number of candidates)-th, which a test holds at 5% or less.
- **Proven lever:** the single lever with the most proven gain over carry on on the practice states, or carry on if none is proven.
- Both are built twice for every test mishap: with all three mishaps practised, and with that mishap left out of practice.
- **Compared on the same test states:** never; always each lever; the dummy; proven lever; learned rule; the best lever for each state. Runs with no alarm are counted and reported apart.

## Stage D results (`results/decided.json`): fresh seeds, read once

**The velocity alarm on fresh runs.** Every one of the 450 push and 450 slip runs and 225 of the 300 weak-joint runs raised it; no run fell without an alarm first. Median delay after the mishap: push 0.06 s (longest 0.08 s), slip 0.12 s, weak joint 0.44 s. The alarm came before the mishap in 11, 6 and 3 runs (1.9% of 1,050); those states are counted below like any other, with the lever spent early.

Falls out of the alarm states, every rule on the same states. The last column pools the three, as a robot is not told which mishap it meets. Saved / caused are against never acting.

| Rule | Push (450) | Slip (450) | Weak joint (225) | All three (1,125) |
|---|---|---|---|---|
| never act | 211 | 246 | 168 | 625 |
| dummy | 212 | 251 | 166 | 629 (15 / 19) |
| always stop | 209 | 251 | 169 | 629 |
| always with it at half | 162 | 245 | 171 | 578 |
| always with it, clock × 1.5 | 164 | 279 | 172 | 615 |
| always torques × 1.5 | 157 | 249 | 164 | 570 |
| always torques × 2 | 178 | 234 | 160 | 572 |
| always with it, torques × 1.5 | 149 | 264 | 164 | 577 |
| always with it at half, torques × 1.5 | 127 | 230 | 162 | 519 |
| **proven lever** (all three practised) | 127 | 230 | 162 | **519** (174 / 68) |
| **learned rule** (all three practised) | 152 | 221 | 168 | **541** (127 / 43) |
| proven lever, this mishap never practised | 211 | 230 | 162 | 603 (77 / 55) |
| learned rule, this mishap never practised | 211 | 247 | 165 | 623 (35 / 33) |
| best lever for each state, in hindsight | 77 | 110 | 132 | 319 |

| Against never acting, fall rate | Push | Slip | Weak joint | All three |
|---|---|---|---|---|
| proven lever | −18.7 points (−22.9 to −14.4), p < 0.0001 | −3.6 (−8.0 to +0.9), p 0.14 | −2.7 (−7.1 to +1.8), p 0.33 | −9.4 (−12.2 to −6.9), p < 0.0001 |
| learned rule | −13.1 (−16.7 to −9.3), p < 0.0001 | −5.6 (−9.1 to −1.8), p 0.005 | 0.0 (−2.7 to +3.1), p 1.0 | −7.5 (−9.8 to −5.4), p < 0.0001 |
| learned against proven lever | +5.6 (+2.2 to +9.1), p 0.003 | −2.0 (−6.0 to +2.2), p 0.41 | +2.7 (−1.3 to +6.7), p 0.26 | +2.0 (−0.4 to +4.3), p 0.12 |
| proven lever, never practised | 0.0 (it did not act) | −3.6, p 0.14 | −2.7, p 0.33 | −2.0 (−3.9 to 0.0), p 0.07 |
| learned rule, never practised | 0.0 (it did not act) | +0.2, p 1.0 | −1.3, p 0.70 | −0.2 (−1.5 to +1.2), p 0.90 |

Intervals are paired bootstrap, p-values exact McNemar. The proven lever was "with it at half, torques × 1.5" in every case but one: with pushes left out of practice nothing was proven, and both rules did nothing on pushes. The learned rule's margin was 0.05 with all three practised; it left the robot alone in 98 push, 166 slip and 145 weak-joint states.

**Reading.**
- Acting on the alarm now cuts falls on fresh runs: by 17% over the three mishaps with one fixed lever found by practice (625 to 519), and by 40% after pushes (211 to 127, 97 falls saved and 13 caused). Stage B's best was 12% on pushes and nothing elsewhere.
- The learned choice among levers does not beat always using the proven lever: it is worse on pushes (152 against 127, p 0.003) and no different overall (p 0.12). Where it helps is the slippery floor, the one place where it beats never acting and no fixed lever does (221 against 246, p 0.005); it acts in fewer states there.
- Nothing carried over to a mishap that was left out of practice. With pushes left out the rules found no proof and did nothing, which is safe and gains nothing. On the slippery floor and the weak joint the left-out rules changed nothing that can be told from chance.
- For a joint with little or no torque no rule helps.

**Limits.** No sensor noise. Practice knew every lever's outcome for every state, which needs a simulator that can be rewound. The lever list, the practice ranges and the alarm were chosen in stages 2 and C with all three mishaps in view, so "never practised" is not "never seen". The hindsight row is inflated by luck (see stage C). One policy, one robot model, one simulator. The first practice run of each mishap has a strength tied to its command by a shared seed (3 of 1,200 runs).

## Stage E: sensor noise (`noise.py`), fixed before any outcome was seen

Stages A to D had perfect sensors. Here every reading carries noise, the policy's and the alarm's alike.

- **Noise.** The policy was trained with uniform noise of ±0.01 rad on joint angles, ±1.5 rad/s on joint speeds, ±0.2 rad/s on the gyro and ±0.05 on the gravity direction (`legged_robot_config.py` in the cloned repo; the G1 config keeps it). Levels 0, 0.25, 0.5 and 1 give that share of it. The fall rule reads the truth. Foot contact is still taken as known, and joint torque carries no noise. With level 0 the walker re-runs the saved stage 2 logs bit for bit.
- **Nothing is tuned for noise.** The alarm is the velocity alarm as it stands (3-row mean, 3 rows above). Its threshold is set again at each level from that level's mishap-free runs, by the same rule (stage 2's seeds: 50 for the expected contacts, 150 for the threshold, 150 for the false alarms).
- **Lever.** Only the one stage D's practice proved: with it at half, torques × 1.5, for 1 s, reading the felt velocity, which is now noisy. Beside it carry on and the dummy. All three meet the same noise after the alarm.
- **Test.** Seeds from 20,000, the same at every level: 100 runs per stage A strength (300 push, 300 slip, 200 weak joint).
- **Reported per level:** the threshold, false alarms, mishap-free falls, the alarm's delay, falls with no alarm, and falls under the three choices on the same states with the paired comparison.
- A first look at 12 mishap-free runs at level 1 (no outcome of the test): none fell, and the score's largest value per run had a median of 1.85 m/s, against 0.19 m/s for the threshold without noise. So at full training noise the threshold will be far above the size of the pushes, and the alarm is expected to miss many. If so, the alarm needs a filter, to be chosen on other seeds and tested on fresh ones.

## Stage E results (`results/noise.json`): fresh seeds, read once

No mishap-free run fell at any level.

| Noise level (share of the policy's training noise) | 0 | 0.25 | 0.5 | 1 |
|---|---|---|---|---|
| Alarm threshold, m/s | 0.19 | 0.47 | 0.94 | 1.87 |
| False alarms, 150 fresh mishap-free runs | 7 | 4 | 2 | 1 |
| Push: runs with an alarm (300) | 300 | 300 | 300 | 287 |
| Push: median delay after the push | 0.06 s | 0.06 s | 0.08 s | 0.12 s |
| Slip: runs with an alarm (300); median delay | 300; 0.12 s | 300; 0.20 s | 297; 0.30 s | 261; 0.76 s |
| Weak joint: runs with an alarm (200); median delay | 157; 0.56 s | 144; 0.80 s | 128; 1.31 s | 120; 1.91 s |
| Falls with no alarm before (push / slip / weak joint) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 5 |

Falls out of the alarm states: never acting, then the lever (saved / caused), then the change in fall rate.

| Noise level | 0 | 0.25 | 0.5 | 1 |
|---|---|---|---|---|
| Push | 133, 85 (56 / 8), −16.0 points (−21.0 to −11.3) | 133, 85 (57 / 9), −16.0 (−20.7 to −11.0) | 132, 85 (54 / 7), −15.7 (−20.3 to −11.0) | 126, 97 (45 / 16), −10.1 (−15.7 to −4.9) |
| Slip | 170, 164, −2.0 (−7.0 to +3.0) | 162, 177, +5.0 (+0.3 to +9.7) | 178, 177, −0.3 (−5.4 to +4.7) | 180, 186, +2.3 (−2.7 to +7.3) |
| Weak joint | 113, 109, −2.5 (−7.6 to +2.5) | 120, 119, −0.7 | 120, 120, 0.0 | 118, 116, −1.7 |
| All three | 416, 358, −7.7 (−10.7 to −4.5), p < 0.0001 | 415, 381, −4.6 (−7.7 to −1.5), p 0.005 | 430, 382, −6.6 (−9.7 to −3.7), p < 0.0001 | 424, 399, −3.7 (−6.6 to −0.6), p 0.02 |
| Dummy, all three (saved / caused) | 10 / 18 | 10 / 8 | 10 / 5 | 1 / 7 |

Push p-values are below 0.001 at every level (exact McNemar).

**Reading.**
- After a push the alarm and the lever hold up under noise. Up to half the training noise nothing changes: the alarm still comes 0.06–0.08 s after every push and the lever cuts falls by 36% (132 to 85). At the full training noise the alarm misses 13 of 300 pushes, comes a median 0.12 s late, and the lever still cuts falls by 23% (126 to 97). The first look had led me to expect worse.
- Level 0 repeats stage D on a third set of seeds: 133 to 85 here, 211 to 127 there.
- On the slippery floor the lever gains nothing at any level, as in stage D for a fixed lever, and at level 0.25 it tends to harm (+5.0 points, p 0.06). The alarm there slows from 0.12 s to 0.76 s as noise rises.
- For the weak joint nothing helps, the alarm slows to 1.9 s, and at full noise 5 runs fell with no alarm.

**Limits.** The noise is uniform and independent from step to step, as in training; real sensors also have bias, delay and drift. Foot contact is still known exactly and joint torque is noise-free. The lever was not re-chosen under noise, and the learned rule was not tested under noise.

## Stage F: a second robot (Unitree H1), fixed before any outcome was seen

Stages 1 to E are one policy on one robot. Stage F repeats the push part of stages D and E on Unitree's H1 (`h1.py`), with nothing about the alarm or the lever changed for it.

**The robot.** From the same clone: `deploy/pre_train/h1/motion.pt` (sha256 44a0fbce…0589eb), `deploy/deploy_mujoco/configs/h1.yaml`, `resources/robots/h1/scene.xml` with `h1.xml`. Loaded as the G1's files are; none of the clone's scripts were run.
- The H1 is taller and heavier: 51.7 kg against 32.1 kg, pelvis at 1.03 m against 0.77 m. It has 10 leg joints (no ankle roll) against 12. Its torso and arms are fixed to the pelvis in this model.
- Its policy has the G1's shape: an LSTM (41 inputs, 64 units) with a 32-unit layer to 10 actions. Its training config has the G1's pushes (up to 1.5 m/s every 5 s), friction range, command range and gait clock.
- The deploy script is one loop for both robots. The two configs differ only in the files, the gains, the default angles and the sizes (a test holds this). So `Walker("h1")` is the same loop with those read from the H1's config, the feet taken as the body each leg's last joint moves, and its own fall height. The G1 walker is unchanged: saved runs repeat bit for bit and the tables of stages 2, C, D and E rebuild to the stored numbers.
- The crouch lever does not exist for the H1 (it is a zero change). No stage uses it.

**Seen before this plan was written.** At the config's command (0.5 m/s forward) for 20 s the H1 did not fall, walked 0.42 m/s forward with the pelvis at 1.027–1.036 m after the first 2 s, and tilted at most 0.041 rad. Its legs feel the pelvis velocity as the G1's do (median error below 0.02 m/s per axis, same test). Apart from that the H1 ran only inside the tests: seed 1 up to its push, and seed 3 with one mishap of each kind to check that a restored state repeats the run exactly. Whether those runs fell was not looked at.

**Fall rule, fixed now:** pelvis below 0.67 m or tilt above 0.8 rad. 0.67 m is 65% of the walking height, as 0.5 m is for the G1. The tilt limit is the roll at which the H1's training also ended an episode.

**Plan.** Runs are 10 s with a seeded command, as for the G1 (forward 0–1 m/s, sideways ±0.3 m/s, turn ±0.5 rad/s). Those ranges were checked for the G1 only; step 1 shows whether the H1 walks them. No sensor noise.
1. **Mishap-free runs,** seeds 0–349. As in stage 2 (`run.calibration`): the first 50 give the expected contacts, the next 150 the velocity alarm's threshold (5% per 10 s run), the last 150 its false alarms. Reported: the threshold, the false alarms, and how many of the 350 fell. If some fall, nothing is changed; it is reported and stands as a limit.
2. **Strength scan,** seeds 1,000–1,179, used for nothing else (the seeds up to 1,599 are left unused): pushes of 0.5, 1.0, 1.5, 2.0, 2.5 and 3.0 m/s, 30 runs each, no lever. Chosen from it: the three strengths whose fall counts are closest to 15, 7.5 and 22.5 of 30, taken in that order, none twice. On a tie the first takes the weakest push and the other two the push nearest to the first's. Only pushes: on the G1 the lever helped after pushes and not on the slippery floor or with a weak joint.
3. **Test,** seeds 30,000–30,449, 150 runs per chosen strength in rising order of strength. Each run goes to its first velocity alarm (`decide.alarm_state`). From the state there, three choices on the same state: carry on; the dummy (command moved by 0.001 for 1 s); and the one lever stage D's practice proved on the G1, "with it at half, torques × 1.5": the command becomes half the felt pelvis velocity and the joint torques are multiplied by 1.5, for 1 s. The outcome is a fall within 5 s of the alarm. The score (felt velocity against one 0.8 s gait cycle earlier, a mean over 3 rows, 3 rows above the threshold, from 2 s on), the lever's gain, factor and hold are the G1's. Only the threshold is set again, by the same rule, from the H1's own mishap-free runs, as at each noise level of stage E.
4. **Reported** (`results/h1.json`, data in `data/humanoid/h1/`): walking speed and height; the scan table, and whether every scanned run that fell was still down at 10 s; the threshold and false alarms; the alarm's delay after the push, runs with no alarm and falls with no alarm; falls under the three choices with the paired comparison (`learn.compare`), per strength and pooled. An alarm before the push is counted like any other, as in stage D.
5. **"The result carries over" means,** fixed now: the lever's pooled fall rate is below carry on's with p < 0.05 (exact McNemar), and at every one of the three strengths the lever saves more falls than it causes. Anything less is reported as not carrying over.

If the scan finds no strength where falls and recoveries mix, the three strengths the rule gives are tested all the same and the reading says so.

## Stage F results (`results/h1.json`): fresh seeds, read once

**The H1 walks in this loop.** At 0.5 m/s commanded: 0.42 m/s forward, pelvis at 1.03 m (the G1: 0.46 m/s, 0.77 m). None of the 350 mishap-free runs fell, so it walks the G1's command ranges.

**Scan** (no lever, 10 s runs). All 93 falls were still down at 10 s.

| Push (m/s) | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|---|---|
| H1, falls of 30 | 0 | 3 | 16 | 23 | 23 | 28 |
| G1, falls of 30 (stage 2, other seeds) | 0 | 1 | 7 | 9 | 22 | 28 |

The rule chose 1.0, 1.5 and 2.0 m/s: 16 falls is closest to 15, 3 to 7.5, and of the two strengths with 23 falls 2.0 is nearer to 1.5. The H1 falls to weaker pushes than the G1, whose mixed range was 1.5 to 2.5 m/s.

**The alarm carries over.** Threshold 0.152 m/s (G1: 0.190). False alarms: 7 of 150 fresh mishap-free runs (1.9–9.4%), the G1's count. All 450 test runs raised it, a median 0.06 s after the push (longest 0.06 s). In 13 runs (2.9%) it came before the push. No run fell without an alarm.

**The lever does not.** Falls within 5 s of the alarm, the three choices on the same states. Saved / caused are against carry on; intervals are paired bootstrap, p is the exact McNemar test.

| Push (m/s) | Alarm states | Carry on | Dummy | Lever: with it at half, torques × 1.5 | Lever against carry on, fall rate |
|---|---|---|---|---|---|
| 1.0 | 150 | 7 | 7 (0 / 0) | 23 (2 / 18) | +10.7 points (+5.3 to +16.7), p 0.0004 |
| 1.5 | 150 | 79 | 78 (2 / 1) | 84 (15 / 20) | +3.3 (−4.0 to +11.3), p 0.50 |
| 2.0 | 150 | 104 | 105 (0 / 1) | 129 (6 / 31) | +16.7 (+10.0 to +24.7), p < 0.0001 |
| Pooled | 450 | 190 | 190 (2 / 2) | 236 (23 / 69) | +10.2 (+6.0 to +14.4), p < 0.0001 |

**Reading.**
- The result does not carry over. The test set before the run asked for fewer falls with the lever, p < 0.05, and more falls saved than caused at every strength. The opposite happened: the lever caused three falls for each one it saved (69 against 23), and caused more than it saved at every strength. On the G1 the same lever on the same kind of test cut push falls from 133 to 85 (56 saved, 8 caused; stage E, no noise).
- So the lever is the G1 policy's, not a general one. What stage D proved is that practice on a robot can find a lever that helps that robot. Stage F did not practise on the H1; it carried the G1's answer over, and that answer is harmful there.
- The alarm did carry over with nothing changed but its threshold, set by the same rule: the same false alarms, and every push noticed within 0.06 s.
- The dummy changed 4 of 450 outcomes, so the lever's 92 changed outcomes are its own doing and not the luck of a near-fall.
- A look at the saved fall times after the result was known (not a test): the falls the lever caused came a median 1.2 to 2.2 s after the alarm at the three strengths, 59 of the 69 after the 1 s hold had ended. The robot mostly stays up while the lever is held and goes down after it is let go. Whether the command or the torque factor does the harm was not separated. Leaving out the 13 states where the alarm came before the push changes nothing (186 falls against 231).

**Limits.** One H1 policy, one set of seeds, pushes only, no sensor noise, foot contact known exactly. The lever was carried over, not found again: stage D's practice was not run on the H1, so this says nothing on whether some lever helps the H1. The scan had 30 runs a strength, and carry on's fall rates in the test were 5%, 53% and 69%, not the 25%, 50% and 75% aimed for; at 1.0 m/s there were only 7 falls to save. The fall rule's height (0.67 m) was set from one 20 s walk. In this model the H1's torso and arms are fixed to the pelvis. Falls later than 5 s after the alarm are not seen.

## Stage G: one try per alarm, on both robots, fixed before any outcome was seen

Stage D found the G1's lever by rewinding the simulator and trying every lever on the same alarm state, which no real robot can do. Stage F showed that the lever itself does not carry over. What should carry over is the method: practise, prove, then act. Stage G runs that method on both robots with practice a real robot could do, one lever per alarm (`practice.py`).

1. **Setting.** Pushes only, no sensor noise, each robot on its own with its own alarm threshold (G1: 0.190 m/s from stage 2; H1: 0.152 m/s from stage F). Levers: carry on and stage D's seven real levers (stop; with it at half; with it, clock × 1.5; torques × 1.5; with it, torques × 1.5; torques × 2; with it at half, torques × 1.5), held 1 s, reading the felt velocity.
2. **Practice,** 1,500 runs per robot. Push strength is drawn evenly from 1.0–3.0 m/s for the G1 (as stage D) and 1.0–2.5 m/s for the H1 (where its scan mixed falls and recoveries), from a stream of its own, not the one the run's command comes from. Each run goes to its first velocity alarm and gets exactly one lever; the outcome is no fall within 5 s of the alarm. The lever is chosen by Thompson sampling: each lever has a Beta(1, 1) belief about its chance of no fall, updated by its own tries; before a run one value is drawn from each (seeded by the run's seed) and the lever with the highest is used. The choice does not read the alarm state. A run with no alarm teaches nothing. An alarm before the push is counted like any other. Each run is saved as it ends, and a practice stopped and started again is the same practice (a test holds it).
3. **The proven lever.** 100,000 draws from every lever's belief. A lever counts only if it beats carry on in at least 1 − 0.05/7 of the draws (the 5% shared among seven). Of those that count, the one with the highest 5th percentile is the proven lever. If none counts the rule is carry on.
4. **Checked on made-up practices before any real one** (levers with chosen chances of no fall, no simulator):
   - Levers no better than carry on: something was called proven in 23, 21 and 42 of 1,000 practices (all chances 0.5, 0.3, 0.8). So at most about 5%, as wanted.
   - Levers as good as stage D measured them on the G1's test pushes (no fall: carry on 0.53, the best lever 0.72): a lever was proven in only 231 of 400 practices (58%), stage D's lever in 210. The cause: Thompson sampling stops trying what looks worse, and that includes carry on, which was tried a median 30 times of 1,500. The proof is against carry on, so it starves.
   - **Added for that reason, before any real run: a second practice with a control.** The same, but every fifth run is given carry on. On the made-up practices: false proofs 26, 36 and 25 of 1,000; with stage D's rates a lever was proven in 398 of 400 (stage D's in 335); one lever better by 15 points was proven in 392 of 400 (168 of 300 without the control), by 10 points in 243 of 400.
   - Both practices are run on each robot and each is judged on its own by point 7. The first is the plan as first set. The made-up practices say the second is the one likely to prove anything.
5. **Seeds.** Practice: G1 40,000–41,499 (plain) and 42,000–43,499 (with control); H1 50,000–51,499 and 52,000–53,499. Test: G1 60,000–60,449, H1 70,000–70,449.
6. **Test.** 150 fresh runs for each of the robot's three strengths (G1: 1.5, 2.0, 2.5 m/s; H1: 1.0, 1.5, 2.0 m/s). At each alarm state carry on, the dummy and all seven levers are tried; full information here only measures. Reported per robot: tries and no-fall counts per lever in each practice and the lever it proved, or none; then falls on the test states under never acting, the dummy, every lever and each practice's proven-lever rule, with the paired comparison against never acting, per strength and pooled.
7. **Success, fixed now.** G1: a lever is proven, and the rule "always that lever" has fewer falls than never acting on the pooled test states with p < 0.05 (exact McNemar). H1: either the same, or no lever is proven, so the rule does nothing, which is safe. In that second case the test table shows whether any single lever would have beaten never acting, so it can be seen whether practice missed something.

Data: `data/humanoid/practice/` (G1) and `data/humanoid/h1/practice/` (H1). Results: `results/practice.json`.

## Stage G results (`results/practice.json`): fresh seeds, read once

Every practice run and every test run raised the alarm (6,000 and 900 runs); on the test it came a median 0.06 s after the push (longest 0.08 s), and before the push in 12 (G1) and 13 (H1) of 450 runs. No run fell without an alarm.

In the tables, practice is "no fall / tries". Test falls are out of 150 alarm states per strength, every choice on the same states; saved / caused and the change in fall rate are against never acting, pooled over the 450; intervals are paired bootstrap, p is the exact McNemar test. A proven-lever rule's falls are those of its lever.

**G1.** Plain practice proved nothing. Practice with a control proved "with it at half, torques × 1.5", the lever stage D found.

| Lever | Practice, plain | Practice, with control | Test falls at 1.5, 2.0, 2.5 m/s | Pooled (saved / caused) | Against never acting |
|---|---|---|---|---|---|
| never act (carry on) | 80 / 130 (62%) | 180 / 314 (57%) | 20, 51, 113 | 184 | |
| dummy | | | 21, 51, 111 | 183 (3 / 2) | −0.2 points (−1.1 to +0.7), p 1.0 |
| stop | 59 / 101 | 31 / 56 | 20, 63, 112 | 195 (19 / 30) | +2.4 (−0.7 to +5.3), p 0.15 |
| with it at half | 170 / 259 | 119 / 182 | 11, 38, 102 | 151 (45 / 12) | −7.3 (−10.7 to −4.2), p < 0.0001 |
| with it, clock × 1.5 | 38 / 66 | 34 / 62 | 9, 43, 107 | 159 (48 / 23) | −5.6 (−9.1 to −2.0), p 0.004 |
| torques × 1.5 | 99 / 159 | 52 / 79 | 30, 42, 87 | 159 (48 / 23) | −5.6 (−9.1 to −2.0), p 0.004 |
| with it, torques × 1.5 | 6 / 16 | 91 / 148 | 12, 46, 77 | 135 (69 / 20) | −10.9 (−14.9 to −7.1), p < 0.0001 |
| torques × 2 | 67 / 113 | 11 / 24 | 39, 54, 87 | 180 (53 / 49) | −0.9 (−5.3 to +3.6), p 0.77 |
| **with it at half, torques × 1.5** | 440 / 656 (67%) | 435 / 635 (69%) | 10, 35, 77 | **122** (76 / 14) | −13.8 (−17.8 to −9.8), p < 0.0001 |

The rule from the practice with a control, per strength: 20 to 10 falls (11 / 1, p 0.006), 51 to 35 (23 / 7, p 0.005), 113 to 77 (42 / 6, p < 0.0001).

**H1.** Both practices proved "with it, clock × 1.5".

| Lever | Practice, plain | Practice, with control | Test falls at 1.0, 1.5, 2.0 m/s | Pooled (saved / caused) | Against never acting |
|---|---|---|---|---|---|
| never act (carry on) | 22 / 57 (39%) | 148 / 322 (46%) | 11, 65, 104 | 180 | |
| dummy | | | 11, 65, 105 | 181 (4 / 5) | +0.2 points (−1.1 to +1.6), p 1.0 |
| stop | 23 / 57 | 48 / 97 | 14, 69, 107 | 190 (17 / 27) | +2.2 (−0.7 to +5.1), p 0.17 |
| with it at half | 30 / 68 | 51 / 104 | 10, 57, 99 | 166 (29 / 15) | −3.1 (−6.0 to −0.2), p 0.049 |
| **with it, clock × 1.5** | 721 / 1,242 (58%) | 528 / 882 (60%) | 7, 33, 85 | **125** (73 / 18) | −12.2 (−16.4 to −8.2), p < 0.0001 |
| torques × 1.5 | 4 / 17 | 7 / 22 | 24, 77, 122 | 223 (17 / 60) | +9.6 (+6.0 to +13.3), p < 0.0001 |
| with it, torques × 1.5 | 3 / 15 | 3 / 17 | 32, 89, 134 | 255 (7 / 82) | +16.7 (+12.9 to +20.7), p < 0.0001 |
| torques × 2 | 0 / 7 | 2 / 13 | 40, 92, 128 | 260 (19 / 99) | +17.8 (+13.1 to +22.0), p < 0.0001 |
| with it at half, torques × 1.5 (the G1's) | 13 / 37 | 17 / 43 | 25, 79, 129 | 233 (16 / 69) | +11.8 (+8.0 to +15.6), p < 0.0001 |

The proven rule per strength: 11 to 7 falls (9 / 5, p 0.42), 65 to 33 (40 / 8, p < 0.0001), 104 to 85 (24 / 5, p 0.0006).

**Against what was set as success.**
- G1, plain Thompson sampling: not met. No lever was proven, so the rule does nothing. Practice did try stage D's lever most (656 of 1,500 runs, no fall in 67%), but carry on had 130 tries with no fall in 62%, and that is no proof. The made-up practices had put the chance of a proof at 58%.
- G1, with a control: met. The proven lever is stage D's, found now with one try per alarm, and on fresh pushes it cuts falls from 184 to 122 (−13.8 points, p < 0.0001), with more saved than caused at every strength.
- H1, both practices: met. A lever was proven, and it cuts falls from 180 to 125 (−12.2 points, p < 0.0001).

**Reading.**
- The method carries over where the lever did not. Each robot's own practice, with one lever tried per alarm and no rewinding, found a lever that cuts push falls by about a third on fresh runs (G1 34%, H1 31%). The two levers differ: stiffer joints with a half "with it" command for the G1, quicker steps with a full "with it" command for the H1.
- Neither robot's lever is the other's best. The H1's lever is middling on the G1 (184 to 159). The G1's lever harms the H1 again, as in stage F (180 to 233 here, 190 to 236 there).
- This also answers what stage F left open. On the H1 every lever with a torque factor adds falls (+10 to +18 points), with or without a command, and "with it" without one helps. So the torque factor is what harms the H1. Practice saw that early: the four torque levers got 76 and 95 of the 1,500 tries.
- Plain Thompson sampling is not enough for the proof asked here. It worked on the H1, where the gap was large (58% against 39% with only 57 tries of carry on), and failed on the G1, where it was smaller. Keeping every fifth run for carry on fixed that at the cost of 300 runs that try nothing.
- The practice itself is not cheap: of each 1,500 practice pushes, 541 and 547 ended in a fall on the G1 and 684 and 696 on the H1.

**Limits.** One practice of each kind per robot: whether a practice ends with a proof is partly luck, and it was not repeated on other seeds. The control was added to the plan after the made-up practices and before any real run; the plain practice is the plan as first set, and on the G1 it failed. The seven levers were chosen in stages C and D with the G1 in view. The rule is one fixed lever at every alarm; it does not learn when to leave the robot alone. Pushes only, no sensor noise, foot contact known exactly, one policy per robot, one simulator. At 1.0 m/s the H1 had only 11 falls to save. The test tried every lever on the same states, which only the simulator allows; the practice did not.

## Video (`video.py`, `report/push_pairs.mp4`): the rule, fixed before any picture was seen

The video plays the same push at the same instant twice, side by side: left the robot does nothing, right it uses the response its own practice with a control proved in stage G. The runs are stage G's test runs, run again to their alarm; the state there is saved and each choice is played from it for 5 s, of which 4 s are shown. The program stops unless the alarm and each choice's fall come at the instant stage G recorded.

Which runs are shown:
- Per robot the test sets are searched at the middle strength first (G1 2.0 m/s, H1 1.5 m/s), then the weaker, then the stronger, each in seed order.
- A run is left out if its alarm came before the push, or if either choice falls later than 3.5 s after the alarm, because a clip ends 4 s after it.
- Shown are the first runs of each kind: (a) falls when it does nothing, stays up with its own response: 2 clips; (b) stays up either way: 1; (c) falls either way: 1; (d) stays up when it does nothing, falls with its own response: 1. For the H1 also (e): stays up when it does nothing, falls with the G1's response: 1.
- Each clip says how many of the robot's 450 test pushes ended as it does.

**The runs shown.** All came from the middle strength. Fall times are seconds after the alarm, does nothing / response; "–" is no fall in 5 s.

| Kind | G1, push 2.0 m/s: seed, falls | of 450 | H1, push 1.5 m/s: seed, falls | of 450 |
|---|---|---|---|---|
| (a) falls when it does nothing, stays up with its own response | 60150: 0.56 / –; 60154: 0.46 / – | 76 | 70154: 0.94 / –; 70155: 2.68 / – | 73 |
| (b) stays up either way | 60151: – / – | 252 | 70152: – / – | 252 |
| (c) falls either way | 60190: 0.36 / 0.38 | 108 | 70151: 0.78 / 2.50 | 107 |
| (d) stays up when it does nothing, falls with its own response | 60157: – / 0.78 | 14 | 70150: – / 2.70 | 18 |
| (e) stays up when it does nothing, falls with the G1's response | | | 70150: – / 1.90 | 69 |

The rule left out 16 of the G1's 450 runs (12 with the alarm before the push, 4 with a late fall) and 23 of the H1's (13 and 10; for kind (e) 13 and 6). On the H1 the first run of kind (d) is also the first of kind (e): seed 70150 stays up when left alone and falls with either response.

**The check.** For all 11 clips the alarm came at the recorded row and both choices fell, or did not, at the recorded instant; the program asserts it for each clip before any frame is written. After a fall the picture goes on with the same simulation, which stage G had stopped there.

**What the first render got wrong,** found by looking at frames of it: every H1 panel was black, because the G1's renderer was closed after the H1's had been made. The renderer is now closed first, and a black picture stops the program. The camera was also raised so that the dark H1 stands against the floor and not the black sky.

The video is 66 s, 1280 × 720, 25 frames a second, real time. `report/push_pair.gif` is its first clip at half size and a third of the frames. Neither file is kept in the repository: `python -m robot.recovery.video` writes both.

## Stage H: sideways pushes (`sideways.py`), fixed before any outcome was seen

**Where the G1's remaining push falls are.** Read from stage D's saved push test states, with no new simulation (`sideways.diagnosis`; the 439 states whose alarm came after the push). The direction is that of the felt velocity's change over one gait cycle, in the robot's own frame: 0° is sent forward, 90° to its left.

| Sent | States | Falls, never acting | Falls, proven lever |
|---|---|---|---|
| backward, −180° to −135° | 68 | 18 | 9 |
| to its right, −135° to −90° | 51 | 39 | 28 |
| to its right, −90° to −45° | 65 | 49 | 30 |
| forward, −45° to 0° | 64 | 20 | 6 |
| forward, 0° to 45° | 32 | 13 | 7 |
| to its left, 45° to 90° | 45 | 21 | 16 |
| to its left, 90° to 135° | 52 | 33 | 21 |
| backward, 135° to 180° | 62 | 12 | 5 |
| **sideways** (the four middle rows) | 213 | 142 (67%) | 95 (45%) |
| **fore-and-aft** | 226 | 63 (28%) | 27 (12%) |

- The proven lever solves most fore-and-aft pushes and not the sideways ones: 95 of its 122 falls are sideways. To the right is worse than to the left (58 falls of 116 against 37 of 97).
- 44 of the 122 falls under the lever come after its 1 s hold has ended, and so do 8 of the 13 falls it causes.
- A first look at the same states, not rebuilt here: which foot is down at the alarm makes no visible difference; choosing among stage D's seven levers by direction does worse on the test states than the one proven lever (144 falls against 122); of those seven the quicker clock is the best after a push to the left.

**Classes,** from what the robot has: a state is "sideways" when the sideways part of the felt velocity's change over one gait cycle is larger than its forward part (stage D's inputs 55 and 54), else "fore-and-aft".

**Candidates.** The baseline is the proven lever: walking command = half the felt velocity, joint torques × 1.5, for 1 s, then let go in one step. Each candidate is the baseline with one change. All read the felt velocity, and every command is clipped at ±1 as before.

| Candidate | The change |
|---|---|
| quick | gait clock × 1.5 |
| quicker | gait clock × 2 |
| held 2 s | held 2 s, not 1 |
| eased | after the hold, command and torque factor go back to normal in a straight line over 0.5 s (25 control steps) |
| sideways full | command = the sideways part of the felt velocity in full, the forward part at half |
| sideways full, quick | the same with the clock × 1.5 |
| sideways full, quick, plain | the same with the clock × 1.5 and no torque factor |

The last is mine, added before any outcome. Every other candidate keeps the torque factor, and in stage D the torque factor with no command did nothing for sideways pushes (for the robot sent to its right and backward it had more falls than never acting on the practice states, 77% against 63%), while a quicker clock with a command was the best there was after a push to the left. A sideways push is caught by stepping out to the side, where the hip has to move fast and not hold its place. So one candidate tests the sideways command and the quicker clock without the stiffer joints.

For the eased return the lever description got an optional sixth part; a lever without it runs exactly as before (the stored outcomes of stages D and G repeat, and the tables rebuild).

**Practice, with rewinding.** As in stage D, and unlike stage G, every choice is tried from every alarm state, which only a simulator allows. 600 push runs, seeds 80,000–80,599, strength drawn evenly from 1.0–3.0 m/s from a stream of its own. At each alarm state: carry on, the dummy, the baseline and the seven candidates.

**Two rules, both fixed on the practice states only.** The proof is stage D's (`decide.proven`): the low percentile of a bootstrap of falls under the baseline minus falls under the candidate, with the 5% shared among the candidates.
- (i) The one candidate with the most proven gain over the baseline, the 5% shared among the seven; the baseline if none is proven.
- (ii) By class: in each class the candidate with the most proven gain over the baseline there, the 5% shared among the fourteen pairs of class and candidate; the baseline in a class where none is proven.

**Test.** 600 fresh runs, seeds 90,000–90,599, 200 at each of 1.5, 2.0 and 2.5 m/s, every choice on the same states. Reported: falls under never acting, the dummy, the baseline, each candidate, rule (i) and rule (ii), for all states and for each class, with the paired comparison of each rule against the baseline and against never acting. An alarm before the push is counted like any other; runs with no alarm are reported apart.

**Success, fixed now:** rule (i) or rule (ii) has fewer falls than the baseline on the test states with p < 0.05 (exact McNemar), and does not have more falls than the baseline in either class. If neither rule proves anything on practice, the answer is "these candidates do not improve on the proven lever". The test then shows which candidates, if any, would have helped after sideways pushes, and that is hindsight.

Data: `data/humanoid/sideways/`. Results: `results/sideways.json`.

## Stage H results (`results/sideways.json`): fresh seeds, read once

**What practice fixed.** On the 600 practice states the single candidate with proven gain over the baseline was "quicker": the baseline with the gait clock × 2. By class: sideways, quicker; fore and aft, nothing proven, so the baseline.

Falls out of 600 fresh alarm states (200 each at 1.5, 2.0, 2.5 m/s), every choice on the same states:

| Choice | All (600) | Sideways (295) | Fore and aft (305) |
|---|---|---|---|
| never act | 275 | 176 | 99 |
| dummy | 279 | 178 | 101 |
| baseline (stage D's proven lever) | 157 | 110 | 47 |
| clock × 1.5 | 130 | 89 | 41 |
| **clock × 2 ("quicker"): rule (i)** | **125** | **84** | 41 |
| held 2 s | 139 | 103 | 36 |
| eased back over 0.5 s | 141 | 99 | 42 |
| sideways part in full | 172 | 110 | 62 |
| sideways part in full, clock × 1.5 | 133 | 89 | 44 |
| the same without the torque factor | 187 | 111 | 76 |
| rule (ii): quicker when sideways, else the baseline | 131 | 84 | 47 |

| Against the baseline lever | All | Sideways | Fore and aft |
|---|---|---|---|
| rule (i) | −5.3 points (−8.7 to −2.2), 66 saved / 34 caused, p 0.002 | −8.8 (−14.2 to −3.4), p 0.003 | −2.0 (−5.2 to +1.3), p 0.36 |
| rule (ii) | −4.3 (−7.2 to −1.5), 48 / 22, p 0.003 | −8.8, p 0.003 | 0.0 |

Against never acting, rule (i): −25.0 points (−28.7 to −21.2), 159 saved and 9 caused. The alarm came a median 0.06 s after the push in practice and test; no run fell without one.

**The criterion set beforehand is met** by rule (i): fewer falls than the baseline lever (p 0.002) and not more in either class. Rule (ii) meets it too and is no better than rule (i).

**Reading.**
- Quicker steps are what a sideways push needed. With the clock at twice its pace on top of the proven lever, falls after a push go from 275 to 125 on fresh runs (the baseline lever: 157), and after sideways pushes from 176 to 84 (the baseline: 110).
- Following the sideways motion in full does not help, and without the torque factor it harms (187). Holding for 2 s and easing back each help a little (139 and 141), mostly where stage D saw falls after the hand-back; they were not proven on practice and are hindsight here.
- A response for each class is not needed: one response does as well as two.
- What is left: of the 157 falls under the baseline, 61 happen under every candidate too. They are strong pushes (92 of the baseline's falls are at 2.5 m/s, 13 at 1.5 m/s) and fast (half within 0.76 s of the alarm).

**Limits.** Practice rewound the simulator (full information), as in stage D; stage G's one-try practice was not repeated with the new candidates. One robot (G1), no sensor noise, pushes only. The clock at × 2 is outside what the policy was trained on. The candidates were chosen after looking at stage D's test states by direction, so the direction split is not independent of those states; the stage H practice and test seeds are fresh.

## Stage I: the robot finds its own response (`self_found.py`), fixed before any outcome was seen

In stages D, G and H a person wrote the candidate responses (seven levers, then seven more) and the robot's practice only chose among them. Here nobody writes a response. The robot is given the knobs and has to find a response by its own practice, one try per alarm, as a real robot would have to.

1. **The knobs.** A response is one point in this box. Nothing else is given.

   | Knob | Lowest | Highest |
   |---|---|---|
   | walking command, forward: this many times the forward part of the felt velocity | 0 | 1.5 |
   | walking command, sideways: this many times its sideways part | 0 | 1.5 |
   | pace of the gait clock | × 1 | × 2.5 |
   | joint-torque factor | × 1 | × 2 |
   | hold | 0.5 s | 3 s |
   | easing back to normal after the hold | 0 s | 1 s |

   The command's turn part is 0 and it is clipped at ±1, as every command so far. "Do nothing" is a choice of its own, not a point of the box. A response runs through the levers' own code (`levers.lever`, `with_it`, `steps`), which is not changed: it takes the clock's pace in tenths and the hold and the easing in control steps (0.02 s), and an easing shorter than 0.01 s is none. The hand-written levers of the earlier stages are points of this box (the G1's proven lever is 0.5, 0.5, × 1, × 1.5, 1 s, 0 s). The search is not told where they are.

2. **A practice** is 2,000 pushes with one response tried per alarm and no rewinding. Pushes only, no sensor noise, each robot with its own alarm threshold, push strength drawn evenly from 1.0–3.0 m/s for the G1 and 1.0–2.5 m/s for the H1, all as in stage G. A try's outcome is no fall within 5 s of the alarm. A push with no alarm teaches nothing and still counts as one of the 2,000.
   - **Search, tries 1 to 1,500.** It starts from 16 responses drawn evenly from the box, and "do nothing". Each try is chosen by Thompson sampling as in stage G (a Beta(1, 1) belief per choice about its chance of no fall; one draw from each of the 17; the highest is tried), and every fifth try is given to "do nothing". After tries 250, 500, 750, 1,000 and 1,250 the eight responses with the lower posterior means ((no falls + 1) / (tries + 2); on a tie the response earlier in the search's list stays, and a response kept at the last change is before every copy) are dropped for good. Each of the eight that stay adds one copy of itself with every knob moved by a random step: normal, with a standard deviation of a tenth of the knob's range, clipped to the box. A copy starts at Beta(1, 1); a response that stays keeps its tries. "Do nothing" is never dropped. So a search tries at most 16 + 5 × 8 = 56 responses.
   - **Finalist.** Of all the search's responses tried at least 40 times, dropped or not, the one whose posterior has the highest 5th percentile. If none was tried 40 times there is no finalist and the rule is "do nothing".
   - **Confirmation, tries 1,501 to 2,000.** Fresh pushes, the finalist and "do nothing" in turn, 250 each. The finalist is adopted only if it has fewer falls than "do nothing" in these tries with one-sided p < 0.05 (Fisher's exact test). Otherwise the robot's rule is "do nothing". This is the whole proof: the search's own tries count for nothing in it, because the search picked its finalist for having done well in them. Only one response is confirmed, so the 5% is not shared.
   - **Seeds.** Everything random comes from the practice's first seed. A try's run has the seed "first seed + try number", which fixes its command and the push's time and direction as in every stage; the Thompson draws come from that run seed, and the push strengths, the 16 starting points and the random steps from the first seed, each from a stream of its own. A try's response depends only on the first seed and the tries before it, so a practice stopped and started again is the same practice (a test holds it, on made-up outcomes across every change of responses and on the simulator through the saved file).

3. **Three practices per robot,** each with its own search and confirmation: six in all. First seeds: G1 110,000, 112,000 and 114,000 (runs 110,000–115,999); H1 120,000, 122,000 and 124,000 (runs 120,000–125,999). No stage has used a seed above 90,599.

4. **Test.** Rewinding is used here, where it only measures: every choice is tried from the same alarm state.
   - G1: stage H's 600 test runs (seeds 90,000–90,599, 200 at each of 1.5, 2.0 and 2.5 m/s), recorded again with these choices: do nothing, the dummy, stage D's proven lever, stage H's "quicker" (the same with the clock × 2), and the three practices' finalists. The table is not made unless every alarm state (what the robot knows at the alarm, 57 numbers) and every fall time under the four earlier choices equal those stage H stored.
   - H1: 600 fresh runs, seeds 130,000–130,599, 200 at each of 1.0, 1.5 and 2.0 m/s: do nothing, the dummy, the lever its own practice proved in stage G ("with it, clock × 1.5"), and its three finalists.
   - A finalist is tried on the test whether it was adopted or not.

5. **Reported** (`results/self_found.json`; data in `data/humanoid/self_found/` and `data/humanoid/h1/self_found/`). Per robot and practice: the finalist's knobs; its and "do nothing"'s tries and no-fall counts in the search and in the confirmation; the p-value; adopted or not; the falls during the 2,000 practice pushes. On the test: falls under every choice, per strength and pooled, each against doing nothing (`learn.compare`: saved, caused, paired bootstrap interval, exact McNemar), and each finalist against the hand-written lever with the fewest falls on those states. That lever is picked with hindsight, which favours it.

6. **Success, fixed now.** For a robot: at least two of its three practices adopt a response, and every adopted response has fewer falls than doing nothing on the pooled test states with p < 0.05 (exact McNemar). How an adopted response compares with the best hand-written lever is reported and is not part of success. A practice that adopts nothing is a safe outcome and is reported as that. An adopted response with more falls than doing nothing on the test would be a failure of the proof and is reported first.

7. **Checked on made-up practices before any real one** (no simulator: each choice keeps a made-up robot up with a chosen chance; the practice program is the real one).
   - **No response differs from doing nothing** (chance of no fall 0.3, 0.57, 0.8 for everything): a finalist was adopted in 42, 42 and 39 of 1,000 practices. So about 4%, within the 5% wanted. Had the finalist been judged on its own search tries with the same test, it would have been adopted in 132 of 300 such practices; that is why the confirmation is on fresh pushes.
   - **Every response is worse than doing nothing** (0.45 against 0.57): adopted in 0 of 200.
   - **Every response is better by the same amount** (this measures the confirmation alone): by 15 points, adopted in 192 of 200; by 10 points, in 151 of 200.
   - **A hill in the box:** doing nothing 0.57; a response 0.75 at one point (0.5, 0.5, × 2, × 1.5, 1 s, 0 s) and less with distance from it, down to 0.45, below doing nothing. With a broad hill (a point drawn from the box has 0.60 on average and three in four are better than doing nothing) a finalist was adopted in 150 of 200 practices, and in 145 of them it was truly better than doing nothing by more than 5 points; the finalist's true chance had a median of 0.68. With a narrower hill 107 of 200, and with a narrow one, where most of the box is worse than doing nothing, 44 of 200. The search moves only a little from its 16 starting points: five changes, each a step of a tenth.
   - **One knob harms,** as the torque factor did on the H1 in stage G (doing nothing 0.46; a response 0.62 with the torque factor at 1, falling to 0.22 at 2, the other knobs without effect): adopted in 175 of 200, with a median true chance of 0.61.
   - In none of the worlds with a real effect was a response adopted that was truly no better than doing nothing.
   - So the proof is safe, and whether a practice ends with an adopted response depends on how much of the box helps, which nobody knows for these robots. With a chance of 75% per practice, two of three adopt in 84% of cases; with 54%, in 56%; with 22%, in 13%. Nothing in the plan was changed after these checks.

8. **Known before the run.** Falls later than 5 s after the alarm are not seen, in practice or on the test; a response held 3 s and eased over 1 s is watched for only 1 s after it has let go, and in stage F the falls a lever caused came mostly after its hold. The budget, the 16 responses, the changes every 250 tries, the step of a tenth, the 40 tries and the 250 confirmation tries were set by the owner before any made-up practice and were not tuned. The earlier levers were written and chosen with these robots' pushes in view, the finalists get 2,000 pushes each. The G1 test states are stage H's, which the hand-written levers were measured on once already and the finalists never.

To reuse the earlier programs two functions got an optional count (`practice.tally`: how many choices; `h1.tested`: how many runs). Without it they run as before.

## Stage I results (`results/self_found.json`): fresh seeds, read once

Every one of the 12,000 practice pushes and of the 1,200 test runs raised the alarm. On the test it came a median 0.06 s after the push, and before the push in 11 (G1) and 14 (H1) of the 600 runs. No run fell without an alarm. The G1's 600 test states, and their fall times under the four earlier choices, are those stage H stored (asserted when the table is made).

**What each practice found.** The knobs are in the plan's order: forward and sideways share of the felt velocity in the command, clock, torque factor, hold, easing, with the clock, the hold and the easing as the lever applies them. Counts are no fall / tries.

| Practice (first seed) | Finalist's knobs | Search: finalist | Search: do nothing | Confirmation: finalist | Confirmation: do nothing | Fisher p | Adopted | Falls in the 2,000 practice pushes |
|---|---|---|---|---|---|---|---|---|
| G1, 1 (110,000) | 0.61, 0.19, × 2.5, × 1.91, 2.68 s, 0.82 s | 68 / 76 (89%) | 157 / 300 (52%) | 196 / 250 (78%) | 150 / 250 (60%) | < 0.0001 | yes | 585 |
| G1, 2 (112,000) | 0.62, 0.57, × 1.5, × 1.35, 2.02 s, 0.58 s | 104 / 125 (83%) | 152 / 301 (50%) | 181 / 250 (72%) | 147 / 250 (59%) | 0.0009 | yes | 618 |
| G1, 3 (114,000) | 0.42, 0.42, × 2.2, × 1.69, 2.52 s, 0.88 s | 52 / 61 (85%) | 160 / 300 (53%) | 211 / 250 (84%) | 137 / 250 (55%) | < 0.0001 | yes | 585 |
| H1, 1 (120,000) | 0.38, 0.73, × 1.8, × 1.19, 2.66 s, 0.26 s | 125 / 156 (80%) | 145 / 302 (48%) | 181 / 250 (72%) | 118 / 250 (47%) | < 0.0001 | yes | 709 |
| H1, 2 (122,000) | 0.31, 0.37, × 2.1, × 1.56, 2.56 s, 0.28 s | 42 / 56 (75%) | 142 / 300 (47%) | 176 / 250 (70%) | 126 / 250 (50%) | < 0.0001 | yes | 801 |
| H1, 3 (124,000) | 0.05, 0.00, × 2.4, × 1.38, 3.00 s, 0.34 s | 174 / 228 (76%) | 142 / 303 (47%) | 184 / 250 (74%) | 122 / 250 (49%) | < 0.0001 | yes | 829 |

Each search tried all of its 56 responses, and 8 to 11 of them at least 40 times. Every finalist is a changed copy made during the search (at the 5th, 3rd and 5th change on the G1; the 2nd, 5th and 3rd on the H1), not one of the 16 starting points. The search's own tries flatter its finalist, as the made-up practices said they would: 89%, 83% and 85% no fall in the search against 78%, 72% and 84% in the confirmation on the G1, and 80%, 75%, 76% against 72%, 70%, 74% on the H1. The proof used the confirmation only.

**Test.** Falls within 5 s of the alarm out of 600 alarm states per robot, every choice on the same states. Saved / caused and the change in fall rate are against doing nothing; intervals are paired bootstrap, p is the exact McNemar test. The last column is against the hand-written lever with the fewest falls on these states.

| G1: choice | Falls at 1.5, 2.0, 2.5 m/s | Pooled (saved / caused) | Against doing nothing | Against stage H's "quicker" (saved / caused) |
|---|---|---|---|---|
| do nothing | 30, 86, 159 | 275 | | |
| dummy | 32, 87, 160 | 279 (1 / 5) | +0.7 points (0.0 to +1.5), p 0.22 | |
| stage D's proven lever, hand-written | 13, 52, 92 | 157 (138 / 20) | −19.7 (−23.5 to −15.8), p < 0.0001 | |
| stage H's "quicker", hand-written | 6, 35, 84 | 125 (159 / 9) | −25.0 (−28.8 to −21.2), p < 0.0001 | |
| **practice 1's response** | 6, 34, 62 | **102** (185 / 12) | −28.8 (−32.8 to −24.8), p < 0.0001 | −3.8 (−7.0 to −0.8), p 0.015 (53 / 30) |
| **practice 2's response** | 4, 34, 76 | **114** (168 / 7) | −26.8 (−30.7 to −23.2), p < 0.0001 | −1.8 (−4.7 to +0.8), p 0.23 (40 / 29) |
| **practice 3's response** | 4, 31, 57 | **92** (187 / 4) | −30.5 (−34.0 to −26.5), p < 0.0001 | −5.5 (−8.2 to −2.8), p 0.0002 (54 / 21) |

| H1: choice | Falls at 1.0, 1.5, 2.0 m/s | Pooled (saved / caused) | Against doing nothing | Against stage G's "with it, clock × 1.5" (saved / caused) |
|---|---|---|---|---|
| do nothing | 16, 93, 144 | 253 | | |
| dummy | 15, 90, 144 | 249 (6 / 2) | −0.7 points (−1.7 to +0.2), p 0.29 | |
| stage G's "with it, clock × 1.5", hand-written | 4, 56, 120 | 180 (91 / 18) | −12.2 (−15.2 to −8.8), p < 0.0001 | |
| **practice 1's response** | 2, 22, 71 | **95** (162 / 4) | −26.3 (−29.8 to −22.8), p < 0.0001 | −14.2 (−17.3 to −11.2), p < 0.0001 (95 / 10) |
| **practice 2's response** | 3, 26, 80 | **109** (157 / 13) | −24.0 (−28.0 to −20.2), p < 0.0001 | −11.8 (−15.5 to −8.7), p < 0.0001 (94 / 23) |
| **practice 3's response** | 2, 19, 67 | **88** (179 / 14) | −27.5 (−31.5 to −23.7), p < 0.0001 | −15.3 (−19.2 to −11.8), p < 0.0001 (116 / 24) |

**Against what was set as success.** Met on both robots. All three practices of each robot adopted a response (two were asked for), and each of the six has fewer falls than doing nothing on the test with p < 0.0001. No adopted response has more falls than doing nothing.

**Reading.**
- Given only the knobs, each robot found a response of its own. With 2,000 pushes, one try per alarm and no rewinding, all six practices ended with a response that was proven on fresh pushes and then cut the falls on the test by about three fifths: 275 to 102, 114 and 92 on the G1, 253 to 95, 109 and 88 on the H1. Each caused 4 to 14 falls and saved 157 to 187.
- Within the 5 s watch the self-found responses are not worse than what a person wrote, and mostly better. G1: 102, 114 and 92 falls against 125 for stage H's "quicker" (p 0.015, 0.23, 0.0002). H1: 95, 109 and 88 against 180 for its stage G lever (each p < 0.0001). The next point says how far the 5 s watch can be trusted here.
- **The watch is short for responses held this long.** The six let go 2.6 to 3.5 s after the alarm, so the 5 s watch sees only 1.5 to 2.4 s of the robot on its own again. On the G1 that looks enough: 4, 8 and 7 of the three responses' falls came after they had let go, and 1, 0 and 3 in the watch's last second (doing nothing: 2). On the H1 it is not: 26, 56 and 24 of their falls came after they had let go, and 16, 30 and 18 in the last second, against 4 for doing nothing and 7 for the hand-written lever. So H1 falls were still coming when the watch ended, and the H1 counts of the self-found responses are too low by an amount this test does not show. The same holds for the confirmation that adopted them.
- **What the six share:** a quicker gait clock (× 1.5 to × 2.5), a hold of 2 to 3 s where the proven hand-written levers were held 1 s, and a torque factor above 1 (× 1.2 to × 1.9). In the rest they differ: the command follows the felt velocity by anything from nothing (the H1's third response steps almost on the spot, at × 2.4, for 3 s) to 0.7 of it. Which knob does the work was not separated. On the H1 all three have a torque factor above 1 (× 1.19, × 1.56, × 1.38); in stage G a factor of 1.5 harmed the H1, there with the normal clock and a 1 s hold.
- The made-up practices put the chance that a practice adopts anything between 22% and 88%, by how much of the box helps. Six of six says that for these robots much of it does. "Do nothing" was almost never the sampler's own choice: it had 300 to 303 of the 1,500 search tries, and 300 are its fixed share.
- **Cost.** Of each 2,000 practice pushes 585, 618 and 585 ended in a fall on the G1 and 709, 801 and 829 on the H1.

**Limits.** The 5 s watch, as above. Three practices per robot: six of six shows the chance of adoption is high, not what it is. The box was drawn by a person who knew from stages C to H which knobs matter; the robot found the point, not the knobs. The hand-written levers were each chosen among 7 candidates, the G1's "quicker" on 600 rewound practice states; the best of them here was picked on the test states. Pushes only, no sensor noise, foot contact known exactly, one policy per robot, one simulator. The clock and torque factors are outside what the policies were trained on. A response held 2 to 3 s is also what the robot would do on a false alarm (7 of 150 mishap-free runs raise one); what a response costs there has not been measured in any stage. The G1 was practised on pushes of 1.0 to 3.0 m/s and tested at 1.5, 2.0 and 2.5.

**The test watched for 10 s** (recorded 2026-11-12 in `watched_10_s/` beside each robot's test files, analysed later the same day; numbers in `results/self_found.json` under `watched_10_s`). Same 600 alarm states per robot (seed, push row and alarm row checked equal), every response tried again with the outcome read 10 s after the alarm instead of 5 s. No fall seen at 5 s disappears at 10 s.

| Robot | Do nothing | Hand-written | Self-found 1 / 2 / 3 | Self-found against hand-written (exact McNemar) |
|---|---|---|---|---|
| G1, 5 s | 275 | 125 | 102 / 114 / 92 | |
| G1, 10 s | 275 | 125 | 102 / 115 / 92 | p 0.015 / 0.28 / 0.0002 |
| H1, 5 s | 253 | 180 | 95 / 109 / 88 | |
| H1, 10 s | 253 | 182 | 102 / 120 / 98 | p < 10⁻⁷ for each |

- The G1's counts barely move: its 5 s watch was long enough.
- The H1's self-found responses gain 7, 11 and 10 falls, as the last-second counts predicted. The latest fall comes 8.9 s after the alarm, so none fall in the 10 s watch's last second. With the longer watch each still has under half the falls of doing nothing (p < 10⁻²⁸) and clearly fewer than the hand-written lever.
- The practices' confirmations still used the 5 s watch. Their adoptions stand, because every adopted response also wins on the 10 s test.
- The program that first recorded `watched_10_s/` was not kept. `self_found.py <robot> test <strength> 10` now records the same thing: run for the H1 at 2.0 m/s into an empty folder, it gave a file identical in every field to the saved one.

## Stage J: does the trigger matter, does a residual with the same budget do better, and which knobs do the work (`claim.py`), fixed before any outcome was seen

Written 2026-11-25, before any Stage J seed was run. The code that follows this section is the one that will be run. Nothing in this section is chosen from a Stage J outcome.

The response under test is each robot's first practice in Stage I (`self_found_0`), not the practice with the fewest test falls. Its six numbers are already fixed. The test pushes are Stage I's 600 per robot, the same seeds, watched for 10 s after the alarm. A fall is still the Stage I fall rule.

1. **Triggers, the same response.** Three ways to decide the moment, then that one response. Carry on is branched from the same moment.
   - **Velocity.** The Stage I velocity alarm and its existing threshold.
   - **Gyro.** The tilt-rate score. Its threshold is set on the quiet runs that did not set the velocity threshold, so the number of those runs that alarm is as close as ties allow to the velocity alarm's count on the same runs. The higher threshold wins a tie.
   - **Blind.** On each push, it fires with probability equal to that velocity false-alarm rate, at a row drawn from the rows where the velocity alarm fired on those quiet runs. Otherwise it never fires. The draw is fixed by the run's seed.
   - A run the trigger misses is not given the response. The paired comparison uses only runs where that trigger fired. The missed runs are counted.
2. **What a false alarm costs.** 150 mishap-free runs, seeds 170000–170149, the same three triggers and the same response. Count alarms and falls within 10 s of acting.
3. **Knobs.** At the velocity alarm, the intact response, carry on, and six copies that each put one knob back to "off": forward 0, sideways 0, clock × 1, torques × 1, hold 0 s, ease 0 s. Hold 0 means the response never applies.
4. **Residual, same budget, same adoption rule.** A linear map from the 57 alarm numbers, squashed with tanh, to the six knobs through a sigmoid onto the Stage I box. Gaussian noise in the unconstrained numbers, standard deviation 0.5. Learning rate 0.01, a baseline that tracks the reward with step 0.05, weights and means clipped to ±2 after each update. Reward: no fall within 5 s of the velocity alarm, the watch Stage I trained on. 1,500 updates, then 500 confirmation pushes alternating the mean action with doing nothing. Adopt only if Fisher's exact test on that confirmation gives one-sided p < 0.05. The test watch is 10 s. The mean action is what gets tested when it is adopted; otherwise the reported rule does nothing. Three practices, seeds 200000, 202000, 204000 on the G1 and 220000, 222000, 224000 on the H1. Pushes are drawn as in Stage I practice. The reported test number is the adopted rule. The mean action is also scored when adoption fails, and that score is labelled as not adopted.
5. **Estimated contact and training noise, on the frozen response only.** On the first 50 quiet runs, choose the joint kind among knee, ankle pitch and ankle roll whose absolute torque best matches which foot is down (balanced accuracy, a threshold per foot). Freeze that choice. Then 350 quiet runs with the policy's full training noise and that estimate in place of the simulator's foot force, new alarm thresholds from those runs, and the same 600 pushes. This cell does not wait to see which of the trigger, the knobs or the residual looked best.

Seeds 170000 and above have not been used by Stages A–I. Stage J does not rewind during a residual update. The test rewinds, as Stage I's test did, so every rule meets the same push.

## Stage K: the search under realistic sensing (`realistic_search.py`), fixed before any outcome was seen

Written 2026-12-11 and committed before any Stage K seed was run. Stage I's result used exact simulated foot forces, velocity kicks and the velocity alarm. The sensor study then showed that under estimated contact and the policy's training noise the velocity alarm loses to a plain gyro threshold. Stage K asks whether the robot still finds its own response, and whether that response still beats the hand-written ones, when everything the robot senses and suffers is the realistic version.

1. **What changes from Stage I.** Only the sensing, the disturbance and the trigger, each taken frozen from the sensor study's `both` cell (`results/validation-fresh.json`): the policy's full training sensor noise, foot contact estimated from joint torque, a 200 ms horizontal force on the pelvis in place of a velocity kick, and the gyro alarm at its calibrated threshold (G1 0.769, H1 0.446). The velocity alarm is not used.
2. **What does not change.** The knobs, the box, the 2,000-try practice (1,500 search, 500 confirmation alternating the finalist with doing nothing), Thompson sampling, the population changes, the 40-try finalist rule and adoption by one-sided Fisher's exact test, p < 0.05. The code is Stage I's `practise` and `verdict`, called unchanged.
3. **Practice forces** are drawn evenly from the range the sensor study screened: G1 1.15–1.35 m/s, H1 0.80–1.50 m/s. A try's outcome is no fall before the 10 s episode clock ends (the sensor study's rule; about 6.7 s after a typical alarm, longer than Stage I's 5 s).
4. **Three practices per robot.** First seeds G1 500,000, 502,000, 504,000; H1 520,000, 522,000, 524,000. No stage has used seeds from 500,000 to 599,999. A 20-try timing check per robot used seed 900,000 and its outcomes were not read beyond confirming the alarm fires.
5. **Test.** Fresh forced runs at the sensor study's frozen strengths: G1 256 runs at 1.25 m/s (seeds 530,000–530,255), H1 256 runs at 1.5 m/s (seeds 531,000–531,255). Each run walks unchanged to its end; every choice is branched from the same gyro alarm state. Choices: carry on, the dummy, the hand-written levers of Stage I's test (G1 stage D's proven lever and "quicker"; H1 "with it, clock × 1.5"), Stage I's three responses (searched under exact sensing, tested here as they are), and Stage K's three finalists, adopted or not. 40 quiet runs per robot (seeds + 500 to + 539) with the same choices count the falls a false alarm causes.
6. **Success, fixed now.** For a robot: at least two of its three practices adopt, and every adopted response has fewer test falls than carry on with exact McNemar p < 0.05. **The claim the README would make** ("the searched response still beats hand-written ones under realistic sensing") needs, in addition, that every adopted Stage K response has fewer test falls than the hand-written lever with the fewest falls on these runs, picked with hindsight. Each finalist against Stage I's `self_found_0` (does searching under realistic sensing beat carrying the exact-sensing answer over?) is reported and is not part of success. A failure is reported as plainly as a success.
7. **Known before the run.** In the sensor study, 256 paired runs had 80% power for a difference of about 10 points, not 5; small differences between responses may not be detected. Practice forces end at 1.50 m/s on the H1, the test strength, so the H1 test is at the edge of what it practised on. The best hand-written lever is chosen on the test runs, which favours it.
8. **Secondary, added 2026-12-12 while the practices were still running and before any Stage K result was read.** The same choices at the sensor study's two other screened force levels, 128 fresh runs each: G1 1.15 and 1.35 m/s (seeds 532,000–532,127 and 532,200–532,327), H1 0.80 and 1.15 m/s (seeds 533,000–533,127 and 533,200–533,327). Each adopted Stage K response is compared with carry on and with the hand-written lever picked on the main test. This asks whether the main test's answer holds across push strengths; it does not change success.

## Stage K results (`results/realistic-search.json`): fresh seeds, read once

Recorded 2026-12-11/12. The gyro alarm fired on 253 of 256 G1 test runs and all 256 H1 runs, a median 200 ms (G1) and 120 ms (H1) after the force began; no run fell without an alarm. On the 40 quiet runs per robot it fired 1 (G1) and 2 (H1) times, and no response caused a fall there.

**Practices.** All six adopted their finalist (Fisher p from 4 × 10⁻¹⁹ to 0.0004). Falls in the 2,000 practice pushes: G1 491, 487, 437; H1 625, 615, 634.

**Test.** Falls before the episode clock ends, out of 256 fresh forced runs, every choice from the same gyro alarm state. p is the exact McNemar test.

| Choice | G1 (1.25 m/s) | H1 (1.5 m/s) |
|---|---:|---:|
| carry on | 106 | 189 |
| best hand-written lever (picked on these runs) | 46 (`quicker`) | 145 (`with_it_quick`) |
| Stage I responses, searched under exact sensing | 41 / 45 / 27 | 91 / 101 / 88 |
| **Stage K responses, searched under realistic sensing** | **23 / 29 / 26** | **81 / 111 / 117** |
| Stage K against the hand-written lever | p 0.00007 / 0.0015 / 0.00004 | p < 10⁻¹⁴ / 0.00008 / 0.0002 |
| Stage K against Stage I's `self_found_0` | p 0.0014 / 0.029 / 0.0041 (fewer) | p 0.21 (fewer) / 0.0091 / 0.0011 (more) |

**Against what was set as success.** Met on both robots: all six practices adopted, and each adopted response has fewer falls than carry on with p < 10⁻¹³. The stronger condition fixed for the README claim is also met on both: every adopted Stage K response has fewer falls than the best hand-written lever, though that lever was picked on these runs.

**Reading.**
- The weakest point of Stage I was that it assumed exact foot contact, noiseless sensors and instant kicks. Under the realistic version of all three, with the trigger that won the sensor study, the same search with the same budget still finds a response by itself, proves it on fresh pushes, and beats every hand-written lever: G1 falls 106 → 23–29 against 46, H1 189 → 81–117 against 145.
- **Searching in the realistic setting helped the G1 and not the H1.** Every G1 Stage K response beat the transferred Stage I response. On the H1 one was level (81 vs 91, p 0.21) and two were worse (111 and 117). The H1's Stage K finalists are milder than its Stage I ones (clock × 1.6–1.9 and torques × 1.0–1.3, against × 1.8–2.4 and × 1.2–1.6), and its practice forces (0.80–1.50 m/s, drawn evenly) were mostly weaker than the 1.5 m/s test, as the protocol warned. One reading is that the search fitted the milder pushes it mostly met. The secondary sweep at 0.80 and 1.15 m/s tests that reading.
- On the H1 the spread between practices (81 to 117) is larger than the gap between the sensing conditions, so three practices are too few to rank the two searches there.

**Secondary sweep (pre-registered as point 8).** 128 fresh runs at each of the two other screened force levels; falls out of 128.

| Choice | G1 1.15 | G1 1.35 | H1 0.80 | H1 1.15 |
|---|---:|---:|---:|---:|
| carry on | 39 | 80 | 12 | 56 |
| best hand-written of the main test | 12 | 29 | 11 | 35 |
| Stage I responses | 12 / 13 / 11 | 23 / 31 / 24 | 9 / 9 / 4 | 20 / 23 / 19 |
| Stage K responses | 12 / 12 / 10 | 30 / 30 / 30 | 4 / 4 / 9 | 21 / 25 / 29 |

- Every Stage K response has fewer falls than carry on at every level, significantly except H1 `realistic_2` at 0.80 m/s, where carry on fell only 12 times (8 prevented / 5 caused, p 0.58).
- **The G1's margin over the hand-written lever does not hold at the other levels.** At 1.15 and 1.35 m/s each G1 Stage K response is level with `quicker` (p 0.75 to 1). Its main-test lead (23–29 against 46) is specific to that cohort; `quicker`'s 46 falls there is high next to its 12 and 29 at the levels on either side. Pooled over the three levels (512 runs): `quicker` 87, Stage K 65 / 71 / 66.
- On the H1 the Stage K responses have fewer falls than the hand-written lever at every level (significant at 0.80 m/s for two, at 1.15 m/s for one, at 1.5 m/s for all three).
- **The reading offered above for the H1 is not supported.** If the H1's Stage K responses had fitted mild pushes, they should beat Stage I's at 0.80 and 1.15 m/s. At 0.80 they are mixed (4 / 4 / 9 against 9 / 9 / 4) and at 1.15 slightly worse (21 / 25 / 29 against 20 / 23 / 19). Stage I's H1 responses are as good as or better than Stage K's at every level.

**What Stage K shows, with the sweep.** Under estimated contact, full training noise, finite forces and a gyro trigger, the search still finds and proves a response on both robots, and every one beats doing nothing at every force level tested. Against the best hand-written lever the search wins clearly on the H1 and only in one of three cohorts on the G1. Searching again in the realistic setting did not reliably improve on the responses found with exact sensing: those carried over. That makes the remaining cost the 437–634 falls each practice spent, and Stage L asks whether carrying a response over and only confirming it is enough.

## Stage L: carry the exact-sensing response over and only confirm it (`realistic_search.py`), fixed before any outcome was seen

Written 2026-12-12 after Stage K and its sweep were read, and committed before any Stage L seed was run. Stage K showed that searching again under realistic sensing did not reliably beat Stage I's responses, which carried over. Each Stage K practice spent 437–634 falls. Stage L asks the cheaper question: if a response found in the easy simulator is only *confirmed* in the realistic setting, is that enough to adopt it, and at what cost in falls?

1. **Responses.** Stage I's three responses per robot, as they are (found with exact contact, no noise, velocity kicks, the velocity alarm).
2. **Confirmation.** Stage K's setting exactly: estimated contact, full training noise, 200 ms forces drawn evenly from G1 1.15–1.35 m/s and H1 0.80–1.50 m/s, the calibrated gyro alarm, the 10 s episode clock. 500 fresh pushes per response, the response and doing nothing in turn (response first), one try per push, no rewinding. Adopted only if the response has fewer falls than doing nothing with one-sided p < 0.05 (Fisher's exact test on alarmed tries), Stage I's rule.
3. **Seeds.** G1 response n from 540,000 + 500 n, H1 from 545,000 + 500 n (n = 0, 1, 2). Unused by any stage.
4. **Reported.** Per response: adopted or not, p, no-fall counts, and every fall among the 500 pushes (the cost). Compared with each Stage K practice's 437–634 falls.
5. **Success, fixed now.** For a robot: at least two of the three carried-over responses are adopted. The test performance of these responses under realistic sensing is already known from Stage K's test (G1 41 / 45 / 27, H1 91 / 101 / 88 falls of 256); Stage L adds only whether the cheap confirmation reaches adoption and what it costs.
6. **Known before the run.** About half the confirmation tries are doing nothing, so roughly half the falls spent are falls the response could not prevent. Stage I's own search spent 585–829 falls in the exact simulator; that cost is not counted here because simulator falls are free, but it would count if the search itself ran on hardware.

## Stage L results (`results/realistic-search.json` under `carry_over`): fresh seeds, read once

| Response carried over | No fall of alarmed tries: response | Doing nothing | Fisher p | Adopted | Falls spent in 500 pushes |
|---|---|---|---:|---|---:|
| G1 `self_found_0` | 218 / 248 | 129 / 245 | 2 × 10⁻¹⁸ | yes | 146 |
| G1 `self_found_1` | 200 / 246 | 123 / 247 | 9 × 10⁻¹⁴ | yes | 170 |
| G1 `self_found_2` | 214 / 247 | 125 / 248 | 8 × 10⁻¹⁹ | yes | 156 |
| H1 `self_found_0` | 212 / 248 | 151 / 250 | 2 × 10⁻¹⁰ | yes | 135 |
| H1 `self_found_1` | 183 / 250 | 138 / 250 | 2 × 10⁻⁵ | yes | 179 |
| H1 `self_found_2` | 212 / 250 | 131 / 250 | 2 × 10⁻¹⁵ | yes | 157 |

**Against what was set as success.** Met on both robots: all six carried-over responses were adopted.

**Reading.**
- A response found in the easy simulator (exact contact, no noise, kicks, velocity alarm) and only confirmed in the realistic one was adopted every time, at 135–179 falls per response against 437–634 for searching again (Stage K). Of those falls 99–124 came from the doing-nothing half of the confirmation, which a deployed robot would not need once a response is adopted; the responses themselves fell 30–67 times in about 250 tries.
- With Stage K's test (the carried-over responses had 41 / 45 / 27 and 91 / 101 / 88 falls of 256, as good as or better than a fresh search), this says the expensive step, the search, can stay in the cheap simulator. What has to happen in the realistic setting is a check.
- **Limits.** Both settings are simulated, on the same robot models; the realistic one only adds what the sensor study could model (estimated contact, the policy's training noise, finite forces). A real robot's gap is larger. The confirmation still costs about 150 falls, too many for hardware without a harness; a smaller confirmation would need its own power check.

**Exploratory, after Stage K and L were read: headroom for choosing per push.** On Stage K's test runs, with every response's outcome known for every push, a choice made per push with hindsight (the run falls only if every response falls) gives G1 16 falls of 256 against 23 for the best single response, and H1 37 against 81. This is an upper bound no real selector reaches, since it sees the outcomes. On the G1 a fixed response is already near it; on the H1 a selector that could tell pushes apart could at best halve the falls. The [uplift gate](https://github.com/jastijayakrishna/Specimen/blob/recovery-study/report/recovery/uplift-gate.md) (exploratory) tried a learned act-or-not choice on the H1 and could not rank harmful episodes (AUROC 0.35), so this headroom is open, not claimed.

## Stage M: one adapted gain against each fixed gain, every alarm calibrated for its own gain (`continuous.py --stage m`), fixed before any outcome was seen

Written 2026-12-12 and committed before any Stage M seed was run. Three exploratory pilots came first, none pre-registered here: [frame adaptation](https://github.com/jastijayakrishna/Specimen/blob/recovery-study/report/recovery/adaptation.md), the [unknown payload](https://github.com/jastijayakrishna/Specimen/blob/recovery-study/report/recovery/payload.md) and the [continuous push study](https://github.com/jastijayakrishna/Specimen/blob/recovery-study/report/recovery/continuous.md). The continuous pilot reported 85 adaptive falls against 108 for a fixed gain of 1.25 on 298 paired pushes. A review found two confounds. The gyro threshold, calibrated at the original gain, fired before the push on 144 of 298 fixed-gain runs against 39 adaptive; on the 151 pushes where no arm alarmed early the falls were 45 against 47. And the adaptive gain sits at 1.0 when unloaded, but no fixed 1.0 arm was run; under load the two arms were level (32 vs 33). Stage M asks the question again on fresh seeds: does carrying one adapted joint gain across unannounced changes beat each fixed gain, when every arm's alarm is calibrated for its own gain?

1. **Arms.** *Adaptive*: starts at gain 1.0 and is updated after every trial by the pilot's rule, unchanged (`payload.update`: mean knee angle over seconds 1–2 of the trial, 0.9 × its error from the unloaded reference 0.6881 rad, dead band 0.035 rad, clipped to 1–1.5). It gets no load, friction or change signal and keeps its gain after a fall. *Fixed 1.0*: the original gains. *Fixed 1.25*: the pilot's comparator. Everything else is the pilot's: G1, 0.8 m/s, estimated contact, full training noise, a 200 ms force of 1.25 m/s impulse, the `quicker` response once at the gyro alarm, the 10 s clock, a point payload at the pelvis, floor friction 1.0 or 0.35, the same seven conditions in the same order, six to eight trials each, lengths drawn at random.
2. **Alarm calibration, per gain.** The sensor study's rule (60 quiet walks, the threshold that 3 of 60 exceed), in this study's walking: unloaded, normal floor, 0.8 m/s, at gain 1.0 and at 1.25, on the same quiet seeds 761,000–761,059. Adaptive and fixed 1.0 use the 1.0 threshold, fixed 1.25 its own. The adaptive arm keeps the 1.0 threshold at every gain it reaches; that is part of the method tested.
3. **Seeds.** 12 sequences. Sequence n draws its condition lengths from the generator [760,000, n] and its pushes from 762,000 + 1,000 n. No stage has used seeds from 750,000 to 899,999. On each trial every arm meets the same push: force, onset, direction and sensor noise.
4. **Success, fixed now.** Against each fixed arm separately, adaptation wins if, over all pushes: it has fewer falls; the exact two-sided McNemar test gives p < 0.025 (Bonferroni for two comparisons); and more sequences have fewer adaptive falls than more, with a two-sided exact sign test over sequences (ties dropped) at p < 0.025. With 12 untied sequences that takes 11 wins. The README may say adaptation beats a fixed gain only for an arm it wins against, and "beats each fixed gain tested" only if it wins against both. If it wins against neither, the README says so.
5. **Reported, not part of success.** Falls on the sixth trial after each change; falls per phase; early alarms (before force onset) per arm, and each comparison on the pushes where no arm alarmed early; knee angle within 0.035 rad on the sixth trial (the quantity the rule regulates, so not evidence of safety); each fall replayed from its alarm with three alternatives, as in the pilot.
6. **Known before the run.** Pushes within a sequence share a history and are correlated; the sign test over sequences is the guard against counting them as independent. The pilot suggests no difference from fixed 1.25 once the alarm confound is gone, and an advantage over fixed 1.0 under load (in the payload study the original gains fell 82 times against 17 for learned gains at 6 and 14 kg). In the first phase the adaptive arm and fixed 1.0 have the same gain and threshold, so their outcomes there are identical. The 1.25 gain was picked after the payload study, on its result, which favours that arm. The 0.6881 reference comes from the payload study's unloaded walks. A timing check ran before this commit on throwaway seeds from 900,000 with a shortened schedule; its 13 trials are not part of any result.

## Stage M results (`results/continuous-m.json`): fresh seeds, read once

Recorded 2026-12-12. Alarm calibration on the 60 quiet walks: gain 1.0 threshold 0.754, gain 1.25 threshold 0.967, 3 of 60 over each (the pilot gave both arms 0.769). 12 sequences, 588 paired pushes. No fall came without an alarm except one fixed 1.25 run.

| Falls of 588 | Adaptive | Fixed 1.0 | Fixed 1.25 |
|---|---:|---:|---:|
| All pushes | 189 | 240 | 184 |
| Sixth trial after a change (72) | 23 | 32 | 26 |
| Alarms before the push | 71 | 4 | 3 |

| Adaptive against | Saved / caused | McNemar p | Sequences won / lost / tied | Sign p | Win |
|---|---|---:|---|---:|---|
| Fixed 1.0 | 93 / 42 | 0.00001 | 11 / 0 / 1 | 0.001 | **yes** |
| Fixed 1.25 | 67 / 72 | 0.73 | 4 / 7 / 1 | 0.55 | **no** |

Falls per phase, adaptive / fixed 1.0 / fixed 1.25: unloaded 19 / 19 / 20; 6 kg 9 / 11 / 3; 14 kg 10 / 59 / 15; load removed 26 / 15 / 19; slippery 55 / 57 / 57; slippery + 14 kg 50 / 71 / 52; normal again 20 / 8 / 18.

**Against what was set as success.** Adaptation wins against fixed 1.0 and does not win against fixed 1.25. The README may say only that one adapted gain beats the original gains; it does not beat the fixed 1.25 gain, and "beats each fixed gain tested" is not supported.

**Reading.**
- With its own calibrated alarm, the fixed 1.25 arm is level with adaptation (184 vs 189). The pilot's 85 vs 108 came from the shared alarm, as the review suspected. On the pushes where no arm alarmed early the two are still level (163 vs 171).
- Against the original gains the adaptive arm wins under load (14 kg: 10 vs 59; slippery + 14 kg: 50 vs 71) and loses after the load comes off (26 vs 15, 20 vs 8), when it still carries a raised gain for a few trials.
- **The adaptive arm now has the early-alarm problem.** 69 of its 71 early alarms came in the two phases after the load is removed, when its gain is still high while it walks unloaded, against a threshold calibrated at 1.0: the mechanism that hurt fixed 1.25 in the pilot. The protocol fixed this threshold as part of the method. An alarm threshold that moves with the gain is an untested fix, not a result.
- Slippery floor is unchanged by any gain (55–57 falls of 83); the rule reads knee angle and cannot sense friction.
- Knee angle on the sixth trial was within 0.035 rad on 63 of 72 changes; the rule regulates that quantity, so this is not evidence of safety.

## Stage N: the robot learns which response to use for each push (`selector.py`), fixed before any outcome was seen

Written 2026-12-12 and committed before any Stage N seed was run. Every stage so far applies one fixed response to every push. On Stage K's test pushes, picking the best response per push with hindsight would cut H1 falls from 81 to 37 of 256 (G1 23 to 16). A dummy that moves the command by a thousandth changed 7 of 256 H1 outcomes (G1 2), so most of that gap is not chaos. Stage N asks whether the robot can learn, from its own practice and only what it senses at the alarm, which response to use.

1. **Setting.** Stage K's realistic setting unchanged: estimated contact, full training noise, 200 ms forces, the calibrated gyro alarm, the 10 s clock.
2. **Menu.** Do nothing, the hand-written levers (G1 `baseline`, `quicker`; H1 `with_it_quick`), Stage I's three responses and Stage K's three, as they are.
3. **Reading at the alarm.** Only what the robot senses: felt velocity, gyro, gravity reading, gait phase, which feet the contact estimate has down, its own command, joint angles and speeds, and the change in gyro, gravity and felt velocity over the last 0.1 s. Not the true height, tilt, force, direction or onset.
4. **Practice.** 2,000 pushes per robot, forces drawn evenly from Stage K's practice range (G1 1.15–1.35, H1 0.80–1.50 m/s), seeds G1 800,000–801,999, H1 803,000–804,999. Each push is walked to its alarm in simulation and every menu response is tried from that same state. No person labels anything: the outcomes are the robot's own trials.
5. **Learning, decided only on practice.** Candidate policies: always use the response with the fewest practice falls ("single"); a linear model; a 64-unit network; the network with stronger weight decay. The models predict each response's chance of a fall from the reading (ensemble of five) and pick the lowest. The policy with the fewest falls in five-fold cross-validation on practice is the one tested (ties go to the simpler). The robot thus uses per-push choice only if its own held-out practice says it helps. A learning curve (cross-validation at 250, 500, 1,000, 2,000 pushes) is reported.
6. **Test.** 512 fresh pushes per robot at the frozen test strengths (G1 1.25, H1 1.5 m/s), seeds G1 806,000–806,511, H1 807,000–807,511. Every response is branched from the same alarm state, so every policy is scored on the same pushes; a push with no alarm keeps its unchanged outcome under every policy.
7. **Success, fixed now.** Primary: the H1, where the hindsight gap is. The chosen policy has fewer test falls than the best single response chosen on practice, exact two-sided McNemar p < 0.05. The G1 is judged by the same rule and reported, with its small hindsight gap known before the run. If cross-validation picks "single", success is not met and the result is that the robot found nothing to gain from choosing per push.
8. **Known before the run.** Practice in simulation tries every response from the same state, which a real robot cannot; Stage L showed practice can stay in simulation, but this is still a simulation result. The uplift gate (exploratory, 160 pushes, act or not) could not tell pushes apart; Stage N has 2,000 pushes and nine or eight responses. A timing check on throwaway seeds 900,000–900,005 ran before this commit; its outcomes are not part of any result.

## Stage O: the robot notices what changed and picks its correction (`notice.py`), fixed before any outcome was seen

Written 2026-12-12 while Stage N was running, before any Stage N or O result was read, and committed before any Stage O seed was run. Stage M's learner corrected one gain from one reading and could not tell a load from a slippery floor. The joint pilot (exploratory, never committed, since deleted) identified hidden faults with hand-set thresholds and applied hand-written corrections. Stage O asks whether the robot can learn the whole mapping itself: from a short walk, sense that something changed, and choose the correction and recovery that work for that change, with no label and no hand-written rule.

1. **Hidden changes, G1, drawn at random per episode from the seed:** pelvis load 0 or 12 kg; floor friction 1.0 or 0.35; motor strength 0.6 on the left knee, on the right knee, or on neither. Twelve conditions. Stage K's realistic setting otherwise (estimated contact, full noise, 200 ms forces, gyro alarm, 10 s clock).
2. **Reading.** At 1.5 s, before any push can come (pushes start at 2–6 s), the robot summarises 0.5–1.5 s of its own walk: mean and spread of joint angles, how far each joint lags its target (mean and mean absolute), its commanded torques, felt velocity against its command, felt-velocity and gyro spread, gravity reading, contact share and its command. No mass, friction, motor or condition label.
3. **Actions.** It commits at 1.5 s to one of 15: a gain correction (none; all joints × 1.25; all × 1.5; left knee × 1.6; right knee × 1.6) paired with a recovery response at the alarm (do nothing, `quicker`, Stage K's `realistic_0`).
4. **Alarm per correction.** Stage M showed a gain change moves the gyro score. Each correction gets its own threshold by the sensor study's rule (3 of 60 quiet walks over it), unloaded on a normal floor, quiet seeds 826,000–826,059.
5. **Practice.** 3,000 episodes, seeds 820,000–822,999, forces drawn evenly over 1.15–1.35 m/s. From the 1.5 s state every correction is walked to its own alarm, and from each alarm every response is tried. Outcomes are the robot's own trials.
6. **Learning, decided only on practice,** exactly as Stage N: always the action with the fewest practice falls ("single"), a linear model, a network, a network with stronger decay; five-fold cross-validation on practice picks one.
7. **Test.** 600 fresh episodes, seeds 825,000–825,599, conditions drawn the same way, 1.25 m/s.
8. **Success, fixed now.** The chosen policy has fewer test falls than the best single action chosen on practice, exact two-sided McNemar p < 0.05. **Secondary:** a policy told the true condition (the best action per condition on practice) is the reference for what noticing could reach; the README may say the robot noticed the change "as well as being told" only if the learned policy has no more test falls than it. Picks per hidden condition are reported, so it can be seen whether different changes get different corrections.
9. **Known before the run.** All practice is simulated with replay. Some conditions (slippery floor with load) may defeat every action. The told policy is chosen on practice too and can overfit small conditions (about 250 practice episodes each). A timing check on throwaway seeds 900,600–900,703 ran before this commit; its outcomes are not part of any result.

## Stage P: the robot learns new moves, joint by joint (`new_moves.py`), fixed before any outcome was seen

Written 2026-12-12 with Stage O, before any Stage N, O or P result was read, and committed before any Stage P seed was run. Every response so far lives in six knobs a person chose: command gains, gait-clock pace, a torque factor, hold and ease. None moves a joint directly. Stage P gives the robot a move space no person shaped: a small network adds its own offset to every leg joint's target.

1. **Controller.** Stage K's `realistic_0` response (the knob response with the fewest H1 test falls) runs as before. For 1.5 s after the alarm, a network (inputs: joint angles and speeds, gyro, gravity reading, felt velocity, time since the alarm; 16 tanh units) adds up to ±0.25 rad to each leg joint's target every control step. Its output layer starts at zero, so training starts from the knob response itself.
2. **Training.** Antithetic evolution strategies, population 48, step 0.05, rate 0.03, rank-shaped scores, 80 generations, each on 60 practice alarm states drawn from 600; score 1 for staying up plus 0.5 × share of the remaining clock survived. 200 further practice states are validation: every 10 generations the mean network is scored there and the best-scoring one is kept. Practice: H1, 800 seeds from 842,000, forces drawn evenly over 1.0–1.6 m/s (harder than Stage K's practice range, since milder pushes mostly end upright and teach nothing).
3. **Test.** 512 fresh H1 pushes at 1.5 m/s, seeds 847,000–847,511. On each, the knob response alone and the knob response with the network run from the same alarm state.
4. **Success, fixed now.** Fewer test falls with the network than without, exact two-sided McNemar p < 0.05. The README may then say the robot learned moves outside the knob space that beat its best knob response. Which joints the network moves, and how far, is reported.
5. **Known before the run.** Stage J's linear REINFORCE residual with Stage I's 2,000-push budget did no better than the knobs; this uses about 230,000 simulated recoveries. The G1 (seeds from 840,000 and 846,000, forces 1.15–1.45 m/s) is run the same way afterwards if time allows, as a secondary. A timing check on throwaway seeds 900,800–900,807 ran before this commit; its outcomes are not part of any result.

## Stage N results (`results/selector.json`): fresh seeds, read once

Recorded 2026-12-12. Practice: 1,986 (G1) and 1,997 (H1) of 2,000 pushes alarmed. Cross-validation on practice (falls of the held-out pushes): G1 single 265, linear 288, network 234, network with stronger decay 232 (chosen); H1 single 345, linear 332, network 302 (chosen), stronger decay 303. Best single response on practice: G1 `realistic_2`, H1 `realistic_0`.

| Falls of 512 fresh pushes | G1 (1.25 m/s) | H1 (1.5 m/s) |
|---|---:|---:|
| Do nothing | 223 | 373 |
| Best single response (chosen on practice) | 61 | 151 |
| **Learned per-push choice** | **60** | **139** |
| Per-push choice with hindsight (bound) | 36 | 57 |
| Learned against best single: prevented / caused, McNemar p | 14 / 13, p 1.0 | 43 / 31, p 0.20 |

**Against what was set as success.** Not met on either robot. On the H1 the learned choice had 12 fewer falls (8%), in the expected direction, but p = 0.20. On the G1 it tied.

**Diagnosis, on practice data only (no test outcome used).** Was practice too mild for the 1.5 m/s test? On H1 practice pushes of 1.35 m/s and above (437), the cross-validated network fell 105 times against 120 for the single response, a 12% cut, close to the 8% seen on the test; trained on the harder pushes alone it did worse (118), having less data. So the effect is not lost to the force mismatch; it is small and the test was too small to see it. The learning curve was still falling at 2,000 pushes (H1 at 1,000: network 168 against single 183). The G1 has little to gain (hindsight 36 against 61, and its responses are already close).

## Stage N2: the same per-push learner with more practice and a test large enough to see it (`selector.py --stage n2`), fixed before any outcome was seen

Written 2026-12-12 after Stage N was read, and committed before any Stage N2 seed was run.

1. **Unchanged from Stage N:** the H1, the setting, the menu, the reading, the candidate policies, the cross-validation that chooses among them, and the success rule (fewer test falls than the best single response chosen on practice, exact two-sided McNemar p < 0.05).
2. **Practice:** Stage N's 2,000 H1 practice pushes plus 6,000 new ones (seeds 850,000–855,999, forces drawn evenly over 0.80–1.50 m/s), 8,000 in all. The learning curve is reported to 8,000.
3. **Test:** 2,048 fresh H1 pushes at 1.5 m/s, seeds 856,000–858,047. Stage N's 512 test pushes are not reused.
4. **Known before the run.** If the true cut is Stage N's 8%, the test has roughly 80% power at this size; if it is smaller, a null is likely. A null here would close per-push choice from the alarm reading for this menu; it would not rule out richer readings.

## Stage O results (`results/notice.json`): fresh seeds, read once

Recorded 2026-12-12. Practice: 2,991 of 3,000 episodes reached the 1.5 s reading. Each correction's alarm threshold was set by the sensor study's rule (3 of 60 quiet walks over it). Cross-validation on practice (falls of the held-out episodes): single 1,438, linear 1,380, network 1,380, network with stronger decay 1,371 (chosen). Best single action on practice: `all_1.5+realistic_0`.

| Falls of 600 fresh episodes (G1, 1.25 m/s) | |
|---|---:|
| No correction, do nothing | 481 |
| Best single action (chosen on practice) | 281 |
| Told the hidden condition (best action per condition on practice) | 273 |
| **Learned from its own 1 s of walking** | **267** |
| Learned against best single: prevented / caused, McNemar p | 47 / 33, p 0.15 |
| Learned against told | 23 / 17, p 0.43 |

**Against what was set as success.** Not met: 14 fewer falls (5%) than the best single action, p = 0.15. The secondary condition holds (no more falls than the policy told the condition: 267 against 273), but it may be quoted only with the primary.

**What it learned to notice.** The picks follow the load: without a load it chose `all_1.25` on 317 of 318 episodes, with 12 kg `all_1.5` on 274 of 282. It did not change its correction for the slippery floor or a weak knee, and being told about those did not help either: the knee-only corrections never beat raising all gains, and the slippery floor defeats every action about equally.

**Diagnosis, on practice data only.** The cross-validated cut on practice was 4.7% (1,438 → 1,371), the same size as on the test. As in Stage N, the effect is small and the test too small to show it. The menu caps it: knowing the condition is worth only 8 falls in 600 here.

## Stage P results (`results/new-moves.json`): fresh seeds, read once

Recorded 2026-12-12. Training: the knob response alone scored 1.175 on the 200 validation states; the mean network scored 1.288 after 10 generations and 1.364 after 80 (the best, kept). It was still rising.

| Falls of 512 fresh H1 pushes (1.5 m/s), from the same alarm state | |
|---|---:|
| Knob response `realistic_0` alone | 150 |
| **Knob response + learned joint moves** | **70** |
| Prevented / caused, McNemar p | 94 / 14, p 1 × 10⁻¹⁵ |
| Fall-rate difference (95% bootstrap interval) | −15.6 points (−19.5 to −11.9) |

**Against what was set as success.** Met: falls more than halved, p 1 × 10⁻¹⁵. The knob response's 150 matches its 151 on Stage N's separate 512 test pushes. Every push alarmed.

**Which joints it moves.** Mean absolute offset over the 1.5 s, radians: right hip roll 0.158, left knee 0.145, left hip roll 0.117, left ankle 0.115, right knee 0.109; hip yaw, hip pitch and the right ankle 0.07–0.09. Largest single mean 0.235 (the limit is 0.25). Whether the moves depend on the state, or are mostly a fixed posture change, was not analysed.

## Stage O2: the same noticing learner with more practice and a test large enough to see it (`notice.py --stage o2`), fixed before any outcome was seen

Written 2026-12-12 after Stage O was read, and committed before any Stage O2 seed was run.

1. **Unchanged from Stage O:** the G1, hidden changes, reading, 15 actions, per-correction alarms (same quiet seeds), the candidate policies, the cross-validation that chooses among them, and the success rule (fewer test falls than the best single action chosen on practice, exact two-sided McNemar p < 0.05). The told policy is again reported as the secondary.
2. **Practice:** Stage O's 3,000 episodes plus 3,000 new ones (seeds 830,000–832,999, forces drawn evenly over 1.15–1.35 m/s), 6,000 in all.
3. **Test:** 2,400 fresh episodes at 1.25 m/s, seeds 833,000–835,399. Stage O's 600 test episodes are not reused.
4. **Known before the run.** Sized from Stage O's test discordance (80 in 600, 47 against 33): about 87% power if that effect is real. A null would close this menu for noticing; the menu, not the reading, looks like the limit (told is only 8 falls better than single).

## Stage N2 results (`results/selector-n2.json`): fresh seeds, read once

Recorded 2026-12-12. Practice: 7,985 of 8,000 H1 pushes alarmed. Cross-validation on practice (falls of the held-out pushes): single 1,369, linear 1,312, network 1,124 (chosen), network with stronger decay 1,200. Best single response on practice: `realistic_0`, as in Stage N. Learning curve (cross-validated falls, network against single): 1,000 pushes 168 / 183, 2,000 304 / 346, 4,000 556 / 686.

| Falls of 2,048 fresh H1 pushes (1.5 m/s) | |
|---|---:|
| Do nothing | 1,492 |
| Best single response `realistic_0` (chosen on practice) | 645 |
| **Learned per-push choice** | **518** |
| Per-push choice with hindsight (bound) | 242 |
| Learned against best single: prevented / caused, McNemar p | 219 / 92, p 4 × 10⁻¹³ |
| Fall-rate difference (95% bootstrap interval) | −6.2 points (−7.9 to −4.6) |

**Against what was set as success.** Met: 127 fewer falls (20%) than the best single response, p 4 × 10⁻¹³. It also beats every other response on the menu. It used six of the eight: `realistic_0` on 845 pushes, `self_found_1` 487, `self_found_2` 344, `realistic_1` 184, `self_found_0` 124, `realistic_2` 64. Stage N's failure was a data limit: the cut grew from 8% at 2,000 practice pushes to 20% at 8,000. Rerunning Stage N from its checkpoints reproduced `results/selector.json` exactly and saved its trials.

## Stage Q: is the learned add-on better than the obvious alternatives? (`baselines.py`), fixed before any outcome was seen

Written 2026-12-12 after Stage P was read, and committed before any Stage Q seed was run. The questions are the ones a reviewer asks first: why not retrain the walker itself; would a classical balance controller in the same joint space do as well; and do the learned moves react to the push, or are they a fixed posture that happens to help?

1. **Rival 1, retrain the walker.** Stage P's evolution strategies, population 48, batches of 60, 80 generations, validation every 10 on 200 pushes, the best kept, applied to the H1 walker's actor layers (2,410 numbers; the LSTM memory is unchanged), starting from the pretrained weights. Noise 0.02 and rate 0.012, chosen so the joint-target noise is about Stage P's (0.03 rad) and the rate-to-noise ratio is Stage P's. Practice: Stage P's 800 H1 seeds and forces; each try is the full 10 s episode with the knob response `realistic_0` at the gyro alarm, scored as Stage P (1 for staying up plus 0.5 × share of the clock survived). The untouched walker is a candidate too: if no checked generation beats it on validation, it is kept. After training, 60 quiet walks (seeds 836,600–836,659) give its falls, velocity tracking error and its own gyro threshold by the sensor study's rule; the original walker is measured the same way. If the retrained walker falls on a quiet walk, it keeps the original threshold.
2. **Rival 2, classical hip-and-ankle feedback.** In Stage P's offset space and window (±0.25 rad, 1.5 s after the alarm, on top of `realistic_0`): hip pitch and ankle offsets proportional to the forward gravity reading and pitch rate, hip roll to the sideways reading and roll rate, both legs alike (six gains). Tuned on Stage P's practice alarm states: 256 random gain sets plus zero, each scored on 300 practice states; the top five scored on the 200 validation states; the best kept.
3. **Rival 3, the learned moves open-loop.** Stage P's network run on its 600 training alarm states; the mean offset at each step after the alarm (over the pushes still standing) is replayed identically on every test push.
4. **Test.** 512 fresh H1 pushes at 1.5 m/s, seeds 836,000–836,511. Per push: the original walker to its alarm, then from the same state the knob response alone, with Stage P's network, with the open-loop replay and with the tuned feedback; separately, the retrained walker's full episode with the knob response at its own alarm. A fall is any fall before the 10 s clock ends. A push without an alarm on the original walker counts for those four arms by whether the unchanged walk fell.
5. **Verdicts, fixed now.** Three comparisons with Stage P's network, each exact two-sided McNemar, Bonferroni α = 0.05/3. Against the retrained walker: the README may say the add-on beats retraining the walker with the same algorithm and budget only if the network has fewer falls with p < 0.0167; if the retrained walker has fewer with p < 0.0167, the README says so. Against the open-loop replay: "the moves react to the push" only if the network has fewer falls with p < 0.0167; otherwise "mostly a fixed move after the alarm". Against the feedback: "beats a tuned hip-and-ankle feedback" only if fewer falls with p < 0.0167.
6. **Known before the run.** The retraining rival is evolution strategies on 2,410 numbers, not PPO retraining with push randomisation at the original training scale; a loss to it would be strong evidence, a win weaker. Quiet walking is reported because a retrained walker changes all walking, while the add-on acts only after an alarm. A smoke run on throwaway seeds 900,900–900,957 checked the code; its outcomes are not part of any result.

## Hardware check of the H1 recoveries (`inspect_moves.py`, `results/inspect-moves.json`): exploratory

Run 2026-12-12 on the first 128 of Stage P's test pushes (already read, so descriptive only) and 20 quiet walks (seeds 836,700–836,719). Over the 3 s after the alarm, against the H1 URDF's effort limits (hips 200, knees 300, ankles 40 N·m) and velocity limits (23, 14, 9 rad/s). Torques are sampled per control step. Medians (90th percentile):

| | Quiet walking | Do nothing | Knob response | Knob + learned moves |
|---|---:|---:|---:|---:|
| Peak torque / limit | 1.01 (1.10) | 2.23 (2.95) | 2.27 (3.04) | 2.24 (3.06) |
| Share of steps over a limit | 0.1% (1%) | 44% (63%) | 42% (61%) | 37% (53%) |
| Peak torque change per step / limit | 0.51 (0.60) | 1.07 (1.91) | 1.14 (1.58) | 1.27 (1.75) |
| Peak joint speed / limit | 2.18 (2.31) | 1.99 (3.69) | 1.79 (2.41) | 1.87 (2.49) |
| Peak ground force / body weight | 1.91 (2.21) | 2.61 (4.21) | 3.14 (4.19) | 3.12 (4.08) |
| Pelvis height over the first 1.5 s (m) | 1.01 | 0.95 | 1.01 | 0.95 |
| Stance width over the first 1.5 s (m) | 0.37 | 0.27 | 0.28 | 0.42 |
| Touchdowns in the first 1.5 s | 5 | 5 | 6.5 | 7 |

- **What the robot does.** The knob response steps faster (gait clock × 1.7) partly in the direction it was pushed, a capture-point-like strategy: get a foot under the centre of mass sooner. The learned moves add a crouch and a wider stance: both knees bend 0.10–0.13 rad more on average and both hips roll outward (left +0.05, right −0.14 rad), lowering the centre of mass by about 5 cm and widening the support by about 14 cm.
- **Hardware.** The MuJoCo model clamps no torque. After a hard push, every arm, doing nothing included, asks for about twice the H1's torque limits on 37–44% of steps; quiet walking stays at the limit. The learned moves are over a limit less often than the knob response alone, but change torque about 11% faster. Joint speeds exceed the URDF limits about 2× even in quiet walking, so this walker is not hardware-faithful in speed either; only relative comparisons mean anything here. Stage R tests whether the results survive real torque limits.

## Stage R: do the H1 results survive the real torque limits? (`limits.py`), fixed before any outcome was seen

Written 2026-12-12 after the hardware check above, and committed before any Stage R seed was run.

1. **Setting.** Stage K's realistic H1 setting, with every leg actuator clamped by MuJoCo to the URDF effort limit. The gyro alarm is recalibrated by the sensor study's rule on 60 quiet walks under the limits (seeds 839,100–839,159).
2. **Nothing is retrained.** The per-push choice is Stage N2's model, refitted on its saved practice exactly as in Stage N2 (practice without limits). The joint moves are Stage P's network.
3. **Test.** 2,048 fresh pushes at 1.5 m/s, seeds 837,000–839,047. On each, from the same alarm state, all eight responses (the selector's pick is one of them), and the knob response `realistic_0` with and without Stage P's network.
4. **Verdicts, fixed now, Bonferroni α = 0.05/2.** Per-push choice holds under the limits if the selector has fewer falls than `realistic_0` (Stage N2's best single response), exact two-sided McNemar p < 0.025. Joint moves hold if the network has fewer falls than the knob response alone, p < 0.025. Otherwise the README says the result was not shown under real torque limits.
5. **Known before the run.** Clamping removes torque the recoveries relied on; every arm may fall more. The selector and network learned without limits, so a loss here points to retraining under limits, not to a broken idea. Velocity limits are not enforced. A smoke run on throwaway seeds 900,960–900,962 checked the code.

## When the per-push choice causes falls (exploratory, from `results/selector-n2-trials.json.gz`)

Read 2026-12-12 from Stage N2's saved test trials, with the Stage N2 model refitted on its practice. Of the 92 pushes where the chosen recovery fell and `realistic_0` did not, 65 fell while the chosen recovery was held or easing back and 27 after it had let go (median 1.47 s after the alarm). Of the 219 the choice prevented, `realistic_0` itself fell after letting go on only 9 (median 0.88 s). Caused falls came from `self_found_1` (31), `self_found_2` (30), `realistic_1` (14), `self_found_0` (11) and `realistic_2` (6). Falls after hand-back are over-represented among caused falls (29% against 4%). One untested explanation: during a recovery the LSTM walker's inputs (command, gait clock) are overridden, so its memory may be out of step when control returns.

## Stage R results (`results/limits.json`): fresh seeds, read once

Recorded 2026-12-12. Under the URDF torque limits the recalibrated gyro threshold was 0.434 (0.446 without limits), with 0 falls in the 60 quiet walks. All 2,048 test pushes alarmed. The knob response's falls agree between the two code paths on every push.

| Falls of 2,048 fresh H1 pushes (1.5 m/s), torques clamped to the URDF limits | |
|---|---:|
| Do nothing | 1,485 (72.5%) |
| Best single response `realistic_0` | 622 (30.4%) |
| **Learned per-push choice** (Stage N2's model, not retrained) | **515 (25.1%)**; 197 prevented / 90 caused, p 2 × 10⁻¹⁰ |
| **Knob response + learned joint moves** (Stage P's network, not retrained) | **285 (13.9%)**; 392 prevented / 55 caused, p 9 × 10⁻⁶⁴ |

**Against what was set as success.** Both met at α = 0.025. Fall rates are close to those without limits (best single 31.5%, choice 25.3%, knob 29.3%, moves 13.7%): in this simulator the recoveries do not depend on torque beyond the H1's ratings. Velocity limits were not enforced.

## Stage O2 results (`results/notice-o2.json`): fresh seeds, read once

Recorded 2026-12-12. Practice: 5,986 of 6,000 episodes reached the reading. Cross-validation on practice: single 2,879, linear 2,798, network 2,769, network with stronger decay 2,728 (chosen). Best single action on practice: `all_1.5+realistic_0`.

| Falls of 2,400 fresh G1 episodes (1.25 m/s) | |
|---|---:|
| No correction, do nothing | 1,993 (83.0%) |
| Best single action (chosen on practice) | 1,183 (49.3%) |
| Told the hidden condition | 1,115 (46.5%) |
| **Learned from its own 1 s of walking** | **1,110 (46.3%)** |
| Learned against best single: prevented / caused, McNemar p | 146 / 73, p 9 × 10⁻⁷ |
| Learned against told | 32 / 27, p 0.60 |

**Against what was set as success.** Met: 73 fewer falls (6%) than the best single action, p 9 × 10⁻⁷. The secondary also holds: no more falls than the policy told the hidden condition (1,110 against 1,115).

**What it noticed.** Without a load it chose `all_1.25` on 1,150 of 1,151 episodes; with 12 kg, `all_1.5` on 1,244 of 1,249. The whole gain comes from the unloaded episodes, where the single action (`all_1.5`, best for loads) is too stiff: 73 fewer falls there (583 against 510), and exactly level under load (600 against 600). It did not change its correction for the slippery floor or a weak knee; being told those did not help either. What it learned is one hidden variable, the load, read from its own walking.

**Stage P on the G1 (secondary): not run.** Stage P's protocol made the G1 run optional ("if time allows"). On 2026-12-12 it was dropped before any G1 seed was run, to keep the project to its main results; no G1 outcome exists.

## Stage Q results (`results/baselines.json`): fresh seeds, read once

Recorded 2026-12-12. All 512 test pushes alarmed. Evolution strategies on the walker's actor layers reached its best validation score at generation 49 (1.476, against 1.214 for the untouched walker), so the retrained walker was used. Both walkers stayed up on all 60 quiet walks; retraining doubled the velocity tracking error (0.18 → 0.40 m/s) and the gyro threshold its quiet walks give (0.437 → 0.893).

| Falls of 512 fresh H1 pushes (1.5 m/s), realistic sensing | |
|---|---:|
| Knob response alone | 146 |
| Knob + learned moves (Stage P network) | **82** |
| Knob + the learned moves replayed open-loop | 139 |
| Knob + tuned hip-and-ankle feedback | 169 |
| Retrained walker, knob response at its own alarm | 82 |

| Learned moves against | Saved / caused | Exact McNemar p | Verdict (α = 0.0167) |
|---|---:|---:|---|
| Retrained walker | 65 / 65 | 1.0 | Neither better |
| Open-loop replay | 71 / 14 | 2.4 × 10⁻¹⁰ | Learned better: the moves react to the push |
| Tuned feedback | 99 / 12 | 3.4 × 10⁻¹⁸ | Learned better |

**Reading.** The add-on tied retraining the walker with the same algorithm and budget (82 vs 82), so the README may not say it beats retraining. The tie came with different costs: the add-on leaves quiet walking untouched by construction, while the retrained walker's quiet-walk velocity tracking error more than doubled. The two fell on mostly different pushes (65 each way, 17 shared). The moves react to the push: replayed as a fixed trajectory they kept little of their gain (139 vs 146 for the knob alone). The tuned feedback rival is weak: its gains were picked by random search on 300 practice states, and on the test it fell more often than the knob response alone (169 vs 146). The win over it says a six-gain linear hip-and-ankle law tuned this way does not help, not that no classical controller would.

**Reproducing the retrained walker.** Its training stopped after generation 36 and resumed from the checkpoint. The training loop of that time drew fresh noise on resuming instead of the noise an uninterrupted run would have drawn, so generations 37 to 79 used a different random stream. The run is still a valid run of the same algorithm, and its weights at every generation are saved in `data/humanoid/baselines/finetune.json`, from which every reported number rebuilds. A rerun from scratch, with the loop now in `robot/recovery/evolve.py` (which redraws the saved generations' noise on resuming), would follow the uninterrupted stream and so differ from generation 37 on. Stage P's training ran in one go.

## Stage S: do the H1 results survive a 20 ms actuation delay as well? (`limits.py --stage s`), fixed before any outcome was seen

Written 2026-12-12 after the Stage R results, and committed before any Stage S seed was run.

1. **Setting.** Stage R's setting (realistic H1, every leg actuator clamped to the URDF effort limit) with one change: each new set of joint targets reaches the PD controller 20 ms late, one control step (`Walker.lag` = 10 physics steps; until then the previous targets hold). The delay applies to everything that sets targets: the walker, the recoveries and the learned moves. It is saved and restored with the simulator state, so every arm still branches from the same alarm state. The gyro alarm is recalibrated by the sensor study's rule on 60 quiet walks with the limits and the delay (seeds 872,100–872,159).
2. **Nothing is retrained.** As in Stage R: Stage N2's selector, refitted on its saved practice; Stage P's network. Both learned with no delay and no limits.
3. **Test.** 2,048 fresh pushes at 1.5 m/s, seeds 870,000–872,047, with Stage R's arms: all eight responses, and the knob response `realistic_0` with and without Stage P's network.
4. **Verdicts, fixed now, Bonferroni α = 0.05/2.** Per-push choice holds under the delay if the selector has fewer falls than `realistic_0`, exact two-sided McNemar p < 0.025. Joint moves hold if the network has fewer falls than the knob response alone, p < 0.025. Otherwise the README says the result was not shown under a 20 ms delay.
5. **Known before the run.** 20 ms is a stress level, not the H1's measured latency, which was not measured here. A smoke run on throwaway seeds 900,980–900,989 found no quiet-walk falls with the delay, but the largest quiet gyro peak rose from 0.47 to 0.63, so the threshold will rise and the alarm will come later. Falls against Stage R are on different seeds and are compared descriptively only. Sensor delay is not modelled.

## Stage T: is the walker's memory why recoveries fall after they hand control back? (`handback.py`), fixed before any outcome was seen

Written 2026-12-12 to test the explanation offered for the per-push choice's caused falls (above), and committed before any Stage T seed was run.

1. **Setting.** Stage N2's: realistic H1, no torque limits, no delay, the sensor study's gyro threshold. At each alarm Stage N2's selector, refitted on its saved practice, picks one of the eight responses.
2. **Arms.** From the same alarm state, the picked recovery runs three ways that are identical until it hands control back (the first row at which `core.steps` has let go fully). *Deployed*: as in Stage N2. *Memory*: from the alarm, a copy of the walker's LSTM reads the same observations as the walker except that the command is the run's own, not the recovery's; at hand-back the walker's memory is replaced by the copy's. *Memory and clock*: the copy also reads the gait clock advancing at its normal pace, and at hand-back the walker takes over that clock as well as the copy's memory. The body is never touched.
3. **Test.** 2,048 fresh pushes at 1.5 m/s, seeds 874,000–876,047.
4. **Verdicts, fixed now, Bonferroni α = 0.05/2.** The explanation is supported, and the arm is a fix, if that arm has fewer falls than *deployed*, exact two-sided McNemar p < 0.025. If neither arm does, the README says the explanation was tested and not supported.
5. **Known before the run.** Only falls after hand-back can differ; the arms agree before it by construction, and this is checked. On Stage N2's test (already read) the deployed choice fell 518 times, 80 of them after hand-back, so about 80 falls are at stake. *Memory and clock* also moves the gait phase the walker sees at hand-back, which may hurt on its own. A smoke run on throwaway seeds 900,990–900,995 checked the code; a unit test checks that with nothing overridden (`carry_on`) all three arms are identical bit for bit.

## Stage S results (`results/delay.json`): fresh seeds, read once

Recorded 2026-12-13. With the torque limits and the 20 ms delay the recalibrated gyro threshold was 0.744 (0.434 with the limits alone), with 0 falls in the 60 quiet walks. 2,047 of the 2,048 test pushes alarmed. The knob response's falls agree between the two code paths on every push.

| Falls of 2,048 fresh H1 pushes (1.5 m/s), torque limits and a 20 ms actuation delay | |
|---|---:|
| Do nothing | 1,626 (79.4%) |
| Best single response `realistic_0` | 1,156 (56.4%) |
| Learned per-push choice (Stage N2's model, not retrained) | 1,288 (62.9%); 62 prevented / 194 caused, p 5 × 10⁻¹⁷ |
| Knob response + learned joint moves (Stage P's network, not retrained), on the 2,047 alarmed pushes | 1,289 against 1,156 for the knob response alone; 244 prevented / 377 caused, p 1 × 10⁻⁷ |

**Against what was set as success.** Neither met: under the delay both learned parts caused significantly more falls than they prevented. The hand-written knob response still helps (1,626 → 1,156). Every arm falls far more than in Stage R (best single 56% against 30%); part of that is the later alarm, since the delay raised the quiet-walk gyro threshold from 0.434 to 0.744, and this run does not separate the later alarm from the delay itself. The choice and the moves were learned without delay; learning them with it is untested.

## Stage T results (`results/handback.json`): fresh seeds, read once

Recorded 2026-12-13. All 2,048 test pushes alarmed, and on every one the three arms agree up to hand-back.

| Falls of 2,048 fresh H1 pushes, Stage N2's choice | All falls | After hand-back | Against deployed |
|---|---:|---:|---|
| Deployed | 527 | 82 | |
| Memory re-synced at hand-back | 524 | 79 | 11 prevented / 8 caused, p 0.65 |
| Memory and gait clock re-synced | 610 | 165 | 22 prevented / 105 caused, p 4 × 10⁻¹⁴ |

**Against what was set as success.** Neither arm met. The explanation is not supported: giving the walker, at hand-back, the memory it would have formed reading its own command changed 19 of 2,048 outcomes, both ways. Re-syncing the gait clock too doubled the falls after hand-back, so the clock the walker reads must stay matched to where its legs are. Why recoveries fall after hand-back remains open; the body's state at hand-back is untested.

## Stage U: the joint moves learned again, practising with the delay (`delay_moves.py`), fixed before any outcome was seen

Written 2026-12-13 after the Stage S results, and committed before any Stage U seed was run. In Stage S, Stage P's moves, learned without delay or torque limits, caused more falls than they prevented once both were added. Stage U changes one thing: where the moves practise.

1. **Training.** Stage P's recipe unchanged (network, knob response `realistic_0` underneath, evolution strategies with population 48, step 0.05, rate 0.03, 80 generations of 60 states from 600, 200 validation states, the best-validated mean kept, same score), started from scratch, on 800 fresh practice pushes, seeds 876,100–876,899, forces 1.0–1.6 m/s. Practice runs in Stage S's setting: torque limits, the 20 ms actuation delay, and Stage S's gyro threshold (0.744).
2. **Primary test.** 2,048 fresh pushes at 1.5 m/s in Stage S's setting, seeds 878,000–880,047. On each, from the same alarm state: the knob response alone, with Stage P's network, and with Stage U's.
3. **Success, fixed now.** Stage U's network has fewer falls than the knob response alone, exact two-sided McNemar p < 0.05. The README may then say the moves, learned with the delay, help under it.
4. **Secondary, reported with their p-values, not part of success.** Stage U against Stage P under the delay, on the same pushes. And on 2,048 more fresh pushes in Stage R's setting (torque limits, no delay, Stage R's threshold 0.434), seeds 880,100–882,147: Stage U against the knob response and against Stage P, to show whether moves learned with delay still help without it.
5. **Known before the run.** Only a 20 ms delay is trained and tested; other delays, sensor delay and training across a range of delays are untested. The later alarm from the higher threshold stays part of the setting. A timing check on throwaway seeds 900,900–900,907 ran before this commit (about 0.23 s per practice recovery); its outcomes are not part of any result.

## Exploratory diagnoses after Stages S and T (2026-12-13; throwaway or already-read seeds, not results)

- **Stage S's cause is the delay, not a later alarm.** Under the delay the gyro alarm came a median 10 rows after the push against 6 in Stage R. On Stage S pushes alarmed as early as Stage R's (0–8 rows after the push), the learned moves still fell more than the knob response alone (318 vs 277 of 609); in Stage R they helped at every alarm time. The lower Stage R threshold is no fix: under the delay it fires before most pushes.
- **What the delay takes from the knob response is its faster gait clock.** On 256 throwaway pushes (seeds 901,000–901,255), `realistic_0` without its stiffening fell as often as with it (150 vs 153 under the delay, 83 vs 83 without), and without its faster clock about as often as doing nothing (219 vs 215; 196 vs 190). Its 1.7× pace is still the best of 1.3–2.6× under the delay (153 falls; 160 at 1.5×, 171 at 2.0×). The delay mostly weakens the response rather than the walker: doing nothing fell 215 times against 190 without delay, while `realistic_0` fell 153 against 83.
- **Feeding the walker its joints predicted 20 ms ahead does not help:** 212 against 215 falls when doing nothing, 47 pushes discordant (p 0.77); quiet-walk gyro peaks unchanged. So retraining the moves under the delay (Stage U) is the fix tested.
- **The per-push choice's caused falls come from switching on thin evidence.** Cross-validated on Stage N2's practice, switching away from `realistic_0` only when the predicted fall chance is lower by more than 0.05 kept total falls (1,126 against 1,124 ungated) and cut caused falls from 204 to 89. Tested in Stage V.

## Stage V: the per-push choice switches only on clear evidence (`gate.py`), fixed before any outcome was seen

Written 2026-12-13, and committed before any Stage V seed was run.

1. **Setting.** Stage N2's: realistic H1, no torque limits or delay, the sensor study's gyro threshold, Stage N2's selector refitted on its saved practice.
2. **Gate.** At the alarm the selector predicts each response's chance of a fall. It uses the response with the lowest prediction only if that beats the default `realistic_0`'s by more than a margin; otherwise `realistic_0`. The margin was chosen on Stage N2's practice pushes alone by five-fold cross-validation, as the value in 0–0.30 (steps of 0.01) with the fewest falls plus caused falls (a caused fall counts twice): **0.05**, before this commit.
3. **Test.** 2,048 fresh H1 pushes at 1.5 m/s, seeds 882,200–884,247; on each, all eight responses from the same alarm state, so the gated choice, the ungated choice and `realistic_0` are compared on the same pushes.
4. **Verdicts, fixed now, Bonferroni α = 0.05/2. Both must hold.** *Fewer caused falls:* the pushes on which the gated choice falls and `realistic_0` does not are fewer than the ungated choice's, exact two-sided McNemar p < 0.025. *Still helps:* the gated choice has fewer falls than `realistic_0`, p < 0.025. Gated against ungated total falls is reported, not part of success.
5. **Known before the run.** The gate trades some prevented falls for fewer caused ones; cross-validated on practice it prevented 332 against 449 ungated. Falls after hand-back are not addressed.

## Stage W: the G1 learns to balance with its arms (`arm_moves.py`), fixed before any outcome was seen

Written 2026-12-13, and committed before any Stage W seed was run. People who are pushed swing their arms; this robot's arms were welded to its torso, because the walker was trained on a 12-joint G1 whose pelvis carries the whole upper body.

1. **Body.** The 12-joint G1 with its arms freed (`Walker(arms=True)`): shoulder pitch, roll and yaw and elbow per arm, taken from Unitree's 23-joint model, whose upper body the 12-joint pelvis is (17.7349 kg either way), wrist and hand fixed, motors limited to its ±25 N·m. The pelvis keeps the rest of the mass, so at rest the body's mass, centre of mass and inertia equal the trained body's (checked to 10⁻⁹ in `tests/test_walker.py`). The arms are held at rest by PD (gains 40 and 2). Checked before this commit on throwaway seeds: no falls in 10 quiet walks, and 36 against 37 falls of 100 pushes for the welded body (11 discordant). The 29-joint G1 model is not usable: the walker falls within a second on it, even with its upper body welded.
2. **Setting.** The realistic G1 (training noise, estimated contact). The gyro alarm is recalibrated by the sensor study's rule on 60 quiet walks with the arms freed (seeds 885,200–885,259). Underneath: the G1's best knob response `realistic_0`.
3. **Training.** Stage P's recipe with the network aimed at the arms: the same inputs (leg joints, gyro, gravity reading, felt velocity, time since the alarm) and 16 tanh units, outputs the 8 arm joints' targets within ±1.5 rad of rest for 1.5 s after the alarm, after which the arms go back to rest. Evolution strategies as in Stage P (population 48, step 0.05, rate 0.03, 80 generations of 60 states from 600, 200 validation states, best-validated mean kept), from the arms at rest, on 800 practice pushes, seeds 884,300–885,099, forces 1.15–1.45 m/s.
4. **Test.** 1,024 fresh G1 pushes at 1.25 m/s, seeds 886,000–887,023; on each, from the same alarm state, the knob response with the arms at rest and with the learned arm moves.
5. **Success, fixed now.** Fewer test falls with the arm moves, exact two-sided McNemar p < 0.05. The README may then say the robot learned to use its arms to stay up. Which arm joints move, and how far, is reported.
6. **Known before the run.** G1 only; the H1 is not done. The network reads no arm sensors. The walker never saw moving arms in training. Timing on throwaway seeds 900,930–900,935: about 0.4 s per practice recovery; a test on throwaway seeds 900,960–900,962 checks that a network with a zero output layer gives the knob response exactly.

## Stage U results (`results/delay-moves.json`): fresh seeds, read once

Recorded 2026-12-13. Training kept generation 69 (validation 1.031 against 0.757 for the knob response alone). Every one of the 4,096 test pushes alarmed.

| Falls of 2,048 fresh H1 pushes, torque limits | With the 20 ms delay | Without delay |
|---|---:|---:|
| Knob response alone | 1,189 (58.1%) | 623 (30.4%) |
| + Stage P's moves (learned without delay) | 1,292 (63.1%) | 325 (15.9%) |
| **+ Stage U's moves (learned with the delay)** | **892 (43.6%)** | 469 (22.9%) |
| Stage U against the knob response | 422 prevented / 125 caused, p 1 × 10⁻³⁸ | 298 / 144, p 2 × 10⁻¹³ |
| Stage U against Stage P | 533 / 133, p 1 × 10⁻⁵⁷ | 99 / 243, p 4 × 10⁻¹⁵ (Stage P better) |

**Against what was set as success.** Met. Learned with the delay, the moves cut falls under it by a quarter, where the moves learned without it made things worse. Each network is best in the setting it practised in: without delay Stage U still helps but Stage P helps more. One network for both is untested; practising across delays from 0 to 20 ms is the obvious next step.

## Stage V results (`results/gate.json`): fresh seeds, read once

Recorded 2026-12-13. Margin 0.05, chosen on practice before the run. All 2,048 test pushes alarmed.

| Falls of 2,048 fresh H1 pushes | Falls | Caused (fell where `realistic_0` stayed up) | Prevented | Switched from `realistic_0` |
|---|---:|---:|---:|---:|
| `realistic_0` | 607 (29.6%) | | | |
| Per-push choice, ungated (Stage N2) | 504 (24.6%) | 81 | 184 | 1,161 |
| **Per-push choice, gated** | **509 (24.9%)** | **41** | 139 | 582 |

**Against what was set as success.** Both met. Fewer caused falls: 41 against 81, on 40 pushes the ungated choice fell where the gated one did not and none the other way (p 2 × 10⁻¹²). Still helps: 509 falls against `realistic_0`'s 607 (139 prevented / 41 caused, p 1 × 10⁻¹³). Gated against ungated total falls: 509 against 504, p 0.66. The gate halves the falls the choice causes, at no measurable cost in falls overall.

## Stage W results (`results/arm-moves.json`): fresh seeds, read once

Recorded 2026-12-13. With the arms freed the recalibrated gyro threshold was 0.743, with 0 falls in the 60 quiet walks. Training kept generation 39 (validation 1.365 against 1.205 for the knob response alone). 1,021 of the 1,024 test pushes alarmed.

| Falls of 1,024 fresh G1 pushes (1.25 m/s), arms freed, on the 1,021 alarmed | |
|---|---:|
| Knob response `realistic_0`, arms at rest | 104 (10.2%) |
| **+ learned arm moves** | **69 (6.8%)** |
| Arm moves against the knob response | 58 prevented / 23 caused, p 1 × 10⁻⁴; difference −3.4 points (95% CI −5.1 to −1.6) |

**Against what was set as success.** Met: the robot learned to use its arms to stay up. **What the arms do**, as the protocol asks (median over the first 128 test pushes, 127 alarmed, during the 1.5 s of moves): both arms swing out to the sides. Shoulder roll moves most, about 1.1–1.2 rad at its peak (mean target 0.75 rad outward on the left, 0.90 on the right); shoulder pitch, shoulder yaw and elbow each peak at 0.5–0.9 rad. The moves also cause falls (23 of 1,021), and the knob response alone falls little at this force, so the absolute gain is 35 falls. G1 only.


## Exploratory diagnoses after Stage W (2026-12-13; throwaway or already-read seeds, not results)

- **Under the delay the per-push choice failed because it was learned without it, and it needs more practice to learn with it.** Refitted on Stage S's own (already read) pushes by five-fold cross-validation, a choice learned under the delay still fell more than `realistic_0` (1,189 against 1,156 ungated; 1,161–1,175 gated at margins 0.02–0.1), though picking the best response per push in hindsight would fall only 812 times. On 547 held-out Stage S pushes its falls went 341, 348, 331, 318 as practice grew from 250 to 1,500, against `realistic_0`'s 311: still falling. Stage N2 needed 8,000 practice pushes; Stage X learns from 8,000 with the delay.

## Stage X: the per-push choice learned with the delay (`delay_choice.py`), fixed before any outcome was seen

Written 2026-12-13, and committed before any Stage X seed was run.

1. **Setting.** Stage S's: the realistic H1, torque limits, the 20 ms actuation delay and Stage S's gyro threshold (0.744); the same eight responses.
2. **Practice.** 8,000 fresh pushes, seeds 888,000–895,999, forces drawn evenly from the H1's practice range as in Stage N; every response tried from each alarm state. The model (linear, net or net with strong decay) is chosen by five-fold cross-validated falls on practice as in Stage N, then Stage V's gate margin by Stage V's rule on practice alone.
3. **Test.** 2,048 fresh pushes at 1.5 m/s, seeds 896,000–898,047; every response from each alarm state.
4. **Success, fixed now.** The gated choice has fewer falls than `realistic_0`, exact two-sided McNemar p < 0.05. Reported, not part of success: the ungated choice against `realistic_0`, and the falls with hindsight.
5. **Known before the run.** The exploratory check above suggests the gain, if any, will be small. The choice is tested without Stage U's moves; combining them is untested. A timing check on throwaway seeds 901,600–901,602 (about 0.8 s per push) is not part of any result.
- **The slow falls after hand-back give warning in the lean the robot senses, not in its gyro.** On 800 throwaway pushes (seeds 902,000–902,799) with Stage N2's choice, 29 falls came after hand-back, a median 45 rows (0.9 s) later. Re-arming the gyro alarm after hand-back caught 1. The sensed lean (the gravity reading's tilt) passed the level quiet walks reach (third highest of 60) before all 29, 4–136 rows ahead. Running `realistic_0` once more when it did prevented 19 of the choice's falls and caused none (195 → 176); for `realistic_0` alone 7 and none (238 → 231). Tested in Stage Z.
- **The slippery floor is not a noticing failure but a missing remedy.** In Stage O2's practice, μ 0.35 raised unloaded falls from 18% to 65% under the best action, and no correction or response helped (best action the same with and without it). Unpushed, the G1 never fell on it (0 of 30 walks under each gain). 320 of its 975 unloaded falls came before the gyro alarm. On 154 throwaway slippery pushes (seeds 903,000–903,159) the best of 48 random recoveries from a wider knob box (slower clocks and softer gains allowed) fell 84 times against `realistic_0`'s 93, no more than picking the best of 48 gives by chance. No six-knob recovery fixes slipping.
- **A weak knee matters only under load, and making up its gain helps there.** In Stage O2's practice a weak knee did not change unloaded falls (42–43%) but raised loaded ones from 42% to 51–58%; the menu's knee corrections could not be combined with the load's `all_1.5`. On 300 throwaway loaded, weak-knee pushes (seeds 910,500–910,799), `all_1.5` with the weak knee's gain made up (×1.6) fell 56 times against 65.

## Stage Z: a second recovery when the robot still leans after hand-back (`second_recovery.py`), fixed before any outcome was seen

Written 2026-12-13, and committed before any Stage Z seed was run.

1. **Setting.** Stage N2's: realistic H1, no torque limits or delay, the sensor study's gyro threshold. The first recovery is Stage V's gated choice (Stage N2's selector refitted on its practice, margin 0.05).
2. **The second recovery.** Once the first recovery has let go fully (its hand-back row), the robot reads its lean, the tilt of its sensed gravity reading. The first time it passes a level, the robot runs `realistic_0` from there with its felt velocity, once; nothing else changes. The level is set by the sensor study's rule on 60 quiet walks, seeds 913,100–913,159: the value 3 of them pass.
3. **Test.** 2,048 fresh pushes at 1.5 m/s, seeds 911,000–913,047; from each alarm state, the gated choice and `realistic_0`, each with and without the second recovery.
4. **Verdicts, fixed now, Bonferroni α = 0.05/2.** The second recovery helps the gated choice if it has fewer falls with it, exact two-sided McNemar p < 0.025; and helps `realistic_0` alone by the same rule.
5. **Known before the run.** It can only change falls after hand-back; in the exploratory run these were 29 of 195 falls. A test checks that without a second recovery the code gives the first recovery's fall row exactly.

- **Most of the falls the learned moves cause are chaos, not harm.** On 800 throwaway pushes in Stage S's setting (seeds 909,500–910,299), running the knob response again with only the sensor-noise stream changed flipped 142 outcomes (81 one way, 61 the other); Stage U's moves flipped 132 (61 / 71). Against the knob response on the same noise, the moves prevented 162 and caused 43, fewer than noise alone flips one way. Pushes near the edge of a fall are decided by noise, so a caused count this size is mostly chance, and the net gain is the measure. The per-push choice's caused falls were different: the gate removed half of them on the same noise (Stage V).

- **The joint speed limits do not break the walker or the recoveries.** With each H1 leg motor limited by its torque-speed line (full torque at rest, no driving torque at its URDF speed: 23, 23, 23, 14 and 9 rad/s from hip to ankle) on top of the torque limits, 60 quiet walks (seeds 916,500–916,559) gave no falls and the same tracking error (0.191 m/s) as with torque limits alone. On 300 throwaway pushes (seeds 916,600–916,899), with each setting's own gyro threshold: do nothing 217 and 189, `realistic_0` 87 and 88, with Stage P's moves 43 and 46. The walker's own joint speeds above the ratings (Hardware check) are speeds the physics now refuses, and it walks anyway.

## Stage O3: the noticing learner given a remedy for a weak knee (`knee.py`), fixed before any outcome was seen

Written 2026-12-13, and committed before any Stage O3 seed was run.

1. **Setting.** Stage O2's: the G1 with a hidden 12 kg load or not, slippery floor or not, weak knee motor (gain 0.6) or not; the same reading after 1.5 s of walking and the same three responses.
2. **The new remedy.** Two corrections join Stage O2's five: every joint gain ×1.5 with the left knee's (or the right knee's) ×2.4, making up the weak motor on top of the load's correction. Each gets its own gyro threshold by Stage O's rule on the same quiet seeds (826,000–826,059). 21 actions in all.
3. **Practice.** Stage O2's 6,000 practice episodes, replayed: only the two new corrections are simulated, and the replay must reproduce each episode's Stage O2 reading exactly or the run stops. Both learners, Stage O2's 15 actions and the 21, are chosen and fitted by Stage O's method on this practice.
4. **Test.** 2,400 fresh episodes at 1.25 m/s, seeds 914,000–916,399, every action simulated.
5. **Success, fixed now.** The 21-action learner has fewer test falls than the 15-action learner, exact two-sided McNemar p < 0.05. Falls by hidden condition are reported.
6. **Known before the run.** Only about a sixth of episodes (loaded with a weak knee) can gain; on 300 throwaway such pushes the remedy cut falls from 65 to 56. The slippery floor stays without a remedy here. A replay check on three practice episodes ran before this commit.

## Stage Z results (`results/second-recovery.json`): fresh seeds, read once

Recorded 2026-12-13. The lean level from 60 quiet walks was 0.134 (3 of 60 passed it). All 2,048 test pushes alarmed.

| Falls of 2,048 fresh H1 pushes (1.5 m/s) | Without | With the second recovery | Prevented / caused, p |
|---|---:|---:|---|
| Stage V's gated choice | 506 (24.7%) | **475 (23.2%)** | 33 / 2, p 4 × 10⁻⁸ |
| `realistic_0` alone | 616 (30.1%) | 600 (29.3%) | 19 / 3, p 9 × 10⁻⁴ |

**Against what was set as success.** Both met. Watching its own lean after a recovery lets go, and recovering once more when it passes the quiet-walk level, removed most of the falls that came after hand-back, at almost no cost.

## Stage X results (`results/delay-choice.json`): fresh seeds, read once

Recorded 2026-12-13. Practice: 7,677 of 8,000 pushes alarmed. Cross-validated falls on practice: linear 2,796, network 2,762 (chosen), network with stronger decay 2,762; `realistic_0` alone 2,762. Margin chosen on practice: 0.11. All 2,048 test pushes alarmed.

| Falls of 2,048 fresh H1 pushes, torque limits and 20 ms delay | Falls | Against `realistic_0` |
|---|---:|---|
| `realistic_0` | 1,181 (57.7%) | |
| Choice learned with the delay, ungated | 1,179 | 11 prevented / 9 caused, p 0.82 |
| **Choice learned with the delay, gated** | **1,181** | 0 / 0 (switched on 4 pushes) |
| Hindsight (best response per push) | 846 | |

**Against what was set as success.** Not met: the gated choice tied `realistic_0`. What it did fix is the harm. Stage N2's choice, learned without the delay, caused 194 falls under it; learned with it, the choice causes 9 ungated and none gated.

**Why there was no gain.** Under the delay every other response on the menu falls far more than `realistic_0` (practice: 3,781–5,337 falls against 2,762), because all of them were found without the delay. Cross-validated, the learned choice matched `realistic_0` exactly, so it had nothing better to choose. The hindsight figure (846) comes from pushes on a knife-edge, where outcomes cannot be predicted from the alarm reading. As with the moves in Stage U, the remedy is to search for the responses themselves under the delay; that is untested.

## Stage Y: one network of moves for both settings (`mixed_moves.py`), fixed before any outcome was seen

Written 2026-12-13, and committed before any Stage Y seed was run. Stage U's moves, practised with the delay, help under it but less than Stage P's without it (469 against 325 falls); each network is best only where it practised.

1. **Training.** Stage P's recipe unchanged (as in Stage U), from scratch, on 800 fresh practice pushes, seeds 904,000–904,799, forces 1.0–1.6 m/s, taking the two settings in turn: even pushes in Stage R's (torque limits, no delay, threshold 0.434), odd pushes in Stage S's (torque limits, 20 ms delay, threshold 0.744). The validation pushes are mixed the same way.
2. **Tests.** 2,048 fresh pushes at 1.5 m/s in each setting: with the delay, seeds 905,000–907,047; without, seeds 907,100–909,147. On each, from the same alarm state: the knob response alone, with Stage P's moves, with Stage U's, and with Stage Y's.
3. **Success, fixed now, Bonferroni α = 0.05/2.** Stage Y has fewer falls than the knob response alone in both settings, exact two-sided McNemar p < 0.025 in each. Reported, not part of success: Stage Y against Stage U with the delay and against Stage P without it.
4. **Known before the run.** Half the practice in each setting means half as much as Stages P and U had in theirs. A check before this commit confirmed that practice in one setting is unchanged by the code that lets practice alternate.

## Stage O3 results (`results/knee.json`): fresh seeds, read once

Recorded 2026-12-13. The replay reproduced every one of Stage O2's 6,000 practice readings exactly. New thresholds: 1.378 (left knee made up) and 1.358 (right), 3 of 60 quiet walks each. Cross-validated practice falls: 15 actions 2,728, 21 actions 2,618 (both chose the network with stronger decay).

| Falls of 2,400 fresh G1 episodes (1.25 m/s) | |
|---|---:|
| Noticing learner, Stage O2's 15 actions | 1,121 (46.7%) |
| **Noticing learner with the weak-knee remedy, 21 actions** | **1,084 (45.2%)** |
| Prevented / caused, McNemar p | 115 / 78, p 0.009 |

**Against what was set as success.** Met. The gain is where the diagnosis put it: loaded episodes with a weak knee went from 436 to 394 falls (normal floor 153 → 135, slippery 283 → 259); loaded episodes without one from 178 to 183; unloaded episodes did not change (507 and 507). The robot now notices a weak knee under load from its own walking and makes up its gain. The slippery floor still has no remedy.

## Stage SL: do the H1 results survive its joint speed limits? (`limits.py --stage sl`), fixed before any outcome was seen

Written 2026-12-13, and committed before any Stage SL seed was run.

1. **Setting.** Stage R's (realistic H1, every leg actuator clamped to its URDF torque limit), and each leg motor on its torque-speed line: full torque at rest, falling in a straight line to no driving torque at its URDF speed limit (23, 23, 23, 14 and 9 rad/s from hip to ankle); braking torque stays at the torque limit. The gyro alarm is recalibrated by the sensor study's rule on 60 quiet walks, seeds 919,100–919,159.
2. **Nothing is retrained.** Stage N2's selector, refitted on its saved practice, and Stage P's network, as in Stage R.
3. **Test.** 2,048 fresh pushes at 1.5 m/s, seeds 917,000–919,047; all eight responses, and `realistic_0` with and without Stage P's network.
4. **Verdicts, fixed now, Bonferroni α = 0.05/2.** As Stage R: the selector has fewer falls than `realistic_0`, and the network has fewer falls than the knob response alone, each exact two-sided McNemar p < 0.025.
5. **Known before the run.** The exploratory check above (throwaway seeds) found no quiet falls and the same gains; a check before this commit reproduced its gyro threshold exactly (0.466) with the limit built into the walker. The walker's default is unchanged (golden master and fast tests).

## Stage SL results (`results/speed.json`): fresh seeds, read once

Recorded 2026-12-13. With the torque-speed lines the recalibrated gyro threshold was 0.441 (Stage R: 0.434), with 0 falls in the 60 quiet walks. All 2,048 test pushes alarmed. The knob response's falls agree between the two code paths on every push.

| Falls of 2,048 fresh H1 pushes (1.5 m/s), torque limits and torque-speed lines | |
|---|---:|
| Do nothing | 1,322 (64.6%) |
| Best single response `realistic_0` | 600 (29.3%) |
| **Learned per-push choice** (Stage N2's model, not retrained) | **520 (25.4%)**; 166 prevented / 86 caused, p 5 × 10⁻⁷ |
| **Knob response + learned joint moves** (Stage P's network, not retrained) | **342 (16.7%)**; 329 prevented / 71 caused, p 9 × 10⁻⁴¹ |

**Against what was set as success.** Both met at α = 0.025. The walker walks within its motors' speed limits, and both learned parts keep most of their gain (Stage R, torque limits alone: choice 25.1%, moves 13.9%). The moves lose a little: 16.7% against 13.9%.


## Stage SF: joint moves for a slippery floor (`slip_moves.py`), fixed before any outcome was seen

Written 2026-12-13, and committed before any Stage SF seed was run. Stage O2 found the slippery floor unhandled, and the diagnosis above found no six-knob recovery that helps on it.

1. **Setting.** The realistic G1 (training noise, estimated contact) on a floor of friction 0.35 throughout, Stage O2's slippery floor; no load, no weak knee, normal gains. The gyro alarm is calibrated by the sensor study's rule on 60 quiet walks on that floor, seeds 921,100–921,159.
2. **Training.** Stage P's recipe unchanged for the G1 (network on the leg joints' targets within ±0.25 rad for 1.5 s after the alarm, on top of `realistic_0`; evolution strategies, population 48, step 0.05, rate 0.03, 80 generations of 60 states from 600, 200 validation states, the best-validated mean kept), on 800 fresh practice pushes, seeds 920,000–920,799, forces 1.15–1.45 m/s.
3. **Test.** 1,024 fresh pushes at 1.25 m/s on the same floor, seeds 922,000–923,023; from each alarm state, the knob response alone and with the learned moves.
4. **Success, fixed now.** Fewer test falls with the moves, exact two-sided McNemar p < 0.05.
5. **Known before the run.** About a third of slippery-floor falls came before the gyro alarm in Stage O2; the moves cannot reach those. A smoke run on throwaway seeds 900,975–900,976 checked that a network with no output gives the knob response (about 0.9 s per push). Practice settings may now be given as a function that makes the walker; existing settings give unchanged practice scores (checked).

## Stage SF results (`results/slip-moves.json`): fresh seeds, read once

Recorded 2026-12-13. The gyro threshold on the slippery floor was 0.711, with 0 falls in the 60 quiet walks. Training kept generation 69 (validation 0.646 against 0.417 for the knob response alone). 1,019 of the 1,024 test pushes alarmed; the other 5 have no recovery to compare and are left out.

| Falls of 1,019 alarmed G1 pushes (1.25 m/s), floor friction 0.35 | |
|---|---:|
| Knob response alone (`realistic_0`) | 640 (62.8%) |
| **Knob response + joint moves learned on the slippery floor** | **467 (45.8%)** |
| Prevented / caused, McNemar p | 222 / 49, p 2 × 10⁻²⁷ |

**Against what was set as success.** Met. The slippery floor, which no six-knob recovery helped on, now has a remedy: joint moves practised on it cut falls by 17.0 points (95% interval 14.0 to 20.0). The moves were trained for this floor only; they are not yet part of the noticing learner, so the robot does not choose them by itself.

## Stage Y results (`results/mixed-moves.json`): fresh seeds, read once

Recorded 2026-12-13. Training kept generation 59 (validation 1.240 against 1.060 for the knob response alone). All 4,096 test pushes alarmed.

| Falls of 2,048 fresh H1 pushes, torque limits | With the 20 ms delay | Without delay |
|---|---:|---:|
| Knob response alone | 1,185 | 681 |
| + Stage P's moves (practised without delay) | 1,306 | **320** |
| + Stage U's moves (practised with it) | **913** | 465 |
| + **Stage Y's moves (practised in both, in turn)** | 977 | 359 |
| Stage Y against the knob response | 380 / 172, p 5 × 10⁻¹⁹ | 426 / 104, p 3 × 10⁻⁴⁷ |
| Stage Y against the specialist (U with delay, P without) | 211 / 275, p 0.004 | 115 / 154, p 0.02 |

**Against what was set as success.** Met in both settings. One network works with and without the delay. It comes close to the network practised only in that setting but falls slightly more (977 against 913 with the delay, 359 against 320 without), on half the practice in each.

## Stage T1: does the recipe work on a walker trained by other people with other tools? (`t1.py`), fixed before any outcome was seen

Written 2026-12-16, and committed before any Stage T1 seed was run. Every result so far is on two walkers from one training codebase (`unitree_rl_gym`: Isaac Gym, rsl_rl PPO, LSTM). Stage T1 asks whether Stage K's search, unchanged, finds a recovery for a walker from a different team, toolchain and robot.

1. **Walker.** MuJoCo Playground's Booster T1 joystick policy (google-deepmind/mujoco_playground at f94196458d, `rss2025/.../sim2sim/onnx/t1_policy.onnx`; meshes from mujoco_menagerie at 1b86ece576, the commit Playground pins). It was trained with Brax PPO in MJX, with pushes of 0.1–1.0 m/s every 5–10 s and its own sensor noise. It is an MLP with no memory, it reads its body velocity, and its gait phase runs at 1.5 Hz. It runs as its own sim2sim script runs it. Its position actuators are driven as torque motors with the same law, so the stiffness knob can scale them; a test checks this reproduces its walk to within 1 µm. The knobs act as on the G1 and H1: command, gait-clock pace (its phase), stiffness (its actuator gains and joint damping), hold, ease.
2. **Realistic sensing.** Its own training noise (uniform: joint angle 0.03, joint speed 1.5, gyro 0.2, gravity 0.05, body velocity 0.1) on everything it and the add-on read. The body velocity it reads is the noisy truth; a real T1 would estimate it, so this is one way the T1 setting is easier than the H1's. Foot contact from joint torque, fit to the simulator's contact on 50 quiet walks with exact sensing (seeds 1,000,000–1,000,049). Gyro alarm calibrated by the sensor study's rule, 3 of 60 quiet walks over it (seeds 1,000,100–1,000,159). Fallen: pelvis below 0.43 m (65% of its 0.666 m walking height, as for the G1 and H1) or tilt above 0.8 rad.
3. **Push strength.** 200 ms forces, as from Stage K on. Screen: 64 unaided pushes at each of 0.8, 1.0, 1.2, 1.4 and 1.6 (seeds 1,001,000–1,001,063). The test strength is the level whose falls are nearest 32 of 64 (ties: the lower). Practice pushes are drawn evenly within ±0.2 of it.
4. **Search.** Stage I's and Stage K's, unchanged: the six-knob box, 1,500 Thompson-sampling tries (every fifth to doing nothing), a 500-try confirmation, adopted if Fisher's exact p < 0.05. Three practices, seeds 1,010,000 + 2,000 n.
5. **Test.** 600 fresh pushes at the test strength, seeds 1,020,000–1,020,599. From the same alarm state: doing nothing and every adopted recovery.
6. **Success, fixed now.** At least one recovery is adopted, and every adopted recovery has fewer test falls than doing nothing, exact two-sided McNemar p < 0.05/k (k adopted). Otherwise the README says the recipe did not carry to this walker, and the cause is diagnosed on practice data only.
7. **Known before the run.** A smoke probe ran on throwaway seeds 0–19 (quiet: none fell; it walks at 0.666 m) and 1,000–1,159 (instant velocity kicks: 0, 10, 30 and 40 of 40 fell at 0.5, 1.0, 1.5 and 2.0 m/s). No Stage T1 seed was run. Joint moves (Stage P's recipe) on the T1 follow as Stage T1b, fixed after Stage T1 is read.

## Stage Q2: is the add-on better than retraining the walker with PPO? (`ppo.py`), fixed before any outcome was seen

Written 2026-12-16, and committed before any Stage Q2 seed was run. Stage Q's retraining rival used evolution strategies. The walker was trained with PPO (rsl_rl, with pushes up to 1.5 m/s), so the natural rival is more PPO.

1. **Unchanged from Stage Q's retraining rival.** The H1's actor layers (2,410 numbers) start from the shipped weights; the LSTM stays frozen. Whole realistic episodes, the knob response at the gyro alarm (the original threshold in training), Stage P's 800 practice pushes (600 to train, 200 to validate), and Stage Q's score. Budget: 230,400 whole episodes.
2. **PPO.** A Gaussian policy around the actor's output, its log standard deviation learned, starting at 0.12 in action units (0.03 rad of joint-target noise, Stage Q's exploration). A critic (65 → 64 → 64 → 1, tanh) reads the memory's output and the time. The score is paid row by row (0.5/500 per row upright, 1 more if the run ends upright), so a return is Stage Q's score. GAE with γ = 1 and λ = 0.95, clip 0.2, 5 epochs of minibatches of 8,192 rows, Adam (actor 3 × 10⁻⁴, critic 10⁻³). 160 iterations of 1,440 episodes. Every 20 iterations the deterministic actor is scored on the 200 validation pushes; the best, the shipped weights included, is kept.
3. **Test.** 1,024 fresh H1 pushes at 1.5 m/s, seeds 1,030,000–1,031,023, realistic sensing. Arms: the knob response alone; with Stage P's learned moves; the PPO-retrained walker and Stage Q's ES-retrained walker, each with the knob response at its own alarm, recalibrated on Stage Q's 60 quiet walks. Quiet walking (falls, tracking error) is measured on those walks.
4. **Verdict, fixed now.** Learned moves against the PPO-retrained walker, exact two-sided McNemar at α = 0.05: "add-on better", "PPO better" or "neither". The README reports it and the quiet-walk tracking error of each, whatever it is.
5. **Known before the run.** A smoke run on practice pushes 200–203 (practice, not test seeds) checked that the row-by-row return equals Stage Q's score exactly. About 4–5 hours on 10 laptop CPU processes.

## Stage Q2 results (`results/ppo.json`): fresh seeds, read once

Recorded 2026-12-17. **Verdict, by the rule fixed in advance: neither** (learned moves against the PPO-retrained walker, exact McNemar p = 0.0502). Read plainly, PPO retraining fell less often than the add-on, and the margin sits on the edge of the threshold.

| Falls of 1,024 fresh 1.5 m/s H1 pushes | Falls | Quiet-walk tracking error | Gyro threshold |
|---|---:|---:|---:|
| Knob response alone (shipped walker) | 318 (31.1%) | 0.182 m/s | 0.437 |
| + learned moves (the add-on) | 169 (16.5%) | 0.182 m/s | 0.437 |
| PPO-retrained walker + knob response | **140 (13.7%)** | 0.194 m/s | 0.521 |
| ES-retrained walker (Stage Q) + knob response | 160 (15.6%) | 0.400 m/s | 0.893 |

Moves against PPO: 88 prevented / 117 caused, +2.8 points (bootstrap 95% interval 0.2 to 5.6, which just excludes zero while the exact test just misses 0.05). Moves against ES: 117 / 126, p 0.61, the Stage Q tie again. Against the knob response the moves cut falls by 14.6 points (174 / 25, p 1 × 10⁻²⁸). No retrained walker fell in its 60 quiet walks.

PPO's validation score rose at every check, from the shipped weights' 1.214 to 1.378 at the last iteration (159), so it had not converged: with more budget it would likely do better still. Why it beat Stage Q's rival: PPO credits each row of each episode, using the walker's own training algorithm, while evolution strategies score whole episodes; and it held quiet walking close to the shipped walker (tracking +7%, against ES's +120%).

What this changes. Stage Q's reading, "the add-on matches retraining without its cost to normal walking", held only against the weaker rival. Against PPO with the same budget the add-on is not better on falls, and the cost to normal walking is small. The add-on's remaining case: it needs only the exported network (no training environment, reward or gradients, as on the Playground walkers of Stages T1–T4), and it cannot change normal walking at all. Whether the two combine (the moves learned on top of the PPO-retrained walker) is untested.

## Stages T2 and T3: the same on two more Playground walkers (`playground.py pg_g1`, `playground.py bh`), fixed before any outcome was seen

Written 2026-12-16 before any Stage T1 test seed was read, and committed before any Stage T2 or T3 seed was run. `t1.py` becomes `playground.py`, one walker class for the three Playground robots; a check found the T1's IMU site frame equal to its body frame in every bit, so the T1's runs are unchanged by it.

1. **Walkers.** MuJoCo Playground's joystick policies for the Unitree G1 (T2: 29 joints, arms and waist included, trained with pushes up to 2.0 m/s; a different walker from `unitree_rl_gym`'s G1) and the Berkeley Humanoid (T3: 12 joints, 16 kg, trained with pushes up to 2.0 m/s and per-joint angle noise 0.03–0.08 rad). Each runs as its sim2sim script runs it (reset keyframe, default pose, action scale 0.5, its own velocity and gyro sensors and IMU site). Falls: below 65% of the walking height measured on 20 throwaway quiet walks (G1 0.737 m, BH 0.530 m) or tilt above 0.8 rad.
2. **Everything else is Stage T1's**: realistic sensing at each walker's training noise, contact fit (50 quiet walks), gyro alarm (3 of 60), the screen rule (falls nearest 32 of 64), practice within ±0.2 of the test strength, three practices of Stage K's search, 600 fresh test pushes, and the success rule (every adopted recovery beats doing nothing, McNemar p < 0.05/k).
3. **Seeds.** G1 from 1,100,000 and BH from 1,200,000, laid out as the T1's (fit +0, calibration +100, screen +1,000, practice +10,000 + 2,000 n, test +20,000). The screen covers 0.8, 1.2, … 3.2 for both, since throwaway kicks of 2.0 m/s felled only 12 of 20 G1 runs and 1 of 20 BH runs.
4. **Known before the run.** Throwaway probes (seeds 0–19 quiet, 1,000–1,019 kicked) found no quiet falls on either.

## Stage T1 results (`results/t1.json`): fresh seeds, read once

Recorded 2026-12-16. Contact from the two ankle-roll torques had a balanced accuracy of 0.754 (the H1's: 0.974). The gyro threshold was 0.624, crossed by 3 of 60 quiet walks. The screen felled 41, 58, 64, 64 and 64 of 64 pushes at 0.8, 1.0, 1.2, 1.4 and 1.6, so the test strength was 0.8. All three practices adopted a recovery (Fisher p 6 × 10⁻⁶, 2 × 10⁻⁹, 2 × 10⁻⁸). 596 of the 600 test pushes alarmed; the 4 that did not count the same in every arm.

| Falls of 600 fresh Booster T1 pushes (0.8) | | Prevented / caused | McNemar p |
|---|---:|---:|---:|
| Do nothing | 380 (63.3%) | | |
| Recovery `t1_0` | **194 (32.3%)** | 190 / 4 | 5 × 10⁻⁵¹ |
| Recovery `t1_1` | 220 (36.7%) | 169 / 9 | 2 × 10⁻³⁹ |
| Recovery `t1_2` | 195 (32.5%) | 194 / 9 | 2 × 10⁻⁴⁶ |

**Against what was set as success.** Met. Stage K's search, unchanged, halved the falls of a walker trained by another team with another toolchain (Brax PPO in MJX, a memoryless MLP): 31.0 points fewer for `t1_0` (95% interval 27.0 to 34.7). All three recoveries turn the stiffness up (1.7 to 2.0 times) and hold it 1 to 2.6 s.

**What the screen showed.** The T1 fell at far weaker pushes than its training (instant kicks up to 1.0 m/s) suggests. Throwaway probes (seeds 3,000–3,039) found why: the force acts on the root body, which on the T1 is its trunk, not a pelvis. An instant 1.0 m/s kick felled 6 of 40, the 200 ms force of strength 1.0 felled 37 of 40, and sensor noise made no difference (5 and 38 of 40 with it). This is the protocol as fixed, not a change to it, but the T1's strengths are not comparable with the G1's and H1's.

## Stage T1b: Stage P's learned joint moves on the Booster T1 (`new_moves.py t1`), fixed before any outcome was seen

Written 2026-12-16 after Stage T1 was read, and committed before any Stage T1b seed was run. Stage T1 showed the six-knob search carries to a walker from another team. The paper's main result is the learned joint moves (Stage P), so far only on `unitree_rl_gym` walkers. Stage T1b runs Stage P's recipe, unchanged, on the T1.

1. **Unchanged from Stage P.** A 16-unit network reads the T1's noisy sensors for 1.5 s after the gyro alarm and adds offsets of at most ±0.25 rad to every joint target (all 23 of the T1's: it has no separate leg list, and its walker sets every joint). It starts at zero and is trained by Stage P's evolution strategies, budget and validation rule: 800 practice pushes (600 to train, 200 to validate), the mean kept when it scores best on validation.
2. **T1 settings.** Realistic sensing, contact estimate and gyro threshold from Stage T1 (`results/t1.json`). The base is the six-knob recovery `t1_0`, the one with the fewest Stage T1 test falls (194 of 600). Practice pushes are drawn evenly from 0.6 to 1.0 (Stage T1's practice range), seeds 1,040,000–1,040,799.
3. **Test.** 512 fresh pushes at Stage T1's test strength (0.8), seeds 1,050,000–1,050,511. From each alarm state: the knob response alone and the knob response with the learned moves.
4. **Success, fixed now** (Stage P's rule). Fewer falls with the moves than with the knob response alone, exact two-sided McNemar p < 0.05. Otherwise the README says the moves did not carry to the T1, and the cause is diagnosed on practice data only.
5. **Known before the run.** A smoke check on throwaway seed 1,049,000 ran the zero network (1,335 numbers) and found the knob response unchanged by it. No T1b seed was run.

## Stage T1b results (`results/new-moves.json`): fresh seeds, read once

Recorded 2026-12-16. Met. Training kept the mean network of generation 69 (validation 1.112 against the knob response's 1.012). 509 of 512 test pushes alarmed; the rest count the same in both arms.

| Falls of 512 fresh 0.8 pushes | Booster T1 |
|---|---:|
| Knob response `t1_0` | 178 (34.8%) |
| + learned moves | **143 (27.9%)**, 36 prevented / 1 caused, p 6 × 10⁻¹⁰ |

The drop is 6.9 points (95% interval 4.5 to 9.2). Stage P's recipe, unchanged, carries to a walker from another team and toolchain. The gain is smaller than on the H1 (15.6 points), from a lower starting rate.

## Stages T2 and T3 results (`results/pg_g1.json`, `results/bh.json`): fresh seeds, read once

Recorded 2026-12-16. Calibration: contact from the knee torques on the G1 (balanced accuracy 0.818) and the ankle-pitch torques on the BH (0.834); gyro thresholds 1.58 and 0.61, each crossed by 3 of 60 quiet walks. Screen, falls of 64 at 0.8, 1.2, … 3.2: G1 3, 22, 33, 51, 60, 63, 64 (test strength 1.6); BH 11, 52, 64, 64, 64, 64, 64 (test strength 1.2, by 1 fall over 0.8: |52 − 32| = 20 against |11 − 32| = 21). All six practices adopted a recovery (G1 Fisher p 2 × 10⁻⁵, 2 × 10⁻⁵, 6 × 10⁻¹⁰; BH 3 × 10⁻³, 2 × 10⁻⁷, 6 × 10⁻⁸). 516 of the G1's and 598 of the BH's 600 test pushes alarmed; the rest count the same in every arm.

| Falls of 600 fresh pushes | Playground G1 (1.6) | Berkeley Humanoid (1.2) |
|---|---:|---:|
| Do nothing | 280 (46.7%) | 519 (86.5%) |
| Recovery 0 | 161, 125 / 6, p 5 × 10⁻³⁰ | 467, 57 / 5, p 3 × 10⁻¹² |
| Recovery 1 | 172, 114 / 6, p 6 × 10⁻²⁷ | **430**, 93 / 4, p 5 × 10⁻²³ |
| Recovery 2 | **158**, 129 / 7, p 4 × 10⁻³⁰ | 434, 86 / 1, p 1 × 10⁻²⁴ |

(prevented / caused, exact McNemar p; α = 0.05/3)

**Against what was set as success.** Both met. Stage K's search, unchanged, now carries to three walkers from MuJoCo Playground on three different robots. On the G1 the best recovery cut falls by 20.3 points (95% interval 17.0 to 23.8). On the BH the gain is smaller, 14.8 points (12.0 to 17.8), at a push that fells 86.5% of unaided runs: the screen's coarse grid (steps of 0.4) put the test strength far above the intended 50%, which was the rule as fixed, so it is reported as it is. As on the T1, every adopted recovery runs the gait clock faster (1.1 to 2.3 times) and stiffens the joints (1.3 to 1.9 times).

## Stage O4: the noticing learner given the slippery floor's joint moves (`notice_moves.py`), fixed before any outcome was seen

Written 2026-12-16, and committed before any Stage O4 seed was run. Stage O3 left the slippery floor as the noticing learner's largest loss: 805 of its 1,084 test falls came on slippery-floor episodes, and none of its gain corrections helps there. Stage SF then found a remedy for the floor, joint moves practised on it (640 → 467 falls of 1,019), but the learner cannot yet choose them. Stage O4 puts them on its menu.

1. **Menu.** Stage O3's 21 actions (7 gain corrections × 3 responses) plus 7 new ones: each gain correction, then the knob response `realistic_0` with Stage SF's learned moves (`results/slip-moves.json`, unchanged) for 1.5 s after the alarm.
2. **Practice.** Stage O2's 6,000 practice episodes, which replay exactly from their seeds, with Stage O3's added outcomes; only the 7 new actions are simulated. Each correction keeps the gyro threshold it was calibrated with in Stages O2 and O3.
3. **Learner.** Stage O's method, unchanged: the model chosen by cross-validated falls, refitted on all practice, once on Stage O3's 21 actions and once on all 28.
4. **Test.** 2,400 fresh G1 episodes, seeds 960,000–962,399, hidden load, floor and weak motor drawn as in Stage O2, push strength 1.25. Every action is simulated from the same states.
5. **Success, fixed now.** The 28-action learner has fewer falls than the 21-action learner, exact two-sided McNemar p < 0.05. Falls are also reported by hidden condition; the gain is expected on slippery-floor episodes.
6. **Known before the run.** A smoke check replayed Stage O2's first practice episode with the new code: its reading and all 21 of its Stage O2 and O3 outcomes were reproduced exactly; the 7 new actions ran on it and on throwaway seed 959,999. No Stage O4 test seed was run.

## Stage O4 results (`results/notice-moves.json`): fresh seeds, read once

Recorded 2026-12-16. Met, by a small margin. Cross-validated practice falls of 6,000: with 21 actions, best single 2,879, learner 2,618; with 28 actions, best single 2,886, learner 2,486.

| Falls of 2,400 fresh G1 episodes | |
|---|---:|
| Learner, Stage O3's 21 actions | 1,030 (42.9%) |
| Learner, + the floor's moves (28 actions) | **984 (41.0%)**, 158 / 112, p 0.006 |

The drop is 1.9 points (95% interval 0.6 to 3.3). As expected, it comes from slippery-floor episodes without the load (388 → 340 over the three knee conditions); on the dry floor (280 → 277) and on the loaded slippery floor (362 → 367) the two learners are level, although the learner chose the moves on 1,775 of 2,400 episodes. The moves were practised without the load and do not help with it, so the learner's remaining loss is the loaded slippery floor.

## Stage T3b: the Berkeley Humanoid on a finer screen (`playground.py bh2`), fixed before any outcome was seen

Written 2026-12-16 after Stage T3 was read, and committed before any Stage T3b seed was run. Stage T3's screen stepped by 0.4, so its test strength (1.2) felled 86.5% of unaided pushes, far from the intended half; at such a push most falls may be past saving. Stage T3b repeats Stage T3 exactly, except that the screen covers 0.8, 0.9, 1.0, 1.1 and 1.2 (between Stage T3's 11 and 52 falls of 64) and every seed is fresh: from 1,300,000, laid out as Stage T3's. Contact fit and gyro calibration are redone on its own seeds. Success is Stage T3's rule. Future walkers are screened in steps of 0.1 around the half-fall point.

## Stage T3b results (`results/bh2.json`): fresh seeds, read once

Recorded 2026-12-16. Met. Contact from the ankle-pitch torques (balanced accuracy 0.817); gyro threshold 0.600, crossed by 3 of 60 quiet walks. Screen, falls of 64 at 0.8, 0.9, 1.0, 1.1, 1.2: 9, 26, 32, 44, 50, so the test strength is 1.0. All three practices adopted a recovery (Fisher p 9 × 10⁻⁵, 9 × 10⁻⁶, 5 × 10⁻⁵). 593 of 600 test pushes alarmed.

| Falls of 600 fresh 1.0 pushes | Berkeley Humanoid |
|---|---:|
| Do nothing | 347 (57.8%) |
| Recovery 0 | 202, 157 / 12, p 2 × 10⁻³³ |
| Recovery 1 | **192 (32.0%)**, 164 / 9, p 5 × 10⁻³⁸ |
| Recovery 2 | 196, 165 / 14, p 7 × 10⁻³⁴ |

(prevented / caused, exact McNemar p; α = 0.05/3)

Stage T3's small gain (86.5% to 71.7%) came from the too-hard push, as diagnosed: at a push near the half-fall point the same search cuts falls by 26 points, in line with the T1 (31) and the Playground G1 (20).

## Stage DV: hidden damage, danger against visibility (`hidden_damage.py`), fixed before any outcome was seen

Written 2026-12-16, and committed before any Stage DV seed was run. A pilot for the question of whether a robot can tell what changed in its body. Stage O3 hid a knee at 60% strength: the noticing learner could not see it in walking, but without a load it barely raised push falls either. A change that is invisible and harmless does not matter. Stage DV asks whether there is damage that is **dangerous but invisible**: push falls rise while ordinary walking still looks normal.

1. **Robots and damage.** The realistic G1 and H1 (training noise, estimated contact, the sensor study's gyro alarm, calibrated healthy and not recalibrated). One hidden change at a time, in the left knee (actuator 3 on both): **weakness**, the motor's torque scaled to 0.8, 0.6, 0.5, 0.4, 0.3 and 0.2 of normal; and **friction**, Coulomb friction added to the joint at 0.25, 0.5, 1 and 2 times the knee's mean torque in quiet walking (measured on throwaway seeds 0–4: G1 8.7 N·m, H1 29.0 N·m), like a gearbox losing its oil. Ten damaged levels per robot, each compared with the healthy robot.
2. **Visibility.** 60 quiet 10 s walks per level, seeds 970,000–970,059, compared with 60 healthy reference walks on other seeds (970,100–970,159), as a robot compares today's walks with earlier, different ones. Three monitors, from the least to the most informed: **owner**, falls in quiet walking (Fisher's exact test); **behaviour**, mean velocity tracking error per walk (Mann–Whitney U); **joint**, each joint's mean gap between its target and its noisy measured angle per walk (Mann–Whitney U per joint, Bonferroni over the joints). Tracking and gaps use the upright walks; a level with fewer than 10 is visible. A level is visible to a monitor if it differs from the reference at p < 0.05/10. The healthy level gets the same verdict, as a false-alarm check.
3. **Danger.** A screen sets each robot's push strength: 64 healthy unaided pushes at 1.0, 1.25 and 1.5 (seeds 971,000–971,063), the level whose falls are nearest 32 of 64 (ties: the lower). Then 512 pushes per level at that strength, seeds 972,000–972,511, the same seeds at every level. From each push: the walker alone, and the walker with the knob response `realistic_0` at the healthy gyro alarm. A level is dangerous if the walker alone falls more often than healthy, exact McNemar p < 0.05/10. The knob arm is reported as secondary.
4. **Verdict, fixed now.** For each robot and monitor: the levels that are dangerous but not visible. If such a window exists for the joint monitor, the hypothesis holds in its strongest form (dangerous damage hidden even from joint-level data); if only for the owner or behaviour monitors, ordinary walking hides it but joint data reveal it; if no window exists for any monitor, the hypothesis fails here, and the larger diagnosis study is not run on it.
5. **Known before the run.** The knee torque probe above, and a smoke check on throwaway seeds 0–11 and 100–111. It first compared damaged and healthy walks on the same seeds; that pairing detected a 0.8 knee from 12 walks (p 0.002), which no real robot could, since it never walks the same walk twice, so the comparison was changed to the unpaired one above before this entry was committed. Unpaired, 12 healthy walks showed nothing against 12 reference walks, and a 0.8 knee pointed to the left knee joint (p 0.14). No Stage DV seed was run.

## Stage DV results (`results/hidden-damage.json`): fresh seeds, read once

Recorded 2026-12-16. Screen: G1 6, 27, 42 of 64 at 1.0, 1.25, 1.5; H1 19, 35, 44; both tested at 1.25. Healthy push falls of 512: G1 217 alone (59 with the knob response), H1 276 (107). The healthy false-alarm check passed: no monitor flagged the healthy level on either robot.

| Left knee | G1 push falls, alone (knob) | G1 seen by owner / behaviour / joint | H1 push falls, alone (knob) | H1 seen by owner / behaviour / joint |
|---|---:|---|---:|---|
| Healthy | 217 (59) | – / – / – | 276 (107) | – / – / – |
| Strength 0.8 | 230 (55) | – / – / yes | 253 (89) | – / yes / yes |
| Strength 0.6 | **283** (62) | – / yes / yes | **504** (488) | yes / yes / yes |
| Strength 0.5 | **349** (158) | – / yes / yes | **512** (512) | yes / yes / yes |
| Strength 0.4 | **486** (423) | yes / yes / yes | **512** | yes |
| Strength 0.3, 0.2 | **512** (512) | yes / yes / yes | **512** | yes |
| Friction 0.25 | 227 (58) | – / – / – | 284 (114) | – / yes / – |
| Friction 0.5 | 231 (57) | – / – / yes | 291 (127) | – / yes / yes |
| Friction 1 | 232 (62) | – / – / yes | **326** (165) | – / yes / yes |
| Friction 2 | **283** (80) | – / yes / yes | **369** (232) | – / yes / yes |

Bold: dangerous (more unaided falls than healthy, exact McNemar p < 0.005). "Yes": differs from the 60 healthy reference walks at p < 0.005; with fewer than 10 upright walks a level counts as visible.

**Verdict, by the rule fixed in advance: ordinary walking hides dangerous damage, the robot's own data reveal it.** Five levels are dangerous yet never felled the robot in 60 quiet walks, so an owner watching it walk would not know: the G1 knee at 0.6 and 0.5 strength and at friction 2, and the H1 knee at friction 1 and 2. G1 at 0.6 raises push falls by 30% (217 to 283), H1 at friction 2 by 34% (276 to 369). No dangerous level was hidden from the behaviour or joint monitors: velocity tracking and the target-to-angle gaps flagged all of them, and flagged several harmless levels too, before they became dangerous. Of the 11 levels the joint monitor flagged from upright walks, its most changed joint was the left knee in 9 (G1 strength 0.6 and 0.4 pointed elsewhere). The hypothesis in its strongest form, damage hidden even from joint data, fails here. With 60 walks of 10 s, detection is easy; the open questions are how few walks are enough, whether the kind of damage (weakness or friction) can be told apart, and whether the recovery can be adapted to it. The knob response hides some of the danger on its own: G1 at 0.6 strength falls 62 times with it, against 59 healthy.

## Stage T4: Stage P's learned joint moves on the Playground G1 and the Berkeley Humanoid (`new_moves.py pg_g1`, `new_moves.py bh2`), fixed before any outcome was seen

Written 2026-12-16 after Stages T1b and T3b were read, and committed before any Stage T4 seed was run. Stage T1b showed the learned moves carry to one walker from another team. Stage T4 runs Stage T1b's recipe, unchanged, on the other two.

1. **Unchanged from Stage T1b.** The same network, evolution strategies, budget and validation rule; offsets on every joint target the walker sets (29 on the G1, 12 on the BH).
2. **Settings.** Realistic sensing, contact estimate and gyro threshold from `results/pg_g1.json` and `results/bh2.json` (the BH from Stage T3b, whose test strength is near the half-fall point). The base is each walker's six-knob recovery with the fewest test falls: `pg_g1_2` (158 of 600) and `bh2_1` (192 of 600). Practice pushes are drawn evenly within 0.2 of the test strength, as Stage T1b's: 1.4–1.8 on the G1, seeds 1,140,000–1,140,799; 0.8–1.2 on the BH, seeds 1,340,000–1,340,799.
3. **Test.** 512 fresh pushes at each walker's test strength (G1 1.6, BH 1.0), seeds 1,150,000–1,150,511 and 1,350,000–1,350,511. From each alarm state: the knob response alone and with the learned moves.
4. **Success, fixed now**, for each walker separately (Stage P's rule). Fewer falls with the moves than with the knob response alone, exact two-sided McNemar p < 0.05. A walker that fails is reported as such, and the cause is diagnosed on practice data only.
5. **Known before the run.** A smoke check ran the zero network (1,629 numbers on the G1, 796 on the BH) on throwaway seeds 1,149,000 and 1,349,000 and found the knob response unchanged by it. No Stage T4 seed was run.

## Stage T4 results (`results/new-moves.json`): fresh seeds, read once

Recorded 2026-12-17. Met on both walkers. Training kept generation 49 on the G1 (validation 1.126 against the knob response's 0.997) and generation 59 on the BH (1.231 against 0.985).

| Falls of 512 fresh pushes | Playground G1 (1.6) | Berkeley Humanoid (1.0) |
|---|---:|---:|
| Knob response (`pg_g1_2`, `bh2_1`) | 156 | 171 |
| + learned moves | **122**, 35 / 1, p 1 × 10⁻⁹ | **88**, 92 / 9, p 2 × 10⁻¹⁸ |

439 of the G1's and 507 of the BH's pushes alarmed. Drops of 7.7 points (95% interval 5.2 to 10.3) and 16.4 (12.6 to 20.1). With Stage T1b, Stage P's recipe, unchanged, cut falls on all three walkers from another team and toolchain.

## Stage Q2 follow-up (exploratory, not pre-registered): is PPO really better than the add-on?

Recorded 2026-12-17. Run after Stage Q2 was read, to find why PPO won; it does not change Stage Q2's verdict. The same three arms as Stage Q2 (knob response on the shipped walker, + Stage P's moves, the PPO-retrained walker), on three sets of 400 pushes:

| 400 pushes | Knob | + moves | PPO-retrained | moves-only / PPO-only falls |
|---|---:|---:|---:|---|
| Stage P's own practice pushes (both learned from them), 1.0–1.6 | 87 | **30** | 43 | 22 / 35 |
| Fresh, drawn as practice, seeds 1,080,000–1,080,399 | 93 | **45** | 51 | 29 / 35, p 0.53 |
| Fresh, 1.5 m/s as in Stage Q2, seeds 1,090,000–1,090,399 | 109 | **58** | 63 | 36 / 41, p 0.65 |

1. **The moves overfit their practice somewhat.** Their falls rise by half from practice to fresh pushes drawn the same way (30 → 45), PPO's by a fifth (43 → 51). Stage P's evolution strategies replay the same 800 alarm states, sensor noise included, at every generation, while PPO's sampled actions make every practice episode different.
2. **But overfitting does not explain Stage Q2.** On both fresh sets the add-on fell slightly less than PPO, neither difference near significance. Pooled over all fresh 1.5 m/s pushes (Stage Q2 and this set, 1,424), the add-on fell 227 times and PPO 203. The honest reading: the two are about equal on push falls, PPO perhaps slightly ahead, and Stage Q2's p = 0.050 is the edge of a small difference.
3. **Not the cause:** the moves' 1.5 s limit (25 of the moves' 30 practice falls come inside it) and the alarm time (the same in pushes either one alone saves).

## Stage Q3: the learned moves on top of the PPO-retrained walker (`ppo_moves.py`), fixed before any outcome was seen

Written 2026-12-17 after Stage Q2 was read, and committed before any Stage Q3 seed was run. Stage Q2 found PPO retraining of the H1 at least as good as the add-on on push falls (140 vs 169 of 1,024). If the add-on still helps on top of the retrained walker, the two combine: retrain if you can, then add the moves.

1. **Walker.** Stage Q2's PPO-retrained H1 (`results/ppo.json`, the kept delta), with realistic sensing and the gyro threshold its own quiet walks gave in Stage Q2 (0.521). The knob response `realistic_0` at its alarm.
2. **Moves.** Stage P's recipe, unchanged (network, evolution strategies, budget, validation rule), learned on this walker from 800 fresh practice pushes, seeds 1,060,000–1,060,799, forces drawn as Stage P's (1.0–1.6).
3. **Test.** 1,024 fresh pushes at 1.5 m/s, seeds 1,070,000–1,071,023. From each alarm state: the knob response alone, with Stage P's moves (learned on the shipped walker, unchanged), and with Stage Q3's moves.
4. **Success, fixed now.** Fewer falls with Stage Q3's moves than with the knob response alone on the retrained walker, exact two-sided McNemar p < 0.05. Stage Q3's moves against Stage P's are reported as secondary.
5. **Known before the run.** A smoke check on throwaway seeds 1,069,990–1,069,999: the new code's knob arm on the retrained walker gave Stage Q2's outcome on all 10, and zero networks left it unchanged. No Stage Q3 seed was run. Runs after Stage T4.

## Stage Q3 results (`results/ppo-moves.json`): fresh seeds, read once

Recorded 2026-12-17. **Met.** On the PPO-retrained H1, Stage Q3's moves cut falls from 145 to 108 of 1,024 fresh pushes (56 prevented / 19 caused, 3.6 points, 95% interval 2.1 to 5.3, exact McNemar p 2 × 10⁻⁵). All 1,024 pushes alarmed.

| Falls of 1,024 fresh 1.5 m/s pushes, PPO-retrained H1 | Falls | Against the knob response |
|---|---:|---|
| Knob response alone | 145 (14.2%) | |
| + Stage P's moves (learned on the shipped walker, unchanged) | 115 (11.2%) | 64 / 34, p 0.003 (exploratory) |
| + Stage Q3's moves (learned on this walker) | **108 (10.5%)** | 56 / 19, p 2 × 10⁻⁵ |

Secondary, Stage Q3's moves against Stage P's: 40 / 33, 0.7 points (−1.0 to 2.2), p 0.48, no detectable difference. Training kept generation 29 (validation 1.361 against the knob response's 1.341; on the shipped walker Stage P went from 1.175 to 1.364): the retrained walker survives most practice pushes already, so validation had little room, yet the fresh 1.5 m/s test shows a clear gain. The knob arm's 145 here matches Stage Q2's 140 for the same walker on other fresh pushes.

What this changes. Retraining and the add-on combine: on top of PPO retraining the moves still cut a quarter of the falls. The moves learned on the shipped walker carry, unchanged, to the retrained one, and relearning them added nothing detectable. One retrained walker, one robot.

## Stage CF: how much of a push's outcome is decided at the alarm? (`coin_flip.py`), fixed before any outcome was seen

Written 2026-12-18, and committed before any Stage CF seed was run. Earlier stages found that about 1 push in 6 flips its outcome when only the sensor-noise stream changes (exploratory, 800 throwaway pushes at 1.5 m/s), that hindsight per-push choices promised far more than any learned choice reached (Stages C, X), and that harm could not be predicted (uplift gate, AUROC 0.35). Every one of those tests was run at a push strength chosen to fell about half the robots, where coin flips should be most common. Stage CF asks whether they are real away from that point, where they come from, and how much of the hindsight headroom is luck.

1. **Robots and responses.** The realistic H1 and G1 (training noise, estimated contact, the sensor study's gyro alarm). Responses from each alarm state: doing nothing, the knob response `realistic_0`, and on the H1 also Stage P's learned moves.
2. **Pushes.** 200 fresh 200 ms pushes at each of 1.0, 1.25, 1.5, 1.75 and 2.0 per robot; seeds H1 2,000,000 + 1,000 i, G1 2,010,000 + 1,000 i (i = 0–4), 200 each.
3. **Replays.** From each alarm state, every response is replayed K = 20 times, replay k with its sensor noise from the alarm on drawn from stream (seed, 2, k), the same stream for every response in replay k (**noise**). The knob response is also replayed 20 times with the sensors exact and the pelvis velocity nudged by 10⁻⁴ m/s in a direction drawn from stream (seed, 3, k) (**physics**): a difference no sensor can read.
4. **Measures**, per robot, strength and response, over alarmed pushes: fall rate; **coin-flip share**, the share of pushes whose replays fall 2–18 times of 20 (fall chance 0.1–0.9); **flip chance**, the chance two independent replays disagree, 2p(1−p)·K/(K−1) averaged; **irreducible share**, half the flip chance over P̄(1−P̄). 95% intervals by bootstrap over pushes (2,000 draws, generator seed 0).
5. **Headroom** (noise replays, all responses of the robot): falls per push for the best single response; for the **true per-push choice**, the response with the fewest falls on replays 1–10 scored on replays 11–20, and the reverse, averaged; and **hindsight**, whether every response fell in the same replay, averaged over replays, which is how earlier stages reported their oracle. **Luck share** = (true per-push − hindsight) / (best single − hindsight), with a bootstrap interval.
6. **Verdicts, fixed now.** **CF1** (per robot): at every strength where the knob response falls on 10–90% of pushes, the coin-flip share's lower 95% bound exceeds 0.10. If not, the README says coin flips are common only near the half-fall point. **CF2:** at the H1's test strength (1.5) the luck share's lower 95% bound exceeds 0.5: most of the hindsight headroom earlier stages reported is luck. **CF3** (H1, 1.5): with exact sensors, the nudged replays' coin-flip share is at least half the noise replays', and its lower bound exceeds 0.05: the coin flips come from the walking itself, not only from the sensors.
7. **Known before the run.** Throwaway seeds 900,500–900,516 checked that a replay with a given stream repeats exactly, that the unmodified state still repeats, and that the measures compute. Turning the sensor noise off for physics replays also changes what the walker reads, so physics fall rates are not comparable with noisy ones; only the coin-flip shares are compared. With K = 20, a push with a true fall chance just outside 0.1–0.9 can land inside by chance; the share is a measure at K = 20.

## Stage RT: do learned joint moves belong to the body or to the walker? (`reflex_transfer.py`), fixed before any outcome was seen

Written 2026-12-18, and committed before any Stage RT seed was run. Stage Q3 found that Stage P's moves, learned on the shipped H1 walker, also helped the PPO-retrained walker (145 → 115, exploratory). That walker differs little from the shipped one (quiet-walk tracking +7%). The ES-retrained walker of Stage Q differs much more (tracking 0.18 → 0.40 m/s).

1. **Walkers.** The realistic H1 three ways: shipped; Stage Q2's PPO-retrained; Stage Q's ES-retrained. Each uses the gyro threshold its own 60 quiet walks gave (0.437, 0.521, 0.893) and the knob response `realistic_0`.
2. **Moves.** Stage P's (learned on the shipped walker), Stage Q3's (on the PPO one) and, new here, Stage P's recipe unchanged (network, evolution strategies, budget, validation rule) on the ES walker: 800 fresh practice pushes, seeds 2,100,000–2,100,799, forces 1.0–1.6.
3. **Test.** 1,024 fresh 1.5 m/s pushes per walker: shipped 2,110,000–2,111,023, PPO 2,120,000–2,121,023, ES 2,130,000–2,131,023. From each alarm state: the knob response alone and with each of the three sets of moves.
4. **Success, fixed now.** Each of the six moves-on-another-walker cells has fewer falls than the knob response alone on that walker, exact two-sided McNemar p < 0.05/6. All six met: the moves belong to the body across this family of walkers. Reported, not part of success: native moves against the knob response, and the share of the native moves' gain each transfer keeps.
5. **Known before the run.** One body and three walkers that all start from Unitree's weights, so "any walker" is not tested. A smoke check on throwaway seed 900,700 ran Stage P's moves on the ES walker.

## Stage ST: can the robot tell from quiet walking how much more often it would fall? (`stethoscope.py`), fixed before any outcome was seen

Written 2026-12-18, and committed before any Stage ST seed was run. Stage DV found knee damage that raised push falls by up to 34% while the robot never fell in quiet walking, and that the robot's own signals revealed it, from 60 walks of 10 s each, at one joint. Stage ST asks the real-world questions: is such hidden danger common across joints and kinds of damage, can the robot predict how much danger it is in from its quiet walking for a joint it has never seen damaged, and how many seconds that takes.

1. **Conditions.** Per robot (realistic H1 and G1), 240: 24 healthy, then 216 each with one change in one leg joint drawn at random (stream (2,200,000, 1) for the H1, (2,500,000, 1) for the G1): the motor's torque scaled by a factor drawn from 0.3–1, or Coulomb friction added at 0–2 times that joint's mean quiet-walking |torque| (measured on healthy throwaway seeds 0–4), each kind with chance one half.
2. **Danger.** 160 pushes of 1.25 (Stage DV's screened strength on both robots), the same seeds in every condition (H1 2,210,000–2,210,159; G1 2,510,000–2,510,159); the frozen walker alone, a fall anywhere in the 10 s run. Danger Δ = the condition's fall rate minus the healthy one's on the same pushes. **Dangerous:** Δ ≥ 10 points and exact McNemar p < 0.05. **Silent:** no fall in the condition's 24 quiet walks.
3. **Quiet walking.** 24 quiet 10 s walks per condition, seeds base + 100,000 + 100 c + i (H1 base 2,200,000, G1 2,500,000). After a 2 s settle, each second gives what a real robot can read: the mean gap between the velocity its legs feel and its command, each leg joint's mean |target − measured angle| and its mean signed gap (noisy readings). A healthy reference of 200 more walks (base + 50,000 + i): the first 100 set each reading's healthy mean and spread, the second 100 set alarm lines.
4. **Prediction.** For windows of 2, 4, 8, 16, 32, 64, 128 and 192 s of upright quiet walking (at most 8 non-overlapping windows per condition), readings averaged over the window and scaled by the healthy reference. A ridge regression predicts Δ from the window, its penalty chosen by leave-one-joint-kind-out error on training data. **Every prediction comes from a model that never saw a fault of that joint kind** (hip yaw, hip roll, … with left and right together; healthy conditions spread over the folds). Its alarm line is the level 5% of the second healthy reference half's windows cross under that model. A model-free score (mean squared scaled reading, its own 5% line) is reported beside it.
5. **Verdicts, fixed now, per robot.** **ST1** (hidden danger is common): of the dangerous conditions, the silent share's exact 95% lower bound exceeds 0.10. **ST2** (danger predicted on unseen joints): with 192 s of walking, the Spearman correlation between predicted and measured Δ over silent conditions' windows is at least 0.5, with a bootstrap (over conditions) lower bound above 0.3. **ST3** (how fast), reported: the shortest window at which the model's alarm finds at least 80% of silent dangerous windows while firing on at most 10% of healthy conditions' windows.
6. **Known before the run.** Throwaway seeds 900,600–900,601 checked that a walk gives 8 seconds of 21 readings (H1) and that a condition is fully undone before the next. The analysis ran on synthetic data before this commit. Simulated faults are a torque scale and Coulomb friction only: no heat, backlash or sensor faults. The push danger is the walker alone, without any recovery.

## Stage SF: the per-push choice learned from fall chances instead of single outcomes (`chance_selector.py`), fixed before any outcome was seen

Written 2026-12-18 after reading Stage CF, and committed before any Stage SF seed was run. Stage CF found that 14–43% of H1 pushes fall on some replays and stand on others, so the single outcome every earlier selector learned from is often a coin flip. It also found that a per-push choice made from each push's true fall chances would cut the falls of the best single response (Stage P's moves) by 11–17% at 1.75 and 2.0. Stage SF tests the simplest fix for what earlier selectors could not learn: the same method, taught each response's share of falls over replays.

1. **Robot and menu.** The realistic H1 and Stage CF's three responses: doing nothing, the knob response `realistic_0`, and the knob response with Stage P's moves.
2. **Practice.** Stage CF's 1,000 H1 pushes with their 20 replays, each walked to its alarm again to record the reading (it must reach the alarm at the same row, or the run stops), and 2,000 fresh pushes (seeds 2,700,000–2,701,999, strengths uniform on 1.0–2.0 from stream (2,700,000, 3)) with 5 replays per response. Replay k uses Stage CF's noise stream (seed, 2, k).
3. **Method.** Stage N's unchanged: its reading at the alarm, its models (best single, linear, net, net with strong decay, five-network ensembles), and the one with the fewest falls on held-out practice (five folds, permutation seed 0) chosen. The **chance selector** learns each response's share of replays that fell, and the **outcome selector** only the first replay's outcome, as earlier selectors did. The best single response is the one with the lowest mean fall chance in practice.
4. **Test.** 1,024 fresh pushes, seeds 2,710,000–2,711,023, strengths uniform on 1.0–2.0 from stream (2,710,000, 3). Every response is replayed 20 times from each alarm state. Each choice is scored by its **fall chance**, the share of its 20 replays that fell, on alarmed pushes. Comparisons are paired over pushes: mean difference, bootstrap 95% interval (2,000 draws), and a two-sided sign-flip permutation p (100,000 flips; generator seed 0).
5. **Verdicts, fixed now.** **SF1:** the chance selector's mean fall chance is below the best single response's, p < 0.05/2. **SF2:** it is below the outcome selector's, p < 0.05/2: the labels are why. Reported, not verdicts: falls by strength (1.0–1.5, 1.5–2.0); picks; the outcome selector against the best single response; and the share of the true per-push headroom reached, using the best response on replays 1–10 scored on 11–20 and the reverse.
6. **Known before the run.** Throwaway seed 900,800 recorded a reading and replays, three Stage CF pushes reached their alarms at the same rows when walked again, and the analysis ran on synthetic data. Stage CF's pushes come only at five strengths, so practice mixes those with uniform ones. The test measures expected falls from 20 replays per push, not one outcome, so it can resolve a smaller gain than earlier stages' tests could. If cross-validation picks the best single response, the chance selector is that response, and SF1 fails.

## Stage ST-L: danger looked up in a library of simulated faults (`fault_library.py`), fixed before any G1 outcome of Stage ST was seen

Written 2026-12-18 after reading Stage ST's H1 result (ST1 met; ST2 and ST3 not met) and diagnosing it on the saved H1 data (exploratory). Committed while Stage ST's G1 conditions were still running: no G1 outcome had been written or read. Findings that motivate it, all H1, exploratory:
- **The pooled ST2 correlation is negative (−0.45) because of the leave-one-joint-kind-out design.** Holding out the most dangerous kind, hip pitch (mean Δ +14 points), leaves the training set's lowest mean (+2.5), and the reverse for harmless kinds, so pooled predictions rank backwards.
- **Danger is set by the fault itself.** With the joint kind, fault kind and severity known, a line fit predicts Δ at Spearman 0.84 over silent faults. The noise ceiling of Δ from 160 pushes is about 0.94.
- **The bottleneck is telling which fault it is.** The joint with the largest own deviation is the damaged one only 45% of the time. A fault's signature spreads over the joints that compensate for it.
- **How dangerous an unseen joint kind is, per unit of deviation, cannot be learned from other joints' faults** (unseen-kind look-up: Spearman 0.11–0.17). A real robot's maker can simulate faults at every joint, so the library below covers every joint kind.

1. **Data.** Stage ST's G1 run exactly as recorded: 240 conditions, their Δ, silent and dangerous flags, quiet walks and the healthy reference.
2. **Method.** Each condition's first window of S seconds of upright quiet walking (S = 32, and 192 reported), its 1 + 2 × 12 readings scaled by the first healthy reference half as in Stage ST. Its predicted danger is the mean Δ of the 5 other conditions with the nearest scaled window (Euclidean). The library is every other condition, healthy ones included: leave one condition out. Nothing is fitted; k = 5 and S = 32 were chosen on the H1 data.
3. **Verdicts, fixed now (G1).** **L1:** at 32 s, Spearman between predicted and measured Δ over silent conditions ≥ 0.5, with a 95% bootstrap lower bound (500 resamples of silent conditions, generator seed 0) above 0.3. **L2:** at 32 s, predicted Δ > 0.05 finds at least 80% of silent dangerous conditions while flagging at most 10% of healthy conditions. Reported: the 192 s results, the share of harmless faults flagged, the unseen-joint-kind version, and the same numbers on H1 (where the method was chosen, so not a test).
4. **Known before the run.** On H1 (exploratory, where k and S were picked): 32 s gave Spearman 0.67 [0.57, 0.75], finding 83% of 36 silent dangerous faults, flagging 9% of harmless faults and no healthy condition. 192 s gave 0.77. G1 tests the method on a robot it was not chosen on, but with Stage ST's conditions, not fresh ones. If L1 and L2 are met, a fresh-seed test on both robots follows.

## Stage ST-L results (`results/fault-library.json`): G1 read once

*Corrected 2026-12-21 by [the threshold fix](#the-threshold-fixs-effect-on-recorded-results-c2-regenerated-2026-12-21-from-saved-runs-nothing-simulated): H1 now has 39 silent dangerous faults, 79% found, so H1's L2 would miss; G1 unchanged.*

| G1, 32 s | 5-nearest look-up | Bar |
|---|---|---|
| Spearman over 160 silent conditions | **0.818** [0.764, 0.857] | ≥ 0.5, lower bound > 0.3: **L1 met** |
| Silent dangerous found | **93.8%** of 80 | ≥ 80% |
| Healthy flagged | **0%** | ≤ 10%: **L2 met** |
| Harmless faults flagged | 16.3% | reported |

At 192 s: 0.899 [0.868, 0.920], 98.8% found, 27.6% of harmless faults flagged. Unseen-joint-kind version: 0.565 (32 s), 0.759 (192 s); on H1 it was 0.17 and 0.15. H1 (where k and S were chosen): 0.672 [0.576, 0.756], 83.3% of 36 found, no healthy condition flagged. Stage ST's own G1 verdicts, read at the same time: ST1 met (80 of 93 dangerous conditions silent, 86.0% [77.3, 92.3]), ST2 met (Spearman 0.658 [0.556, 0.747] at 192 s), ST3 32 s.

## Stage ST-F: fresh faults looked up in the library, and in a grid of faults seen only walking (`fresh_faults.py`), fixed before any fresh fault was run

Written 2026-12-19 after Stage ST-L and further exploratory work on Stage ST's saved data of both robots:
- **The signature method.** As in model-based fault diagnosis (fault signatures built by injecting known faults at known sizes, isolation against the healthy noise, severity read off a fault-size curve), each fault cell (joint × strength or friction) gets a signature line through zero: the mean scaled readings per unit of severity, fitted by least squares on the library faults of that cell.
  - A query is matched to the cell and severity (a grid of 111 values up to 1.1 × the cell's largest) whose point on the line is nearest after whitening by the healthy reference's covariance (10% shrunk to its diagonal). The healthy point, zero, is also a candidate.
  - Its danger is read off a line fit of Δ against severity over the labelled faults of that joint kind and fault kind.
  - Leave-one-out on Stage ST (exploratory): H1 0.761 at 32 s with the exact fault found for 78% of faults (the largest-own-deviation rule: 45%); G1 0.798, 85%.
- **The library's size limits both methods.** With half the library as library and the other half as queries, H1 fell to 0.60 (5-nearest) and 0.62–0.63 (signature), finding 68–79% of silent dangerous faults.
- **Recognising a fault needs only quiet walking; its danger needs 160 pushes.** So a dense grid of faults seen only walking is cheap (about 5 minutes on both robots) and can sharpen recognition, while the danger lines stay on the push-tested faults.

1. **Library.** Stage ST's 240 conditions per robot: their readings, faults and Δ, and its healthy reference (first half for scaling and whitening).
2. **Grid** (walking only). Every leg joint with motor strength 0.9, 0.8, …, 0.3 and with friction 0.25, 0.5, …, 2 times its mean quiet-walking |torque| (Stage ST's measure): 150 faults (H1), 180 (G1). 24 quiet walks each, seeds base + 100,000 + 100 f + i, base H1 3,500,000, G1 3,700,000.
3. **Fresh faults.** 240 per robot drawn as in Stage ST (24 healthy, 216 one-joint faults) from stream (base, 1), base H1 2,800,000, G1 3,300,000. 160 pushes of 1.25 (seeds base + 10,000 + i, the same in every condition) and 24 quiet walks (base + 100,000 + 100 c + i). Δ, dangerous and silent are judged as in Stage ST, against the fresh healthy condition on the same pushes.
4. **Three look-ups**, from each fresh condition's first 32 s window (192 s reported):
   - **nearest**: Stage ST-L's 5-nearest library conditions, flag above 0.05.
   - **signature**: the signature method on the library alone, flag above 0.075.
   - **signature_grid**: the signature method with signature lines fit on the library and the grid together, danger lines on the library alone, flag above 0.075.

   The flag line 0.075 was chosen on Stage ST's data of both robots.
5. **Verdicts, fixed now, each on both robots.** A look-up **passes** on a robot when, at 32 s, its Spearman over silent conditions is ≥ 0.5 with a bootstrap lower bound above 0.3, it finds at least 80% of silent dangerous conditions, and it flags at most 10% of healthy conditions. **F1:** nearest passes on both robots. **F2:** signature_grid passes on both robots. Reported, not verdicts: signature alone; the share of faults whose exact fault (joint and kind) and joint kind each signature look-up found; harmless faults flagged; and a bootstrap interval for signature_grid's Spearman minus nearest's.
6. **Known before the run.** The library halves above (exploratory). The grid's effect has not been measured on any data. With about 18–40 silent dangerous fresh faults per robot, the 80% bar has an interval of about ±10–15 points. Stage SF runs first.

## Stage SF results (`results/chance-selector.json`): fresh seeds, read once

1,024 fresh H1 pushes (all alarmed), strengths 1.0–2.0, each choice scored by its fall chance over 20 replays.

| | Fall chance per push |
|---|---|
| Best single response (Stage P's moves, chosen in practice) | 0.2194 |
| **Chance selector** (net, strong decay) | **0.2105**: −0.89 points [−1.46, −0.43], p = 7×10⁻⁵, **SF1 met** |
| Outcome selector (net, strong decay) | 0.2103: the chance selector minus it is +0.03 points [−0.15, +0.25], p = 0.86, **SF2 not met** |
| True per-push choice (split replays) | 0.1917 |

At 1.5–2.0: 0.3282 → 0.3121; at 1.0–1.5: 0.1115 → 0.1098. The chance selector switched 62 of 1,024 pushes to the knob response and reached 32% of the true per-push headroom. **Diagnosis:** the labels were not why earlier per-push choices failed. Both selectors learn the same choice once Stage P's moves are on the menu. The menu was the bottleneck. The gain is real but small: 4% of falls.

## Stage CO: encoder calibration offsets (`calibration.py`), fixed before any Stage CO seed was run

Written 2026-12-19. Exploratory, on throwaway seeds:
- **Peak-torque cuts are mostly hidden but mostly harmless.** Halving one hip or knee motor's torque limit left 9–10 of 10 quiet walks bit-identical to a healthy robot's on both robots (quiet walking uses 30–40% of those limits), yet changed push falls by 0 to +6 of 40. Only a 70% cut mattered (H1 hip pitch 22 → 35 of 40; G1 knee 22 → 32), and at that level the motor saturates in quiet walking too. Five commanded self-tests (sprint, stop-go, zigzag, turn, corners) barely changed the readings of a halved hip.
- **A joint encoder that reads wrong is different.** It is modelled exactly by shifting that joint's default angle: the policy reads q − default and the PD loop drives toward targets built on it. On H1 (40 throwaway pushes at 1.25, 10 quiet walks per case), +0.2 rad at the left knee raised push falls from 18 to 36 of 40 with no quiet fall; −0.2 rad at the hip pitch to 30, no quiet fall; +0.1 rad at the hip roll to 28, one quiet fall.

1. **Conditions.** Per robot (realistic H1 and G1), 240: 24 healthy, then 216 with one leg joint's encoder offset by a level drawn uniformly on ±0.2 rad (stream (base, 1); base H1 3,900,000, G1 4,200,000).
2. **Danger, silence, quiet walking:** as in Stage ST. 160 pushes of 1.25 (seeds base + 10,000 + i, the same in every condition), 24 quiet walks (base + 100,000 + 100 c + i), the same readings, scaled by Stage ST's healthy reference.
3. **Look-ups** (Stage ST-L's 5-nearest, flag above 0.05), from each condition's first 32 s window (192 s reported):
   - **own library**: the other calibration conditions, leave one out.
   - **Stage ST library**: Stage ST's 240 conditions of that robot, which hold no calibration fault.
   - **both**: all of them, leave one out.
4. **Verdicts, fixed now, each on both robots.** **CO1:** of dangerous calibration faults, the silent share's exact 95% lower bound exceeds 0.10. **CO2:** the own-library look-up passes as in Stage ST-F (Spearman over silent conditions ≥ 0.5 with lower bound > 0.3, at least 80% of silent dangerous conditions found, at most 10% of healthy conditions flagged). Reported: the Stage ST library (a fault type it has never seen) and both libraries.
5. **Known before the run.** The felt-velocity reading uses the true joint angle, not the offset one; the policy and the gap readings use the offset one. Healthy walks after an offset condition are exactly healthy again, and a saved Stage ST condition rebuilds bit-identically after this change. Runs after Stage ST-F.

## Stage CF results (`results/coin-flip.json`): fresh seeds, read once

The knob response, coin-flip share (pushes falling on 2–18 of 20 noise replays) with its 95% interval, and the same share with exact sensors and a 10⁻⁴ m/s nudge:

| Strength | H1 falls | H1 coin flips | H1 exact sensors | G1 falls | G1 coin flips | G1 exact sensors |
|---|---|---|---|---|---|---|
| 1.0 | 7.7% | 7.0% [3.5, 10.5] | 1.5% | 6.2% | 9.4% [5.6, 13.9] | 1.1% |
| 1.25 | 18.1% | 14.0% [9.5, 19.0] | 1.0% | 13.7% | 18.2% [13.1, 23.7] | 2.0% |
| 1.5 | 27.7% | 28.0% [22.0, 34.0] | 3.5% | 29.2% | 37.7% [31.2, 44.2] | 7.5% |
| 1.75 | 43.7% | 35.0% [28.5, 42.0] | 6.0% | 77.3% | 25.0% [19.5, 31.0] | 2.5% |
| 2.0 | 73.1% | 42.5% [36.0, 49.5] | 9.5% | 92.0% | 12.5% [8.0, 17.0] | 2.0% |

- **CF1:** G1 met (lower bounds 0.13–0.31 at 1.25–1.75). H1 not met: at 1.25 the lower bound is 0.095, just under 0.10. The README says coin flips are common from 1.5 up on the H1 and from 1.25 on the G1.
- **CF2 not met.** At 1.5 the luck share is 0.60 [0.35, 1.21]. At 1.75 and 2.0 it is 0.37 [0.25, 0.53] and 0.41 [0.29, 0.59]: there the true per-push choice cuts the best single response's falls from 0.299 to 0.248 and from 0.600 to 0.535 (11–17%).
- **CF3 not met.** With exact sensors only 1–10% of pushes flip, against 7–43% with noise, and the fall rate barely moves (H1 1.5: 26.3% against 27.7%). **Diagnosis:** the sensor noise decides *which* pushes fall, not *how many*; the walking itself is close to deterministic. Earlier "oracle" headroom was largely noise luck at 1.0–1.5 and partly real above it, which motivated Stage SF.

## Stage RT results (`results/reflex-transfer.json`): fresh seeds, read once

1,024 pushes of 1.5 per walker; falls with the knob response alone and with each set of moves (exact McNemar p).

| Walker (knob alone) | Stage P's moves | Stage Q3's moves | Stage RT's moves |
|---|---|---|---|
| Shipped (339) | **166** (native) | **199**, p = 6×10⁻²⁸ | **277**, p = 3×10⁻⁶ |
| PPO (131) | 123, p = 0.48 | **93** (native) | 157, p = 0.015, worse |
| ES (149) | 278, p = 2×10⁻¹⁹, **worse** | 169, p = 0.08 | 137 (native), p = 0.25 |

**Two of six transfers met: not met.** Every set of moves helps the shipped walker. Moves learned on one walker can badly hurt another: Stage P's moves nearly double the ES walker's falls. Stage P's recipe on the ES walker learned weakly: its best validation came at generation 19, and its moves were not significantly better than the knob response alone. **Diagnosis:** learned moves belong to the walker, not the body. Reusing them needs retraining or a per-walker check, which the shipped-walker results cannot replace.

## Stage ST results (`results/stethoscope.json`): fresh seeds, read once

*Corrected 2026-12-21 by [the threshold fix](#the-threshold-fixs-effect-on-recorded-results-c2-regenerated-2026-12-21-from-saved-runs-nothing-simulated): H1 66 dangerous, 39 silent (59%).*

| | H1 | G1 |
|---|---|---|
| Dangerous conditions (Δ ≥ 10 points, p < 0.05) | 63 of 216 | 93 of 216 |
| Silent (no quiet fall in 24 walks) | **36, 57.1% [44.1, 69.5]**: ST1 met | **80, 86.0% [77.3, 92.3]**: ST1 met |
| ST2, unseen joint kind, 192 s | −0.45: **not met** | 0.658 [0.556, 0.747]: met |
| ST3 | none | 32 s |

Hidden danger is common: most faults that make the robot fall more often under pushes never show a quiet fall. The H1's ST2 failure was diagnosed and fixed in Stage ST-L.

## Stage ST-F results (`results/fresh-faults.json`): fresh faults, read once

*Corrected 2026-12-21 by [the threshold fix](#the-threshold-fixs-effect-on-recorded-results-c2-regenerated-2026-12-21-from-saved-runs-nothing-simulated): H1 16 silent dangerous, all found.*

240 fresh conditions per robot. The H1 has 29 dangerous faults, 14 of them silent; the G1 has 72 dangerous, 60 silent. Grid: 150 (H1) and 180 (G1) faults, walking only.

| 32 s | H1 nearest | H1 signature + grid | G1 nearest | G1 signature + grid |
|---|---|---|---|---|
| Spearman, silent conditions | 0.617 [0.506, 0.708] | 0.694 [0.609, 0.765] | **0.766** [0.700, 0.815] | 0.622 [0.506, 0.707] |
| Silent dangerous found | 14 of 14 | 14 of 14 | 54 of 60 (90%) | 49 of 60 (82%) |
| Healthy flagged | 0% | 0% | 0% | 0% |
| Harmless faults flagged | 23% | 29% | 29% | 23% |
| Exact fault named | – | 76% | – | 85% |

- **F1 met. F2 met.** Signature alone also passes on both robots: H1 0.688, G1 0.646.
- **Signature + grid minus nearest, Spearman:** H1 +0.08 [−0.01, +0.16]; G1 −0.14 [−0.22, −0.07]. Neither method is better on both robots. On the G1 the grid made the signature method no better (0.646 → 0.622), while it named the exact fault more often (83% → 85%).
- **At 192 s:** nearest 0.705 (H1) and 0.785 (G1).
- **What it means:** 32 s of quiet walking, looked up against simulated faults, found 68 of 74 silent dangerous fresh faults on two robots (92%), and flagged no healthy robot.
- **The cost** is that a quarter of harmless faults are flagged too: the check says "push-test this robot", not "this robot will fall".
- **Diagnosis of the G1 gap:** recognising the fault and reading its danger are separate steps. The signature method recognises the fault better (85% exact), but its danger line, one straight line of Δ against severity per joint kind and fault kind, fits the G1's curved, threshold-like danger worse than the nearest neighbours' Δ does.

## Stage MX: one library of all three fault kinds, tested on fresh faults one or two at a time (`mixed_faults.py`), fixed before any Stage MX seed was run and before Stage CO was read

Written 2026-12-19 while Stage CO was still running. Exploratory, on Stage ST and ST-F pooled (480 conditions per robot, leave one out, library subsampled 20 times):
- **The 5-nearest look-up at 32 s improves steadily with the library's size**, without saturating. H1: Spearman 0.35, 0.49, 0.60, 0.66 and silent dangerous found 35%, 58%, 77%, 90% at 60, 120, 240 and 479 library conditions. G1: 0.61, 0.68, 0.73, 0.78 and 71%, 80%, 90%, 92%.
- **Harmless faults flagged** at 479: 13% (H1) and 16% (G1), against 23–29% in Stage ST-F with 240. No healthy condition was flagged at 240 or more.
- **The library is the bottleneck, and growing it costs only simulation.** A real robot would carry one library holding every fault kind its maker can simulate, and can have more than one fault at a time.

1. **Library**, per robot: Stage ST's, Stage ST-F's and Stage CO's conditions (720: torque loss, friction and encoder offset), their readings and Δ as recorded, scaled by Stage ST's first healthy reference half.
2. **Fresh conditions.** Per robot, 240 from stream (base, 1), base H1 4,500,000, G1 4,800,000:
   - 24 healthy;
   - 144 with one fault;
   - 72 with two faults in two different leg joints.

   Each fault is drawn as in Stages ST and CO: kind uniform over strength (0.3–1), friction (0–2 × the joint's mean quiet-walking |torque|) and offset (±0.2 rad). Then 160 pushes of 1.25 (seeds base + 10,000 + i) and 24 quiet walks (base + 100,000 + 100 c + i). Δ, dangerous and silent are judged as in Stage ST, against this stage's healthy condition.
3. **Look-up:** Stage ST-L's 5-nearest, unchanged (k = 5, flag above 0.05), from each condition's first 32 s window (192 s reported). Scored over the healthy conditions together with the single-fault conditions, and separately with the double-fault ones.
4. **Verdicts, fixed now, each on both robots.** Pass: Spearman over silent conditions ≥ 0.5 with a bootstrap lower bound above 0.3, at least 80% of silent dangerous conditions found, at most 10% of healthy conditions flagged.
   - **MX1:** with the full library, the single-fault conditions pass.
   - **MX2:** with the full library, the double-fault conditions pass. The library holds no double fault.

   Reported: the share hidden in quiet walking; the library without offsets; silent dangerous single faults found by kind; harmless faults flagged.
5. **Known before the run.** A throwaway seed (900,900) checked that a double fault changes the walk and that a healthy walk after it is exactly healthy again. Applying faults as a list leaves every earlier stage's single faults unchanged. Stage CO's results are part of the library and had not been read when this was written. Runs after Stage CO.

## Stage CO results (`results/calibration.json`): fresh seeds, read once

*Corrected 2026-12-21 by [the threshold fix](#the-threshold-fixs-effect-on-recorded-results-c2-regenerated-2026-12-21-from-saved-runs-nothing-simulated): silent dangerous H1 50 (48 found), G1 24 (20 found); verdicts unchanged.*

| | H1 | G1 |
|---|---|---|
| Dangerous offsets (Δ ≥ 10 points, p < 0.05) | 70 of 216 | 38 of 216 |
| Silent (no quiet fall in 24 walks) | **47, 67.1% [54.9, 77.9]**: CO1 met | **20, 52.6% [35.8, 69.0]**: CO1 met |
| Own library, 32 s: Spearman over silent conditions | **0.825** [0.754, 0.875] | **0.730** [0.636, 0.806] |
| Silent dangerous found | 45 of 47 (96%) | 16 of 20 (80%, exactly the bar) |
| Healthy flagged | 0% | 0%: **CO2 met** on both |
| Harmless offsets flagged | 20% | 11% |
| Stage ST library (holds no offset), 32 s | 0.346; 66% found | 0.333; 90% found |
| Both libraries, 32 s | 0.807; 96% found | 0.714; 85% found |

- **Hidden danger again.** A wrong encoder reading, a few degrees at one leg joint, is a common dangerous fault that quiet walking hides.
- **The look-up finds it, but only if the library holds that fault kind.** Against a library of torque and friction faults only, the ranking falls to 0.33–0.35. Adding offsets to that library costs the other kinds nothing measurable here: both libraries score about as well as the own library.
- At 192 s: own library 0.862 (H1) and 0.784 (G1).
- **The G1 met the 80% bar with no margin** (16 of 20; interval about ±18 points).

## Stage MX results (`results/mixed-faults.json`): fresh faults, read once

*Corrected 2026-12-21 by [the threshold fix](#the-threshold-fixs-effect-on-recorded-results-c2-regenerated-2026-12-21-from-saved-runs-nothing-simulated): H1 single faults 13 of 17 found (76%), so **MX1 is not met** on the H1.*

Full library (720 conditions), 32 s, 5-nearest:

| | H1 single | H1 double | G1 single | G1 double |
|---|---|---|---|---|
| Dangerous; silent | 34; 16 | 37; 16 | 40; 31 | 32; 21 |
| Spearman, silent conditions | 0.635 [0.500, 0.735] | 0.540 **[0.288, 0.720]** | 0.657 [0.530, 0.763] | 0.670 [0.465, 0.812] |
| Silent dangerous found | 13 of 16 (81%) | **12 of 16 (75%)** | 29 of 31 (94%) | 20 of 21 (95%) |
| Healthy flagged | 0% | 0% | 0% | 0% |
| Harmless faults flagged | 18% | 17% | 17% | 28% |
| Library without offsets, Spearman | 0.373 | 0.491 | 0.583 | 0.739 |

- **MX1 met:** single faults of any kind pass on both robots.
- **MX2 not met:** double faults pass on the G1 but not the H1. On the H1 the Spearman lower bound is 0.288 (bar 0.3) and 12 of 16 were found (bar 80%).
- Silent dangerous singles found by kind, H1: strength 75%, friction 89%, offset 67%; G1: 90%, 100%, 100%.
- At 192 s, H1 doubles: 0.512, 69% found.

**Diagnosis (exploratory, on this stage's data).**
- **The look-up names only one of the two faults.** For every missed H1 double, the 5 nearest library conditions were all faults at one of its two joints, usually the more visible one, and carried that fault's danger alone. For example, a hip-yaw strength loss with ankle friction got the hip yaw's Δ of about 0, against a true +13 points.
- **Danger is close to additive.** With each double's two faults known exactly, the sum of each fault's library danger (3 nearest levels in its joint and kind) ranks silent doubles at 0.834 (H1) and 0.859 (G1), against 0.783 and 0.818 for singles the same way. So the bottleneck is recognising both faults, not predicting their combined danger.
- **Fixes tried here,** each chosen on read data. H1 doubles and singles, Spearman:

  | Fix | Doubles | Singles |
  |---|---|---|
  | None (as run) | 0.540 | 0.635 |
  | Look-up of the residual after the first match, Δ added | 0.53 | 0.61 |
  | Other recorded doubles added to the library | 0.51 | 0.66 |
  | Two-signature least squares with a penalty per fault (best penalty) | 0.73 | 0.52 |
  | **10,000 synthetic doubles in the library**, each the sum of two single faults' readings (departure from the healthy mean) with their Δ summed | **0.663** [0.47]; found 88% | 0.628 |

  With the synthetic doubles, the G1 went from 0.669 to 0.797 (doubles) and from 0.656 to 0.695 (singles). Harmless faults flagged rose by 3–6 points. With 2,000 pairs there was no gain; with 40,000 slightly less than with 10,000.

## Stage MP: synthetic double faults in the library (`fault_pairs.py`), fixed before any Stage MP seed was run

Written 2026-12-19 after Stage MX and the diagnosis above.

1. **Library**, per robot: every recorded condition of Stages ST, ST-F, CO and MX that has a 32 s window, with its Δ as recorded. Added: 10,000 draws of two single-fault library conditions (generator seed 0), with draws in the same joint dropped. Each synthetic double has readings z_a + z_b − z̄_healthy and danger Δ_a + Δ_b. Nothing is fitted.
2. **Fresh conditions.** Per robot, 240, drawn as in Stage MX from stream (base, 1), base H1 5,100,000, G1 5,400,000: 24 healthy, 72 single faults, 144 double faults. 160 pushes of 1.25 (base + 10,000 + i) and 24 quiet walks (base + 100,000 + 100 c + i), judged as in Stage ST.
3. **Look-up:** 5-nearest, flag above 0.05, at 32 s (192 s reported). Scored over the healthy conditions with the doubles, and with the singles.
4. **Verdicts, fixed now, each on both robots, with the Stage MX pass bars** (Spearman ≥ 0.5 with lower bound > 0.3, ≥ 80% of silent dangerous found, ≤ 10% of healthy flagged). **MP1:** the double faults pass with the synthetic pairs. **MP2:** the single faults pass with the synthetic pairs: no harm to singles. Reported: the same library without synthetic pairs, and harmless faults flagged.
5. **Known before the run.** The diagnosis above, and that the pair count (10,000) was chosen on Stage MX's read data. A stand-in run on Stage MX's own conditions checked the code.

## Stage MP results (`results/fault-pairs.json`): fresh faults, read once

*Corrected 2026-12-21 by [the threshold fix](#the-threshold-fixs-effect-on-recorded-results-c2-regenerated-2026-12-21-from-saved-runs-nothing-simulated): H1 doubles 26 of 33 with synthetic pairs, still missed by one; verdicts unchanged.*

32 s, 5-nearest. With synthetic pairs, and in brackets the same recorded library without them:

| | H1 single | H1 double | G1 single | G1 double |
|---|---|---|---|---|
| Dangerous; silent | 22; 9 | 69; 32 | 17; 14 | 67; 48 |
| Spearman, silent conditions | 0.626 [0.412, 0.770] (0.549) | **0.693** [0.565, 0.802] (0.578) | 0.640 [0.442, 0.792] (0.646) | **0.763** [0.651, 0.838] (0.703) |
| Silent dangerous found | **7 of 9** (8 of 9) | **25 of 32, 78%** (21 of 32) | **11 of 14** (11 of 14) | 45 of 48, 94% (39 of 48) |
| Healthy flagged | 0% | 0% | 0% | 0% |
| Harmless faults flagged | 4% | 23% (19%) | 18% (13%) | 18% (18%) |

- **MP1 not met:** the G1's doubles pass. The H1's doubles miss the 80% bar by one fault (25 of 32; 26 needed).
- **MP2 not met:** both robots' singles miss the 80% bar, at 7 of 9 and 11 of 14. With 72 singles per robot, there were too few silent dangerous singles to test that bar.
- **The fix works on fresh doubles but did not clear the bars.**
  - H1 doubles: Spearman 0.578 → 0.693, found 21 → 25 of 32.
  - G1 doubles: 0.703 → 0.763, found 39 → 45 of 48.
  - Singles moved by at most one fault.
- **Diagnosis of the misses.** 13 of the 15 silent dangerous conditions missed were predicted below the line by under 6 points: 7 of 9 on the H1 at +2 to +5 points, 5 of 6 on the G1 at −1 to +4. Most hold a heavy friction (1.4–1.8 × the joint's torque) at a knee, ankle or hip roll, or a small offset, whose danger the library underrates. The flag line is the remaining lever; lowering it trades against harmless flags. Not tested.

## Stage BV: healthy robots under changes no library holds (`benign.py`), fixed before any Stage BV seed was run

Written 2026-12-19 after an outside review. The review argued that "no healthy robot flagged" holds only because every healthy test robot is the exact nominal model. Checked in the code, and true: a healthy test walk differs from the library's healthy walks only in its command and its sensor noise. A real healthy robot never matches the model, so the claim is untested. The review also proposed two remedies:
- comparing with the robot's own first healthy walk;
- a left-right asymmetry score.

Exploratory, on the saved faults of Stages ST-F, CO and MX: a healthy-only asymmetry score (mean squared scaled left-minus-right difference per joint kind, mirrored for roll and yaw, line at 95% of healthy reference windows) found 94–100% of silent dangerous faults on both robots. It also flagged 49–78% of harmless faults and 0–17% of healthy conditions (a line set on only 25 windows): it detects one-sided faults, not danger.

1. **Conditions**, per robot, from stream (base, 1); base H1 5,700,000, G1 6,000,000. No fault in any of the first 144.
   - 24 nominal healthy.
   - 24 of each change:
     - **floor**: friction × U(0.7, 1.3);
     - **slope**: 1–3°, uphill direction uniform. Gravity is tilted and the gravity sensor reads it truly; level ground is unchanged bit for bit.
     - **payload**: 1–3 kg on the pelvis, which carries the upper body in these models;
     - **masses**: every body's mass and inertia × U(0.9, 1.1), from its own seed;
     - **all**: the four at once.
   - 24 **twins**: each `masses` robot again with one fault drawn as in Stage MX.
2. **Danger and walking** as in Stage ST: 160 pushes of 1.25 (base + 10,000 + i), 24 quiet walks (base + 100,000 + 100 c + i). Δ against the nominal healthy condition. A change that raises push falls is dangerous, and flagging it is right.
3. **Look-up:** 5-nearest, flag above 0.05, at 32 s, in every recorded condition of Stages ST, ST-F, CO, MX and MP.
4. **Verdict, fixed now.** **BV1** (each robot): of the 120 changed healthy robots that are not dangerous, the look-up flags at most 10%, the bar healthy robots were held to. The review predicted 30–80%.
5. **Reported, not verdicts:**
   - flags by kind, for dangerous and safe changes;
   - the asymmetry score's flags;
   - for the twins: the look-up raw, and from the robot's own first healthy walk (the twin's window minus its `masses` twin's, plus the healthy mean). Each is scored against the fault's own added danger (Δ twin − Δ masses robot): Spearman and the share found.
6. **Known before the run.** Throwaway seed 900,960 checked that each change alters the walk without a fall, that a healthy walk after it is exactly healthy, and that a saved Stage MX condition rebuilds exactly. The analysis ran on stand-in data.

## Stage BM: Stage BV's mass changes again, each robot its own (`benign_masses.py`), fixed before any Stage BM seed was run and before Stage BV's G1 result was read

Written 2026-12-19 after reading Stage BV's H1 result.
- **A bug in Stage BV's conditions:** every `masses` condition of a robot got the same mass seed. The seed was computed from the list's length inside a comprehension that had not yet added to it.
- **What the bug did.** Stage BV's 24 `masses` conditions are one mass-varied robot walked with 24 different seeds. Its pushes are the same, so the falls are identical: 105 of 160 on the H1, against 89 healthy. Its `all` conditions share that one mass setting, and its 24 twins carry their faults on that same robot. The `floor`, `slope` and `payload` conditions are unaffected.
- Stage BV is recorded as run, with this bug.

1. **Conditions**, per robot, from stream (base, 1); base H1 6,300,000, G1 6,600,000:
   - 24 nominal healthy;
   - 24 robots with every body's mass and inertia × U(0.9, 1.1), robot i from mass seed base + 1,000 i;
   - each of those robots again with one fault drawn as in Stage MX.
2. **Danger, walking, look-up, asymmetry and the own-baseline comparison** exactly as in Stage BV (`benign.analysed`).
3. **Verdict, fixed now.** **BM1** (each robot): of the 24 mass-varied healthy robots that are not dangerous, the look-up flags at most 10%. Reported: everything Stage BV reports, for these conditions.
4. **Known before the run.** The 24 mass seeds differ (checked). Stage BV's one H1 mass-varied robot was not flagged in any of its 24 windows, and it fell on 16 more of 160 pushes than the nominal robot (not significant).

## Stage BV results (`results/benign.json`): read once (H1, then G1)

32 s look-up in the fault library (1,148 conditions H1, 1,194 G1). Changed healthy robots flagged; every one of them is not dangerous unless stated. Mass seed bug: see Stage BM.

| Change | H1 flagged | G1 flagged |
|---|---|---|
| None (nominal) | 0 of 24 | 0 of 24 |
| Floor friction × 0.7–1.3 | 0 of 24 | 0 of 22 safe; the 2 dangerous ones (friction × 0.72, 0.75: +11 points) were not flagged |
| Slope 1–3° | 0 of 24 | 0 of 24 |
| Payload 1–3 kg | 0 of 24 | **8 of 24** |
| Masses × 0.9–1.1 (one robot, seed bug) | 0 of 24 | 0 of 24 |
| All four | 0 of 24 | **13 of 24** |
| **All 120 changed robots** | **0%: BV1 met** | **17.8%: BV1 not met** |

- **Asymmetry score** on changed safe robots: 11% (H1) and 25% (G1). On nominal healthy ones: 4% and **38%**. Its line rests on 25 reference windows and does not hold.
- **Twins** (faults on the one mass-varied robot), scored on the fault's own added danger:
  - H1: 22 twins, 4 dangerous. Spearman 0.54 raw, 0.50 from the robot's own first walk; 3 of 4 found either way.
  - G1: 24 twins, 9 dangerous. Spearman 0.82 raw, 0.85 own walk; 7 of 9 found raw, 6 of 9 own walk.
  - The own-walk comparison did not help. It is one mass-varied robot per model.
- **Payload helps the walker** (mean Δ −11 points H1, −10 G1). On the G1 it was still flagged.

**Diagnosis (exploratory).**
- **The G1 mistakes a load for weak ankles.** Of the flagged payload and all-four robots' 5 nearest library conditions, 149 of 225 were ankle-pitch strength faults and 28 knee strength faults. Predicted danger rises with the load: about 0 at 1 kg, +11 points at 2 kg, +15 at 2.5 kg.
- **The two dangerous slippery floors look healthy:** predicted Δ about 0. A floor is not a robot fault, and quiet walking does not show it.
- **Fix tried:** Stage BV's changed robots added to the library with their measured Δ, leave one out.
  - **G1:** changed safe robots flagged 17.8% → 0%; dangerous twins flagged 78% → 78%; Stage MP's fresh faults found 81% → 79%, Spearman 0.70 → 0.72.
  - **H1:** 0% → 17%, all 20 flags on the seed bug's one mass-varied robot (+10 points, not significant), whose 23 identical copies stayed in the library.

## Stage BL: known-harmless changes in the library (`benign_library.py`), fixed before any Stage BL seed was run and before Stage BM was read

Written 2026-12-19 after Stage BV and the diagnosis above.

1. **Library:** Stage BV's library (Stages ST, ST-F, CO, MX, MP) plus every changed healthy robot of Stages BV and BM (not their twins), each with its measured Δ.
2. **Fresh conditions**, per robot, from stream (base, 1); base H1 6,900,000, G1 7,200,000:
   - 24 nominal healthy;
   - 24 of each of Stage BV's five changes, every mass-varied robot from its own seed;
   - 96 one-joint faults on the nominal robot, drawn as in Stage MX.

   Danger and walking as in Stage ST.
3. **Look-up:** 5-nearest, flag above 0.05, 32 s.
4. **Verdicts, fixed now, each on both robots.**
   - **BL1:** the look-up flags at most 10% of the changed healthy robots that are not dangerous.
   - **BL2:** the faults pass the Stage MX bars, scored with the healthy conditions: Spearman ≥ 0.5 with lower bound > 0.3, ≥ 80% of silent dangerous found, ≤ 10% of healthy flagged.

   Reported: the same look-up without the harmless changes, flags by kind, and flags on dangerous changes.
5. **Known before the run.** The diagnosis above. 96 faults give about 15–30 silent dangerous ones per robot, so the 80% bar has an interval of about ±15 points.

## Stage BM results (`results/benign-masses.json`): fresh seeds, read once

| | H1 | G1 |
|---|---|---|
| Mass-varied healthy robots that are dangerous | 4 of 24 | 3 of 24 |
| Safe ones flagged by the look-up | **0 of 20: BM1 met** | **1 of 21 (4.8%): BM1 met** |
| Dangerous ones flagged | **0 of 4** | **0 of 3** |
| Asymmetry: safe / dangerous flagged | 5% / 1 of 4 | 19% / 2 of 3 |
| Twins: fault's own danger, Spearman raw / own first walk | 0.90 / 0.85 | 0.71 / 0.70 |
| Twins: dangerous faults found, raw / own first walk | 7 / 6 of 10 | 6 / 6 of 7 |

- **Hidden danger from mass spread alone.** Every body's mass within ±10% of the model moved push falls by −19 to +17 points (H1) and −12 to +21 (G1).
  - 7 such robots were dangerous by the Stage ST rule, and none fell in quiet walking.
  - The look-up predicted about 0 for all 7: the largest prediction was +4 points.
  - A robot built slightly differently can be fragile in a way that quiet walking, and a library of joint faults, cannot see.
- **Comparing with the robot's own first walk did not help** on 24 distinct mass-varied robots per model. Raw look-up and own-walk comparison found the same faults, within one.
- **Faults on a mass-varied robot are found about as well as on the nominal one** (Spearman 0.71–0.90).

## Stage BL results (`results/benign-library.json`): fresh seeds, read once (H1, then G1)

| 32 s, library with the harmless changes | H1 | G1 |
|---|---|---|
| Changed healthy robots that are dangerous | 32 of 120 | 7 of 120 |
| Safe changed robots flagged | **1.1%: BL1 met** | **0.9%: BL1 met** |
| …without the harmless changes in the library | 0% | 13.3% (payload 25%, all four 37.5%) |
| Dangerous changed robots flagged | 7 of 32 | 2 of 7 |
| Faults: Spearman over silent | 0.605 [0.438, 0.737] | 0.739 [0.621, 0.852] |
| Faults: silent dangerous found | **19 of 30 (63%): BL2 not met** | 32 of 34 (94%) |
| Faults: healthy flagged / harmless flagged | 0% / 2% | 0% / 4% |

- **BL1 met on both robots. BL2 not met:** the G1 passes, the H1 finds too few faults.
- The harmless changes in the library cost no fault detection: without them, the H1 also found 19 of 30 and the G1 32 of 34.
- **Diagnosis of the H1 (exploratory).** This stage's single healthy H1 run fell on 73 of 160 pushes, against 81–94 in the seven other stages' healthy runs. Its mild-floor robots fell on 82 (Stage BV: 88 against a healthy 89).
  - The healthy run looks unlucky, which would raise every Δ of the stage by about 5 points. That fits the 32 "dangerous" changed robots (14 of them slopes; 0 in Stage BV) and faults measuring more danger than the library predicts.
  - Every stage measures Δ against one healthy run whose sensor-noise luck is shared by all its conditions, the library's labels included. Stage CF found 14–34% of pushes at 1.25 to be coin flips.

## Stage HB: danger against the healthy robot's fall chance, not one run (`healthy_baseline.py`), fixed before any Stage HB seed was run

Written 2026-12-19 after Stage BL.

1. **Replays.** For each of the eight stages (ST, ST-F, CO, MX, MP, BV, BM, BL) and each robot, the healthy walker is replayed on that stage's 160 push seeds 8 more times. Replay k uses sensor-noise stream (seed, 4, k), k = 1–8.
2. **Baseline.** The healthy fall chance per push is the mean of the original run and the 8 replays.
3. **Danger, re-judged:** Δ = mean over pushes of (condition's fall − healthy chance). Dangerous if Δ ≥ 0.10 and a two-sided sign-flip test on the per-push differences (10,000 flips, generator seed 0) gives p < 0.05. Silence is unchanged, and healthy conditions without pushes keep Δ = 0.
4. **Stage BL scored again**, unchanged otherwise: library labels and test labels both use the new Δ.
5. **Verdict, fixed now. HB1:** Stage BL's BL1 and BL2 are both met on both robots. This is a re-analysis of Stage BL's read data with new labels, not a fresh test. If it is met, a fresh test follows.

   Reported: each stage's healthy fall rate from one run against the averaged one, and its dangerous count before and after.
6. **Known before the run.** On 6 throwaway pushes (seeds 900,970–900,975), a replay repeats exactly, and another stream changed 4 of 6 outcomes. Scored with the old Δ, the re-scoring code reproduces Stage BL's recorded numbers exactly on both robots.

## Stage HB results (`results/healthy-baseline.json`): read once

Healthy fall rate per stage, one run → mean of 9 runs: H1 0.588 → 0.577, 0.569 → 0.542, 0.519 → 0.536, 0.563 → 0.542, 0.506 → 0.497, 0.556 → 0.527, 0.538 → 0.529, **0.456 → 0.527 (Stage BL)**. G1 **0.350 → 0.413 (Stage ST)**, 0.450 → 0.433, 0.538 → 0.495, 0.475 → 0.449, 0.450 → 0.452, 0.456 → 0.460, 0.488 → 0.488, 0.438 → 0.438. One healthy run's luck moved a stage's every Δ by up to 7 points.

**Stage BL scored again:**

| | H1 | G1 |
|---|---|---|
| Changed healthy robots dangerous | 5 (was 32) | 7 |
| Safe changed robots flagged | 4.3% | 0.9% |
| Faults: Spearman over silent | 0.664 [0.517, 0.790] | 0.714 [0.592, 0.823] |
| Faults: silent dangerous found | 9 of 11 (82%) | 30 of 34 (88%) |
| Faults: healthy / harmless flagged | 0% / 24% | 0% / 5% |

**HB1 met:** BL1 and BL2 on both robots. This is a re-analysis of read data; a fresh test has not been run.

**Exploratory, with every stage re-judged against its averaged baseline:**
- **Hidden danger** (dangerous faults never falling in quiet walking): H1 Stage ST 63% (46 of 73), ST-F 64%, CO 63%, MX 52%, MP 50%. G1 83% (62 of 75), 84%, 71%, 76%, 73%. Before: H1 46–68%, G1 57–86% (corrected 2026-12-25 for the rounding error of the first audit; first given as 45–67% and 53–86%).
- **Earlier look-ups scored again** (32 s, their original libraries, found / healthy flagged / harmless flagged):

  | Look-up | H1 | G1 |
  |---|---|---|
  | ST-F | 27 of 30 / 0% / 21% | 51 of 62 / 0% / 8% |
  | CO, own library | 38 of 39 / 0% / 14% | 39 of 44 / 0% / 12% |
  | MX singles | 22 of 26 / 0% / 18% | 33 of 36 / 0% / 10% |
  | MX doubles | 16 of 19 / 0% / 19% (Spearman 0.57, lower bound 0.35) | 23 of 29 / 0% / 19% |

  Stage MX's H1 doubles would now pass and its G1 doubles just miss (79%). The recorded verdicts stand as run.
- **Lesson:** a single healthy run is too noisy a baseline at a push strength where a quarter of pushes are coin flips. Later stages should measure the healthy chance from replays.

## Stage ID: reading each joint's strength and friction from quiet walking, given the true state (`identify.py`), fixed before any Stage ID seed was run

Written 2026-12-19 after Stage HB. Step 1 of a physics-plus-digital-twin check: the upper bound, with the simulator's true state handed over. If identification fails here, it cannot work from real sensors.

1. **Conditions** (seed generator (BASE, 1), BASE 7,500,000 for H1 and 7,800,000 for G1; 240 per robot):
   - 24 healthy;
   - 48 strength singles and 48 friction singles, each in a random leg joint;
   - 24 healthy robots with a pelvis payload of U(1, 3) kg;
   - 48 doubles: two different joints, each fault strength or friction at random;
   - 24 payload-plus-fault robots (one random single fault);
   - 12 floors with friction scaled U(0.7, 1.3);
   - 12 slopes of U(1°, 3°) in a random direction.

   Strength level is U(0.3, 1.0); friction is U(0, 2) × the joint's quiet-walking torque.
2. **The fault formulas, matched to the simulator's code:**

   | Fault | In the simulator | What the twin fits |
   |---|---|---|
   | Strength | `actuator_gainprm` = level, so torque = clip(level × command) at the joint's torque limit | λ = 1 − level |
   | Friction | `dof_frictionloss` += c on top of the nominal 0.1 N m: MuJoCo's soft dry friction, never above c | c, in N m |
   | Payload | pelvis mass += kg | Δm |
   | Floor | floor friction × scale | scale |
   | Slope | gravity tilted; the gravity sensor reads it truly | not fit: the twin is handed the true gravity |

   **Encoder offsets are left out of Step 1 on purpose.** An offset changes what the robot believes about its own pose, not its physics. Given the true state, it is invisible by construction, so it belongs to Step 2, where sensing is realistic. Per-body mass spread (Stage BM) is also left out. Motor heat and current do not exist in MuJoCo.
3. **Walks and samples.** [Corrected in Stage SN: the walks are 10 s each, 32 s in all after their 2 s settles, 40 s with settling included.] Each condition gets 4 quiet 32 s walks (seeds BASE + 100,000 + 100 × condition + walk). After the 2 s settle, every tenth physics step keeps the true position, speed, command and acceleration (about 1,600 samples).

   **Amended before any result was read:** the first run stopped at H1 condition 61 (knee strength 0.42), which fell inside the 2 s settle on every walk and left nothing to fit. The physics holds while settling too, so samples are now kept from the first step. The partial run was set aside unread and everything was rerun.
4. **The twin.** The nominal model has unknowns λ and c per leg joint, plus Δm and the floor scale. From each kept state and command, it predicts the acceleration with MuJoCo's own forward dynamics, including contacts and soft friction.
   - Fit: least squares on the acceleration error, weighted by the twin's mass matrix (a torque-like unit).
   - Start: a healthy twin (all zero, floor 1).
   - Bounds: λ ∈ [−0.5, 1], c ∈ [0, 200] N m, Δm ∈ [−5, 20] kg, floor ∈ [0.2, 3]. At most 100 evaluations.
5. **Correct if:**
   - |λ̂ − λ| ≤ 0.05;
   - |ĉ − c| ≤ 0.10 × the joint's quiet-walking torque;
   - |Δm̂ − Δm| ≤ 0.3 kg;
   - floor within 0.05 (reported only).

   Unfaulted joints must read λ and c within the same bounds of zero.
6. **Verdicts, fixed now, each on both robots:**
   - **ID1:** ≥ 90% of strength singles found.
   - **ID2:** ≥ 90% of friction singles found.
   - **ID3:** ≥ 95% of unfaulted joints clean, over all conditions.
   - **ID4:** ≥ 90% of doubles with both faults found.
   - **ID5:** ≥ 90% of payloads found, and ≥ 95% of payload-free robots without a false payload.

   **Reported:**
   - for each joint: the median and 90th-percentile error of λ and c, and the found share;
   - friction found by size;
   - clean share by kind (healthy, payload, floor, slope);
   - payload-fault faults found;
   - the largest fit residual.
7. **Kill rule.** If any verdict fails here, no Step 2 is run until the failure's cause is found and a fix is pre-registered. If all pass, Step 2 is pre-registered next, with realistic sensing:
   - noisy encoders, speed from smoothed angles, and no measured acceleration;
   - pelvis velocity from stance-leg kinematics;
   - unknown contacts;
   - encoder offsets added.

   Step 3 then asks whether the twin's predicted push danger beats the 5-nearest look-up, against averaged healthy baselines.
8. **Known before the run, said plainly:**
   - **The first method failed on throwaway seeds.** It solved the nominal equation of motion in single stance and fitted friction as c × sign(speed).
     - Strength and payload came back well, within 0.003 and 0.12 kg.
     - Friction came back at 0.35–0.86 of its true size. MuJoCo's friction is soft: below c, it acts like a stiff damper that holds the joint (only 4% of the H1 knee's moving samples reached c at 2×).
     - Adding a per-joint slope made the fit diverge (ĉ 9.0 for 2.0; 28.7 for 1.0).
   - **The twin fit was then tried on 16 throwaway conditions** (seeds 900,990–900,993 and 1,000,000–1,000,503). These were healthy, friction 1× and 2× at knee and ankle, doubles, payload with a weak ankle, floors 0.72–1.3 with friction, and a 3° slope with strength 0.35. Every value came back to 3 decimals, with residuals below 1e-7 N m. It needed the floor in the fit: without it, a 0.75 floor read as a 5 kg negative payload.
   - **Honestly, given the true state and the simulator's own solver, recovery is close to built in.** This stage tests whether 32 s of quiet walking excites every unknown enough to pin it down, at scale and per joint. It is a minimal increment; Step 2 is the real test.

## Stage ID results (`results/identify.json`): read once (H1, then G1)

| | H1 | G1 | Bar |
|---|---|---|---|
| ID1 strength singles found | 100% (48) | 100% (48) | ≥ 90% |
| ID2 friction singles found | 100% (48), every size 0–2× | 100% (48), every size | ≥ 90% |
| ID3 unfaulted joints clean | 100% | 100% | ≥ 95% |
| ID4 doubles, both found | 97.9% (47 of 48) | 100% (48) | ≥ 90% |
| ID5 payloads found / no false payload | 100% / 100% | 100% / 100% | ≥ 90% / ≥ 95% |
| Faults beside a payload found | 100% | 100% | reported |
| Floor within 0.05 | 100% | 100% | reported |
| Largest fit residual | 0.457 N m | 1.5e-7 N m | reported |

**All five verdicts met on both robots.** Every joint's median and 90th-percentile error rounds to 0 at four decimals. G1's left hip pitch drew no strength single, so that cell is empty.

**The one miss, diagnosed** (H1 condition 151: both hip yaws weak, 0.69 and 0.65):
- **What came back:** losses 0.195 and 0.220 for true 0.307 and 0.355, a false payload of 0.25 kg, and the residual of 0.457 N m (every other fit below 3e-7).
- **Cause:** the optimizer stopped after three Jacobians on its step-size test. Its finite-difference slopes, taken with steps of 1e-4, were poor for this robot. A tighter step test (`xtol` 1e-12) stayed stuck.
- **What recovers it exactly:** restarting from where it stopped, a step of 1e-3, three-point differences, or Jacobian scaling. Each gives 0.3069 and 0.3547, payload 0, residual ≤ 1e-8.
- **Fix, for later stages:** refit from the result while the residual stays above 1e-4 N m. The residual tells a stuck fit apart, so the fix costs time only where needed. The recorded verdicts stand as run.

**Floor friction is read through MuJoCo's soft contacts, not through slipping** (H1, 0.75 floor, throwaway seeds).
- **The feet do slip a little:** 4.6% of samples use more than 95% of the friction cone, and foot speed in contact is 1.3 cm/s median.
- **But the fit doesn't need the slip:** on the 1,600 samples where every foot uses under half its cone, a twin with floor 0.825 or 1.0 already mispredicts the acceleration by 12 or 46 (median, rad/s or m/s²); the true floor gives 5e-12.
- **Why:** MuJoCo's pyramidal cone softens the friction directions by an amount that depends on μ.

So the floor result is a property of the simulator. A real planted foot carries no friction signal, and Step 2 must read the floor only from slipping samples, or not at all. The same caution applies to the joints: c is pinned partly through MuJoCo's soft friction law, which a real joint need not follow.

**What this does and does not show.** With the true state and the simulator's own solver, 32 s of quiet walking holds enough excitation to pin every leg joint's strength and friction, a payload and the floor on both robots. That includes two faults at once, and a payload beside a weak joint, where the 5-nearest look-up confused the two on G1 (Stage BV).

It does not show that real sensors carry the same information. That is Step 2, which should remove the oracle one piece at a time:
1. noisy angles, with speed from smoothed angles;
2. no true pelvis velocity;
3. no true contacts;
4. encoder offsets added;
5. a twin whose friction and contact laws differ from the simulator's.

## Stage IB: Stage ID with no contact model and no friction law (`identify_free.py`), fixed before any Stage IB seed was run

Written 2026-12-19 after Stage ID. Stage ID read the floor through MuJoCo's soft contacts, and read friction through MuJoCo's soft friction law. Neither would carry over to a real robot. This is still Step 1 (true state); it must pass before any noise is added.

1. **Conditions:** Stage ID's recipe on fresh seeds. BASE is 8,100,000 for H1 and 8,400,000 for G1, giving 240 per robot. Quiet walks use seeds BASE + 100,000 + 100 × condition + walk, 4 walks each.
2. **Samples:** every physics step from the first, kept only when all of these hold:
   - exactly one robot body touches the floor;
   - nothing else is in contact;
   - every leg joint is more than 0.01 rad inside its range.

   Within a sample, a joint is left out where its command is at the torque limit.
3. **Contact removed by algebra.** The nominal model's equation of motion is evaluated at the true state and acceleration, and the 6 base rows give the touching body's wrench. Each joint's missing torque is its row minus that wrench's share. The payload's per-kg signature is found the same way.
   - The model also gives the floating base a dry friction of 0.1, which no real pelvis has. Its force is taken from the simulator and removed from the base rows, the one use of solver output.
   - No floor friction is fitted or needed.
4. **No friction law.** missing = −λ × command + f + Δm × per_kg, where f is any torque with |f| ≤ c, the one rule all dry friction obeys.
   - A linear program (HiGHS) finds the λ, c and Δm that make every sample fit and minimise Σ c / the joint's quiet-walking torque.
   - Bounds: λ ∈ [−0.5, 1], c ≥ 0, Δm ∈ [−5, 20].
   - The friction reported is ĉ minus the nominal 0.1.
5. **Correctness, verdicts and reports:** as in Stage ID.
   - The bounds are 0.05 for λ, 0.10 of quiet torque for c, and 0.3 kg for Δm.
   - The verdicts are named IB1–IB5, the same bars as ID1–ID5, each on both robots.
   - There is no floor and no fit residual. A condition with no usable samples counts as missed.
6. **Kill rule:** as in Stage ID. Step 2 (noisy sensing) starts only if IB1–IB5 are met.
7. **Known before the run, said plainly:**
   - **The first draft read healthy joints at up to 0.34 N m** where 0.1 is the most possible. The cause was the floating base's dry friction leaking through the wrench; after removing it, healthy joints read exactly 0.100.
   - **Then 18 throwaway conditions came back exact on both robots.** They used seed 1,000,000 + 100 × case + walk, and covered healthy robots, knee friction 2×, a strength + friction double, two friction faults, both hip yaws weak (Stage ID's stalled fit), friction beside a payload, a weak ankle beside a payload, friction on a 0.72 floor, and a 3° slope with strength 0.35.
   - **A linear program cannot stall the way Stage ID's fit did.**
   - **This is again a minimal increment.** Its value is that the method no longer depends on any simulator rule a real robot lacks, so Step 2 can be built on it.

## Stage IB results (`results/identify-free.json`): fresh seeds, read once (H1, then G1)

| | H1 | G1 | Bar |
|---|---|---|---|
| IB1 strength singles found | 100% (48) | 100% (48) | ≥ 90% |
| IB2 friction singles found | 100% (48) | 95.8% (46); 1.5–2× sizes 75% | ≥ 90% |
| IB3 unfaulted joints clean | 100% | 100% | ≥ 95% |
| IB4 doubles, both found | 97.9% (47) | 93.8% (45) | ≥ 90% |
| IB5 payloads found / no false payload | 100% / 100% | 100% / 100% | ≥ 90% / ≥ 95% |
| Faults beside a payload found | 100% | 95.8% (23) | reported |
| Single-stance samples per robot | 15,183 | 17,586 | reported |

**All five verdicts met on both robots, with no contact model, no floor, and no friction law.** Every joint's 90th-percentile error rounds to 0, except G1 right hip yaw, which found 1 of 2 friction singles.

**Scored strictly (both values right on every faulted joint), not pre-registered:**
- strength singles 48 and 48;
- friction singles 48 and 45;
- doubles 47 and 45;
- faults beside a payload 24 and 23.

The bars still hold. The pre-registered score for a single fault checked only the faulted value, so it missed a false reading of the other kind on the same joint. Stage ID has no such case.

**Every miss, diagnosed.** There are 8 of 223 friction-fault joints (H1 1 of 115, G1 7 of 108), all with friction 1.3–2.0× quiet torque, 6 of the 8 at a hip yaw.
- **What came back:** each read a false strength loss of 0.21–0.35 on the same joint, and friction too low by 0.12–0.31 of quiet torque in the 5 that missed.
- **The data did hold the truth.** The true friction reached its full size within the kept single-stance samples in every one of these (simulator force log).
- **The cause is a real ambiguity under the law-free rule.** While a joint is held, a weak motor and friction holding against the motor are the same data. The linear program, minimising Σ c, chose the explanation with weakness. That alternative fits every sample, so with only |f| ≤ c known, nothing in this data can rule it out.
- **Tested and rejected: "friction opposes motion"** (f × speed ≤ 0 where |speed| > 0.05 or 0.01 rad/s). MuJoCo's true friction pushes along the motion in 3.5–5.8% of such samples: its soft friction holds a slowly moving joint against the motor. So the rule makes the truth infeasible on this simulator. A real joint that slides obeys it, so it may still serve on hardware.
- **What can resolve it:**
  - (a) more varied loading, so heavy friction slides under the motor in both directions. This is the active probe of Step 2.
  - (b) a friction law measured on a bench, as Stage ID used.
  - (c) an honest flag: a second linear program per joint can give the range of λ consistent with near-minimal friction, and report "weak or sticky, cannot tell" when that range is wide.

**What this does and does not show.** Given the true state, single-stance walking identifies every leg joint's strength and friction and a payload, using only rigid-body algebra and the bound |f| ≤ c. That leaves nothing that depends on MuJoCo's contact or friction rules, apart from removing the base friction artifact. The limit is joints that rarely slide under load, where heavy friction can pass for weakness.

Step 2 adds sensor noise one piece at a time, each passive and with an active probe, and includes the ambiguity flag.

## Stage SN: Stage IB's identification from what a robot can sense (`identify_sensed.py`), fixed before any Stage SN seed was run

Written 2026-12-19 after Stage IB. This is Step 2: the true state is taken away one piece at a time, at two noise levels, for quiet walking and for a probe of changing commands.

1. **Conditions:** Stage ID's recipe on fresh seeds, 240 per robot. BASE is 8,700,000 for H1 and 9,000,000 for G1.
   - Each condition gets 4 quiet 10 s walks (seeds BASE + 100,000 + 100 × condition + walk) and 4 probed ones (+50).
   - **The probe:** the seed's command for the first second, then nine 1 s commands within the trained range: forward 1 m/s, stop, step left 0.3, step right 0.3, forward 0.5 turning left 0.5, then turning right, turn left on the spot, turn right on the spot, forward 1.
   - Each walk is recorded once at the physics rate. Every rung is computed from that same recording. Noise uses generator (BASE, condition, rung, noise level, probe).
2. **Rungs, each adding to the one before:**

   | Rung | What the fit is given |
   |---|---|
   | true | the simulator's state, as in Stage IB |
   | blur | the exact equation at every step, each term then smoothed by the Gaussian below: what smoothing alone costs |
   | angles | joint angles with uniform noise; joint angle, speed and acceleration from that Gaussian (σ = 10 steps, 20 ms) and its derivatives; the pelvis's true speed and acceleration, smoothed the same way |
   | imu | plus a gyro (speed, and acceleration as its smoothed derivative) and an accelerometer, rotated by an orientation with a fixed roll and pitch error per walk; pelvis linear speed from the stance leg, its foot assumed still |
   | contact | plus single stance read from the feet's heights: the lower foot is the stance foot when the other is more than 0.02 m higher. No knowledge of other contacts |

   **Noise** (uniform, ±):

   | Level | Angle | Gyro | Accelerometer | Tilt error |
   |---|---|---|---|---|
   | real | 0.001 rad | 0.02 rad/s | 0.05 m/s² | 0.01 rad |
   | worst | 0.01 rad (the policy's training noise) | 0.2 rad/s (training) | 0.5 m/s² | 0.05 rad (training gravity noise) |

   The real column is an assumption near the spec sheets of good encoders and MEMS IMUs, not a measured robot.
3. **One smoothing for both sides.** Past the true rung, every term of the equation passes once through the same Gaussian: the commanded torque, the base-friction artifact (Stage IB) and the accelerations.
   - A sample needs its stance body unchanged, and every command below the torque limit, for 3σ either side.
   - The Gaussian's weights are positive, so a smoothed friction torque still obeys |f| ≤ c. Smoothing lowers the peak that c is read from, though: that is what the blur rung measures.
4. **Fit:** Stage IB's linear program with slack. |missing + λ command − Δm per_kg| ≤ c + s, s ≥ 0, minimising Σ (c + Σ s / (0.02 × N)) / quiet torque, so about 2% of a joint's samples may lie outside c. It uses every 5th step.
5. **Scoring:** Stage ID's bounds. Single faults are scored strictly (both values on the faulted joint must be right). "Faulted right" is the share of all faulted joints with both values right.
6. **Verdicts, fixed now, on both robots:**
   - **SN1–SN5:** ID1–ID5's bars at the full-sensing rung (contact, real noise) on quiet walks. That is the question of whether identification survives realistic sensing.
   - **SN6:** under the probe at that rung, faulted right is at least 5 points higher than on quiet walks.

   Every other rung, noise level and walk type is reported, per joint as in Stage ID. The falls of each walk type are reported too.
7. **Kill rule:** if SN1–SN5 fail, the rung where they first fail names the bottleneck. Its cause is diagnosed and a fix pre-registered before Step 3.
8. **Known before the run, said plainly** (throwaway seeds 1,000,000 + 100 × case + walk, 6 conditions per robot):
   - **The first draft smoothed only the angles,** not the command, and read healthy joints at up to 7× their quiet torque. Smoothing both sides fixed that.
   - **A second draft smoothed the equation's terms after the state, smoothing the accelerations twice.** It read healthy joints at up to 0.56.
   - **Splitting the remaining error** (G1 double):
     - exact physics, then smoothed: strength exact, healthy joints exact, payload exact, but friction 1.0 read 0.75;
     - the per-term approximation adds a median 0.01–0.03 of quiet torque, but 0.12 at G1's right ankle roll, the weakest joint (2 N m).
   - **At real noise, the smoke checks gave:**
     - healthy joints at up to 0.12–0.25 of quiet torque;
     - payload errors of 0.3–0.8 kg;
     - friction faults at 0.6–1.0 of their size;
     - strength within 0.01.
   - **So SN2–SN5 are expected to be hard to meet.** This stage's main product is the ladder: which rung costs what.
   - **The true rung here differs from Stage IB:** slack and every 5th step. In the smoke checks it let a heavy friction take a false strength loss of 0.30 (H1 right knee).
   - **The 0.02 m stance cut-off was chosen on throwaway walks against the true contacts.** It keeps 81% of H1 and 88% of G1 true single stance, and 99.7% and 98.9% of what it keeps is single stance on that foot. 0.03 kept only 45% on H1.
   - **Not in this stage:** encoder offsets, mass and centre-of-mass spread, a leftover-error alarm, and the "weak or sticky" flag. These are Step 2B.

**Stage SN amendment, before any result was read.** The first run stopped while writing H1's summary: a non-finite number, from an empty share or a median over missing fits. Missing fits now count as an infinite error (a miss), non-finite summary numbers are written as null, and the count of fits with no samples is reported per rung. H1's 240 recorded conditions were kept unread and the run resumed.

## Stage SN results (`results/identify-sensed.json`): fresh seeds, read once

**SN1–SN6 not met, on either robot.** Strict scores on quiet walks:

| Rung | Strength H1 / G1 | Friction | Unfaulted clean | Doubles | Payload found / no false | Faulted right |
|---|---|---|---|---|---|---|
| true | 1.00 / 1.00 | 0.71 / 0.90 | 1.00 / 1.00 | 0.79 / 0.88 | 1.00, 1.00 / 1.00, 1.00 | 0.86 / 0.94 |
| blur | 1.00 / 1.00 | 0.48 / 0.48 | 0.99 / 1.00 | 0.58 / 0.50 | 0.96, 0.99 / 1.00, 1.00 | 0.73 / 0.71 |
| angles, real | 0.69 / 0.67 | 0.48 / 0.27 | 0.77 / 0.65 | 0.40 / 0.10 | 0.56, 0.70 / 0.17, 0.11 | 0.60 / 0.44 |
| imu, real | 0.58 / 0.60 | 0.46 / 0.23 | 0.63 / 0.52 | 0.38 / 0.10 | 0.50, 0.74 / 0.83, 0.74 | 0.56 / 0.38 |
| **contact, real** | **0.48 / 0.52** | **0.42 / 0.23** | **0.63 / 0.51** | **0.19 / 0.08** | **0.63, 0.69 / 0.69, 0.63** | **0.42 / 0.34** |
| contact, worst | 0.00 / 0.00 | 0.00 / 0.06 | 0.00 / 0.00 | 0 / 0 | 0, 0 / 0, 0 | 0.00 / 0.01 |

- **The probe** at the contact rung, real noise: faulted right 0.40 (H1) and 0.35 (G1), against 0.42 and 0.34 quiet. No gain (SN6).
- **Falls:** of 960 walks per robot and walk type, H1 73 quiet and 72 probed, G1 27 and 28.
- **Fits with no usable samples:** 1–3 H1 conditions per smoothed rung, none on G1.

**Diagnosis, rung by rung:**
1. **true → blur: smoothing alone halves the friction faults found (0.71 → 0.48 H1, 0.90 → 0.48 G1).** It does so with strength, unfaulted joints and payload still exact. Friction that changes direction inside the 60 ms reach of the Gaussian loses its peak, and c is read from the peak. This is the largest single loss, and it happens without any noise.
2. **blur → angles at real noise: the second loss.** It is mostly a stable offset.
   - On the 24 healthy robots at the contact rung, unfaulted friction reads 0.03–0.22 of quiet torque too high, with a spread across robots ≤ 0.04 (mostly ≤ 0.02). Strength reads 0.00–0.03 high, spread ≤ 0.017; payload −0.11 to −0.19 kg, spread 0.11–0.19.
   - The fit reads c from the top 2% of the residual, and noise lifts that by about its own size.
   - Exploratory, subtracting a leave-one-out baseline from the other healthy robots, at the contact rung (quiet; probe within 0.06):

     | | H1 | G1 |
     |---|---|---|
     | Strength found | 0.81 | 0.88 |
     | Unfaulted clean | 0.91 | 0.95 |
     | Payload found / no false payload | 0.71 / 0.77 | 0.90 / 0.88 |
     | Friction found | 0.40 | 0.33 |
     | Faulted right | 0.56 | 0.60 |

     The baseline mends strength, cleanliness and G1's payload. Friction stays capped by blur.
3. **The worst noise (0.01 rad, the policy's training noise) wipes out everything.** Double differentiation turns it into accelerations about 10× larger than at real noise, and healthy joints read up to 1.8 of quiet torque.
4. **The true rung here falls short of Stage IB** (friction 0.71 against 1.00 on H1). The slack and the every-5th-step thinning let heavy friction trade for false strength more often.
5. **The probe does not help,** because the binding limit is blur, not excitation.

**Fixes to pre-register next:**
- **(a) A healthy baseline from separate walks** of known-healthy robots: a fleet's day-1 calibration, not this stage's own healthy robots.
- **(b) Friction read without blur.** Unknown per-step friction torques with |f_t| ≤ c, constrained so that their Gaussian smoothing matches the smoothed equation: a deconvolution inside the linear program. On exact data, only the true friction satisfies it.
- **(c) The hard linear program where there is no noise,** and slack only where there is.
- **(d) Optionally, measured joint speed** (motor drivers report it), so acceleration needs one differentiation instead of two, allowing a narrower Gaussian.

## Stage SN2: Stage SN with every fixable failure fixed (`identify_sensed2.py`), fixed before any Stage SN2 seed was run

Written 2026-12-19 after Stage SN. Settings were chosen by kill-tests on throwaway seeds (walks 1,100,000–1,300,000 + 1000 × case + walk, 15 robots per kind: 3 healthy calibration robots, then healthy, weak, frictional, double and payload robots).

**Corrections to Stage SN's record, found by the kill-tests:**
- **Stage SN's gyro path lagged half a step.** It took the pelvis's angular acceleration as a centred derivative of smoothed gyro speed. MuJoCo integrates v[t+1] = v[t] + h a[t], so a centred difference returns the mean of a[t] and a[t−1] against the command at t. Its imu and contact rungs carry that error. The joint-angle path was not affected, since the second difference of positions is exact under this integrator. On a healthy H1 at zero noise, σ = 3, the lagged derivative reads friction up to 0.48 of quiet torque; the forward difference reads 0.027.
- **Stage SN's stance test used the ankle bodies' heights.** A foot pitched toe-down can touch while its ankle sits 2 cm up (G1: violations up to 2.24 of quiet torque, all in windows where the "lifted" foot touched). It also cannot see H1's feet touching each other: that is H1's only self-contact, in 15 of 20,000 steps, and each one wrecks the fit.
- **Joint stops were checked only at the sampled step,** not across the smoothing window. A stop hit inside the window leaks its force into the sample: up to 7.4 of quiet torque in an H1 that fell.
- **The last second before a fall** is a stumble where the dynamics at the smoothed state no longer match the smoothed dynamics.
- **Stage SN's fixes (b) and (c) are not taken.**
  - (c): the hard fit is exact on clean samples, but a single wrong sample wrecks it. With the fixes above, slack 0.02 still matched or beat it.
  - (b): deconvolution was not tested; the first kill-test crashed (a harness bug: one diverging forward simulation stopped the pool, and nothing was saved). It is dropped for this stage because of the limit below, which deconvolution would make worse by amplifying noise. It stays open.
- **The limit that remains is information, not a bug.** MuJoCo's dry friction is soft: a heavy friction acts mostly as a speed-dependent drag below c and reaches c only in brief peaks. On a true-state H1 with knee friction 1.0 × quiet torque, only 13–18% of sliding samples sit within 1% of c; on G1, 57–76%. The true state catches the peaks; any smoothing wide enough for real noise flattens them, so c reads low and a false weakness takes up the rest. With the true contacts and zero noise, H1's knee reads exactly at σ = 1 (λ 0.000, friction 1.001), and at σ = 3 it already reads λ 0.16.

**Protocol:**
1. **Conditions:** Stage ID's recipe on fresh seeds, 240 per robot. BASE is 9,300,000 for H1 and 9,600,000 for G1, walks as in Stage SN (4 quiet, 4 probed, same probe).
   - Plus 6 healthy calibration robots per robot, conditions 240–245, on their own walks.
   - Their mean fit, per configuration, is subtracted from every test fit: a fleet's day-1 calibration, not the test's own healthy robots.
2. **Sensing:**
   - joint angles, joint speed as the motors report it, gyro, accelerometer and orientation, each noisy;
   - every signal is smoothed once by one Gaussian (σ = 5 steps, 10 ms), the command included;
   - joint and pelvis angular acceleration is the forward difference of smoothed speed;
   - the pelvis's linear speed is set to zero, which Galilean invariance allows (checked to 1e-14).
3. **Single stance:**
   - one foot's lowest collision point is more than 0.02 m above the other's;
   - the feet's collision shapes are more than 0.01 m apart;
   - no joint is within 0.01 rad of its stop;
   - it is not the last second before a detected fall;
   - and all of this holds for 3σ either side.
4. **Noise** (uniform, ±):

   | Level | Angle | Joint speed | Gyro | Accelerometer | Tilt |
   |---|---|---|---|---|---|
   | real | 0.001 rad | 0.02 rad/s | 0.02 rad/s | 0.05 m/s² | 0.01 rad |
   | worst | 0.01 rad | 0.2 rad/s | 0.2 rad/s | 0.5 m/s² | 0.05 rad |

   Also **none** (the true state and contacts, as in Stage IB) and **zero** (this sensing chain without noise), each quiet and probed.
5. **Fit:** Stage SN's linear program (slack 0.02, every 5th step).
6. **Scoring:**
   - Stage ID's bounds, strict.
   - **The flag:** a joint that reads both weakness above 0.05 and friction above 0.10 of quiet torque is reported as "weak or sticky". Reported: the share of unfaulted joints flagged, and the share of faulted-joint misses that carry the flag.
   - **"Kind found":** the share of single faults whose joint at least shows its kind (strength: weakness above 0.05; friction: friction above 0.10).
   - Each score is also reported without the baseline.
7. **Verdicts, fixed now, on both robots, at quiet walks with real noise:**
   - **SN2-1 to SN2-5:** ID1–ID5's bars.
   - **SN2-6:** the probe raises faulted right by at least 5 points.
   - **SN2-7:** the flag lands on at most 1% of unfaulted joints.
   - **SN2-8:** kind found ≥ 0.9.

   Worst noise is reported as a stress test, not a verdict (it is 10× the real column, and the policy's training noise).
8. **Expected, from the kill-tests (12 test robots per robot, real noise, these settings, with the baseline):**

   | | H1 | G1 |
   |---|---|---|
   | Faulted right | 0.73 | 0.64 |
   | Unfaulted clean | 0.98 | 1.00 |
   | Payload | 1.00 | 1.00 |
   | Flags on healthy or right joints | 0 | 0 |

   Every miss there was friction at 1.0–1.5 × quiet torque on a hip pitch, knee or ankle, read at 0.4–0.9 of its size; mostly flagged.
   - **So SN2-2 (friction found ≥ 0.9) and SN2-4 (doubles ≥ 0.9) are expected to fail.** Stage ID's friction sizes run to 2 × quiet torque, past what this sensing can read.
   - SN2-1, SN2-3, SN2-5, SN2-7 and SN2-8 are expected to pass.
   - SN2-6 is unknown.

## Stage SN2 results (`results/identify-sensed2.json`): fresh seeds, read once

**Met: SN2-1 (strength), SN2-3 (unfaulted joints), SN2-7 (flag honesty), SN2-8 (kind found). Not met: SN2-2 (friction), SN2-4 (doubles), SN2-5 (payload, on H1 only), SN2-6 (probe).** As predicted, except SN2-5, which was expected to pass.

Quiet walks, real noise, strict, with the day-1 baseline (Stage SN's same rung in brackets):

| | H1 | G1 |
|---|---|---|
| Strength found | **0.96** (0.48) | **1.00** (0.52) |
| Friction found | 0.35 (0.42) | 0.35 (0.23) |
| Unfaulted clean | **0.98** (0.63) | **0.99** (0.51) |
| Doubles found | 0.44 (0.19) | 0.44 (0.08) |
| Payload found / no false payload | 0.88 / 0.78 (0.63 / 0.69) | **0.98 / 0.98** (0.69 / 0.63) |
| Payload with fault (fault right) | 0.88 | 0.58 |
| Faulted right | 0.69 (0.42) | 0.65 (0.34) |
| Flags on unfaulted joints | 0.000 | 0.003 |
| Misses carrying the flag | 0.92 | 0.79 |
| Kind found | 0.96 | 0.92 |

- **Without the baseline** at the same rung: strength 0.35 / 0.69, unfaulted clean 0.40 / 0.60, faulted right 0.40 / 0.47. The baseline is most of the gain.
- **Friction found by size,** as a share of quiet torque:

  | Size | H1 | G1 |
  |---|---|---|
  | 0–0.5 | 0.91 | 0.88 |
  | 0.5–1 | 0.67 | 0.44 |
  | 1–1.5 | 0.22 | 0.14 |
  | 1.5–2 | 0.05 | 0.00 |

- **The other rungs** (faulted right, quiet / probe):

  | Rung | H1 | G1 |
  |---|---|---|
  | none (true state, slack fit) | 0.87 / 0.88 | 0.93 / 0.94 |
  | zero (this sensing, no noise) | 0.74 / 0.74 | 0.75 / 0.76 |
  | real | 0.69 / 0.69 | 0.65 / 0.69 |
  | worst | 0.20 / 0.26 | 0.25 / 0.22 |

  Friction found at zero noise is 0.42 (H1) and 0.54 (G1): **most of the friction loss is the 10 ms smoothing and the stricter stance rule (about 45% of the true rung's samples), not the noise.**
- **At worst noise,** 8% (H1) and 3% (G1) of unfaulted joints carry the flag.
- **Falls,** of 960 walks: H1 39 quiet and 37 probed, G1 35 and 29. Fits with no samples: up to 3 H1 conditions and 1 G1 condition per rung.

**Diagnosis:**
1. **Friction (SN2-2) and doubles (SN2-4):** the information limit pre-registered above. Friction up to half the quiet torque is found 88–91% of the time. Beyond one quiet torque it is rarely read at full size, and 79–92% of misses carry the "weak or sticky" flag instead of a wrong name. The doubles fail through their friction halves.
   - Even the true rung reads H1's friction at only 0.63 with the 2% slack: Stage IB's hard fit read 1.00. The slack trims the very peaks c is read from.
2. **Payload on H1 (SN2-5): scatter, not bias.**
   - On the 48 unloaded robots (healthy, floor, slope), H1's raw payload reads −0.29 kg at real noise against a calibration mean of −0.30, so the baseline removes the bias.
   - The spread from robot to robot is 0.19 kg (0.055 at zero noise; G1 0.068). A ±0.3 kg bar then misses about a fifth.
   - Probed walks halve the spread (0.107 kg) and pass (payload found 1.00, no false payload 0.91). So it is data-limited: more varied walking, or quiet and probed walks fitted together, should fix it.
3. **Probe (SN2-6):** faulted right rises by only 0.01 (H1) and 0.03 (G1), short of the 5-point bar. The binding limit is smoothing, which more varied commands do not lift.

**What remains fixable, and what does not:**
- **H1 payload:** fit on more and more varied walking (quiet + probed together). Testable.
- **Heavy friction:** limited by sensor noise against smoothing width. With zero noise and the true contacts, σ = 1 reads H1's heavy knee exactly. What is not yet known is how good the encoders must be to read it. That is a sensor-requirement curve (noise scale × σ), worth measuring as a spec, not a fix.
- **The slack:** trades heavy-friction peaks for robustness to wrong samples. With wrong samples now removed at the source, a smaller slack may help. Testable on throwaway seeds.

## Stage MG: danger read from a small, safe disturbance, with no fault library (`margin.py`), fixed before any Stage MG seed was run

Written 2026-12-20. The 32 s look-up ranks danger well only for change kinds its library holds. On this stage's sample (below), with each robot's own kind left out of the library, its Spearman falls from 0.74 to 0.28 (H1) and from 0.75 to 0.25 (G1), and it finds 24% and 43% of the dangerous robots instead of 83% and 89% (computed from recorded runs before this stage, as the bar). Stage MG asks whether the robot's response to a disturbance too small to fell it tells its danger without any library, as a fall clinic or a cardiac stress test reads a margin without pushing to failure (early-warning signals of lost control: arXiv 2512.20868, 2607.25370).

**Protocol:**
1. **Robots,** per walker, drawn without replacement from stream (BASE, 2); BASE is 10,000,000 (H1) and 10,300,000 (G1):
   - 36 healthy reference robots, which set each feature's scale and the flag line, and 24 healthy test robots;
   - silent robots (no fall in their 24 quiet walks): 60 weaker motors and 60 added frictions (Stage ST), 60 encoder offsets (Stage CO), 24 each of floor, slope, payload and all four (Stage BV), 24 mass spreads (Stage BM; Stage BV's mass robots all share one draw and are left out).
   - **Danger** is Stage HB's: Δ against the averaged healthy fall chance on each robot's own 160 pushes of 1.25; dangerous if Δ ≥ 0.10 with p < 0.05. The sample holds 42 dangerous robots on H1 (8 strength, 15 friction, 13 offset, 6 mass spread) and 56 on G1 (29, 5, 17, 2 floor, 3 mass spread).
2. **Probes,** two arms, each at three sizes, 16 runs per arm and size, each run its own seed (BASE + 100 × robot + 16 × (3 × arm + size) + k), the probe at the seed's mishap time (2–6 s) in its direction:
   - **command:** the commanded velocity steps by 0.5, 1.0 or 1.5 m/s (clipped to ±1, the training range) for 1 s, then returns. No hardware: a self-check.
   - **push:** a 200 ms pelvis force of 0.2, 0.3 or 0.4 m/s per kg, the physics bound.
   - Sizes were set by a healthy-only screen on throwaway seeds (777,000–778,143): healthy falls 0/72 at command 0.5–1.5 on both walkers (2.0 felled 6/144 H1s), 0/144 at push 0.2–0.3 and 1/144 at 0.4 on both (0.75 felled 5/72 H1s).
3. **Readings,** from what the robot senses (the walker's training noise in the gyro and gravity reading) and the torques it commands, over 1 s before and 2 s after the probe start:
   - **tilt:** peak of the sensed tilt (5-row moving mean) after, minus its mean before;
   - **gyro:** mean |roll, pitch rate| after, minus before;
   - **effort:** peak over leg joints of |commanded torque| / torque limit after.
   - A fall within 3 s of the probe is recorded as such.
4. **Score:** each feature's mean over a robot's upright probe runs, scaled by the reference robots' mean and spread; the score is the mean of those over features and sizes. Nothing is fitted to any danger. A robot is flagged if any probe felled it or its score passes the reference robots' 95th percentile; a probe fall ranks as the highest danger.
5. **Comparison:** the 32 s look-up (5 nearest, flag above 5 points) over every recorded non-twin robot of Stage HB's eight stages, with each test robot's own change kinds left out ("unseen"), and with only the robot itself left out ("seen", reported only).
6. **Verdicts, fixed now, per arm, on both walkers (all sizes pooled):**
   - **MG1:** probe Spearman minus unseen look-up Spearman, 95% paired bootstrap interval above 0 (2,000 draws over robots).
   - **MG2:** probe Spearman ≥ 0.5.
   - **MG3:** ≥ 80% of dangerous robots flagged, ≤ 10% of healthy test robots and ≤ 10% of safe changed robots (floor, slope, payload, all, mass spread with no danger).
   - **MG4:** healthy robots fall in ≤ 1% of probe runs at every size.
   - **Stop rule:** if no arm meets MG1 and MG2 on both walkers, the library-free margin is dropped and the paper is written with the look-up and this stage as its limit.
   - Reported, not verdicts: each size alone, each kind, each feature's direction, probe falls of changed robots.
7. **Expected (a guess, recorded so it can be wrong):** the push arm ranks weaker motors and frictions on the loaded joints (Spearman 0.4–0.6) and beats the unseen look-up; offsets are harder; the command arm reads less (0.2–0.4); mass spread and slippery floors are too few (6 + 0 and 3 + 2 dangerous) to judge. MG3's 80% is unlikely. Cost: about 25 minutes on 18 workers.

**Harness fix before any Stage MG result was read:** the first run stopped at its first checkpoint save, with nothing saved: a probe that felled a robot recorded NaN readings, which the checkpoint (rightly) refuses. It now records null, read as NaN when scored. Nothing else changed.

## Stage MG results (`results/margin.json`): read once

Per walker, 300 silent changed robots (42 dangerous on H1, 56 on G1) and 24 healthy test robots, against Stage HB's dangers. Sizes pooled:

| | H1 push | H1 command | G1 push | G1 command | Look-up, kind unseen (H1 / G1) | Look-up, kind seen |
|---|---|---|---|---|---|---|
| Spearman | 0.35 [0.25, 0.46] | 0.25 | 0.33 [0.21, 0.44] | 0.22 | 0.28 / 0.25 | 0.74 / 0.75 |
| Minus unseen look-up | +0.08 [−0.04, 0.20] | −0.03 | +0.08 [−0.08, 0.24] | −0.03 | | |
| Dangerous found | 69% | 67% | 77% | 52% | 24% / 43% | 83% / 89% |
| Healthy flagged | 8% | 13% | 13% | 8% | 0% / 0% | 0% / 0% |
| Safe changed flagged | 14% | 30% | 14% | 24% | 1% / 11% | 2% / 1% |
| Healthy probe-run falls, worst size | 0% | 0.5% | 0.2% | 0.1% | | |

- **MG1, MG2 and MG3 not met** on either walker for either arm; **MG4 met**. The stop rule applies: the library-free margin is dropped.
- No single size does better (best: H1 push 0.4, 0.37). The mass-spread and floor dangers (6 + 0 on H1, 3 + 2 on G1) are mostly missed: push finds 4 of 6 and 0 of 5.

**Diagnosis (exploratory, on the recorded runs, then one throwaway check):**
1. **A bug in one reading.** Tilt was arccos(−g_z) of the noisy gravity reading. Near upright arccos(1 − ε) ≈ √(2ε), so the ±0.05 training noise alone reads about 0.13 rad at every probe size: the reading measured noise. Gyro and effort grew with size as they should.
2. **Effort is reliable but uninformative.** Split-half reliability 0.85–0.93 over a robot's 48 runs, yet Spearman 0.22–0.27 with danger. It moves with any static change (an encoder offset shifts the posture's torques), which is why 51–62% of safe H1 offset robots were flagged. Its within-kind ranks for offsets (0.67–0.72) are a quiet-walking reading, not a margin.
3. **The response's growth with probe size carries nothing** (largest minus smallest size: −0.16 to +0.10 on every reading). No sign of critical slowing down at safe sizes.
4. **Probe readings carry less danger than quiet walking.** In a leave-kind-out 5-nearest look-up inside this sample: probe 0.08 (H1) and 0.14 (G1), quiet 32 s 0.41 and 0.21; with kinds seen: 0.21 and 0.25 against 0.66 and 0.61. Adding probe readings to quiet ones lowers both.
5. **Upper bound with perfect sensors** (throwaway seeds 11,500,000 and 11,800,000, the same robots, 16 runs at the largest safe size of each arm, true tilt and true pelvis rates beside the corrected sensed tilt, atan2 of the gravity reading): the best reading is true tilt after a 0.4 push, 0.37 (H1) and 0.33 (G1). The corrected sensed tilt matches it (0.36, 0.30), so sensor noise is no longer the limit. Allowing for its split-half reliability (0.55, 0.37), even unlimited probes would reach only about 0.50 and 0.54.

**Verdict:** not fixable at safe sizes; an information limit, matching the biomechanics finding that local stability does not predict the largest perturbation a walker survives, and that early-warning signals appear only near the transition. A probe large enough to read the margin starts felling healthy robots (0.75 felled 5 of 72 healthy H1s). Fixing the tilt bug would not change any verdict, so no Stage MG2 is run. What this stage adds to the record: a library that lacks a robot's change kind loses most of its power (Spearman 0.74 → 0.28 on H1, 0.75 → 0.25 on G1), and a small safe disturbance does not replace it. A maker must simulate every fault kind into its chassis's library.

## Stage TW: each robot's own twin, identified from its quiet walking and pushed in simulation (`twin.py`), fixed before any Stage TW seed was run

Written 2026-12-20 after Stage MG. Stage MG found that a robot's danger shows only near the push that fells it, where a real probe is no longer safe. Engineers meet the same problem with bridges and answer it with a model: they update a finite element model from ambient vibration and load-rate the model, never the bridge (within 0 to −17% of conventional ratings in Caltrans-linked work). Stage TW does that for a walker. Stage SN2 identified each robot's strength losses, added frictions and payload from its sensed quiet walking; Stage TW pushes a simulated twin with exactly those values and asks whether the twin's extra falling predicts the robot's. No fault library is used, so a mix of faults or sizes the library never held costs nothing extra. No push has been run on these robots before.

**Protocol:**
1. **Robots:** Stage SN2's 240 test robots per walker (24 healthy, 48 weaker motors, 48 frictions, 24 payloads, 48 doubles, 24 payload with a fault, 12 floors, 12 slopes), as they were.
2. **Twins:** the healthy model with Stage SN2's quiet-walk, real-noise fit, less its calibration robots' mean (as in Stage SN2): each joint's strength loss λ > 0 (strength 1 − λ, at least 0.05), each added friction c > 0 (N m), and the payload (at least −2 kg). Nothing is thresholded or tuned. A robot without a fit has no twin and counts as not flagged. On throwaway seeds (123,000–123,035) a twin built from an exact fit fell on the same pushes as its robot, 36 of 36.
3. **Danger:** Stage HB's rule. The robot's 160 pushes of 1.25 (seeds BASE + 10,000 + i; BASE 12,000,000 for H1, 12,300,000 for G1) against the healthy robot's fall chance on the same pushes over 9 noise streams. The twin's danger is the same on its own 160 pushes (BASE + 20,000 + i), so the robot and its twin share no luck. Silent: no fall in 24 quiet walks (BASE + 100,000 + 100 × robot + i).
4. **Compared with** the 32 s look-up over every recorded non-twin robot of Stage HB's eight stages: all kinds seen, and each robot's own change kinds left out (Stage MG's rule).
5. **Scored on silent, non-healthy robots with a fit:** Spearman with danger (2,000 paired bootstrap draws over robots for differences); flagged if the predicted danger is above 5 points; dangerous found, healthy robots flagged, safe changed robots (payload, floor, slope with no danger) flagged; by kind. The labels' own ceiling: the Spearman between the danger read from even and from odd pushes, stepped up to 160 pushes.
6. **Verdicts, fixed now, on both walkers:**
   - **TW1:** twin minus unseen look-up Spearman, interval above 0.
   - **TW2:** twin minus seen look-up Spearman, interval above −0.10 (as good as a library that holds the kind, within 0.10).
   - **TW3:** ≥ 80% of dangerous robots flagged, ≤ 10% of healthy and ≤ 10% of safe changed robots.
   - **TW4:** Spearman ≥ 0.5 on the combinations (doubles, payload with a fault).
7. **Expected:** weaker motors are identified well (Stage SN2: 0.96–1.00), so their twins should fall like them. Heavy friction reads at a fraction of its size with a false weakness beside it; whether such a twin still falls like its robot is the open question. Floors and slopes are outside the twin's parameters and will read healthy. Guess: Spearman 0.6–0.75, TW1 met, TW2 and TW4 uncertain, TW3 missed on friction. Cost: about an hour on 18 workers.

### Stage TW results (read once, 2026-12-20)

All four verdicts met on both walkers.

| | H1 | G1 |
|---|---|---|
| Test robots (silent, changed, with a fit) / dangerous | 193 / 34 | 202 / 40 |
| Label ceiling (split-half, stepped up) | 0.93 | 0.92 |
| Twin Spearman | 0.85 | 0.89 |
| Look-up Spearman, kind seen / unseen | 0.86 / 0.38 | 0.80 / 0.24 |
| Twin − unseen (95% interval), TW1 | +0.47 (+0.34, +0.60) | +0.65 (+0.49, +0.81) |
| Twin − seen (95% interval), TW2 | −0.01 (−0.08, +0.05) | +0.09 (+0.03, +0.16) |
| Dangerous found: twin / seen / unseen | 85% / 85% / 18% | 100% / 90% / 45% |
| Healthy / safe changed flagged by the twin (TW3) | 0% / 0% | 0% / 4% |
| Combinations Spearman (TW4) | 0.95 | 0.91 |
| Twin flags (dangerous among them) | 49 (29) | 79 (40) |

Without a fault library the twin ranks danger as well as the look-up that holds the kind (better on G1), and near the labels' own ceiling. Robots with no fit (H1 3, G1 1) all fall in quiet walking (H1 danger +0.52 to +0.53), so they were never in the test; falling while walking quietly already says dangerous.

**Diagnosis of the misses and false alarms.** Both trace to one cause, the smoothing in Stage SN2's sensed fit, as item 7 expected:
- **H1's 5 misses are all friction** (danger +0.13 to +0.19, twin −0.07 to +0.03). The friction is always put on the right joint but read small, most on knees and ankles: 48–55 N m reads 10–16. Without noise or smoothing the same walks read 34–43; smoothed with no noise, 9–19; smoothed with real noise, 10–18. At the fit's smoothing width (σ = 5) the noise adds nothing and the smoothing loses the friction's brief peaks (Stage SN's limit). G1 reads its knees at 57–95% of size (right knee 57–73%) and some hip joints at 52–82%, its ankles in full; its frictions are small enough (≤ 17 N m) that no dangerous one was missed.
- **False alarms:** 20 of H1's 49 flags and 39 of G1's 79 were below the danger line. Most were somewhat worse than healthy (H1 16 of 20, G1 21 of 39 at +0.06 to +0.10). Truly fine (danger < 0.05) and flagged: H1 4 of 132, G1 18 of 136; most at 0.05–0.08, inside the twin's own push noise. G1's three largest (0.13–0.20) are robots with a sticky joint (one also carrying a payload) whose fit also read a weakness of 32–48% on that joint (Stage SN2's "weak or sticky" confusion), so the twin was weaker than the robot.

**Fix under test.** Smoothing is a known, fixed step, so its bias can cancel if the twin is matched to the robot through the same pipeline (indirect inference, as bridge models are updated against measurements): walk the twin quietly, sense, smooth and fit it exactly as the robot was, and adjust the twin until its fit equals the robot's. This works only if a larger true friction always reads larger. H1's right knee hints it may not (28 N m read 15, 50 N m read 10). A throwaway check on seeds 13,500,000+ (H1 knees and ankles, 0–60 N m, 2 robots each) is running; a fix is pre-registered only if the reading rises with the true friction.

**Fix checks (throwaway seeds, 2026-12-20/21): no fix; information limit.**
- **Is the reading monotone?** (seeds 13,500,000+, H1 knees and ankles, 0–60 N m, 2 robots each.) With real noise the fit's friction stops rising past about 20 N m: right knee 9–15 at 20 N m, 15–18 at 60; left ankle 8–13 at 20–60. Matching the twin's fit to the robot's through the same pipeline has nothing to lock onto, so indirect inference cannot work.
- **Tracking lag** (seeds 13,600,000+, 6 walks each, both walkers): H1's right knee lags 0.183 at 30 N m and 0.180–0.192 at 40–60 (scatter 0.015), while its danger goes from 0 to +0.13–0.17 over the same range. H1's ankles are flat. (G1's lags still rise to 40 N m, left ankle pitch 0.185 → 0.276, but G1 missed no dangerous friction.) On H1 the walk's one-second averages barely change as the robot grows fragile: hidden fragility again; the exact dynamics still carry it (the true-state fit reads 32–47 N m at 50–60 on the knees).
- **Lighter smoothing** (seeds 13,700,000+, σ = 1, 2, 3, 5 steps): readings rise, but so does the zero-friction floor (15 N m at σ = 1), and 30–60 N m still read within the robot-to-robot spread (right knee 23–30 at σ = 1, falling again at 60; right ankle flat at every σ). A false weakness on the sticky joint appears at every σ (up to 0.2–0.4 for each joint tested).
Large knee and ankle friction on H1 is not recoverable from quiet walking with good-encoder ("real") noise, 10 times below the policy's training noise, and weak versus sticky on one joint stays ambiguous (Stage SN2). How much better encoders would read it is the sensor-requirement curve Stage SN2 left open. H1's five misses and G1's largest false alarms are recorded as this limit, not fixed.

**What Stage TW does not test (to be stated wherever it is cited).** The robot and its twin share the simulator, the walker and the fault family: the twin's model is exact except for the identified values, and floors and slopes are the only changes outside it. A real robot adds model error (contact, actuator and mass errors no fit removes) that this stage cannot see. The result shows that identified values carry the danger, not that a twin of a real robot ranks it this well. A twin built on a deliberately wrong nominal model (every mass and inertia scaled 0.9–1.1, floor friction changed) would measure how much model error the ranking survives.

## Stage TM: Stage TW's twins on a wrong model of the robot (`twin_mismatch.py`), fixed before any Stage TM push was run

Written 2026-12-21. Stage TW's twin shared the robot's exact model; only the fault values were estimated. A maker's model of a real robot is wrong in its masses and in the floor it assumes. Stage TM gives the maker a wrong model and changes nothing else.

**Protocol:**
1. **The wrong model:** every body's mass and inertia scaled by 0.9–1.1, drawn as Stage BV's masses change draws it (seed 14,000,000 for H1, 14,300,000 for G1), and the floor's grip taken as 0.8 of the true one (inside Stage BV's healthy range, 0.7–1.3). One model per walker, as one model serves one chassis.
2. **Identification with it:** Stage SN2's quiet, real-noise fit, from the same walks and the same noise draws, with the wrong model in the inverse dynamics; less the mean fit of the same 6 healthy calibration robots, identified with the wrong model too (a maker calibrates its model on known-healthy units). On throwaway checks the true model reproduces Stage SN2's fits exactly (4 robots per walker), and the wrong model moves the raw payload by about −2.1 kg (H1) and −1.7 kg (G1) and strengths and frictions by at most 0.05 and 0.4 N m.
3. **Twins:** Stage TW's construction on the wrong model (payload divided by the pelvis's mass scale, which the model applies after it), pushed on Stage TW's 160 twin seeds, so each twin differs from its Stage TW twin only by the model.
4. **Danger:** the twin's falls less the wrong model's healthy robot's fall chance on the same pushes over 9 noise streams (the push's own and Stage HB's 8 replay streams). The robots' own danger, silence, the look-up and the scored robots are Stage TW's, read from its trials file. A robot the wrong model gives no fit is predicted 0.
5. **Verdicts, fixed now, on both walkers:**
   - **TM1:** wrong-model twin minus unseen look-up Spearman, 95% interval above 0 (still better than a library without the kind).
   - **TM2:** wrong-model twin minus Stage TW's exact twin Spearman, interval above −0.10 (the ranking survives the model error within 0.10).
   - **TM3:** Stage TW's TW3 flag rule on the wrong-model twin (≥ 80% of dangerous flagged, ≤ 10% of healthy and of safe changed).
6. **Expected:** calibration on healthy units should cancel most of the shared payload shift, so the fits change little; the twins' pushes differ more (masses, floor), and the baseline from the same wrong model should cancel the shared part. Guess: Spearman drops by 0.02–0.10; TM1 and TM2 met; TM3 met on G1, uncertain on H1 (its found rate was 85%). **Honest flag:** one moderate draw of model error per walker; a pass says moderate mass and floor errors do not break the ranking, not that any model error is harmless. Cost: about 2.5 hours on 18 workers.

## Stage TM results (`results/twin-mismatch.json`): read once, 2026-12-21

All three verdicts met on both walkers.

| | H1 | G1 |
|---|---|---|
| Wrong-model twin, Spearman | 0.84 | 0.89 |
| Stage TW's exact twin | 0.85 | 0.89 |
| **TM2:** wrong minus exact, 95% interval | −0.01 (−0.04, +0.02) | −0.00 (−0.04, +0.03) |
| **TM1:** wrong minus unseen look-up | +0.46 (+0.33, +0.60) | +0.65 (+0.49, +0.80) |
| **TM3:** dangerous found (exact) | 88% (85%) | 97.5% (100%) |
| Healthy flagged (exact) | 4%, 1 of 24 (0%) | 0% (0%) |
| Safe changed flagged (exact) | 2% (0%) | 0% (4%) |
| Model's healthy fall chance, true model → wrong | 0.54 → 0.48 | 0.40 → 0.34 |
| Mean fit change: strength, friction, payload | 0.004, 0.05 N m, 0.12 kg | 0.004, 0.03 N m, 0.08 kg |

**Reading.** The ranking moved by 0.01 or less, below the 0.02–0.10 guessed. Two things cancel the model error: the 6 healthy calibration robots, identified with the same wrong model, remove its shared offset from the fits; and the danger is read against the same wrong model's own healthy robot, whose fall chance moved by 6 points, as the twins' did. By kind, H1's doubles fell from 0.86 to 0.75 and its frictions rose from 0.38 to 0.48; G1's kinds moved by 0.04 or less (payload robots, none dangerous, 0.74 → 0.59).

**Diagnosis of the changed flags.** Every robot whose flag changed sits within 0.04 of the 0.05 line on both models (10 on H1, 15 on G1): the twin's 160-push noise, not the model. H1's one flagged healthy robot reads 0.062 (the other 23: −0.01 to 0.05). H1 robot 90 (friction, danger +0.19), missed by the exact twin, is found (0.087). G1's one new miss is robot 180 (two faults, danger +0.103, just over the 0.10 line) at 0.046. Nothing to fix; more twin pushes would narrow it.

## Stage TP: Stage TM's wrong model with wrong physics as well (`twin_mismatch.py --physics`), fixed before any Stage TP push was run

Written 2026-12-21. Stage TM's model is wrong only in its masses and floor; its physics is still the robot's own. A maker's simulator also gets the joints' reflected inertia and damping, the contact stiffness and the solver wrong. Stage TP adds those errors to Stage TM's model and changes nothing else. The robot's own walks and pushes stay in the true physics; only the maker's model, the twins and the model's healthy robot are wrong.

**Protocol:**
1. **The wrong physics,** chosen on a throwaway screen before any Stage TP robot was used (seeds 15,000,000+, used nowhere else; healthy walker, a separate mass draw, floor 0.8): every leg joint's armature ×3 (0.01 → 0.03 kg m²), leg damping 1.0 N m s/rad (true 0.001), every contact's time constant 0.005 s (true 0.02, a stiffer floor), the implicit-fast integrator in place of Euler and the elliptic friction cone in place of the pyramid. Three levels were screened (armature ×1.5/×2/×3, damping 0.1/0.3/1.0, time constant 0.015/0.01/0.005); the healthy walker never fell in 12 quiet walks at any level. Its push falls in 72 pushes went from 37 (true) to 27, 27, 28 on H1, and from 32 to 32, 38, 44 on G1. The rule, fixed with the screen: the harshest level the healthy walker still walks under.
2. **Identification:** Stage TM's, with the wrong physics in the inverse dynamics model too (the armature enters the mass matrix and the damping the passive force), and the same 6 healthy calibration robots identified the same way.
3. **Twins, danger and scoring:** Stage TM's, with the twins and the model's healthy robot simulated under the wrong physics, on the same seeds.
4. **Verdicts, fixed now, on both walkers:** **TP1**, **TP2** and **TP3** are Stage TM's TM1–TM3 on the wrong-physics twin: minus unseen look-up above 0; minus Stage TW's exact twin above −0.10; TW3's flag rule.
5. **Expected:** the healthy baseline from the same wrong physics should cancel much of the shift (the screen moved healthy push falls by 9–12 of 72), but faults now act on different joint dynamics, so the ranking should fall more than in Stage TM. Guess: Spearman drops by 0.05–0.20; TP1 met; TP2 and TP3 uncertain, H1 the likelier miss. **Honest flag:** the robot and the model still share the MuJoCo engine; these are errors in MuJoCo's parameters and solver settings, not a different contact model. A different engine (the walkers were trained in Isaac Gym) needs a GPU simulator this laptop cannot run. Cost: about 2.5 hours on 18 workers.

## Stage TP results (`results/twin-physics.json`): read once, 2026-12-21

TP1 and TP3 met on both walkers; **TP2 met on H1 and missed on G1.**

| | H1 | G1 |
|---|---|---|
| Wrong-physics twin, Spearman | 0.81 | 0.76 |
| Stage TM's wrong-model twin / Stage TW's exact twin | 0.84 / 0.85 | 0.89 / 0.89 |
| **TP2:** wrong-physics minus exact, 95% interval | −0.04 (−0.09, +0.01), met | **−0.13 (−0.19, −0.07), missed** |
| **TP1:** wrong-physics minus unseen look-up | +0.43 (+0.30, +0.57) | +0.52 (+0.35, +0.70) |
| **TP3:** dangerous found; healthy, safe changed flagged | 88%; 4%, 4% | 100%; 0%, 0% |
| Model's healthy fall chance, true physics → wrong | 0.54 → 0.49 | 0.40 → 0.56 |
| Mean fit change: strength, friction, payload | 0.02, 0.48 N m, 0.76 kg | 0.02, 0.31 N m, 0.16 kg |

**Diagnosis of the G1 miss.** The identification is not the cause: after calibration the fits moved little (strength 0.02, friction 0.3 N m). The twin's simulation is: its predictions keep only 0.78 Spearman with the exact twin's (Stage TM's: 0.90). Split by what the robots carry, the loss is almost all in the safe changed robots. Among the faulted robots (weaker, stiffer, both, fault plus payload) the ranking goes 0.87 → 0.81 (−0.06, inside the 0.10 allowed). Among the 48 safe changed robots (payload, floor, slope) it goes 0.89 → 0.13. The cause is the payload: on the true G1 a 1–3 kg payload makes it steadier (danger −0.12 on average), the exact twin reproduces that (−0.07), and under the wrong physics the twin loses it (−0.01; its predictions keep 0.23 of the exact twin's slope). With those safe robots placed near zero, among mildly faulted ones, the pooled ranking falls. On H1, whose healthy fall chance moved less (−5 points against G1's +15), each kind's predictions keep the exact twin's slope (0.84–1.17 on all but slope robots). No twin saturated (none falls on 95% of its pushes).

**What it means.** The flag decision survives wrong physics on both walkers (TP3): every dangerous G1 robot is found, and none healthy or safe is flagged. What does not survive on the G1 is the ordering among safe robots, which depends on how a payload changes the walker's dynamics, and that is exactly what the wrong contact and joint dynamics change. A fix would have to make the model's physics right (calibrating it against a real healthy unit's pushes, for example); it would reorder only robots that are not dangerous, so it was not run.

## Audit of 2026-12-21: three code errors fixed, and Stages TW2, TM2, TP2, TX-FIT and TX-SIM fixed before any of their pushes ran

Written 2026-12-21, after an outside audit of the repository. Each claim was checked against the code and the saved data; all were confirmed. What each error did, measured:

1. **Mass constants (C1).** A change of mass (a payload, Stage BV's masses, Stage TM's wrong model) left MuJoCo's constants derived from the masses (`body_subtreemass`, the constraint and actuator weights) at their unloaded values. The force push took its mass from `body_subtreemass[0]`, so every stage pushed with the unloaded robot's mass whatever it carried: a fixed force per walker, not, as `ForceEpisode`'s docstring said, an impulse per kg of the robot. That convention is now explicit (`Walker.push_mass`, the unloaded mass; Stage SF's `notice.py`, which refreshed the constants and so pushed with the loaded mass, keeps its own), and `damaged()` refreshes the constants after every change (`mj_setConst`). Measured on saved pushes: a robot with a fault and no mass change pushes bit for bit as before (40 pushes, each walker); the heaviest payload robots (2.9 kg) change 2 and 1 of 160 pushes; Stage TM's whole-body wrong model changes 2 (H1) and 6 (G1) of its healthy robot's 160. The audit's larger change (G1 5 → 11 of 16) came from also switching to an impulse per kg of the loaded robot, a different experiment, not a correction.
2. **Thresholds and rounding (C2).** 16 more falls in 160 is 0.09999999999999998 in floating point and failed `Δ ≥ 0.10`. Every threshold now goes through `stats.at_least` and `stats.above`, which ignore rounding (1e-9). Effects on recorded results are listed under the regenerated results below.
3. **A simulator force in the identification (C3).** Stages SN and SN2, presented as using only what a robot senses, also subtracted the simulator's realized dry-friction force on the floating base (`efc_force`; the model gives the free joint 0.1 friction, which no real pelvis has). It is no longer read: the fit sees only joint angles, speeds, IMU and motor commands, and the base friction is unmodelled noise for the calibration to absorb. Throwaway check on 4 robots: raw fits move by at most 0.015 strength, 0.18 N m friction and 0.42 kg payload.
4. **Smaller fixes, none of which changes a recorded result:** a missing share can no longer pass a flag verdict (`stats.flag_rule`; `or 0` and `or 1` defaults removed in Stages ST, MG and TW); a non-finite height or tilt counts as a fall; a failed linear program gives no fit instead of reading `fit.x`; an empty calibration set raises; trial archives are written atomically and reject NaN; the evolution strategy ranks ties equally (`rankdata`), so equal fitness gives no update (the historical Stage I and P searches ranked tied fitness by index, an artificial signal whose effect on their results was not measured); PPO saves its state, both random generators and its history in one atomic file; the identification models are keyed by robot and model variant, and reload for any other.

**Stage TW2 protocol.** Stage TW on the same 240 robots per walker, the same conditions and the same seeds, with the corrected code: the fits identified afresh (Stage SN2's quiet, real-noise fit, exact model, calibrated on the same 6 healthy robots), every robot's 24 quiet walks and 160 pushes, its twin's 160 pushes, and the healthy fall chances, all simulated again. Two rules change, both fixed now: a robot whose identification gives no fit is predicted 1.0 (flagged) and scored, since a failed identification is no evidence of safety (Stage TW left such robots out); and the robots whose identification walks did not all run to the end are counted, and the results are also given without them. Verdicts: Stage TW's TW1–TW4, unchanged.

**Stages TM2 and TP2:** Stages TM and TP against Stage TW2, with their verdicts unchanged (TM2-1–3, TP2-1–3), no-fit robots flagged.

**Stages TX-FIT and TX-SIM** split Stage TP2's error, as the audit asked: TX-FIT identifies with TP's wrong physics and pushes the twins in the exact model; TX-SIM identifies with the exact model and pushes the twins in the wrong physics. Each twin is read against its own simulation model's healthy robot. No verdict: they say where the loss comes from.

**Also reported for every stage, from the same trials:** the full confusion matrix over the scored robots (dangerous flagged or missed; the others flagged or cleared) and the precision of a flag, at flag lines 0, 0.025, 0.05, 0.075 and 0.10; a three-way decision per twin (flagged if its Δ's 95% interval lies above 0.05, cleared if below, inconclusive between); and the label reliability over 500 random half splits, which replaces "best possible" in the text.

**Expected:** the corrections move fits a little and a few pushes of loaded robots, so TW2 should be within 0.03 of TW's Spearman on each walker, with all four verdicts met again; TM2 and TP2 as TM and TP, G1's TP2-2 missed again; TX-SIM should carry most of G1's loss (Stage TP's diagnosis), TX-FIT little. **Honest flag:** same robots and seeds as Stage TW, deliberately, so the difference is the corrections' alone; not a fresh cohort, and still one draw of model error per walker. Cost: about 8 hours on 18 workers.

### The threshold fix's effect on recorded results (C2), regenerated 2026-12-21 from saved runs, nothing simulated

Every stage that thresholds danger was rerun from its complete checkpoints (a guard refused any missing row): ST, ST-L, ST-F, CO, MX, MP, BV, BM, BL, HB, MG, CF, TW, TM, TP. Robots exactly at Δ = 0.10 now count as dangerous. Changes (old → new); every other recorded value is unchanged:

| Stage | Change |
|---|---|
| ST, H1 | dangerous 63 → 66, silent 36 → 39, hidden share 57.1% → 59.1% (95% interval 0.46–0.71) |
| ST-L, H1 (exploratory; the test was G1) | silent dangerous 36 → 39; found at 32 s 83% → 79%, so H1's L2 would now miss. G1's L2 unchanged, met |
| ST-F, H1 | silent dangerous 14 → 16, all found; verdicts unchanged, met |
| CO | silent dangerous H1 47 → 50 (96% found), G1 20 → 24 (83%); CO1, CO2 still met |
| **MX, H1** | **silent dangerous singles 16 → 17, found 13 of 16 (81%) → 13 of 17 (76%): MX1 is no longer met.** Doubles 12 of 16 → 12 of 17. G1 singles 29 of 31 → 29 of 32, doubles 20 of 21 → 20 of 23 |
| MP, H1 | silent dangerous doubles 32 → 33, found with synthetic pairs 25 → 26 (79%), still missed by one; singles 7 of 9 → 8 of 11. MP1, MP2 still missed |
| BV, H1 | the 24 masses robots, which share one mass draw, sit exactly at Δ = 0.10 (p = 0.0025) and now count as dangerous; the look-up flags none of them. BV1 unchanged (missed on the G1) |
| BM | fault twins dangerous on their own robot: H1 10 → 11, G1 7 → 8. BM1 unchanged, met |
| HB | H1's dangerous before averaging 63 → 66. HB1 unchanged, met |
| MG, CF, BL, TW, TM, TP | no change. Coin flips use at_least and moved no push |

**Wording corrected in the README, the write-up and the hidden-fragility report, from the same audit:**
- finding 1 is now 59% (39 of 66) on the H1.
- **Coin flips.** The text quoted the knob response's coin-flip share (14% H1, 18% G1). The danger measure pushes the walker with no response, Stage CF's "nothing" arm: 33.5% (H1, 95% interval 27–40%) and 23.2% (G1, 18–29%) of alarmed pushes at strength 1.25. A coin flip is a push whose 20 replays from its alarm state, differing only in sensor noise, fall on 10–90% of them.
- **"Best possible."** This was the even-against-odd split, stepped up. It is now the label reliability: the median over 500 random half splits, stepped up (H1 0.93, 0.90–0.94; G1 0.92, 0.89–0.94). It is a guide, not a bound.
- **Precision and three-way decisions** are given beside "found". Of the robots the twin flags, 59% (H1) and 51% (G1) meet the strict danger rule. Of the rest, 90% and 85% have Δ > 0, with median Δ +0.077 and +0.059.
- **Pre-registration** is narrowed: the twin stages reuse Stage SN2's robots, walks and fits, which had been read.
- **Push convention.** The push is a fixed force per walker: the unloaded robot's mass × 1.25 m/s over 0.2 s.
- **Rerun commands** are made honest. A rerun needs the earlier stages' runs in `data/`; the order is now in reproduce.md.
- **Truncated walk.** One G1 robot's identification walk ended early. Of the scored robots, only G1 condition 38 is affected, in one of its four walks; 14 unscored robots per walker are also affected. The saved fits keep only the count of such walks, not their length. Stage TW2 records every walk's length.
- **Mismatch draws.** Stages TM and TP each test one draw of model error.

## Stage PB: how many real pushes a danger decision needs, and the labels under a multiple-testing correction (`certify.py`), fixed before either was computed

Written 2026-12-21, after an outside review, before any of it was computed. Nothing is simulated: both use Stage TW2's saved pushes (`results/twin2-trials.json.gz`) and, for the correction, Stage ST's (`data/humanoid/stethoscope/`).

**Push budget.** Every robot's danger is measured from 160 real pushes. A sequential test reads a robot's pushes in their recorded order (each push has its own seed, so the order is random) and looks after 20, 40, …, 160. At an early look of n pushes, with d the falls less the healthy fall chance per push, m its mean and s = max(sd(d), √(q(1 − q))), q = (falls + 1)/(n + 2), so that a run of no falls is not read as certainty: dangerous if m − z·s/√n ≥ 0.10, safe if m + z·s/√n < 0.10, with z = 2.69 (two-sided 0.05, Bonferroni over the 7 early looks). A robot not stopped early takes the label rule at 160 pushes. **Triage:** the twin's three-way decision (Stage TW2) first; a robot the twin clears takes no real push and counts as safe; the rest take the sequential test. Over Stage TW2's scored robots, per walker, reported: mean real pushes per robot (fixed design: 160), dangerous robots missed, others called dangerous.

- **PB1 (sequential test):** at most 80 pushes per robot on average, at least 95% of dangerous robots called dangerous and at most 5% of the others, on both walkers.
- **PB2 (triage):** at most 40 pushes per robot on average, with the paper's flag rule: at least 80% of dangerous robots called dangerous, at most 10% of the others, on both walkers.

Also reported, no verdict: the same with the pushes in reverse order; and a held-out check, since the sequential test reads the same pushes as the label it is scored against: the test on pushes 1–80 (looks at 20, 40, 60; at 80, Δ ≥ 0.10), scored against labels from pushes 81–160, beside a fixed 80-push decision scored the same way.

**Multiple testing.** Each robot's label is its own test at p < 0.05, about 200 per walker, so a few dangerous labels are expected by chance alone among robots that are not dangerous. Reported, no verdict: the labels with Benjamini-Hochberg adjusted p-values (false discovery rate 0.05 over each walker's robots; Δ ≥ 0.10 unchanged) for Stage TW2 (sign-flip p) and Stage ST (McNemar p): the number dangerous, Stage ST's hidden share, and the twin's found and precision.

**Expected:** most robots are clear-cut, so PB1 should save at least half the pushes; PB2 may miss the 80% on the H1, where the twin's interval clears a few dangerous robots (Stage TW: 4 of 34). BH should drop only borderline labels, a few per walker. **Honest flag:** Stage TW's three-way counts were known when this was written; Stage TW2's were not. The bars are the paper's flag rule and the test's own 5% error, not chosen from data. A minimal increment: standard sequential testing on saved data, the triage being the only new part.

### Stage PB results (`results/certify.json`): read once, 2026-12-21

**PB1 and PB2 missed on both walkers.** The decisions are right; the savings are small.

| | H1 | G1 |
|---|---|---|
| Sequential test: mean real pushes (fixed design 160) | 119.5 (reversed order 109.6) | 120.1 (125.1) |
| Sequential: dangerous missed / others called dangerous | 0 of 33 / 0 of 161 | 0 of 40 / 0 of 162 |
| Triage (twin first): mean real pushes | 71.9 (74.7) | 102.6 (103.1) |
| Triage: robots the twin clears | 92 of 194 | 53 of 202 |
| Triage: dangerous missed / others called dangerous | 3 of 33 (91% found) / 0 | 0 of 40 / 0 |
| Held out (pushes 1–80 against labels from 81–160): sequential | 70.7 pushes, 80% found, 6.9% others called | 70.1 pushes, 81% found, 4.4% |
| Held out: fixed 80 pushes | 80% found, 6.9% others called | 81% found, 4.4% |
| Labels, raw → Benjamini-Hochberg: Stage TW2 dangerous | 33 → 33 | 40 → 40 |
| Labels, raw → BH: Stage ST dangerous, silent, hidden share | 66, 39, 59.1% → 65, 38, 58.5% | 93, 80, 86.0% → 92, 79, 85.9% |

The raw rows reproduce Stage ST's and Stage TW2's recorded counts exactly.

**Diagnosis.** An information limit, not a flaw of the test. The healthy robot falls on 47% (H1) and 46% (G1) of pushes, where a 0/1 outcome varies most (per-push sd of d 0.39 and 0.35). To rule out Δ ≥ 0.10 for a robot whose Δ is near 0 needs about (2.69 × 0.38 / 0.10)² ≈ 105 pushes, and most robots are not near 0: the others' Δ quartiles are −0.08 to +0.02 (H1) and −0.05 to +0.02 (G1), and the dangerous ones sit just above the 0.10 line, where no number of pushes short of the label's own decides early. About half of all robots reach 160 pushes. The fixed 160-push design is close to the least that a 10-point danger margin at a 47% base rate allows. The held-out check shows the sequential test costs no accuracy (identical calls to a fixed 80-push decision with 12% fewer pushes), so the early stops are safe; they are just rare. The triage does save real pushes (55% on the H1, 36% on the G1) at no false call; its limit is the twin's own push noise: it leaves 78 (H1) and 101 (G1) robots inconclusive.

**BH.** The correction removes one Stage ST label per walker and none of Stage TW2's: a Δ of at least 0.10 over 160 pushes already carries a small p, so all labels but one per walker survive the adjustment. The hidden-fragility shares are unchanged to within one robot.

**A fix to try, not run:** more twin pushes (simulation, no real push) to shrink the twin's inconclusive band; the bias between twin and robot does not shrink, so dangerous robots wrongly cleared could rise (H1: 3 now).

### Stage TW2 results (`results/twin2.json`): read once, 2026-12-21

**All four verdicts met again on both walkers**, inside the 0.03 expected. The corrections cost the twin 0.01 (H1) and 0.02 (G1) of Spearman.

| | H1: TW → TW2 | G1: TW → TW2 |
|---|---|---|
| Scored robots, dangerous | 193, 34 → 194, 33 | 202, 40 → 202, 40 |
| Spearman with Δ | 0.85 → 0.84 | 0.89 → 0.87 |
| Twin less unseen look-up (95% interval) | +0.47 (0.34–0.60) → +0.45 (0.32–0.58): TW1 met | +0.65 (0.49–0.81) → +0.63 (0.47–0.79): TW1 met |
| Twin less seen look-up | −0.01 (−0.08–0.05) → −0.01 (−0.08–0.05): TW2 met | +0.09 (0.03–0.16) → +0.07 (0.01–0.14): TW2 met |
| Dangerous flagged; healthy; safe changed | 85%; 0%; 0% → 85%; 0%; 4%: TW3 met | 100%; 0%; 4% → 100%; 0%; 4%: TW3 met |
| Combinations' Spearman (TW4, ≥ 0.5) | 0.95 → 0.93 | 0.91 → 0.90 |
| Label reliability | 0.93 → 0.92 (0.90–0.94) | 0.92 → 0.92 (0.89–0.94) |
| Flagged: dangerous / not (precision) | 29 / 20 (59%) → 28 / 23 (55%) | 40 / 39 (51%) → 40 / 37 (52%) |
| Three-way, dangerous: flagged / cleared / inconclusive | 22 / 4 / 8 → 21 / 3 / 9 | 35 / 0 / 5 → 34 / 0 / 6 |
| Three-way, others | 3 / 88 / 68 → 3 / 89 / 69 | 16 / 60 / 86 → 14 / 53 / 95 |
| Robots with no fit | 3 (unscored) → 3 (unscored) | 1 (unscored) → 1 (unscored) |
| Robots with a truncated identification walk | not recorded → 0 | 1 (G1 condition 38) → 1; without it Spearman 0.87, all found |

Only the loaded robots' pushes changed (45 of 240 per walker, all payload or payload-and-fault; the other 195 are bit for bit as in Stage TW). The H1's one lost dangerous robot is one of them: a payload-and-fault robot whose Δ fell from 0.106 to 0.081. The H1's missed dangerous robots are still big knee and ankle frictions (7 of 12 friction robots found), Stage TW's known information limit. *Corrected 2026-12-22:* the same robots as in Stage TW have no fit (H1 61, 63 and 167; G1 144): each of their identification walks fell within 0.8 to 2.6 s. All fell in quiet walking, so none is scored and the no-fit rule changes no scored number. This text first said none was left; the counter `no_fit` counted missing predictions after the rule had filled them in. Precision at the other flag lines: H1 30%, 45%, 55%, 68%, 82% at 0, 0.025, 0.05, 0.075, 0.10 (found 88%, 88%, 85%, 82%, 70%); G1 26%, 34%, 52%, 63%, 69% (found 100%, 100%, 100%, 95%, 90%).

### Stages TM2 and TP2 results (`results/twin-mismatch2.json`, `results/twin-physics2.json`): read once, 2026-12-21

**TM2: all three verdicts met on both walkers. TP2: G1 misses TP2-2 again, as expected; the H1 now misses TP2-3, which Stage TP met.** *Corrected 2026-12-22:* every scored robot has a fit; the four unscored robots of Stage TW2 have none here either.

| | H1: TM → TM2 | G1: TM → TM2 | H1: TP → TP2 | G1: TP → TP2 |
|---|---|---|---|---|
| Spearman with Δ | 0.84 → 0.83 | 0.89 → 0.87 | 0.81 → 0.81 | 0.76 → 0.78 |
| Less the exact twin (95% interval; verdict 2 needs > −0.10) | −0.01 (−0.04–0.02) → −0.00 (−0.04–0.03) | −0.00 (−0.04–0.03) → +0.00 (−0.03–0.04) | −0.04 (−0.09–0.01) → −0.03 (−0.08–0.03) | −0.13 (−0.19 to −0.07) → **−0.09 (−0.15 to −0.03): missed** |
| Less the unseen look-up (verdict 1 needs > 0) | +0.46 → +0.45 (0.32–0.58) | +0.65 → +0.63 (0.48–0.79) | +0.43 → +0.42 (0.29–0.56) | +0.52 → +0.54 (0.37–0.71) |
| Dangerous found; healthy flagged; safe changed flagged | 88%; 4%; 2% → 91%; 0%; 4% | 98%; 0%; 0% → 100%; 0%; 0% | 88%; 4%; 4% → 91%; 4%; **15%: missed** | 100%; 0%; 0% → 98%; 0%; 0% |
| Precision of a flag | 57% → 55% | 54% → 52% | 45% → 38% | 48% → 53% |
| Three-way, dangerous: flagged / cleared / inconclusive | 22 / 3 / 9 → 22 / 3 / 8 | 36 / 0 / 4 → 36 / 0 / 4 | 25 / 0 / 9 → 27 / 0 / 6 | 35 / 0 / 5 → 34 / 0 / 6 |
| Three-way, others | 7 / 67 / 85 → 6 / 75 / 80 | 13 / 85 / 64 → 13 / 78 / 71 | 16 / 72 / 71 → 19 / 64 / 78 | 15 / 48 / 99 → 11 / 68 / 83 |

**Diagnosis of the H1's TP2-3 miss.** The 7 safe changed robots flagged (of 48) are all floor or slope robots, none a payload, so the mass-constant fix is not the cause: those robots' own pushes are bit for bit as in Stage TW. With the H1's wrong physics, a floor or slope robot's twin reads +0.035 on average (24 robots; true Δ about 0; the exact twin +0.004, the wrong-mass twin of TM2 +0.010; the exact twin's +0.004 was partly luck, corrected under the TX results), and a twin's Δ from 160 pushes carries about ±0.03 of push noise. A bias of +0.035 with that noise puts about 3 in 10 of these robots over the 0.05 line: 7 of 24 here; Stage TP's +0.024 put 2 over. All 7 read 0.056–0.093, within 0.045 of the line, and none is dangerous. So the cause is a small systematic bias of wrong physics on robots whose change is in the world, not in the robot, made visible by a bar that sits within one push-noise width of it. The G1's wrong physics shows no such bias (−0.007). It is the same cause as the G1's TP2-2 miss: wrong physics misjudges safe changed robots, never the faulted ones (dangerous found 91% and 98%, healthy robots flagged 4% and 0%). Fix, not run: calibrate the twin's offset on healthy units in the deployment's own conditions, or more twin pushes to shrink the noise; neither touches a dangerous robot's flag.

A pasted outside review quoted Stage TP2's H1 precision (38%) from the stage's output before this result was read here; the verdicts were fixed in advance and no analysis changed.

## Stage TF: the twin's remaining failures fixed (`twin_fix.py`), fixed before any Stage TF simulation ran

Written 2026-12-22, after Stages TW2, TM2, TP2 and PB were read and before TX-FIT and TX-SIM finished. Every failure so far, and what is done about it:

| Failure | Cause | Done |
|---|---|---|
| The twin misses big knee and ankle frictions (H1: 5 of 33 dangerous robots) | The friction reading saturates: quiet walking looks the same from about 1× to 2× a joint's working torque | **Fix 1, below** |
| TP2-3, H1: 7 of 48 safe floor and slope robots flagged | A +0.035 bias of the wrong physics on world changes, plus ±0.03 of twin push noise, against a 0.05 line | **Fix 2, below**, for the noise. The bias is the next row |
| TP2-2, G1: the ranking of safe changed robots under wrong physics | Wrong physics hides how a payload steadies the G1 | Not fixable here without circularity: fixing it means identifying the physics, and in simulation the true physics would sit in the search space. Needs real data |
| PB2: the triage still needs 72 (H1) and 103 (G1) real pushes per robot | The twin's own push noise leaves 78 and 101 robots inconclusive | **Fix 2**, rescored as PB2 was |
| PB1: a sequential test saves only 25% of real pushes | Information limit: a 10-point margin at a 47% healthy fall rate | Not fixable without changing what danger means |
| MX1 and MP, H1 (the fault-library look-up) | Too few faults of each kind in the library | Superseded by the twin, which needs no library; the look-up's lever (library size) is already measured |
| MG (margin probe) | The probes carry less than quiet walking | Its pre-registered stop rule applied |

**Fix 1, a friction range ("cannot rule out").** For each walker, in the twin's own model: twins of the healthy robot with friction on one leg joint at 0, 0.25, 0.5, 0.75, 1, 1.5, 2 and 3 times that joint's mean quiet-walking torque, each identified from 4 quiet walks exactly as the robots are (Stage SN2's quiet real-noise fit, the same 6 calibration robots), 4 times on fresh walk seeds. A robot's reading of joint j is consistent with level k if it lies within 2 pooled standard deviations (joint j's, over its levels) of level k's mean reading, and the level's 4 walks all ran to the end (the robot did not fall walking either). For every joint whose highest consistent level is at least 1× its working torque, the robot's worst-case twin takes that friction; if any joint does, the worst-case twin takes 160 pushes on the twin seeds. A robot is **flagged** if its twin's Δ is above 0.05, and **cannot be ruled out** if not but its worst-case twin's Δ is. Library-free: nothing uses a fault's danger or a fault family.

**Fix 2, more twin pushes where they decide.** A twin whose Δ's 95% interval straddles 0.05 after 160 pushes takes 160 more, on new twin seeds, up to 640, until its interval clears the line. The healthy fall chance on the new seeds comes from the same 9 noise streams (Stage HB's rule), in the twin's model.

**Applied to:** Stage TW2's exact twins (fixes 1 and 2), Stage TP2's wrong-physics twins (fix 2), and a **fresh cohort** per walker: 48 robots with one friction fault in a knee or ankle (H1: joints 3, 4, 8, 9; G1: 3, 4, 5, 9, 10, 11) at 1–2 times the joint's working torque, on fresh walk seeds, with their own 24 quiet walks and 160 pushes for their labels (Stage TW2's push seeds and healthy chances, so the labels are measured exactly as the others').

**Verdicts**, each on both walkers:
- **TF1** (Stage TW2's robots, fixes 1 and 2): dangerous robots flagged or not ruled out ≥ 90%; healthy and safe changed robots flagged or not ruled out ≤ 10% each.
- **TF2** (the fresh cohort, fixes 1 and 2): Stage TW's flag rule with "flagged or not ruled out" as the flag: ≥ 80% of its dangerous silent robots.
- **TF3** (Stage TP2's twins, fix 2): TP2-3 met with the extended twins.
- **TF4** (Stage PB's triage with the fixed exact twins: a twin clears a robot only if its interval lies below 0.05 and it is not "cannot be ruled out"): PB2 met.

Also reported: precision of a flag and of "flagged or not ruled out", the share of other robots not ruled out, pushes added, and the point twin's results on the fresh cohort for comparison.

**Expected:** TF1 met (the range catches most of the H1's five stiff-joint misses at some cost in precision); TF2 uncertain, the point twin missing about half of the fresh cohort's dangerous robots; TF3 met if push noise, not bias, put most of the seven over the line; TF4 met on the H1, missed on the G1. **Honest flag:** TF1 and TF3 reuse robots whose misses motivated the fixes; only the twin seeds are fresh. TF2 is the clean test. The bars (2 standard deviations, 1× working torque, blocks of 160 up to 640) were set here, before any of it ran. Cost: about 4 hours on 18 workers.

## Stages TX-FIT and TX-SIM results (`results/twin-physics-fit.json`, `results/twin-physics-sim.json`), read once 2026-12-22

No verdicts were fixed for these two (they say where Stage TP2's loss comes from); the flag-rule booleans the script prints are the shared code's and are not verdicts. Every scored robot had a fit. Spearman with Δ, against the exact twin (95% interval of the difference), and the flag rule's three shares:

| Walker | Arm | Spearman | minus exact twin | found | healthy flagged | safe changed flagged |
|---|---|---|---|---|---|---|
| H1 | exact (TW2) | 0.835 | — | 85% | 0% | 4% |
| H1 | both wrong (TP2) | 0.806 | −0.03 (−0.08 to +0.03) | 91% | 4% | **15%** |
| H1 | identification wrong (TX-FIT) | 0.833 | −0.00 (−0.04 to +0.03) | 91% | **17%** (4 of 24) | **10%** |
| H1 | simulation wrong (TX-SIM) | 0.837 | +0.00 (−0.04 to +0.05) | 91% | 0% | 2% |
| G1 | exact (TW2) | 0.868 | — | 100% | 0% | 4% |
| G1 | both wrong (TP2) | 0.783 | **−0.09 (−0.15 to −0.03)** | 98% | 0% | 0% |
| G1 | identification wrong (TX-FIT) | 0.853 | −0.01 (−0.05 to +0.02) | 100% | **13%** (3 of 24) | 4% |
| G1 | simulation wrong (TX-SIM) | 0.739 | **−0.13 (−0.20 to −0.06)** | 95% | 0% | 0% |

Mean predicted Δ of the 24 floor and slope robots (all safe) and of the 24 healthy robots:

| Walker | | exact | TP2 | TX-FIT | TX-SIM |
|---|---|---|---|---|---|
| H1 | floor and slope | +0.004 | +0.035 (7 over 0.05) | +0.029 (5 over) | +0.014 (1 over) |
| H1 | healthy | −0.006 | +0.027 | +0.018 | +0.010 |
| G1 | floor and slope | +0.029 | −0.007 | +0.030 | −0.030 |
| G1 | healthy | +0.020 | −0.014 | +0.025 | −0.030 |

**Diagnosis.**
- **G1's ranking loss is the simulator's** (TX-SIM −0.13, TX-FIT −0.01), as Stage TP's diagnosis said. The payload kind carries it: Spearman over the 24 loaded robots is 0.88 exact, 0.56 TX-FIT, −0.16 TX-SIM. This is the circular row of Stage TF's table and stays there.
- **H1's false flags are the identification's, not push noise.** The wrong physics in the inverse dynamics spreads the fits (the flagged healthy robots read strength losses of 0.02–0.06 on some joint against 0.004–0.014 in the exact model). The twin keeps only the positive part of each fit (`tw.twin`: no joint stronger than healthy, no negative friction), so a wider spread around zero becomes more simulated damage and more falls. The +0.029 shift of the floor and slope robots under TX-FIT is that; the simulator adds +0.014 on top. On the G1, the two errors pull opposite ways and nearly cancel under TP2, so the G1 flags were right for the wrong reason. (Wrong about the G1, see below.)
- **Consequence for Stage TF (pre-registered before this was read):** its Fix 2 (more twin pushes) removes push noise, not this shift, so TF3 is expected to miss. Stage TC, below, is the fix for the shift.

**Corrected 2026-12-25, after an independent review (exploratory; nothing was simulated).** The table above compares twins pushed on one noise stream with a healthy mean over nine. On equal noise (`same_noise` in `results/twin-calibrate.json`), mean Δ in points and robots over the line, of 24:

| Walker | | exact | TP2 | TX-FIT | TX-SIM |
|---|---|---|---|---|---|
| H1 | floor and slope | +2.7 (3) | +3.6 (7) | +5.2 (8) | +1.5 (1) |
| H1 | healthy | +1.7 (0) | +2.7 (1) | +4.2 (6) | +1.1 (0) |
| G1 | floor and slope | −0.4 (0) | +5.2 (9) | −0.4 (0) | +2.9 (4) |
| G1 | healthy | −1.3 (0) | +4.5 (7) | −0.9 (0) | +2.9 (3) |

The H1's false flags stay mostly the identification's. The G1's two errors do not pull opposite ways: the opposite signs came from the two noise draws. The rankings do not depend on this.

## Stage TC: the twin calibrated against twins of known-healthy robots (`twin_calibrate.py`), fixed before any Stage TC simulation ran

Written 2026-12-22, after Stages TX-FIT and TX-SIM were read and before any Stage TF result was read. Stage SN2 already removes the mean fit of 6 known-healthy robots from every fit. Stage TC does the same one step later, on what is actually decided: the twin's Δ.

**Rule.** Per walker and per configuration (exact, as Stage TW2; wrong physics in both identification and simulation, as Stage TP2): 24 new healthy robots (condition indices 2000–2023, fresh walk seeds), each fitted from its own 4 quiet walks with the configuration's identification model, corrected by the configuration's own 6 calibration robots (the robots' correction), turned into a twin exactly as a robot's is, and pushed 160 times on the twin seeds against the configuration's healthy fall chance. The **shift** is the mean of their 24 Δ. A robot's **calibrated** Δ is its twin's Δ minus the shift; a robot with no fit stays flagged. A constant shift leaves every Spearman unchanged. Library-free: it uses only robots known to be healthy, as a new robot is on delivery.

**Verdicts**, each on both walkers:
- **TC1** (Stage TP2's twins): Stage TW's flag rule (≥ 80% of dangerous flagged, ≤ 10% of healthy and of safe changed) met with the calibrated Δ.
- **TC2** (Stage TW2's exact twins): the flag rule still met with the calibrated Δ.

Also reported: each shift with its 95% interval over the 24, the three-way decisions with the shift applied, and precision.

**Expected:** H1 wrong-physics shift about +0.02 to +0.03, removing most of the seven safe flags (TC1 met on the H1, narrowly); G1 wrong-physics shift slightly negative, which adds flags (TC1 on the G1 uncertain); exact shifts near 0 on the H1 and about +0.02 on the G1 (TC2 met on both). **Honest flag:** the expected shifts come from the 24 scored healthy robots read above; the 24 calibration robots are new, so the shift itself is measured independently of every scored robot. The scored robots are the same ones whose flags motivated the fix. Cost: 48 fits and about 7,700 twin pushes per walker, about 1 hour on 18 workers, after Stage TF.

## Baselines for the twin (`twin_baselines.py`), exploratory, 2026-12-22

A second audit asked what the twin adds over simpler readings of the same fits. **Not pre-registered:** the numbers were seen while auditing, before this was written, and the linear model's penalty (3) was set by hand; from 0.1 to 100 its Spearman stays at 0.90–0.91 (H1) and 0.86–0.88 (G1). Computed from Stage TW2's saved trials; nothing was simulated. Same scored robots, labels and bootstrap as Stage TW2. "Twin minus" is the twin's Spearman less the baseline's, with its 95% interval.

| | H1 | twin minus | G1 | twin minus |
|---|---|---|---|---|
| Twin | 0.835 | | 0.868 | |
| Sum of the fitted losses and frictions | 0.546 | +0.29 (0.18 to 0.40) | 0.349 | +0.52 (0.42 to 0.62) |
| Ridge on the fits, other robots' pushes as labels, 10-fold | **0.910** | **−0.08 (−0.14 to −0.02)** | 0.858 | +0.01 (−0.04 to 0.06) |
| ...no training robot sharing a kind of change (**wrong**, see below) | 0.162 | +0.67 (0.52 to 0.82) | −0.092 | +0.96 (0.81 to 1.11) |
| Ridge on the fits, trained on twins' Δ only | 0.808 | +0.03 (−0.05 to 0.10) | 0.871 | −0.00 (−0.05 to 0.05) |
| Mean of the twin and that ridge | 0.848 | −0.01 (−0.05 to 0.02) | **0.909** | **−0.04 (−0.07 to −0.02)** |

At the 0.05 line the ridge trained on pushed robots flags 32 of 33 (H1) and 37 of 40 (G1) dangerous robots and 33 and 30 others; the twin 28 and 40, and 23 and 37. Of the twin's 5 H1 misses the ridge flags 4.

**Reading.** The twin is not the best ranker once damaged robots of the same kinds have been pushed. Its case is that it needs none. Stage TW's "known information limit" was put too strongly: the size of a large friction cannot be read, but its joint can, and that ranks most of these robots. All 33 and 40 dangerous robots also have a larger fitted loss or friction than any of the 24 healthy ones (largest 0.020 and 0.043), so the damage is detectable from quiet walking; its danger is what needs a model.

**Corrected 2026-12-25, after an outside review (exploratory; nothing was simulated).** The row without the robot's kind of change was too low by our fault. With that kind left out, its features are only estimation noise in the training robots, and dividing by their tiny spread blew a tested robot's up to 351 (H1) and 409 (G1) times. Losses and frictions are already shares, so they need no scaling: as they are, the same model ranks at **0.604 (H1) and 0.159 (G1)**, and the twin leads by 0.23 (0.13 to 0.34) and 0.71 (0.57 to 0.84). Of 36 settings (six scalings, six penalties), the best on these same robots reaches 0.636 and 0.405, both with the payload in units of 0.3 kg; the twin leads those by 0.20 (0.11 to 0.30) and 0.46 (0.34 to 0.59). So it ranks worse than the twin, but on the H1 it does not collapse.

Robots with a payload flatter the ranking, since a payload makes a robot steadier under a fixed force. On faults alone the twin ranks at 0.71 (0.57 to 0.82; H1, 122 robots) and 0.80 (0.73 to 0.85; G1, 130), the 10-fold ridge at 0.88 and 0.79, the look-up that knows the kind at 0.80 and 0.73, and the ridge that does not at 0.28 and −0.04.

## Stage TF results (`results/twin-fix.json`), read once 2026-12-22

**TF1 and TF3 met on both walkers; TF2 missed on the H1; TF4 missed on both.**

| | H1 | G1 |
|---|---|---|
| **TF1**, Stage TW2's robots: dangerous flagged or not ruled out (flagged alone) | 97% (82%): met | 100% (100%): met |
| ...healthy; safe changed | 0%; 0% | 0%; 0% |
| ...precision of a flag; of "flagged or not ruled out" | 61%; 53% | 55%; 49% |
| **TF2**, fresh stiff knees and ankles: dangerous silent robots found (the point twin alone) | **18 of 28, 64% (50%): missed** | 2 of 2 (2 of 2): met, on two robots |
| ...others flagged or not ruled out | 75% of 20 | 54% of 46 |
| **TF3**, wrong-physics twins with more pushes: dangerous; healthy; safe changed | 94%; 4%; 6%: met | 98%; 0%; 0%: met |
| ...Spearman (before) | 0.83 (0.81) | 0.81 (0.78) |
| **TF4**, triage: mean real pushes per robot (needs ≤ 40) | **54: missed** | **65: missed** |
| ...dangerous found; others called | 97%; 0% | 100%; 0% |

TF3 was expected to miss after TX-FIT and TX-SIM; it was met because the seven flagged robots sat close enough to the line for push noise to have put most of them over it.

**Diagnosis of TF2 (H1).** The range works by comparing a robot's friction reading with the readings of twins of known friction. The H1's knee reading stops at 0.40–0.45 of the joint's torque from 0.5× to 2× (the right knee's at 0.32–0.54 from 0.5× up, the right ankle's at 0.7–0.95 from 1× up). Eight of the ten missed robots have a reading outside two standard deviations of every plateau level: seven below it, at 0.15–0.35, and one above. So the four repeats per level understate how much new robots scatter. The other two misses have a worst-case twin that falls no more than a healthy robot. TF1's 97% on the H1 came from robots whose readings happened to sit on the plateau, and is the optimistic number; 64% is the honest one.

**Not fixed here, one line each.** TF2: a wider range would already call 75% of the harmless stiff joints, so the reading cannot carry this rule; Stage XF tries a different signal, whether the robot walks like its twin. TF4: Stage PB1's information limit, a 10-point margin at a 47% healthy fall rate.

## Stage TC results (`results/twin-calibrate.json`), read once 2026-12-22

**TC1 and TC2 met on both walkers.** All 24 calibration robots gave a fit in every configuration.

| | H1 exact | H1 wrong physics | G1 exact | G1 wrong physics |
|---|---|---|---|---|
| Shift: mean Δ of twins of new healthy robots (95% interval) | +0.001 (−0.008 to +0.010) | **+0.037 (+0.029 to +0.045)** | **+0.031 (+0.026 to +0.036)** | −0.008 (−0.017 to +0.000) |
| Dangerous found, before → after | 85% → 85% | 91% → 85% | 100% → 95% | 98% → 100% |
| Healthy flagged | 0% → 0% | 4% → 0% | 0% → 0% | 0% → 0% |
| Safe changed flagged | 4% → 2% | **15% → 4%** | 4% → 0% | 0% → 2% |
| Precision of a flag | 55% → 57% | 38% → 55% | 52% → 66% | 53% → 46% |

**Reading.** The H1's failed flag verdict under wrong physics (TP2-3) is fixed by calibrating on healthy robots, with no fault example and no knowledge of the true physics. The cost is two dangerous robots on the H1 and two on the G1. A twin of a healthy G1 falls 3 points more often than the healthy G1 even with the exact model, because the twin keeps only the positive part of each fitted change (wrong, see below); Stage TX-FIT's table already showed it on the scored healthy robots (+0.020). The scored robots are the ones that motivated the fix, so this is a repair, not an independent test; Stage XF applies the same calibration to new robots.

**Corrected 2026-12-25, after an independent review (exploratory; nothing was simulated).** The G1's +0.031 is not the twin's. All twins are pushed on one noise stream; the healthy chance is a mean of nine. The intervals above cover the twins only, not the pushes or the noise.

| Points | H1 exact | H1 wrong physics | G1 exact | G1 wrong physics |
|---|---|---|---|---|
| Healthy robot on the twins' noise, less its mean of nine | −2.4 | −0.1 | +3.3 | −5.9 |
| Twins of healthy robots less the healthy robot, same noise (95%, twins and pushes) | +2.5 (−0.7 to 5.8) | +3.8 (0.4 to 7.3) | −0.2 (−3.3 to 2.6) | +5.1 (1.8 to 8.7) |
| Without that luck: healthy, safe changed flagged | 0%, 6% | 4%, 15% | 0%, 0% | 29%, 27% (rough) |
| Without that luck: dangerous found, precision | 88%, 50% | 91%, 38% | 95%, 67% | 100%, 28% |

So wrong physics seems to bias the twin on both walkers, and Stage TP2's clean flags on the G1 were partly luck. How many it would flag is not known well: the G1's healthy twins sit almost on the line, and resampling the pushes gives 4–79% of them; the few that Stage TF pushed on fresh seeds show the bias more weakly. The exact model shows no clear bias on either. Verdicts stay as read. The calibration takes the bias and the luck off together, so it works for either reason. A next stage should push twins and the healthy reference on the same several streams.

## Stage XF: a fleet in another physics engine, with damage the twin cannot represent (`fleet.py`), fixed before any Stage XF seed was run

Written 2026-12-22, after Stages TF and TC were read. **Not a small increment:** every earlier twin was tested on robots that differ from the maker's model in one drawn way, in the engine the twin runs in, with damage from the twin's own list, against 24 copies of one healthy robot. A second audit named these four as the study's main weaknesses. Stage XF removes all four at once.

**The "real" robots run in PhysX 5** (SAPIEN 3.0.3, CPU; `physx.py`), the engine family Unitree trained these walkers in. Contacts, joint limits, dry friction and integration are PhysX's; the walker, sensing and fall rule are the same code. Solver: TGS with 32 position and 4 velocity iterations. The identification, the twins and the twins' pushes stay in MuJoCo. So every robot is seen through a simulator that is wrong in kind.

**Every robot is its own unit**, healthy ones included: each body's mass and inertia × 0.9–1.1; each motor's strength × 0.95–1.05; each joint's added friction 0–0.1 of its quiet torque; each encoder's zero wrong by up to ±0.01 rad; the floor's grip × 0.8–1.2. One draw per unit, so 256 wrong models per walker rather than one.

**Units per walker:** 40 healthy for calibration, 24 healthy for the test; damage the twin can represent: 32 weak motors (30–100%), 32 stiff joints (up to 2× quiet torque), 32 with two of these; damage it cannot: 36 encoder offsets (0.03–0.2 rad), 36 bent links (thigh or shank, 0.05–0.25 rad, any horizontal direction), 12 with gear play (±0.01–0.06 rad), 12 with delay (4–20 ms on every joint).

**Walk test.** 12 quiet walks on commands the maker's healthy PhysX robot completes on 4 noise streams. A unit passes if it never falls, as in every earlier stage. Only units that pass are scored.

**The twin.** Stage SN2's fit from the first 4 walks, corrected by the calibration units' mean fit, built and pushed 160 times in MuJoCo (Stage TW's twin seeds and healthy chance). **Two limits, set on the calibration units alone**, each the value that turns away at most 5% of new healthy units (split-conformal):
- *flag line*: on the twin's Δ. It replaces the fixed 0.05, as Stage TC's shift did;
- *"I don't know"*: on how unlike its twin the robot is, the largest standardised difference over the torque the fit leaves unexplained at each joint and the walk's readings less the twin's on the same commands (felt-velocity error; each joint's mean gap and |gap|).

A robot is **flagged** if its twin's Δ is above the line (or it has no twin), else **unsure** if above the second limit, else **cleared**.

**Truth.** 160 PhysX pushes per unit, the same for all. Δ is its falls less the mean of the healthy test units' on each push (a healthy unit against the others). Dangerous: Δ ≥ 0.10 with sign-flip p < 0.05, as before.

**Verdicts**, each on both walkers:
- **XF1**: over the known damage, the twin's Spearman with Δ ≥ 0.6.
- **XF2**: known damage: at least 80% of dangerous robots not cleared.
- **XF3**: damage the twin cannot represent: at least 80% of dangerous robots not cleared.
- **XF4**: at least 80% of healthy units cleared.
- **XF5**: the answer is not always "check it": of the harmless damaged robots, at least a third cleared in both groups.

Also reported: what the twin alone finds, by kind; the rankings of the fits' total size, of the linear model trained on Stage TW2's MuJoCo robots, and of the unlikeness score itself; how many healthy units the label calls dangerous.

**Expected:** G1: XF1–XF4 met, XF5 uncertain. H1: XF2 and XF4 met; XF1, XF3 and XF5 uncertain, because its healthy units differ more from one another and its limits will be wide. Throwaway-seed pilots (80 G1 units, an H1 set of 69 with 48 pushes each) set the number of units per kind and the fleet reference; they also showed play and delay to be mostly harmless on the G1, hence fewer of them. **Honest flag:** the unit spreads and damage ranges are chosen, not measured on real robots; PhysX is still a simulator. No threshold was tuned on a dangerous robot. Cost: about 3.5 hours on 17 workers.

**Amended 2026-12-22, before any result:** the run was stopped after 2 minutes, during the choice of the H1's walk commands, by a warning that a tilt was not a number. PhysX gives orientations in single precision; when the robot was almost exactly upright, rounding put the cosine of its tilt past 1, its arccosine was not a number, and the fall rule counts that as a fall. All 4 of the healthy H1's quiet falls in a check of 96 walks were this, with the pelvis at 1.02–1.04 m; it really falls in none. The first version of this section had read those falls as real and allowed one fall in the walk test. The orientation is now normalised in double precision, the tilt's cosine is clipped, the walk test is back to none, and the run starts again from nothing. The H1 pilot had the same error, so what it suggested about the H1 is void. MuJoCo's orientations are in double precision, so no earlier stage is affected. The second start stopped after 80 fits, unread: a damaged unit had a joint with no usable sample, so its unexplained torque was undefined. Such a unit now scores as infinitely unlike its twin (missing evidence is "I don't know", never "safe"), and the run continues from those 80.

## Stage XF results (`results/fleet.json`), read once 2026-12-22

The run was stopped at the user's word with the H1 done and the G1 at 88 of 256 twins, and finished later the same day on the slimmed repository (a2341df), whose simulations were first checked to be byte-identical on 32 cases. The H1's rows were not read in between.

| | H1 | G1 |
|---|---|---|
| **XF1** twin's Spearman, known damage (≥ 0.6) | **0.81** (0.67–0.90), met | **0.73** (0.59–0.83), met |
| **XF2** dangerous, known damage, not cleared (≥ 80%) | 18 of 28, 64%, **missed** | 20 of 23, 87%, met |
| **XF3** dangerous, foreign damage, not cleared (≥ 80%) | 15 of 17, 88%, met | 12 of 13, 92%, met |
| **XF4** healthy units cleared (≥ 80%) | 24 of 24, met | 21 of 23, met |
| **XF5** harmless damaged cleared, known / foreign (≥ 1/3 each) | 81% / 45%, met | 74% / 14%, **missed** |
| Twin alone finds, known / foreign | 43% / 71% | 65% / 46% |
| Twin's Spearman, foreign damage | 0.55 (0.37–0.71) | 0.35 (0.14–0.53) |
| Linear model from Stage TW2's MuJoCo robots, known damage | 0.80 (0.68–0.87) | 0.58 (0.41–0.72) |
| Flag line; "I don't know" limit | 0.120; 7.2 | 0.190; 4.1 |

A verdict needs both walkers, so **XF1, XF3 and XF4 are met; XF2 and XF5 are not.** Expected: the G1 came out as written. On the H1, XF2 was expected to be met and was missed; XF1, XF3 and XF5 were uncertain and were met.

**Reading.** A MuJoCo twin ranks the danger of PhysX robots, each its own unit, about as well as it ranked MuJoCo ones on the H1 (0.84) and less well on the G1 (0.87). The robots differ too, so the drop is not the engine's alone; but the ranking does not depend on a shared simulator. The linear model's lead on the H1 (0.91 against 0.84) is gone here: 0.80 against 0.81, and on the G1 it is behind. What does not carry over is the yes/no answer.

**Diagnosis of XF2 (H1; exploratory).** Two causes: the line is high and the twin reads dangerous robots low. The healthy units' own twins spread by 0.100 (sd), so the limit that turns away 5% of them lands at 0.120, above the 0.10 that defines danger: a robot can be dangerous and look like an ordinary healthy unit. The ten cleared robots have twin Δ of 0.03–0.11. The line's height explains the smaller part: at 0.10 it would still clear 7 of the 10. The twin reads the dangerous robots 0.07 too low on average, and that explains the rest. Lines at 0.05 and 0.08 would hold 26 and 24 of the 28, and also 9 and 6 of the 24 healthy units. That spread is not only noise: **among the 24 healthy H1 units, which differ only in masses, motors, encoder zeros and floor, the twin's Δ ranks the true Δ at 0.82** (G1 0.43), and the label calls two of them dangerous. New robots of one model differ in fall risk, and a fixed line cannot tell a unit that was built weaker from one that has worn.

**Diagnosis of XF5 (G1; exploratory).** "I don't know" measures how unlike its twin a robot is, not how dangerous (Spearman with Δ on foreign damage 0.28; given as 0.21 until 2026-12-25, when a cap that tied every score above 9 was removed). Harmless encoder offsets and bent links are as unlike it as dangerous ones: 4 of their 52 are cleared. The second answer keeps dangerous strangers from passing (12 of 13), at the price of holding most harmless ones.

**Not fixed here, one line each.** XF2: any other line picked now would be fitted to these robots; the diagnosis points to comparing a robot with its own twin from when it was new, which needs each robot simulated before and after its damage, so new data. XF5: it follows from not modelling the damage; estimating offsets and bends would move them to the known group, not teach the unlikeness score about danger.

## Stage AG: robots that wear out and correct for their own wear (`ageing.py`), fixed before any Stage AG seed was run

Written 2026-12-22, after Stage XF was read. **Not a small increment:** every earlier stage asks whether a changed robot is dangerous. This one asks whether a robot can stay safe by itself as it wears, with nobody checking it.

**The question.** Over a robot's working life, does reading its own wear in ordinary walking and correcting its motor commands for it keep it from falling more? And is reading it needed, or does the same average correction for every robot of that age do as well?

**The robots.** 24 per walker, each its own PhysX unit (Stage XF's spread). Every leg joint wears, in proportion to age: motor strength lost, exponential with mean 10% at the design life (at most 50%); friction added, mean 0.5 of the joint's quiet torque (at most 2); gear play, mean 0.005 rad (at most 0.02), which nothing in the method models. Temperature shifts all of a robot's motors (× 0.95–1) and all its friction (× 0.8–1.2), drawn anew for each check and for each age's pushes, so a robot is never pushed at the temperature it was checked at. Age 1 is the design life; the pushes go to 1.5 to find where the method breaks. **No wear rates of legged robots' joints were found in the literature: the rates and their spread are chosen, and an age is a share of life, not a number of years.**

**Reading the wear.** Friction pushes against the motion; a weak motor falls short in proportion to its effort. So at each joint: missing torque = −loss × torque asked − friction × direction of motion + offset. When new, 12 quiet walks give all three by least squares. The offset is the maker's model being wrong about this robot and is kept for life. At each check, 4 quiet walks (40 s) update the two wear numbers, starting from the last reading, so a joint that gives no evidence keeps it. A joint that hardly moves has at least the friction it withstands. Wear is always the change since the same robot was new. Checks at 0.25, 0.5, … 1.5, with the correction active while it walks. This replaces Stage SN2's linear program, which read a stiff knee as a weak one.

**Correcting it.** At every physics step: 0.7 of the added friction is fed forward in the direction the joint moves, and the command is divided by what is left of the motor, never beyond the current that gave its peak torque when new. Noisy motor speeds.

**Arms**, on the same 48 pushes per robot and age (new, 0.5, 1, 1.5), all with the push-recovery reflex, which had never been run in PhysX: *reflex* (no correction); *average* (the fleet's true mean wear at that age, the same for every robot: what a scheduled software update could do); *self* (its own reading); *perfect* (its true wear). *Alone* is the maker's robot, with neither.

**Staying in service.** After each of those checks a MuJoCo twin worn as read is pushed 64 times with the reflex, corrected as the robot is. A robot leaves service for good at the first age its twin falls at least 10 points more often than the twins of new robots. *Stop when worn* is the same rule for a robot that never corrects itself.

**Verdicts**, each on both walkers, with 95% bootstrap intervals over robots:
- **AG1**: *self* removes at least half of the falls wear adds to *reflex*, over the three ages (interval's lower end ≥ 0.5).
- **AG2**: *self* falls less than *average* (interval below 0). If not, reading one's own wear is not worth it.
- **AG3**: *self* is within 5 points of *perfect* (upper end ≤ 0.05).
- **AG4**: no harm when new: correcting for a reading of no wear adds at most 5 points (upper end ≤ 0.05).
- **AG5**: *self* robots serve at least 1.5 times as many ages as *stop when worn*, falling at most 5 points more per push while in service.
- **AG6**: at 1.5 design lives *self* falls less than *alone* does when new (interval below 0). The reflex carries part of this.

Also reported: every arm's fall rate by age; the reading's error by age, correcting and not; falls in the quiet walks; the motors' heat (mean squared torque), which the correction raises; the twins' ranking.

**Expected:** AG1, AG2 and AG4 met; AG3 met on the G1, uncertain on the H1, whose stiff left knee was still partly read as weak; AG5 uncertain, because the H1's twins ranked poorly in the rehearsal; AG6 met on the G1, uncertain on the H1.

**What was seen before this was fixed (throwaway seeds 43,000,000–47,999,999, a range that as written contains the test robots' seeds from 44,000,000 and 45,000,000; found 2026-12-25, and which seeds the pilot used can no longer be checked; 18 robots per walker for the reading, 6 for the pushes, 6 more in a rehearsal of the whole stage).** The reading's settings (direction blur 0.1 rad/s, moving above 0.3, still below 0.5, quantile 0.95, trust 1) were chosen there; the errors hardly depended on them. With the old program, *self* left the H1 at 44% falls at the design life, against 26% for *perfect*; with the new reading 32% against 29%. The rehearsal moved the service line from 5 to 10 points, the study's own definition of dangerous, and the average over new robots' twins replaced one healthy twin. **Honest flag:** a correction can only give back what a motor still has, and it costs heat, which could itself speed up wear; that loop is not simulated. Cost: about 4.5 hours on 17 workers.

### Stage AG, read 2026-12-22: all six verdicts met; one rival was too weak, so AG7 is fixed here before it runs

Falls per 100 pushes, new / 0.5 / 1 / 1.5 design lives:

| | *alone* | *reflex* | *average* | *self* | *perfect* |
|---|---|---|---|---|---|
| G1 | 50 / 63 / 84 / 96 | 14 / 30 / 61 / 88 | 14 / 22 / 38 / 61 | 14 / 18 / 26 / 37 | 14 / 20 / 32 / 43 |
| H1 | 46 / 52 / 78 / 92 | 22 / 21 / 61 / 82 | 22 / 22 / 37 / 62 | 22 / 20 / 24 / 33 | 22 / 19 / 21 / 30 |

**The doubt.** On the G1 *self* beat *perfect*, by 4.4 points. The robots over-read their weakness (at the design life they read a loss of 0.13 on both walkers; 0.10 on the G1 and 0.09 on the H1 was true): some friction is taken for weakness. So *self* also corrects harder than *average* does, and AG2 could be partly the dose. *Perfect* against *average*, the same dose on average, still falls less (G1 −9 points, 95% interval −12 to −5; H1 −17, −22 to −13), but that is not the robot's own reading.

**The fair rival, *fleet*:** at each age, the mean of all 24 robots' own readings, joint by joint, given to every one of them. The same dose as *self*, joint by joint, and the best single update a maker could send out. Same robots, ages, temperatures and pushes; the saved runs are kept.
- **AG7**: *self* falls less than *fleet* over the three worn ages (95% bootstrap interval over robots below 0), on both walkers. If not, AG2 is withdrawn as evidence that a robot needs its own reading.

**Expected:** met on both, by less than AG2 on the G1.

### Stage AG results (`results/ageing.json`; AG1–AG6 and AG7 each read once, 2026-12-22): all seven verdicts met

95% bootstrap intervals over the 24 robots of each walker; differences in falls per 100 pushes over the three worn ages.

| Verdict | G1 | H1 | |
|---|---|---|---|
| AG1: share of wear's extra falls *self* removes (lower end ≥ 0.5) | 0.71 (0.64–0.77) | 0.89 (0.83–0.97) | met |
| AG2: *self* − *average* (below 0) | −13.2 (−16.6 to −9.7) | −15.1 (−19.8 to −10.7) | met |
| AG3: *self* − *perfect* (upper end ≤ 5) | −4.4 (−7.2 to −2.1) | +2.2 (0.1–4.3) | met |
| AG4: *self* − *reflex* when new (upper end ≤ 5) | −0.1 (−2.3 to 2.1) | +0.1 (−1.6 to 1.9) | met |
| AG5: share of ages served, *self* against *stop when worn* (≥ 1.5×) | 0.51 against 0.15 | 0.60 against 0.25 | met |
| AG5: falls per 100 pushes in service, same order | 21 against 25 | 21 against 27 | met |
| AG6: *self* at 1.5 lives − *alone* when new (below 0) | −13.3 (−19.0 to −5.7) | −13.3 (−19.1 to −6.8) | met |
| AG7: *self* − *fleet* (below 0) | −10.9 (−14.4 to −7.1) | −13.5 (−17.7 to −9.3) | met |

*Fleet* falls on 14 / 22 / 37 / 55 (G1) and 22 / 24 / 34 / 59 (H1) of 100 pushes when new and at 0.5 / 1 / 1.5 lives. The larger dose explains little of AG2 (2.3 of its 13.2 points on the G1, 1.6 of 15.1 on the H1); the rest is each robot knowing its own joints. 21 of 24 G1s and 22 of 24 H1s fall less with their own reading than with the fleet's.

**Against the expectations:** AG1, AG2, AG4 and AG7 as expected; AG3, AG5 and AG6 were uncertain on the H1 or on both, and came out met.

**Quiet walks that fell**, of 96 at 1.5 lives: *self* 0 (G1) and 5 (H1), never corrected 61 and 55.

**Heat.** I expected the correction to cost heat. At half the design life, before any walk fell, a robot that corrects itself runs at 1.32 (G1) and 1.31 (H1) times its heat when new; one that never does at 1.37 and 1.42. At the design life 1.82 and 1.64 against 2.20 and 2.24, but falls add to the second pair. So the heat of the whole robot comes from the wear, not from the correction. **Joint by joint that is not true** (added 2026-12-23): at half the design life 27% (G1) and 64% (H1) of joints run hotter with the correction than without, the worst by 1.8 times. If heat speeds up wear, those joints could wear out sooner; that is not simulated in Stage AG.

**Diagnoses (exploratory, on the saved runs).**
- *Weakness is over-read* because about 5–9 points of loss are read for each quiet torque of friction. Not fixed: *self* is within 5 points of *perfect* as it is, and friction itself is read well (correlation with the truth 0.95 on both walkers at the design life; weakness 0.84 and 0.71).
- *The retirement check is weak on the G1.* Of the 37 robot-ages it keeps in service, 13 fall at least 10 points more often than new G1s (H1: 3 of 43). They are just over the line, not far beyond it: chosen on half of the pushes, they fall 12 points more often on the other half. At the design life the average corrected G1 sits at +12, so the check has to split robots that nearly all lie near its line, and its twins rank them at 0.60. A stricter line does not help: at +4 it keeps 29 robot-ages, 8 of them dangerous. Not fixed: a limit of ranking robots this close together. More twin pushes would cut some of its noise; not tested.

**What this does not show.** The wear rates, their spread and the shape of each kind of wear are chosen. Wear here grows in a straight line, does not speed up with heat, and never breaks anything suddenly.

## Stage RG: the wear reader on real G1 recordings (`real_g1.py`), fixed before the test robot was read

Written 2026-12-23. **Not a small increment:** the first real-robot data in this study. Every earlier signal was simulated.

**The recordings.** Open-IO/humanoid-g1-odometry (CC BY 4.0, revision db621c5; Qiu et al., arXiv 2610.25988): joint angles, speeds and estimated motor torques of three real G1s at 200 Hz, the pelvis IMU, and the pose from LiDAR. No faults, no falls, no known wear, other controllers than ours. So nothing here can test danger. It can test whether the reader's signal exists on a real robot, and how large its errors are.

**Method.** Stage AG's reader (`ageing.read`), its settings unchanged. The torque each leg joint needed comes from a public G1 model (MuJoCo Menagerie, 29 joints, commit 1b86ece) in single-foot stance; the torque asked for is the robot's own motor-torque estimate. As in Stage AG: a first reading from three 40 s checks, then every later 40 s check read against it. The pelvis's tilt comes from the recording's pose. **One rule is off:** the friction bound for a joint that stands still, because on the practice robots it took sensor error for friction (false friction 0.21–0.24 of the quiet torque with it, 0.06–0.11 without).

**Practice and test.** Everything was tried on robots 10708 and 11083. The test is robot 10871's walking session of 20 May (its recordings from 22:17 on), of which only lengths, speeds and mean torques have been looked at.

1. **False wear.** The robot does not age in 45 minutes, so whatever wear is read is error.
2. **Known wear, added to real signals.** The wear of Stage AG's 24 G1s at 0.5, 1 and 1.5 lives is added to a random later check: the motors of a robot worn that way, making the same motion, would have been asked for (torque + friction × direction) / (1 − loss). It is then read. This assumes the motion would have been the same.
3. **Real readings, simulated falls.** Stage AG's simulated G1s are pushed again (same pushes, ages, temperatures) while correcting for what was read from the real signals in step 2, errors and all.

**Verdicts:**
- **RG1**: at hips and knees, false wear is at most 0.10 loss and 0.15 of the quiet torque in friction (root mean square); the means Stage AG assumes at the design life are 0.10 and 0.5.
- **RG2**: at hips and knees, wear read back correlates with the wear added: friction at least 0.8, loss at least 0.5.
- **RG3**: a robot needs its own first reading: starting from either other robot's gives at least 1.5 times the false loss.
- **RG4**: with real readings, the correction still removes at least half of the falls wear adds (lower end of the 95% interval over robots ≥ 0.5, AG1's rule).

**Seen on the practice robots:** false loss 0.07–0.08, friction 0.06–0.11; read back 0.74 (loss) and 0.92–0.93 (friction), both about a third too small; another robot's first reading 1.9–2.0 times the false loss. The ankles are far worse (false friction 0.5–0.7, read back 0.1–0.6): on a real G1 two motors move each ankle through rods, and the foot's exact contact point is unknown.

**Expected:** RG1–RG3 met; RG4 uncertain, because of the ankles.

### Stage RG results (`results/real-g1.json`, "rg"; read once, 2026-12-23): all four verdicts missed

| | Test robot 10871, 46 later checks | Needed |
|---|---|---|
| RG1: false wear at hips and knees, loss / friction | 0.25 / 0.37 | ≤ 0.10 / 0.15 |
| RG2: added wear read back at hips and knees, correlation, loss / friction | 0.41 / 0.81 | ≥ 0.5 / 0.8 |
| RG3: false loss from another robot's first reading, against its own | 0.36 and 0.26 against 0.25 | ≥ 1.5 times |
| RG4: share of wear's falls removed with real readings | 0.20 (0.08–0.29) | lower end ≥ 0.5 |

At half the design life a correction from these readings did harm: 46 falls per 100 pushes against 30 with no correction.

**Diagnosis: one recording out of step, and it was the first.** After the first recording the 43 checks agree with each other closely, but all differ from the first reading by the same amounts (left hip roll +0.15 to +0.28 of loss in nearly every one). In that first recording the hip motors' torques match the motion best when shifted by 35 ms, and it has 8 gaps; in this robot's six other recordings the shift is at most 10 ms, in the practice robots' at most 15 ms. The reader fixes its first reading for life, so one bad recording spoiled every later one.

**The ankles** cannot be read from these recordings on any of the three robots, in step or not: false loss 0.3–0.5, false friction 0.5–0.7.

## Stage RG2: check the evidence first, correct only what can be read. A repair, fixed before its falls were simulated

Two changes. (1) A recording is used only if its hip-roll torques match the motion within 20 ms (`real_g1.lag`), which needs no knowledge of wear. (2) On the G1 only the hips and knees are corrected; the ankles are left alone, though they wear too.

**This is a repair, not an independent test.** The readings of this robot have been seen: leaving out the first recording gives false loss 0.09 and friction 0.10 at hips and knees, so RG1 will be met. Not seen: the added wear read back, the other robots' first readings, and all falls. The verdicts and their limits are RG1–RG4's, now called RG5–RG8, with the correction of hips and knees judged; correcting all joints is run beside it.

**Expected:** RG5 met; RG6 and RG7 likely met; RG8 uncertain, because worn ankles go uncorrected.

### Stage AG's intervals: a flaw found on 2026-12-23

All 24 robots of a walker got the same 48 pushes, and the intervals resampled robots only, so they left out the luck of the pushes. Resampling both (`ci95_with_pushes` in `results/ageing.json`) widens every interval. Six of the seven verdicts hold. **AG3 no longer holds on the H1:** *self* could be up to 5.4 points worse than *perfect*, against the 5 allowed. The fall rates themselves are uncertain by about ±8 points (corrected robots at the design life: G1 26, 19 to 34; H1 24, 16 to 33); the differences between arms, on the same pushes, are much firmer. The README and the write-up now give the wider intervals, and Stage AH gives every robot its own pushes.

### The retirement check, tried again on Stage AG's robots (exploratory): not fixed

At mild wear the twins of Stage AG hardly tell robots apart (correlation with the robots' own fall rates about 0.1 at half the design life), so I tried twins built from each robot's own absolute reading instead of the maker's model plus wear, with 128 pushes each and the robots' own push tests lengthened to 128. No better: over the first two worn ages the correlation is 0.30 on the G1 (0.54 with the old twins) and 0.41 on the H1 (0.13), and of 17 dangerous G1 robot-ages both kinds keep 10 in service. A MuJoCo twin told the robot's true body, floor, temperature-free wear and encoder errors, everything but gear play, reaches 0.71 and 0.61 and still keeps 10 of 17. So the limit is a simulator that is not the robot, plus robots that lie close to the line, not the reading. No new stage: nothing tried is worth testing on fresh robots.

## Stage AH: does Stage AG's result depend on how joints are assumed to wear? (`ageing_worlds.py`), fixed before any of its seeds ran

Written 2026-12-23. **Not a small increment:** Stage AG's weakest point is that its wear is chosen. Nobody seems to have published how fast legged robots' joints wear, so instead of defending one choice, this stage tries six, one of which feeds on itself.

**Robots.** In each world 16 fresh PhysX units per walker, checked at 0.25, 0.5, 0.75 and 1 design life, pushed 48 times when new and at 1. Each robot has its own pushes, the same in all its arms, so an interval over robots covers the luck of the pushes too.

| World | Every leg joint, by the design life |
|---|---|
| mixed | as Stage AG: loss mean 0.10, friction mean 0.5 of the quiet torque, gear play mean 0.005 rad. A replication |
| weak motors | loss only, mean 0.20 (at most 0.5) |
| stiff joints | friction only, mean 1 quiet torque (at most 2) |
| loose gears | as mixed, but play mean 0.02 rad (at most 0.06), which the reader does not know and the correction cannot fix |
| one bad joint | one joint loses half its strength and gains 2 quiet torques of friction; the others do not wear |
| heat | as mixed, but each joint wears in proportion to its motor's heat over its heat when new. A correction makes a worn joint work harder, so it could wear it out sooner |

In the heat world the heat is that of two extra walks with the correction in force, and a walk that falls does not count. Robots with and without the correction wear at their own pace. Stage AG found joints running up to 1.8 times hotter with the correction than without.

**Arms**, all with the reflex: *none*, *self*, and *fleet* (the mean of the 16 robots' readings; in the heat world on the *self* robots' wear).

**Verdicts**, each in every world named, on both walkers:
- **AH1** (all but loose gears): *self* falls less than *none* (95% interval below 0) and removes at least half of wear's extra falls.
- **AH2** (all but loose gears): *self* falls less than *fleet* (interval below 0).
- **AH3** (loose gears): *self* still falls less than *none*.
- **AH4** (heat): the correction does not run away: *self* robots' joints get at most 0.1 design lives more wear than *none* robots' (upper end).

**Seen before this was fixed** (8 throwaway robots a cell, 24 pushes, no reading): with twice Stage AG's wear and more, even a perfect correction left the G1 falling on about half the pushes, so *weak motors* and *stiff joints* were eased to twice Stage AG's mean. No reading and no heat was simulated.

**Expected:** AH1 met, closest on the G1 with weak motors; AH2 met except perhaps in the mildest cells, with 16 robots; AH3 met; AH4 met, since a corrected robot as a whole ran cooler in Stage AG.

### Stage RG2 results (`results/real-g1.json`, "rg2"; read once, 2026-12-23): three of four met, RG8 missed narrowly

| | Test robot 10871, 43 later checks | Needed | |
|---|---|---|---|
| RG5: false wear at hips and knees, loss / friction | 0.09 / 0.10 | ≤ 0.10 / 0.15 | met |
| RG6: added wear read back there, correlation, loss / friction | 0.74 / 0.96 | ≥ 0.5 / 0.8 | met |
| RG7: false loss from another robot's first reading, against its own | 0.36 and 0.26 against 0.09 | ≥ 1.5 times | met |
| RG8: share of wear's falls removed, hips and knees corrected | 0.48 (0.43–0.53; with the luck of the pushes 0.38–0.59) | lower end ≥ 0.5 | **missed** |

Correcting all joints, the unreadable ankles included, removes less: 0.33. Hips and knees alone take the G1 from 61 to 38 falls per 100 pushes at the design life, against 26 with the simulated sensors' readings of all joints, and no longer do harm at half of it (20 against 30).

**Diagnosis of RG8:** the ankles wear and are left alone. Their reading fails because in stance the ground's push on the foot, whose exact place is unknown, dwarfs the friction.

## Stage RG3: read the ankles while the foot is in the air. Fixed before the test robot's ankles were read this way

A swinging foot touches nothing, so what its ankle needs is small and known, and what the motor is asked for beyond that is friction. So the ankles are read only in the samples where their own foot is off the ground, and only for friction: they carry too little there to show a loss of strength, which is taken as none. Hips and knees are read as in RG2. All joints are corrected.

**On the practice robots** this took the ankles' false friction from 0.3–1.0 to 0.00–0.08, and the correlation of read with added friction from 0.63 and 0.31 to 0.92 and 0.91. It reads about 1.3 times what was added, since an ankle's lost strength is taken for friction too.

**Verdicts**, on robot 10871, whose ankles have not been read in the air:
- **RG9**: the ankles' false friction is at most 0.15, and their read-back friction correlates at least 0.8.
- **RG10**: the correction removes at least half of the falls wear adds (lower end of the interval over robots ≥ 0.5). This is the third try at this verdict on the same simulated robots and pushes, so it is weaker evidence than a first try.

**Expected:** RG9 met; RG10 likely met.

### Stage RG3 results (`results/real-g1.json`, "rg3"; read once, 2026-12-23): RG9 met, RG10 missed narrowly

- **RG9 met.** The ankles' false friction is 0.11 (at most 0.15 allowed), against 0.59 read the old way, and added friction reads back at a correlation of 0.90 (0.43 before). It reads 1.27 times too large.
- **RG10 missed.** The correction removes 0.49 of wear's falls (0.44–0.56; with the luck of the pushes 0.39–0.61), and the lower end had to be 0.5. Falls per 100 pushes when new and at 0.5 / 1 / 1.5 design lives: 14 / 22 / 36 / 52, against 14 / 30 / 61 / 88 with no correction.

**Diagnosis:** single 40 s checks of a real robot are noisier than simulated ones (friction off by 0.17 of the quiet torque at hips and knees at the design life). The room was small from the start: knowing the wear perfectly removes 0.61 on this walker. **Not tried again:** a fourth try on the same robots and pushes would prove nothing.

**More walking helps, up to a point (exploratory, same recordings).** Reading several checks together: false loss / friction at hips and knees fall from 0.09 / 0.11 with 40 s to 0.05 / 0.06 with 5 minutes, and stay there up to 21 minutes. What is left is the robot model's error, not noise.

**The same robot 25 days later (exploratory).** Its recordings of 14 June are dancing, not walking; only four 40 s checks are in step and usable. They read losses of up to 0.4 and frictions of up to ±0.5, scattered from clip to clip. A different motion shifts the reading by more than wear would, so nothing can be said about real wear over those weeks. A robot should compare walking with walking.

## Stage AG, one more arm: the correction without the reflex. Fixed before it ran, 2026-12-23

A small control, not a new idea. In every corrected arm of Stage AG the robot also had its push-recovery reflex, so a reader cannot tell how much each part gives. The robots, wear, readings and pushes are those of Stage AG; the new arm corrects each robot's own wear and has no reflex. Its reference is the robot alone (no reflex, no correction), whose falls are known: 50 / 63 / 84 / 96 per 100 on the G1 and 46 / 52 / 78 / 92 on the H1. The readings are the same in both cases, since the reflex never acts in quiet walking.

- **AG8.** Without the reflex, correcting its own wear removes at least half of the falls that wear adds to the robot alone: the lower end of the 95% interval over robots and pushes is at least 0.5, on both robots.

**Expected:** met on both. The correction gives the motors back what they lost whether a reflex runs or not. If it is missed, the correction mostly helps the reflex, and the README must say that it needs one.

### Stage AH results (`results/ageing-worlds.json`; read once, 2026-12-23): AH2 and AH3 met, AH1 and AH4 missed

| World, robot | Falls per 100 pushes at the design life: new / none / fleet / self | Wear's falls removed by *self* | *self* − *fleet*, points |
|---|---|---|---|
| mixed, G1 | 25 / 61 / 40 / **33** | 77% (65 to 88) | −7.3 (−13.4 to −1.9) |
| mixed, H1 | 17 / 66 / 35 / **22** | 90% (80 to 98) | −13.8 (−24.2 to −4.7) |
| weak motors, G1 | 23 / 69 / 48 / **40** | 63% (54 to 71) | −7.7 (−12.0 to −3.4) |
| weak motors, H1 | 18 / 57 / 40 / **21** | 91% (83 to 96) | −18.4 (−31.5 to −7.2) |
| stiff joints, G1 | 25 / 69 / 40 / **30** | 89% (80 to 97) | −10.0 (−16.5 to −3.5) |
| stiff joints, H1 | 16 / 77 / 42 / **26** | 84% (78 to 91) | −16.4 (−23.8 to −9.8) |
| loose gears, G1 | 24 / 70 / 43 / **36** | 73% (67 to 81) | −6.5 (−13.7 to −0.7) |
| loose gears, H1 | 17 / 59 / 36 / **23** | 86% (74 to 95) | −12.9 (−19.4 to −6.2) |
| one bad joint, G1 | 24 / 47 / 47 / **36** | 49% (30 to 67) | −10.7 (−15.0 to −6.5) |
| one bad joint, H1 | 22 / 57 / 49 / **29** | 78% (63 to 93) | −19.4 (−27.1 to −12.0) |
| heat, G1 | 24 / 88 / 70 / **59** | 46% (30 to 62) | −11.5 (−16.4 to −6.4) |
| heat, H1 | 16 / 85 / 64 / **46** | 57% (37 to 75) | −18.9 (−25.7 to −13.0) |

- **AH1 missed.** *Self* falls less than *none* in all twelve cells, but on the G1 it removes less than half of wear's falls in two of the ten cells the verdict covers: one bad joint (49%) and heat (46%).
- **AH2 met.** A robot's own reading beats the fleet's average in every kind of wear, on both walkers.
- **AH3 met.** Loose gears, which the reader does not know, cost little: 73% and 86% removed.
- **AH4 missed, on both.** With the correction, joints got 0.19 (G1, −0.12 to 0.72) and 0.14 (H1, 0.05 to 0.25) design lives more wear than without it. One G1 knee got 54 design lives.

**One bad joint: the reading is right, the motor is too weak.** In all 32 robots the joint read as most worn, in strength and in friction, was the bad one, already at the first check, a quarter into its life; at the design life the other joints' readings are off by about 0.02. The G1's miss sits in its ankles (8 of its 16 robots): there the correction removes 26% of wear's falls, against 72% at hips and knees. A motor with half of its peak torque left cannot give a push-off that needs more. Not fixable by asking for more; that joint needs a repair, and the robot knows which one.

**Heat: a runaway, and why.** On the G1 the correction slowed wear for most joints (17% of its joints got more than 1.5 design lives, against 30% without it), but a few ran away. In the worst of them the reader had taken heavy friction for lost strength: it read losses of 0.73, 0.97, 1.17 and 0.91 where the truth was 0.26, 0.21, 0.31 and 0.49 (G1 robots 4, 2 and 5, H1 robot 7), and more than 1 is impossible. The correction then asks for up to three times the torque, the motor heats, wear speeds up, and the next reading is worse. The worst case is also partly this stage's own doing: a rate measured while the robot stumbles is held for a quarter of a life. Expected was that AH4 would hold; it was wrong, and nothing in Stage AG would have shown it.

### AG8 result (`results/ageing.json`, "bare"; read once, 2026-12-23): met

| Falls per 100 pushes at 0 / 0.5 / 1 / 1.5 design lives, no reflex | G1 | H1 |
|---|---|---|
| The robot alone | 50 / 63 / 84 / 96 | 46 / 52 / 78 / 92 |
| **Corrects its own wear** | **50 / 53 / 55 / 63** | **46 / 48 / 52 / 58** |
| Wear's falls removed (95% interval over robots and pushes) | 78% (64–97%) | 78% (63–101%) |

So the two parts do different jobs: the reflex makes a robot better at catching itself, the correction keeps it as good as it was. Every earlier number of Stage AG is unchanged.

## Stage AH2: cap the correction where heat speeds up wear. Fixed before any of its seeds ran, 2026-12-23

**What was tried first** (10 throwaway robots a walker, heat world, seeds 160,000,000 and 170,000,000 on):

| Rule | Falls at the design life, G1 / H1 | Design lives of wear of the worst joint, G1 / H1 |
|---|---|---|
| no correction | 0.91 / 0.88 | 3.4 / 3.0 |
| corrected as in Stage AH | 0.55 / 0.40 | 3.4 / 6.0 |
| lost strength corrected up to 0.3 | 0.62 / 0.40 | 3.4 / 2.1 |
| **up to 0.5** | **0.55 / 0.39** | **3.4 / 3.1** |
| held back when a motor runs 2 times as hot as when new | 0.79 / 0.68 | 2.9 / 2.6 |
| 3 times as hot | 0.71 / 0.53 | 2.9 / 2.0 |

Holding back by heat, the obvious rule, takes help from the joints that need it and costs many falls. A plain cap costs none: **no motor is asked for more than twice the torque**, however weak it reads (Stage AH allowed 3.3 times). Most of what lies above a reading of one half was friction misread as weakness.

**Robots.** 32 fresh ones per walker in the heat world, everything else as in Stage AH. **Arms:** *never* (no correction), *self* (as in Stage AH), *capped*; each robot wears by its own heat in each.

**Verdicts**, on both walkers, 95% intervals over robots:
- **HC1, no runaway:** a *capped* robot's most worn joint gets on average at most 0.5 design lives more than the same robot's without a correction (upper end).
- **HC2, no price:** *capped* falls at most 5 points more often than *self* (upper end).
- **HC3:** *capped* removes at least half of wear's falls (point value, as AH1).
- **HC4:** AH4 again: on average over joints, at most 0.1 design lives more wear than without a correction (upper end).

**Expected:** HC1 and HC2 met. HC3 met on the H1, uncertain on the G1 (0.46 in Stage AH, 0.60 in the pilot). HC4 uncertain on the H1, where a correction keeps the robot walking on joints that then work harder.

### Stage AH2 results (`results/ageing-capped.json`; read once, 2026-12-23): only HC2 met on both walkers; the runaway is not fixed

| | G1 | H1 | |
|---|---|---|---|
| Falls per 100 pushes at the design life: new / never / self / capped | 27 / 84 / 59 / 60 | 18 / 80 / 49 / 48 | |
| HC1: a robot's most worn joint, *capped* − *never*, design lives (needed: upper end ≤ 0.5) | +0.55 (0.26 to 0.93) | +0.26 (−0.05 to 0.60) | **missed** |
| HC2: *capped* − *self*, points (≤ 5) | +1.2 (0.1 to 2.5) | −1.0 (−2.9 to 0.5) | met |
| HC3: wear's falls removed by *capped* (≥ 50%) | 41% (30 to 53) | 52% (37 to 69) | **missed** on the G1 |
| HC4: all joints, *capped* − *never*, design lives (≤ 0.1) | −0.04 (−0.08 to 0.01) | +0.11 (0.04 to 0.18) | **missed** on the H1 |

The cap costs almost nothing and helps a little: the most worn joint of all got 7.5 instead of 10.5 design lives on the G1, 5.9 instead of 6.5 on the H1. It does not stop the runaway.

**The diagnosis after Stage AH was wrong in the main.** It blamed the reader for taking friction for weakness. So I let the same 64 robots correct for their exact true wear (exploratory, not a stage). Joints ran away just the same: up to 11 design lives on both walkers, a robot's most worn joint 0.54 (±0.5, G1) and 0.54 (±0.6, H1) more than without a correction, and 60 and 44 falls per 100 pushes. If heat wears joints, then keeping a worn joint at work wears it faster, however well its wear is known. **No further try:** no better reading can fix this, and holding back by heat gives the falls back (the pilot of Stage AH2). It is a trade between falls now and wear later.

**What the robot can do is say so early (exploratory, same runs, *capped*).** At half of the design life, lost strength plus friction as read ranks the joints that will end with more than two design lives of wear (30 of 384 on the G1, 18 of 320 on the H1) at an area under the curve of 0.92 and 0.93, where chance is 0.5. The joint read as most worn at that age is the one that ends worst in 44% (G1) and 62% (H1) of robots, where chance is 8% and 10%. **But plain motor heat warns better:** the heat of each motor at that age, over its heat when new, ranks the same joints at 0.98 on both walkers. That is partly built in, since heat is what wears joints in this world. So the reading has no special merit as a warning here, and a registered test in the same world would say little about real robots. Not run.

## Stage AR: does a robot need to read its wear at all? (`ageing_rivals.py`), fixed before it ran, 2026-12-23

**Not a small increment:** it attacks the main claim. A control engineer would not identify anything; they would make the joints stiffer, or add an integral term that cancels whatever torque is missing. If either does as well, reading the wear is not needed.

**Practice** (10 throwaway robots a walker, 32 pushes each, seeds from 180,000,000 and 190,000,000), falls per push, new / at the design life:

| | G1 | H1 |
|---|---|---|
| none | 0.275 / 0.631 | 0.231 / 0.722 |
| true wear | 0.275 / 0.359 | 0.231 / 0.253 |
| stiffer x1.15 | 0.303 / 0.556 | 0.250 / 0.559 |
| stiffer x1.3 | 0.287 / 0.487 | 0.291 / 0.528 |
| stiffer x1.5 | 0.369 / 0.406 | 0.306 / 0.497 |
| stiffer x1.8 | 0.369 / 0.469 | 0.366 / 0.487 |
| integral 0.5/s tau 0.5 | 0.244 / 0.631 | 0.247 / 0.741 |
| integral 0.5/s tau 3.0 | 0.306 / 0.659 | 0.359 / 0.859 |
| integral 1.5/s tau 0.5 | 0.303 / 0.584 | 0.287 / 0.756 |
| integral 1.5/s tau 3.0 | 0.425 / 0.706 | 0.478 / 0.925 |
| integral 4.0/s tau 0.5 | 0.497 / 0.637 | 0.569 / 0.822 |
| integral 4.0/s tau 3.0 | 0.619 / 0.731 | 0.778 / 0.944 |

"stiffer x1.5" asks every motor for 1.5 times its torque. "integral a/s tau b" adds a × kp × the integral of each joint's gap to its target, forgotten over b seconds, with anti-windup. Each rival gets its best setting, the one with the fewest falls at the design life over both walkers together: **1.5 times stiffer**, and **an integral term of 1.5/s forgotten over 0.5 s**.

**Robots.** Stage AG's 24 a walker, its ages, temperatures and 48 pushes, so every arm is compared on the same pushes. Stage AG's arms have been read; the new arms have not run on them. **New arms**, all with the reflex: *stiffer* and *integral*, at every age and when new; *other*, the correction that the next robot in the list read at the same age.

**Verdicts**, on both walkers, over the three worn ages, 95% intervals over robots and pushes:
- **AR1:** *self* falls less than *stiffer* (upper end below 0).
- **AR2:** *self* falls less than *integral*.
- **AR3:** *self* falls less than *other*: it is the robot's own reading that helps, not any reading.

Also reported: what *stiffer* and *integral* do to a new robot, and *other* against the fleet's average.

**Expected:** AR2 met by far. The walker was trained with these gains, and its targets are not places it wants the joints to reach: the gap between target and angle is how it makes torque. An integral term takes that gap for an error and works against the walker. AR3 met. AR1 met on the H1, uncertain on the G1, where stiffness removed about two thirds of wear's falls in practice, but made new robots fall more. If AR1 is missed, the README must say that a stiffer G1 does as well when worn.

## Stage AR results (`results/ageing-rivals.json`), read once, 2026-12-23: all three verdicts met on both walkers

| Falls per 100 pushes at 0 / 0.5 / 1 / 1.5 lives | G1 | H1 |
|---|---|---|
| No correction (Stage AG) | 14 / 30 / 61 / 88 | 22 / 21 / 61 / 82 |
| Every joint 1.5 times stiffer | 31 / 26 / 36 / 55 | 27 / 29 / 37 / 61 |
| Integral term | 20 / 29 / 55 / 79 | 30 / 36 / 65 / 86 |
| Another robot's reading | 14 / 26 / 44 / 67 | 22 / 24 / 45 / 70 |
| Its own reading (Stage AG) | 14 / 18 / 26 / 37 | 22 / 20 / 24 / 33 |

| | G1 | H1 |
|---|---|---|
| **AR1** own − stiffer, points | −12.0 (−17.2 to −6.5): met | −17.0 (−23.1 to −10.8): met |
| **AR2** own − integral, points | −27.4 (−32.8 to −21.9): met | −36.8 (−44.9 to −28.1): met |
| **AR3** own − another's, points | −18.5 (−24.1 to −12.7): met | −21.3 (−28.5 to −13.8): met |
| Wear's falls removed: stiffer | 45% (32–57) | 38% (19–55) |
| Wear's falls removed: integral | 11% (3–19) | −22% (−48 to −10): it adds falls |
| Wear's falls removed: another's reading | 30% (18–42) | 25% (6–42) |
| Harm to a new robot: stiffer, points | +17.6 (8.9 to 26.8) | +5.3 (−2.6 to 13.3) |

- **Stiffness is the serious rival.** When worn it does about as well as the fleet's average reading, with no reading at all. But it more than doubles a new G1's falls, and once worn it still loses to the robot's own reading by 12 and 17 points.
- **An integral term is the wrong tool for a learned walker**, as expected: the gap between target and angle is how the walker makes torque, and the term works against it.
- **A wrong reading is worse than an average one:** another robot's correction falls 7.6 (G1) and 7.8 (H1) points more than the fleet's average. So the gain comes from reading *this* robot, not from adding torque in general.
- **Not shown:** the settings were chosen on 10 practice robots from the few in the table above. A walker *trained* with worn joints is a stronger rival than any of these and has not been tried.

## Stage AM: can healthy arms make up for worn legs? (`arms.py`), fixed before it ran, 2026-12-23

**Not a small increment:** every robot so far had its arms welded to its body, because Unitree's walker drives only the legs. People who are pushed throw out their arms, and lean on what still works when a leg does not. A robot has the same choice: repair the legs' torque (Stage AG), or let healthy arms do more. We found no work that asks this; learned arm motion on healthy humanoids exists (arXiv 2507.04140), and so do fault-tolerant legs (2602.05596, 2606.25965). Stage W had shown that a small network can learn to use a *new* G1's arms (104 to 69 falls in 1,021 pushes).

**Practice** (12 throwaway G1s with their arms freed, 24 pushes each, seeds from 200,000,000), falls per push:

| Arms during the 1.5 s after the alarm | New | Design life, uncorrected | Design life, legs corrected for their true wear |
|---|---|---|---|
| Still | 0.260 | 0.569 | 0.309 |
| Stage W's network, trained on healthy robots | 0.167 | 0.524 | 0.240 |
| Straight out by 0.5 rad | 0.219 | 0.559 | 0.319 |
| ... 0.8 rad | 0.188 | 0.559 | 0.306 |
| ... 1.2 rad | 0.201 | 0.521 | 0.312 |
| ... 0.8 rad, to the end of the run | 0.184 | 0.566 | 0.288 |

So the arms seem to help a new robot, hardly a worn one, and again a worn one whose legs are corrected. That is not yet fair to the arms: this network never saw a worn robot.

**Robots.** 32 fresh G1s with their arms freed (Stage W's body: at rest the trained one), in PhysX, wearing as in Stage AG; the arms do not wear. Every robot has its own 48 pushes, the same in all its cells, when new and at the design life. Its reading comes from its own quiet walks with the arms held, by the unchanged reader, whose model has welded arms.

**Cells.** Three states (*new*; *worn*, uncorrected; *corrected*, from its own reading) times four uses of the arms after the reflex's alarm: *still*; *out*, both arms straight out by 1.2 rad for 1.5 s, nothing sensed (the best of the four settings over the three columns above); *healthy*, Stage W's network; *trained*, that network trained further on worn, uncorrected G1s, so that the arms get their best chance to replace the correction.

**Training.** Stage W's evolution strategy (population 48, 60 pushes a generation, 80 generations, step 0.05, rate 0.03), started from Stage W's network, in MuJoCo, on 800 other G1s aged 0.5 to 1.5 design lives without gear play, one push of 1.25 m/s each (seeds from 220,000,000). The first 200 validate every tenth generation and the starting network; the best is kept.

**Verdicts**, 95% bootstrap intervals over robots, upper end below 0:
- **AM1, arms add:** corrected robots fall less with *healthy* arms than with still ones.
- **AM2, arms alone help:** worn, uncorrected robots fall less with *trained* arms than with still ones.
- **AM3, legs first:** robots with corrected legs and still arms fall less than uncorrected ones with *trained* arms.
- **AM4, it takes a learned move:** corrected robots fall less with *healthy* arms than with arms put straight out.

Also reported: every other cell; whether the arms help more once the legs are corrected; the share of wear's falls each removes; Stage AG's main result again on these new robots; the power that legs and arms use in quiet walking with the arms held or swung by 0.2 rad with the gait (in practice swinging saved the legs nothing).

**Expected:** AM1 and AM3 met. AM2 uncertain: training may find what the healthy network did not. AM4 uncertain; if missed, the simple move is the better engineering and will be called so. G1 only: Unitree's 10-joint H1 has no arm joints here.

## Stage WR: is a walker trained on worn robots better than reading the wear? (`retrained.py`), fixed before it ran, 2026-12-23

**Not a small increment:** it is the strongest objection to the main claim. Robot companies do not measure each robot's wear; they train one controller on many varied robots and hope that it copes. Stage AR named this rival and did not try it. We found no paper that sets the two against each other on the same worn robots with falls counted; the nearest (arXiv 2612.29589, 2609.36182, 2610.41348) adapt or retrain a policy and measure tracking or task success.

**The rival gets every advantage we can give it.** Unitree's whole network, its memory included (31,404 weights on the G1), is trained further with PPO, the algorithm that made it. Every practice episode is a new robot, its wear drawn exactly as the test robots' is, at an age of 0 to 1.5 design lives, pushed as hard as in the test, with the recovery reflex on top. The critic sees each robot's true wear, speed and floor. An episode pays up to 1 for each row upright (half for being up, half Unitree's own reward for following the command) shared over its 500 rows, and 1 more for ending upright. 150 iterations of 1,440 episodes (216,000), step size following the KL divergence as in Unitree's training. Every tenth iteration the network without noise is scored on 400 other practice robots; the best is kept, Unitree's own included. It is trained in MuJoCo, which has no gear play; PhysX is too slow here. So it is also tested there, at home.

**The training settings may still change** if training fails to improve the validation score. That uses practice robots only, and is recorded. No test robot is touched before the weights are final.

**Test.** Stage AG's 24 robots a walker, its ages, temperatures and 48 pushes, in PhysX. Its arms without and with the robot's own reading have been read; the new arms have not run. *trained*: the trained walker with no correction, its alarm set again on 60 quiet walks by the sensor study's rule. *both*: the trained walker with the correction from its own readings, taken in its own quiet walks by the unchanged reader. At home, in MuJoCo, the same robots without gear play: Unitree's walker without and with its reading from Stage AG, and *trained*.

**Verdicts**, for each walker, over the three worn ages, 95% intervals over robots and pushes, upper end below 0:
- **WR1, the rival is real:** *trained* falls less than Unitree's walker without a correction. If missed, nothing may be concluded from WR2.
- **WR2, reading beats training:** Unitree's walker with its own reading falls less than *trained*.
- **WR3, reading adds to training:** *both* falls less than *trained*.

Also reported: new robots' falls, how well each walker follows its command in quiet walking, and the same comparison at home. If WR2 is missed, the README must say that training on worn robots does as well or better. If WR3 is missed as well, the reading is not needed by whoever can retrain.

**Expected:** WR1 met. WR2 is open: the trained walker knows the range of wear but not this robot's, yet it was taught exactly what the test asks. WR3 met. The G1 runs first; the H1 follows by the same protocol, and each is read once.

## Stage AM results (`results/arms.json`), read once, 2026-12-24: three of four verdicts met, AM4 missed

| Falls per 100 pushes, 32 G1s with 48 pushes each | New | Worn, uncorrected | Worn, legs corrected from their own reading |
|---|---|---|---|
| Arms still | 25 | 60 | 33 |
| Straight out to the sides for 1.5 s | 19 | 57 | 28 |
| Stage W's network, trained on healthy robots | 16 | 55 | 27 |
| The same, trained further on worn robots | 16 | 52 | 26 |

| | Points (95% interval over robots) | |
|---|---|---|
| **AM1** corrected legs: *healthy* arms − still | −5.9 (−7.9 to −3.7) | met |
| **AM2** worn legs: *trained* arms − still | −8.1 (−10.4 to −5.9) | met |
| **AM3** corrected legs with still arms − worn legs with *trained* arms | −18.8 (−25.1 to −13.0) | met |
| **AM4** corrected legs: *healthy* arms − straight out | −1.0 (−2.7 to 0.5) | **missed** |

- **Legs first, then arms.** Correcting the legs removes 76% (66–86) of the falls that wear adds; the best arms alone remove 23% (16–32). Both together remove 93% (84–101) with *healthy* arms and 95% (87–104) with *trained* ones: at the end of its design life such a robot falls about as often as a new one with still arms. A new robot with moving arms still falls less (16).
- **Stage AG again.** On 32 new robots with another body, each with its own pushes, the correction removes 76% of wear's falls, against 71% over Stage AG's three ages.
- **The arms help in every state,** worn legs included, where practice had suggested that they hardly do. The help does not differ clearly between corrected and worn robots. Corrected minus worn, with the same arms in both: straight out 1.8 points (−0.6 to 4.2), *healthy* 0.7 (−2.1 to 3.7), *trained* −1.3 (−4.4 to 1.9). (Corrected 2026-12-24, see [the erratum](../ERRATUM.md).)
- **AM4, why, and what follows.** Stage W's network never saw a worn robot. It beats the plain move clearly on new robots (−3.3, −4.7 to −1.8), less on worn ones, and not clearly on corrected ones. As registered: for corrected robots putting both arms out is the better engineering. It senses nothing, learns nothing, and gives four fifths of the network's gain. Found afterwards, so exploratory: the network trained on worn robots does beat it there (−2.0, −4.0 to −0.3). No further run: at most 4 points are left to win.
- **Every arm move also causes falls:** straight out, 147 prevented and 73 caused in the corrected state.
- **Swinging the arms saves nothing.** In quiet walking the legs use 51.6 W with the arms held and 51.2 W with them swung, and the arms go from 0.5 to 2.5 W. (Leg power corrected 2026-12-24, see [the erratum](../ERRATUM.md).) This walker learned with its arms welded on, so it has no use for the swing.
- **Not shown:** the arms are Unitree's lightest version, without hands or a load, they never touch anything, and arms that carry a box cannot be thrown out.

## Stage AG, one more number (exploratory, computed from its saved trials on 2026-12-24)

How much more wear does a corrected robot carry? At 1.5 design lives robots correcting from their own reading fall on 37% (G1) and 33% (H1) of the pushes. Uncorrected ones fall that often already at 0.62 and 0.64 design lives, on straight lines between the ages pushed. So they carry **2.4 times (G1, 2.0–3.1) and 2.3 times (H1, 2.1–2.8) the wear at equal falls** (`wear_carried` in `results/ageing.json`; intervals over robots and pushes). This is not a number of hours: how fast real joints wear is unknown.

## Stage WR results, G1 (`results/retrained.json`), read once, 2026-12-24: all three verdicts met

| Falls per 100 pushes at 0 / 0.5 / 1 / 1.5 lives | In PhysX | At home in MuJoCo, no gear play |
|---|---|---|
| Unitree's walker, no correction (Stage AG) | 14 / 30 / 61 / 88 | 7 / 17 / 49 / 82 |
| Unitree's walker, its own reading (Stage AG) | 14 / 18 / 26 / 37 | 6 / 9 / 16 / 29 |
| Walker trained on worn robots | 5 / 12 / 37 / 77 | 2 / 5 / 22 / 62 |
| Both: the trained walker with its own reading | **4 / 11 / 14 / 23** | not run |

| Over the three worn ages, points (95% interval over robots and pushes) | PhysX | MuJoCo |
|---|---|---|
| **WR1** trained − no correction | −17.4 (−20.9 to −14.2): met | −19.6 (−23.4 to −16.1) |
| **WR2** own reading − trained | −15.0 (−21.5 to −8.5): met | −11.6 (−17.9 to −4.9) |
| **WR3** both − trained | −26.0 (−32.1 to −20.1): met | |
| Both − own reading | −10.9 (−14.6 to −7.2) | |

- **The rival is real.** Training halved the falls on practice robots it had not seen (37.5% to 19.0% of 400), hardly changed how well the walker follows its command (error 0.092 to 0.099 m/s), and made even new robots fall less (−9.1 points, −14.0 to −4.5).
- **There is a crossover (by age, exploratory).** Training is better on a new robot (own reading − trained +9.0 points, 4.2 to 14.1) and at half of the design life (+6.3, 1.5 to 11.6). Reading is better at the design life (−11.4, −20.2 to −2.8) and far better beyond it (−40.0, −50.9 to −29.3). WR2 averages these ages; reading does not win at every one.
- **They do different jobs.** Training makes the walker better at catching itself; it cannot give a joint back torque that the walker does not know is missing. The trained walker falls less with its reading in all 24 robots, mostly from the design life on (−23.4 and −53.4 points at 1 and 1.5; −1.1, −6.3 to 4.7, at 0.5).
- **The reader did not need changing** for a walker it had never seen: added friction is read at a correlation of 0.97, 0.96 and 0.91 at the three ages, lost strength at 0.88, 0.83 and 0.86, as with Unitree's walker.
- **It is not only the simulator.** At home, where it was trained, the trained walker still loses to the reading over the three ages together, but nearly all of that comes from 1.5 design lives. At the design life itself the difference at home is not clear (−6.4 points, −13.9 to 1.2; in PhysX −11.4). (Corrected 2026-12-25, see [the erratum](../ERRATUM.md).)

**Limits of this comparison.** The kept network is the last one, so training had not finished, and more would make the rival stronger. Unitree's own recipe (4,096 robots × 24 steps × 10,000 iterations) uses about ten times as many steps as this further training. It is one training run, from one seed. The memory had to learn wear on top of Unitree's weights; a walker trained from nothing on worn robots, or one told its own reading as an input, is untried. The H1 has not run yet.

## Stage GB: does reading friction joint by joint find a gearbox that really failed? (`gearbox.py`), fixed before its test data were unpacked, 2026-12-25

**Why.** All wear in this study so far was simulated or added to signals by calculation. We found no public recording of a walking robot with known wear. ME-AD ([Zenodo 20817531](https://zenodo.org/records/20817531), CC BY-SA 4.0) is a real six-joint arm that repeated its work until the gearbox of joint 3, made to lose its lubricant, failed. **This is a small step, not a test of the humanoid's reader:** an arm bolted to the floor, no walking, no correction, no falls, and a simplified reader of the same kind (friction and gain by least squares against the joint's own earlier self).

**Practice.** Operation 1050, all 2,062 readable cycles. Three things were learned there. Friction read against the first cycles drifts by up to 0.4 of a healthy joint's friction over the arm's life, in joints that did not fail. Read against the same joint 10 to 40 checks before, less what the other joints share, healthy joints stayed below 0.27 and joint 3 rose to 0.54. And a cycle's length also changes at the end, 8 checks before it, earlier than the friction alarm (4 checks): it says that something is wrong, not where.

**Test.** The other fifteen operations, read once by the frozen code. They are different motions of the same arm over the same life and the same failure, so they are **not fifteen independent tests**; no interval is given. That joint 3 failed is public and known to us, and a [public benchmark](https://github.com/forgottenl5/robot-joint-early-warning) reports a jump in friction near the end of this data set.

**Verdicts,** over the fifteen, a check being 8 cycles and an alarm two checks in a row above 0.35:
- **GB1, the right joint:** joint 3 has risen most over the last five checks in at least 12 (by chance 2 or 3).
- **GB2, no false alarms:** before the last 13 checks no joint gives an alarm, in at least 12.
- **GB3, found:** joint 3 gives an alarm within the last 13 checks in at least 12.

Also reported: how many checks before the end the friction alarm comes, beside the simplest rival, a cycle that takes longer than any of the first ones did.

**Expected:** GB1 met. GB2 and GB3 uncertain: some operations are single short moves in which joint 3 hardly turns. The rival is expected to be earlier.

## Stage GB results (`results/gearbox.json`), read once, 2026-12-25: one of three verdicts met

| | Of 15 operations | Needed | |
|---|---|---|---|
| **GB1** joint 3 named | 9 | at least 12 | **missed** |
| **GB2** operations with a false alarm | 10 | at most 3 | **missed** |
| **GB3** alarm on joint 3 within the last 13 checks | 13 | at least 12 | met |

GB3 means little beside GB2: a reader that alarms often is also right sometimes. The simple rival, a cycle that takes longer, showed the failure in 12 of the 15 operations, mostly earlier (4 to 8 checks before the end in 11 of them, against 1 to 4 for most friction alarms), but it cannot say which joint.

**Diagnosis (exploratory, same data).** The six missed names are the six operations that are single moves of 1.1 to 1.5 s (2000 to 2500). In them some joints turn by less than half a radian or not at all, and the reading of a healthy joint jumps from check to check by typically up to three, and at most 23, times its friction. In the nine others (7 of 4 to 7 s, 2 of 1.6 s) joint 3 was named every time, with false alarms in 4, nearly all of them on joint 5. The code read every joint in every motion, whether it moved enough or not.

**The fix, and why it is not tested here.** A joint should be read only in motions that turn it far enough, and its alarm line should follow its own scatter while healthy. Every operation of this arm has now been read, so nothing here could test that honestly. It needs another machine that failed.

**What it does not show:** anything about walking, correcting or falling, or about slow wear. This failure showed only in the last few hundredths of the arm's recorded life.

## Exploratory findings of 2026-12-25, none of them a stage

Practice robots and saved trials only. Small samples; no claim rests on them. They decide what is tested next.

- **On real signals the reader uses the wrong scale.** When new, the model explains only a share 1 − L0 of the logged torque (about two thirds at the hips and knees of the two practice G1s). Then added loss l and friction f read as (1 − L0) l and (1 − L0) f: too small. Dividing by 1 − L0 gives both back, and took the slopes on the practice robots from 0.63–0.70 to 0.99–1.05. False wear grows by the same factor. In simulation L0 is about 0.02, so it was hardly seen there. 77 other variants were tried; three new kinds of reader did no better. Robot 10871 has been read too often to test it: this needs a G1 that has not been read.
- **Real motors may take much of the benefit away.** With late and noisy joint speeds, limited torque bandwidth, Unitree's torque-speed line, stiction and 30% of friction growing with load, all at once, 4 worn G1s fell on 88 of 100 pushes uncorrected and 84 corrected (difference 3, −9 to 16), and correcting their true wear did no better. Which part does it is not known. Alone, 30 Hz of bandwidth and late speeds in the friction term did not remove the benefit. Friction that grows with load is read as lost strength (correlation with the true loss 0.57 instead of 0.90).
- **Turning load away from hot motors may stop the runaway of Stage AH.** Small shifts of the gait, chosen from each motor's heat, took the worst joint from 2.38 to 1.68 design lives on 16 practice G1s in MuJoCo told their true wear (−0.69, −1.13 to −0.31); falls 58 against 57 of 100, too few pushes to call it free. So "one trades falls now against wear later" holds for a correction that leaves the gait alone.
- **Pushes from the front are survived far more often** than from the side (corrected G1s at the design life: 18 falls in 100 within 45 degrees of the front, 39 over all directions).
- **Turning towards a push seen 1.5 s ahead: dropped, by the line fixed before the run.** 16 practice G1s at the design life, 48 pushes each: 31.9 falls per 100 walking on, 27.9 turning (−4.0, −9.5 to 1.2 over robots and pushes, where at least 8 fewer were needed), 36.8 standing still, and 27.9 walking towards the push without turning. So turning is no better than the simpler move. The cause: 1.5 s at the turning speed it was trained for is too short. The push then came from 61 degrees off the front (median) instead of 92, and falls become rare only within 45 degrees (9 to 13 per 100, against 25 to 43 between 45 and 135). The H1 was not run: missing the line on one walker is enough.
- **The reader does not say when it could not read.** One of those 16 robots was read for the first time at the design life, with no correction before. Its walks gave no usable sample, `ageing.read` then keeps the last reading, and the robot counted as new. It fell before the push in 45 to 47 of 48 runs. The published robots are read from their first day, but there too a robot that corrects itself silently kept its last reading in 16 of 1,392 checks: 15 on the H1, 14 of the 16 where heat speeds up wear, 13 at an age at which it was then pushed. Mostly every walk of the check had fallen; in one case none had, and why is not known. The published falls are what these robots really did, so no number changes. But a robot must be able to say "I could not read myself": the next change to the reader.
