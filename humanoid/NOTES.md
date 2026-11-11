# Catch on a humanoid: feasibility notes (2026-11-11)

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
- Learner: `phase3.learner.Ensemble` with four outputs, fitted on every correction's outcome for every fitting state. Value = the lowest of the five networks' chances of not falling.
- Learned rule: use the correction (other than carry on) of highest value if it exceeds carry on's value by more than a margin, else carry on. Margin: the smallest of 0, 0.05, …, 1 for which at most 5% of the margin states get a choice that falls where carry on does not.
- Hand rule: the single correction with fewest falls on the practice states, used when torso tilt at the alarm exceeds a threshold. Threshold: the one with fewest falls on the practice states, the largest on ties.
- "Best fixed rule" in the comparisons means the best of never and always-each-correction on that test set, chosen with hindsight, which favours it.

## What was installed and downloaded

- Nothing was installed. `.venv` already had Python 3.11.9, mujoco 3.3.7, torch 2.15.0+cpu, numpy 2.4.6, scipy 1.17.1, PyYAML 6.0.3, pytest 9.2.0.
- `data/humanoid/unitree_rl_gym`: a shallow clone of github.com/unitreerobotics/unitree_rl_gym at commit 276801e (2025-07-25), BSD-3-Clause, 195 MB. Used from it: `deploy/pre_train/g1/motion.pt` (sha256 cf668f75…c1759d), `deploy/deploy_mujoco/configs/g1.yaml`, `resources/robots/g1_description/scene.xml` with `g1_12dof.xml` and its meshes. None of its scripts were run. The policy is loaded with `torch.jit.load` on the CPU and the config with `yaml.safe_load`.
- The policy is an LSTM (47 inputs, 64 units) with a 32-unit layer to 12 actions. That matches the repo's G1 training config, which trains with pushes up to 1.5 m/s every 5 s and friction 0.1–1.25. It is not stated that the shipped file came from that config.

## Stage 1: the walker runs headless (`humanoid/results/results.json`, key `walk`)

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

## Stage A results (`humanoid/results/branching.json`)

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

## Stage B results (`humanoid/results/learned.json`)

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

## Stage C: why so few falls change (`humanoid/levers.py`), fixed before any outcome was seen

Read from the saved stage A and B states first, with no new simulation:

- **Most falls happen whatever is chosen.** Under all four choices: 65 of 86 push falls (76%), 77 of 112 slip falls (69%), 148 of 159 weak-joint falls (93%).
- **Those falls are fast.** Push: the alarm comes a median 0.22 s after the push, and a fall that nothing changed follows a median 0.32 s after the alarm. A fall that some correction prevented came a median 1.14 s after it. The robot takes a step every 0.4 s.
- **The network can tell danger, not what helps.** "Will it fall if left alone" from the 51 inputs: AUC 0.86 on pushes, 0.64 on the slippery floor, 0.50 on the weak joint (gyro size alone: 0.78, 0.64, 0.83). "Where does this correction help": AUC 0.44–0.56 on the push test states.
- **No signal in the logs fires sooner at 5% false alarms.** Of mismatch, tilt rate and step-to-step jumps of gyro, joint speed and torque, with means over 1 to 10 rows, the fastest fires a median 0.14–0.18 s after a push.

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
- **The threshold is set by the start.** The robot is dropped in and is still settling at 2 s: in mishap-free runs the score's largest value is 0.13 (median) in the second up to 2.8 s and 0.006 after 3.8 s, and all 7 false alarms came before 2.5 s. A monitor started once the gait has settled could use a threshold near 0.06.

| | Mismatch | Velocity | Tilt rate |
|---|---|---|---|
| False alarms, 150 fresh mishap-free runs | 1 | 7 (1.9–9.4%) | 4 |
| Push: median delay after the push | 0.22 s | 0.04 s (longest 0.06 s) | 0.18 s |
| Push: falls with an alarm before (67) | 63 | 67 | 67 |
| Push: lead before the fall, median (shortest) | 0.42 s (0.02 s) | 0.56 s (0.20 s) | 0.42 s (0.10 s) |
| Push: recoveries with an alarm (113) | 110 | 113 | 85 |
| Slip: median delay after the floor turns slippery | 0.36 s | 0.14 s | 0.64 s |
| Slip: falls with an alarm before (50) | 50 | 50 | 50 |
| Slip: median lead | 0.80 s | 1.05 s | 0.70 s |
| Slip: recoveries with an alarm (70) | 54 | 57 | 43 |
| Weak joint: median delay after the joint weakens | 0.64 s | 0.43 s | 0.40 s |
| Weak joint: falls with an alarm before (30) | 30 | 30 | 29 |
| Weak joint: median lead | 0.64 s | 0.79 s | 0.76 s |
| Weak joint: recoveries with an alarm (90) | 17 | 10 | 5 |

A push fall comes a median 0.6 s after the push, so this lead is nearly all there is. Like the others, the alarm fires on pushes and slips the robot survives; it says "something hit me", not "I will fall".

Limits: no sensor noise; each run has one constant command (a commanded change of speed would also raise the score); foot contact is taken as known.

## Stage C results (`humanoid/results/levers.json`)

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

- **Luck?** On pushes, no: a dummy changes 4 of 210 outcomes and the best of three dummies saves one fall. On the slippery floor a dummy changes 16 outcomes, so single changed outcomes there mean little, but the best of three dummies saves 7 falls where the best of three real levers saves 43.
- **Lever too weak?** Yes, that was the main fault. Stage B had no lever that cut push falls by more than 12%. Stiffer joints cut them by 30% (86 to 60) and cause 2 falls. Three levers (stiff, with it and stiff, with it at half) hold all the room there is: choosing rightly among them and carry on leaves 41 falls. 41 push falls, 55 slip falls and 130 weak-joint falls happen under every lever tried.
- **Alarm too late?** Partly. Starting at 0.02 s helps "with it" with a faster clock on pushes (70 to 61) and not the stiff lever. On the slippery floor acting at once is harmful (stop: 95 to 129 falls): there, waiting is better.
- The crouch, going against the push, a slower clock and a command beyond the trained range do harm and are dropped. For a joint with no torque nothing tried helps.

These are a second look at the stage A states. Stage D tests what was learned here on fresh seeds.

## Stage D: the pipeline with its faults fixed (`humanoid/decide.py`), fixed before any outcome was seen

- **Alarm:** the velocity alarm, threshold 0.190 m/s from the stage 2 mishap-free runs.
- **Levers at every alarm state:** carry on; one dummy; stop; with it at half; with it with clock × 1.5; torques × 1.5; torques × 2; with it with torques × 1.5; with it at half with torques × 1.5. All held 1 s. The levers read the velocity the legs feel, not the simulator's.
- **Practice:** 400 runs per mishap on seeds from 10,000: pushes of 1–3 m/s, friction 0.02–0.1 (log scale), a joint at 0–15% strength. Every lever's outcome is known for every practice state (the simulator is rewound), which a real robot could not do.
- **Test:** 150 fresh runs for each stage A strength (450 push, 450 slip, 300 weak joint).
- **Inputs (57):** the 51 of stage B, the felt velocity (3), its change over one gait cycle (2), the velocity score.
- **Learned rule:** `phase3`'s ensemble fitted on a random two thirds of the practice states. On the other third, the margin with the most proven gain is chosen, where proven gain is the 5th percentile (bootstrap) of falls under carry on minus falls under the rule. If no margin has a proven gain above 0 the rule never acts.
- **Proven lever:** the single lever with the most proven gain over carry on on the practice states, or carry on if none is proven.
- Both are built twice for every test mishap: with all three mishaps practised, and with that mishap left out of practice.
- **Compared on the same test states:** never; always each lever; the dummy; proven lever; learned rule; the best lever for each state. Runs with no alarm are counted and reported apart.
