# Catch Phase 1: can a robot feel its own mistakes in time? (design)

- **Date:** 2026-11-10.
- **Branch:** `catch`, with fresh history. The earlier Specimen project is on `phase1` (cdea8f6) and `main` (020e7a9).
- **Status:** design agreed in chat, and this document is the reference. Any change after approval goes in §16.

## At a glance

- **Question:** when a robot taught from a few demos meets unfamiliar conditions or a sudden mishap, how often does it fail, how does it fail, and could it have noticed in time, on jobs it has never seen?
- **Catch (our method):** the robot predicts the contact state it should be in from its own commands, and compares that with the contact state it feels through the sensors a stock Franka has. A mismatch raises an alarm and names the failure. It learns only from successful runs.
- **Thesis:** jobs differ; physics doesn't. Every job is built from the same few contact states, so an expectation over contact states learned on some jobs should work on new ones.
- **Setup:** ManiSkill 3.0.1 with a Franka Panda, and one camera Diffusion Policy per job. There are 3 practice jobs and 5 new jobs. The stresses are 7 unfamiliar conditions and 5 mishaps, and 4 of them stay unseen until the final test.
- **Rivals:** physics checks, a force autoencoder, and a feel model trained on failures; on the camera side, Sentinel's consistency check, FAIL-Detect and a SAFE-style detector; plus two combinations.
- **Phase 1 only watches.** Each episode is recorded once, and every detector is scored offline on the same recordings. Fixing failures is Phase 2.
- **Compute:** free Colab GPU for training and recordings; the laptop for code, tests and analysis.
- **Cost:** about 3–4 weeks and $0. A rented GPU at about $10–30 is the fallback.

## 1. Goal and hypotheses

The go/no-go rules for Phase 2 are in §10. The hypotheses below are tested on the final test and reported with 95% intervals. None of them is a gate.

- **H1, before contact:** on failures that start before the robot touches anything, the camera detector named in advance catches more in time than Catch.
- **H2, during contact:** on failures that start during contact, Catch catches more in time than that camera detector, and reacts faster.
- **H3, fusion:** Catch combined with that camera detector catches more than either alone.
- **H4, expectation matters:** on new jobs, Catch beats the force autoencoder, which feels without expecting.
- **H5, transfer:** Catch's in-time catch rate on new jobs is within 10 points of its rate on practice jobs, both under seen stresses.

## 2. Verified facts this design rests on (checked 2026-11-09 and 2026-11-10)

### ManiSkill (mani_skill 3.0.1, the latest on PyPI)

- All 10 jobs below exist. Physics runs at 100 Hz and control at 20 Hz.
- The robot's links have gravity switched off by default (`balance_passive_force`). Joint effort therefore shows only motion and outside contact. A held object keeps its weight.
- The Panda arm and gripper drives use stiffness 1000, damping 100 and a force limit of 100.
- These work on the GPU:
  - per-link net contact forces;
  - pairwise contact forces;
  - drive targets;
  - link incoming joint forces.
- `is_grasping` means both fingers push on the object with at least 0.5 N, at no more than 85°.
- `_after_simulation_step` runs after every physics step, so signals can be logged at 100 Hz.
- `get_state` and `set_state` save and restore the whole scene as one flat vector, controller state included.
- The Panda URDF that ManiSkill ships lists the mass and inertia of every link.
- **Supported systems:**
  - Linux: CPU sim, GPU sim and rendering.
  - Windows: CPU sim and rendering, but no GPU sim.
  - WSL: CPU sim only, with no rendering.
  - The README says "Everything is runnable on Colab free tier."

### Policy recipe

The recipe is `examples/baselines/diffusion_policy/train_rgbd.py`. It lives in the GitHub repo, not the pip package.

- Camera images: the README assumes 128×128.
- PlainConv image encoder with 256 features.
- UNet with layers [64, 128, 256].
- Horizons: 2 observations, 8 executed actions, 16 predicted actions.
- Batch 256, learning rate 1e-4, and 100 denoising steps.
- The README example uses 30k iterations and `pd_ee_delta_pos`. It reports no success rates.

### Demos

- **Motion-planning solutions exist** for PickCube, PushCube, StackCube, LiftPegUpright, PullCubeTool, PegInsertionSide and StackPyramid.
- **None exist** for PokeCube, PushT and RollBall, so their demos are RL-generated. Step 0 confirms this.
- None of the demos are human.

### Franka

Sources: the Franka/NVIDIA ICRA 2019 fact sheet and the libfranka docs.

- Every one of the 7 joints has a link-side torque sensor. At 1 kHz the robot reports:
  - joint torques;
  - an estimated external torque;
  - the external wrench at the hand;
  - its model (M, C, G, J).
- The gripper state is width, max width, a grasped flag, temperature and time. It has **no force**, and gripper access is not real-time.
- The torque-noise figure could not be verified: sources give 0.005 Nm or 0.055 Nm. Noise is therefore a stated assumption (§6.3).

### Closest prior work

- **SAFE** (NeurIPS 2025; Gu, Ju, Sun, Gilitschenski, Nishimura, Itkina, Shkurti): failure detection from the internal features of vision-language-action models, trained on successes and failures, tested on unseen tasks.
- **FAIL-Detect** (RSS 2025) and **Sentinel** (CoRL 2024).
- **Grambow et al.** (arXiv 2509.26308): force autoencoders.
- **TER-DAgger** (arXiv 2603.04038): predicted vs measured force.
- **Haddadin et al. 2017:** collision detection with momentum observers.

What Catch claims as new: one expectation over contact states that transfers to unseen jobs without failure examples, names the failure, and is compared head-to-head with camera-based detectors.

## 3. Scope

- **In:**
  - 8 jobs, with 2 spares;
  - one camera Diffusion Policy per job;
  - 7 conditions and 5 mishaps;
  - a failure labeler;
  - Catch and 8 comparison detectors;
  - three charts and an open-source stress-test tool.
- **Out:**
  - recovery (Phase 2) and self-practice (Phase 3);
  - a second simulator and a second policy type (Phase 4);
  - a real robot and humanoids;
  - big pretrained models;
  - Sentinel's vision-language-model half.

## 4. The world

### 4.1 Jobs

| Job | Role | First object touched | Grasp? | Demos |
|---|---|---|---|---|
| PickCube-v1 | practice | cube | yes | motion planning |
| PushCube-v1 | practice | cube | no | motion planning |
| StackCube-v1 | practice | top cube | yes | motion planning |
| LiftPegUpright-v1 | new | peg | yes | motion planning |
| PullCubeTool-v1 | new | tool | yes (tool) | motion planning |
| PokeCube-v1 | new | peg | yes (peg) | RL |
| PegInsertionSide-v1 | new | peg | yes | motion planning |
| StackPyramid-v1 | new | cube | yes | motion planning |
| PushT-v1 | spare 1 | T block | no | RL |
| RollBall-v1 | spare 2 | ball | no | RL |

- **Control mode.** Each job uses the mode its demos convert to cleanly. The order of preference is `pd_ee_delta_pos` (the recipe's default), then `pd_ee_delta_pose`, then `pd_joint_delta_pos`. Step 0 fixes the choice. Detectors never see the control mode, because they read commands as joint targets and every mode produces those.
- **Time limit.** Twice the job's mean demo length (ManiSkill's guidance), fixed in step 0.
- **Success.** The task's own success check stays true for 1 s (20 control steps in a row) before the time limit. The episode ends at that moment or at the time limit.

### 4.2 Policies

- **Recipe.** One policy per job, trained with `train_rgbd.py` at a pinned commit.
- **What changes.** Only the demo count, the demo files (replayed on the GPU simulator) and the evaluation backend. Everything else in the recipe stays as it is.
- **Checkpoint.** Training runs for 30,000 iterations, and the final checkpoint is used. Picking the best checkpoint on evaluation seeds is not allowed.
- **Runs.** One training run per job.

**Demo gate:** success on 100 familiar episodes, using gate seeds, must be at least 60%.
- Otherwise retrain with 25 demos, then with 50.
- If a job is still below 60%:
  - a practice job means something is broken, so stop and debug;
  - a new job is replaced by the next spare (PushT, then RollBall).
- At least 4 new jobs must pass. With exactly 3, continue and say so. With fewer, stop and rethink.
- After the gate the job list is frozen (tag `jobs-v1`).

### 4.3 Where things run

- **Colab (free GPU, GPU simulation).** Policy training and every recording that produces a result. All results come from this one simulator mode.
- **Laptop.**
  - Code and unit tests.
  - Tiny CPU-simulation smoke tests. These never produce results.
  - All offline analysis.
- **Moving data.**
  - Code reaches Colab as a git bundle stored in Google Drive.
  - Recordings go to Drive in shards, and each shard moves to the laptop when it's finished, to stay inside Drive's free 15 GB.
- **Fallback.** If Colab proves too unreliable, a rented Linux GPU (about $10–30).

### 4.4 Seeds

- **Separate ranges for each use:**
  - demos (ManiSkill's own);
  - gate;
  - detector training runs;
  - calibration runs;
  - practice phase;
  - labeler check;
  - final test.
- **Pairing.** Within a job, every stress cell uses the same seeds as the familiar cell.
- **Where they live.** The ranges are written in `catch/world.py` and frozen in step 0.

## 5. Stress test

### 5.1 Conditions

Conditions are set when the scene is built, one change at a time.

| # | Condition | What changes | Held out? |
|---|---|---|---|
| C1 | Wider placement | Task objects start in the ring between 1× and 1.5× the normal start range, always outside the demos' range. | no |
| C2 | Size | The main object is scaled ×0.75 in half the episodes and ×1.25 in the other half. The success check uses the scaled size. | no |
| C3 | Heavy | All task objects get 3× mass. | no |
| C4 | Slippery | Task objects get ½ friction. | **yes** |
| C5 | Light and texture | A different light direction and intensity, plus table and object colours from a fixed set. | no |
| C6 | Camera shift | The policy camera is moved 3 cm in half the episodes, or turned 5° in the other half, in a random direction. | **yes** |
| C7 | Clutter | 3 distractor objects sit on the table, away from where task objects start and away from the goal. | no |

### 5.2 Mishaps

A mishap is triggered by a simulator event, after a seeded delay of 0.05–0.3 s (one control step at least). It happens at most once per episode.

| # | Mishap | Trigger, then action | Jobs | Held out? |
|---|---|---|---|---|
| M1 | Bump | The hand comes within 10 cm of the first object it must touch, before touching it. That object is then pushed 3–5 cm in a random horizontal direction. | all | no |
| M2 | Drop | An object is held and lifted at least 3 cm. A short push, stronger than the grip, then pulls it out of the fingers. | jobs with a grasp (all except PushCube and the spares PushT and RollBall) | no |
| M3 | Shove after place | The object first reaches its goal while nothing the robot holds touches it. It is then pushed 5 cm off the goal. | all except PickCube and PegInsertionSide | **yes** |
| M4 | Arm hiccup | At a random time between 20% and 80% of the mean demo length: half the episodes stall (joint targets held for 0.3 s, ignoring the policy), and the other half jerk (+0.05 rad on one random joint for one step). | all | **yes** |
| M5 | Camera blink | At a random time in the same window, the policy camera goes black for 0.3 s. | all | no |

If the trigger never happens, the episode is marked "mishap not applied". It still counts for success rates but is left out of mishap timing analyses.

The held-out set (C4, C6, M3, M4) balances the two senses:
- C4 favours feel;
- C6 and M3 favour the camera;
- M4 is mixed.

### 5.3 Cells and episode counts

A cell is one job crossed with one stress, or with the familiar condition. Each cell has 200 episodes on paired seeds.

| Block | What | Episodes |
|---|---|---|
| Gate (step 1) | 100 familiar episodes per training attempt | ~1,400 |
| Labeler check (step 2) | 20 episodes per seen practice cell, on labeler-check seeds | 520 |
| Detector training (step 3) | 500 familiar episodes per practice job | 1,500 |
| Calibration (step 3) | 40 successful familiar episodes per job | ~500 |
| Practice phase (step 3) | practice jobs × (familiar + seen stresses): 26 cells | 5,200 |
| Final test (step 4, fresh seeds) | all 8 jobs × (familiar + all 12 stresses where they apply): 101 cells | 20,200 |
| **Total** | | **~29,000** |

**Contingency, fixed now:** if step 0's timing projects more than 60 Colab GPU-hours of recording, every cell drops to 100 episodes.

The final test fills a 2×2 grid:

|  | seen stress | unseen stress |
|---|---|---|
| **practice job** | ✓ | ✓ |
| **new job** | ✓ | ✓ |

## 6. Sensing ("feel") and truth

### 6.1 Logged at 100 Hz, every physics step

- Joint positions and velocities (9 each).
- Drive targets (9).
- Motor effort: stiffness × (target − position) − damping × velocity, clipped at the force limit.
- Gripper width.
- Ablation-only channels: finger motor effort ("gripper force") and the net contact force on each fingertip.

### 6.2 Computed offline (the detector inputs)

- **Estimated outside torque τ̂_ext (7 numbers)** comes from a generalized momentum observer (Haddadin et al. 2017).
  - The observer uses the Panda's analytical rigid-body model, built from ManiSkill's URDF with Pinocchio, with gravity off to match the simulator.
  - It needs no acceleration estimates.
  - The observer gain is fixed in step 0 on demo replays of the practice jobs, then frozen.
- **Force and twist at the hand F̂ (6 numbers)** is τ̂_ext mapped through the dynamically consistent pseudoinverse of Jᵀ, expressed in the robot's base frame.
  - Weight therefore appears on the vertical axis.
  - The raw τ̂_ext is kept too, because a forearm contact gets misread as a force at the hand.
- **Gripper width** at 20 Hz with a 50 ms delay, plus a grasped flag. The flag is set when the close command is on and the fingers have stopped at least 2 mm short of fully closed, as in libfranka.

### 6.3 Error model

The error model is applied offline. Its values are stated assumptions, and the whole model is swept.

| Error | Nominal value at level k = 1, scaled by k |
|---|---|
| Model error | each link's mass and inertia × (1 ± 0.1·k), drawn per episode, capped at ±50% |
| Unmodelled friction | 0.2·k Nm × tanh(velocity / 0.01 rad/s) + 0.05·k Nm·s/rad × velocity |
| Torque noise | white, 0.05·k Nm per joint |
| Drift | random walk, 0.02·k Nm/√s per joint |
| Gripper width noise | 0.5·k mm |
| Lag | 10 ms for arm signals and 50 ms for gripper width; always uses past readings only |

- **Levels:** k ∈ {0.5, 1, 2, 4, 8}. The headline uses k = 1.
- **Retraining:** at each level, the feel detectors are retrained on practice data at that level and tested at that level.
- **What the friction term stands for:** mainly arms that sense torque through motor current. Franka's link-side sensors see little gearbox friction.

### 6.4 Truth

Truth is known to the simulator only, never fed to a detector, and logged at 100 Hz.

- **Contact state**, one of 4:

  | State | Meaning |
  |---|---|
  | free | no robot contact of at least 0.5 N |
  | touching | robot contact, but no grasp |
  | holding | `is_grasping` an object that touches nothing else |
  | holding-and-touching | the grasped object also touches something |

- **Physical facts:**
  - true contact forces on robot links and task objects;
  - task-object poses;
  - grasp flags;
  - stress parameters and timing;
  - success.
- **Branching state:** a full scene snapshot (`get_state`) at every control step, plus the policy's own state (observation history, current action chunk, random-generator state). Phase 2 can then branch from any step.
- **Video:** compressed video of the policy camera.

## 7. Failure labeler

The labeler uses truth only and is frozen before the final test.

Each failed episode gets one category: the first problem the robot never recovered from. Each category defines **t_onset** (the trouble starts) and **t_term** (this attempt is lost).

| Category | Detected when | t_onset | t_term |
|---|---|---|---|
| Never reached | The hand never gets within 2 cm of the first object. | The job's reach deadline: the 90th percentile of first-contact time in successful familiar runs. | time limit |
| Missed grasp | A close command ends with the fingers within 1 mm of fully closed and the object not between them. | start of the close command | fingers fully closed |
| Dropped | The object leaves the grasp while the close command is still on and the object is not at its goal. | First slip: the object moves faster than 1 cm/s relative to the hand while grasped. For an injected drop, the mishap start. | the object loses contact with both fingers |
| Wrong place | The object is released, or comes to rest, outside its goal. | the release, or the moment it comes to rest | same as t_onset |
| Knocked over | A resting object other than the held one moves more than 2 cm or tips more than 30°, or a placed object leaves its goal, or anything falls off the table. | The first contact that moves it. For an injected shove, the mishap start. | threshold crossed |
| Stuck or timeout | None of the above apply, and there is no progress in the final stretch. | The start of the last stretch with no progress, meaning no stage advance and no gain of more than 1 cm toward the goal. | time limit |

**Episode types:**

| Type | Meaning |
|---|---|
| clean success | success, with no labeled problem and no applied mishap |
| recovered | success after a problem or an applied mishap |
| failure | no success |

**Blind check:**
- Jaya labels 50 failure videos, stratified by category and job, without seeing the labeler's labels. The videos come from the step-2 labeler-check runs and the step-1 gate runs, never from final-test runs.
- Jaya also marks t_onset on 20 of them.
- **Pass:** at least 85% agreement on category, and at least 80% of onsets within 0.3 s.
- If it fails, fix the rules and check 30 fresh videos.
- Then freeze the labeler (tag `labeler-v1`).

## 8. Detectors

- Every detector reads only the past, and a test checks this.
- They run offline on the recordings.
- Each one outputs a score per time step. Its alarm is the first time the score crosses its threshold.

### 8.1 Catch (our method)

- **Felt-state network F.**
  - Input: the last 0.2 s of F̂, τ̂_ext, gripper width and the grasped flag.
  - Output: the probability of each of the 4 contact states.
- **Expected-state network E.**
  - Input: the last 0.5 s of commands only, plus F's outputs up to the previous step. The commands are the commanded hand position and velocity, obtained from the drive targets by forward kinematics, and the gripper open/close command.
  - Output: the probability of each state now.
- **Score:** −log Σₛ P_E(s)·P_F(s), which measures how unlikely it is that expectation and feeling agree. The alarm fires when the score stays above the threshold for 30 ms.
- **Name:** read from the most likely expected state and the most likely felt state.

  | Expected | Felt | Name |
  |---|---|---|
  | holding, or holding-and-touching | free | drop; "missed grasp" if within 1 s of a close command |
  | free | touching | unexpected contact (bump) |
  | touching | free | lost contact |
  | holding | holding-and-touching | hit something while carrying |
  | holding-and-touching | holding | lost support |
  | any other pair | | other |

- **Training:** on successful familiar runs of the practice jobs only, with truth contact states as labels. Catch is never trained on failures, and its design choices are tuned on practice-phase data only.

### 8.2 Comparison detectors

| Detector | Senses | Learns from | Faithful or adapted |
|---|---|---|---|
| Physics checks | feel | thresholds from successful runs | adapted |
| Force autoencoder (Grambow-style) | feel | successful runs | adapted |
| Feel trained on failures (SAFE's idea, on feel) | feel | practice-phase successes and failures | adapted |
| Sentinel, consistency half (STAC) | policy action samples | nothing (a statistic) | adapted: no vision-language-model half; K extra samples, default 16 |
| FAIL-Detect (logpZO with its time-varying band) | policy image features | the job's demos; band from successful runs | faithful method, new policy and tasks |
| SAFE-style | policy image features | practice-phase successes and failures | adapted; practice jobs only, because each job has its own policy network and nothing carries over to new jobs |
| Catch + physics checks | feel | — | fusion |
| Catch + camera detector | feel and camera | — | fusion; the camera detector is named in advance from practice data |

**Physics checks** use four channels:

| Channel | Fires when | Name |
|---|---|---|
| Unexpected contact | The force at the hand goes above its successful-run range while the gripper is open. | bump |
| Empty closure | A close command ends with the width settled at its minimum. | missed grasp |
| Slip or drop | While grasped, the vertical load moves away from its value 0.3 s after lift, or the width shrinks. | drop |
| Stall | Motor effort is high and joint speed is near zero while the targets keep moving, for more than 0.3 s. | jam |

Thresholds are set separately for each gripper state: open, closed on nothing, and closed on something.

**Fusion:**
- **Alarm:** when either part alarms.
- **Thresholds:** each part's threshold uses half the false-alarm budget.
- **Main number:** the fused score is the larger of the two parts' scores, each divided by its own threshold.

### 8.3 Thresholds

The same rule applies to every detector.

- **Calibration data:** for each job, its demos plus 40 successful familiar runs. Never failures, never stress.
- **Detectors trained on practice jobs** (Catch, physics checks, the autoencoder, and feel trained on failures) use a new job's runs only to set their threshold.
- **FAIL-Detect** trains on the demos and sets its band on the runs, as in its paper.
- **The threshold rule** for every detector except FAIL-Detect: the threshold is the conformal quantile for 5% false alarms over each run's maximum score. With 40 runs, that is the 39th smallest of the 40 maxima.
- **Extra rows:** Catch and physics checks also run with practice-job thresholds only (zero-shot).

## 9. Scoring

- **Caught in time:** the first alarm comes no later than t_onset + 0.5 s. Earlier alarms count.
- **Reaction time:** alarm − t_onset.
- **Warning margin:** t_term − alarm. It shows whether a reflex could have saved the attempt.
- **False alarm:** any alarm in a clean success.
- **Main number:** the in-time catch rate at 5% false alarms.
  - Each job's threshold is set on that job's clean successes in the final test.
  - Catch rates are then averaged over jobs.
  - The deployable operating point from §8.3, with its actual catch rate and false-alarm rate, is reported alongside.
- **Splits:**
  - pre-contact vs in-contact failures, using the contact state at t_onset;
  - each stress;
  - each cell of the 2×2;
  - each job;
  - each failure category.
- **Naming accuracy**, for Catch and the physics checks:
  - drop matches dropped;
  - missed grasp matches missed grasp;
  - unexpected contact, bump and hit-while-carrying match knocked over;
  - jam matches stuck.

  Accuracy is measured over the failures where both sides give a name.
- **Compute cost** per detector, including any extra policy sampling.
- **Uncertainty:** 95% bootstrap intervals over episodes, stratified by job and cell. Success drops use the paired seeds.

## 10. Pre-registered rules for Phase 2

These are evaluated once, on the final test.

1. **Trouble must cost at least 20 points of success.** The measure: for each new job, average (familiar success − stress success) over its stress cells, then average over new jobs.
2. **The plain robot must fix less than 50% of mishaps by itself.** The measure: success rate among new-job episodes with an applied mishap.
3. **Detection.** The detector named in advance (the best on practice-phase data) is scored by its in-time catch rate at 5% false alarms on new jobs:
   - 70% or more: Phase 2 is recovery;
   - 40–70%: Phase 2 starts by improving detection;
   - below 40%: rethink.

If rule 1 or rule 2 fails, Phase 2 as planned has no motivation, so rethink.

**Change from the 2026-11-09 plan:** "in time" used to mean at least 0.5 s before the failure is final. "Final" can't be measured from recordings, because it depends on which fix is tried. "In time" now means no more than 0.5 s after the trouble starts, with the warning margin reported beside it.

## 11. Steps

Each step ends with a check that must pass.

### Step 0: Lock the world

**Setup:**
- Pin mani_skill 3.0.1, SAPIEN, torch, the Python version on Colab, and the ManiSkill commit for `train_rgbd.py`.
- Download demos for all 10 jobs and replay them on the GPU simulator in each job's control mode.
  - Need: at least 90% replay success, and at least 50 usable demos per job.
  - Set the time limits from the demo lengths.

**Checks:**
- **(a) Determinism.** Run 20 demo replays twice and record whether the logs are bit-identical. If they aren't, the paired-seed design still holds, because the starting states are identical, and Phase 2 branches from snapshots.
- **(b) Motor effort** matches the simulator's own joint-force readout within 5% when the arm holds still and when it moves slowly.
- **(c) Observer:**
  - it reads near zero in free motion;
  - it matches the true contact force within 10% when the hand presses on the table;
  - it matches a held cube's weight within 10%.
- **(d) Snapshots:** restoring one replays the next 20 steps exactly.
- **(e) Timing:** measure speed on Colab, using an untrained policy of the same size (inference cost doesn't depend on training), and project the total GPU-hours. Apply the §5.3 contingency if needed.

### Step 1: Policies

- Train PickCube first, then run the **pilot**: 20 familiar episodes with every channel recorded.
  - Check that frames, features, samples, feel and truth line up in time.
  - Check that policy actions are identical with diagnostic sampling on and off.
  - Check that every step-0 check still holds.
- Train the other 7 jobs, plus spares if needed.
- Apply the demo gate (§4.2) and tag `jobs-v1`.

### Step 2: Stress test and labeler

- Build the conditions and mishaps for every job, and run a few episodes per cell to confirm each one takes effect.
- Record the labeler-check runs (§5.3). They supply the blind-check videos.
- Build the labeler, run the blind check (§7), and tag `labeler-v1`.

### Step 3: Practice phase

- Record the practice cells, detector training runs and calibration runs (§5.3).
- Build and tune every detector on practice-phase data only.
- **Check:** Catch catches at least 50% of practice-phase failures in time at 5% false alarms. If it doesn't, fix it using practice data only before going on.
- Name the detector for rule 3 and the camera detector used in the fusion and in H1–H3.

### Step 4: Pre-register, then run the final test

- Tag `prereg-v1`, freezing the code, the threshold procedure, the analysis script, the rules and the hypotheses.
- Record the final test on fresh seeds.
- Run the frozen analysis once and write the report.

## 12. Architecture

```
catch/
  world.py         jobs table, pins, seed ranges
  policy/          training wrapper around train_rgbd.py; inference with diagnostics (separate generator)
  stress/          conditions.py, mishaps.py (one small adapter per job)
  sense/           record.py (100 Hz hook), observer.py, errors.py
  truth.py         contact states, events, snapshots
  rollout.py       batched recording into shards; resume by episode ID
  labeler.py
  detectors/       catch.py, physics_checks.py, force_ae.py, failure_feel.py,
                   stac.py, fail_detect.py, safe_style.py, fusion.py
  calibrate.py     conformal thresholds
  score.py         in-time catch rate, timing, naming, bootstrap
  report.py        the three charts
notebooks/         one thin Colab notebook per step
tests/
```

- **Shards:** one compressed file per shard of episodes, plus a small video per episode.
- **Index:** an index of episode IDs, each made of job, cell and seed.
- **Resuming:** writes are atomic, so a resumed run never duplicates an episode.
- **Size target:** at most 0.4 MB per episode, about 12 GB in total.

## 13. Testing

- **Unit tests (laptop CPU):**
  - the motor-effort formula;
  - the observer recovers a known torque on a simulated model;
  - the projection to the hand;
  - the error model;
  - contact-state labels on scripted cases;
  - the labeler's rules on synthetic trajectories;
  - mishap triggers;
  - scoring: the in-time rule, false alarms, and catch rate at 5%;
  - conformal thresholds;
  - seed ranges never overlap.
- **Past-only test for every detector:** changing future data never changes past scores.
- **Random-number isolation test:** in the step-1 pilot.
- **Smoke test:** 1–2 episodes per job on the laptop's CPU simulator, checking the logging pipeline end to end. It produces no results.

## 14. Deliverables

- **Report with three charts:**
  - **how much it breaks:** success by cell, with paired drops;
  - **how it fails:** the share of each failure category;
  - **could it notice in time:** the catch rate at 5% false alarms by detector, regime and 2×2 cell, plus distributions of reaction time and warning margin.
- **Stress-test tool,** open source: conditions, mishaps, labeler and scorer.
- **Git tags:** `jobs-v1`, `labeler-v1`, `prereg-v1`.

## 15. Risks

| Risk | Response |
|---|---|
| Diffusion Policy is too weak with few demos | gate of 10 → 25 → 50 demos, plus spare jobs |
| Simulated contact is unrealistic | coarse signals, the error sweep, and a second simulator in Phase 4 |
| Feel is blind before contact | expected; H1 tests it, and the fusion row covers it |
| Catch's training labels come from the simulator | a real robot would need a few labelled runs, or self-labelling through the physics checks; stated as a limitation |
| Colab limits | resumable runs, a rented GPU as fallback, and the 100-episode contingency |
| Drive space | compact logs, with shards moved to the laptop as they finish |
| Close prior work (SAFE, FAIL-Detect, Sentinel, Grambow) | claims limited to: job-general expectation, transfer without failures, naming, and head-to-head comparison |
| Scope creep | this spec is frozen after approval, and changes go to §16 |

## 16. Amendments

### 2026-11-10, before any policy or detector data existed

Jaya asked for the build to start and for open decisions to be made without waiting. These were made that night.

**A1. Heavy and slippery are set from the measured grip margin.**
- **Why:** read from ManiSkill's source, the gripper is far stronger than the objects need. The finger pads have friction 2.0, each finger pushes about 30 N on a 4 cm cube, and the cube weighs 64 g. With 3× mass or ½ object friction (§5.1, C3 and C4) the grasp would almost never slip, and two empty stress cells would dilute rule 1.
- **Grip margin:** the largest weight the grasp holds at rest, divided by the object's weight. People hold with a margin of about 1.1–1.4 (Johansson and Westling 1984).
- **New rule for jobs with a grasp:**
  - C3 scales the main object's mass until the margin is 2.0, capped so the object weighs at most 3 kg, the Franka's payload.
  - C4 scales the friction of both the object and the finger pads until the margin is 2.0.
- **Jobs without a grasp** keep 3× mass and ½ friction, which change how the object slides.
- **Where it is measured:** step 0 measures the margin on the GPU simulator and fixes the factors. A laptop CPU measurement comes first and is marked preliminary.

**A2. The expected-state network sees the felt state with a 0.2 s lag.**
- §8.1 gave network E the felt states "up to the previous step". E would then accept a surprise within 10 ms, shorter than the 30 ms an alarm needs.
- E now reads the commands of the last 0.5 s and the felt state from 0.2 s earlier, so an unexplained change stays visible for 0.2 s.

**A3. The arm's dynamics model is our own NumPy code.**
- Pinocchio doesn't install on Windows, where the offline analysis runs, and SAPIEN's built-in model is missing there too.
- `catch/sense/model.py` reads link masses, inertias and joint frames from the simulator once, saves them in the repo, and computes the dynamics with recursive Newton–Euler.
- The two finger joints are treated as frozen. Step 0 check (c) validates the model against the simulator.

**A4. A laptop stage comes before Colab (step 0L).**
- It runs on the laptop's CPU simulator with no camera and no policy, replaying the motion-planner demos of the three practice jobs.
- **It checks** the recorder, the dynamics model, the observer, snapshots and the grip margin.
- **It adds a feasibility pilot:** contact-state read-out and mishap detection on demo replays, with one practice job left out of training at a time.
- **It is not a Phase 1 result.** Replays are open-loop, so the robot never reacts, and the CPU simulator is not the simulator used for results. New jobs are not touched.
- The seed range for the pilot is separate from every range in §4.4.

**A5. Candidate for Phase 2: belief over the object.**
- Proposed to Jaya on 2026-11-10 under the name "Catch, Cut, Commit". The robot keeps a set of guesses about the object (mass, friction, size, centre of mass), removes the guesses each named failure rules out, and acts when one action is safe for all that remain.
- It is recorded here only. Nothing in Phase 1 depends on it.
- If Phase 2 takes it up, two comparisons are required: a slip reflex that starts gentle and tightens when it feels slip, and the same method without failure names.

**A6. Correction to §2.**
- PickCube also ships human teleoperation demos. Phase 1 uses none of them: every demo we use is from a motion planner or an RL policy.

### 2026-11-10, from the laptop stage (step 0L)

Measured on the laptop's CPU simulator, before any policy existed. Numbers are in `experiments/step1_detect/results/check_laptop.json`. Each item is checked again on the GPU simulator in step 0.

**A7. The arm's torque signal is the measured joint torque, not the motor law.**
- §6.1 computed motor effort as stiffness × error − damping × speed, and step 0 check (b) required it to match the simulator's joint-force readout within 5%. It doesn't: the simulator integrates its stiff drives implicitly, and the motor law is off by up to 1 Nm.
- The readout (the torque each joint applies to its link, about the joint axis) balances the arm's momentum to 0.02 Nm in free motion. It is also what a real Franka measures with its link-side torque sensors.
- The recorder logs it as `joint_torque` and the observer uses it. Check (b) becomes: in free motion the observer reads at most 0.1 Nm on every joint.
- **Measured:**
  - a known 5 N force on the hand is felt as 4.999 N;
  - an extra 2 N pull on a held cube is felt as 1.997 N;
  - in free motion the force at the hand reads 0.02–0.04 N.

**A8. The drop mishap removes the object in one step.**
- §5.2 described M2 as a short push stronger than the grip. The grip holds about 50 times the cube's weight, so any force that beats it launches a 64 g cube at about 6 m/s.
- M2 now moves the object 4.5 cm straight down, out of the fingers, at rest. It then falls freely. It fires once the object is held at least 5 cm above where it started.

**A9. Each job's robot has its own body model.**
- The jobs use three robots:
  - a plain Panda;
  - a Panda with a wrist camera (0.56 kg more), in StackCube, PegInsertionSide and StackPyramid;
  - a stick robot with no gripper, in PushT.
- `catch/sense/models/` holds one model per robot, read from the simulator. A missing wrist camera raised the free-motion reading tenfold, which is how this was found.
- PushT has no gripper, so the gripper signals don't exist there. If PushT is ever used as a spare, its detectors run on arm signals only.

**A10. Other facts found in step 0L.**
- **Repeatability:** the scene must be rebuilt on every reset. Otherwise the physics engine keeps contact data from the previous episode and two replays of one demo differ. With the rebuild they are bit-identical.
- **Snapshots are approximate:** restoring a snapshot mid-episode and continuing diverges (by up to 0.36 in one state value over 20 steps). Exact branching for Phase 2 is done by replaying from the start, which is exact.
- **Contact truth holds normal forces only.** The simulator's contact points report no friction. Truth forces are therefore normal forces, which is enough for contact states. The observer is validated against known applied forces instead.
- **Simulator artefact while grasping:** when the gripper squeezes an object, the simulator reports small joint velocities although nothing moves, and the torque readout carries a steady false force of about 1.6 N at the hand (spread 0.3 N). It disappears when the grasp ends.
- **The objects are light.** A cube weighs 0.63 N. A real Franka's force accuracy is about 0.8 N, so arm torque alone cannot be relied on to feel that a cube is held. Gripper width is the dependable sign of holding.
- **Grip margin (A1), preliminary:** about 51 on PickCube and StackCube. A margin of 2 needs the cube's mass × 25 (1.6 kg, under the 3 kg payload) or the friction of pads and object × 0.035.

### 2026-11-10, from the feasibility pilot

Evidence is in `experiments/step1_detect/results/pilot/REPORT.md`. The pilot used open-loop demo replays of the practice jobs on the CPU simulator, so these changes are confirmed or dropped in step 3, on policy runs.

**A11. Catch's expectation network is learned per job.**
- **What changes in §8.1:**
  - Network F (feeling) is still trained once, on the practice jobs, with truth contact states.
  - Network E (expectation) is now trained for each job on that job's own successful runs: its demos and calibration runs. Its target is what F reports during those runs.
  - E needs no truth labels and no failures from the job.
- **Why:** an expectation shared across jobs treats a new job's normal behaviour as a failure. In the pilot, PushCube's closed empty gripper and StackCube's release both raised alarms in normal runs. Across five training seeds, Catch as specified caught 30–77% of PickCube drops and 7–64% of StackCube drops (regenerated on 2026-11-12 with exact seeding: 40–85% and 0–76%).
- **Thesis, restated:** jobs differ, physics doesn't. F is the physics and is shared. E is the job's script and belongs to the job.
- **Fair comparison:** FAIL-Detect is also trained per job on that job's demos, so both use the same data from a new job.

**A12. Gripper-only Catch is a main row, and the fused detector is the candidate for rule 3.**
- **Gripper-only Catch:** F reads only gripper width and the grasped flag. In the pilot it was the only Catch variant stable across seeds and error levels: at level 1 it caught 88–100% of drops and 71–91% of bump failures on the grasp jobs (regenerated on 2026-11-12: 88–99% and 71–93%).
- **All-signals Catch stays as a row.** Arm forces made it fragile on 64 g cubes. The heavy condition and the contact-rich new jobs test whether arm forces earn their place.
- **Fused detector:** physics checks plus gripper-only Catch with the job's own expectation. In the pilot it caught 95–100% of drops and bump failures on the grasp jobs at 0–8% false alarms (regenerated on 2026-11-12: 96–99% of drops and 90–100% of bump failures, 0–8% false alarms).
- **Naming in advance:** step 3 still names the detector for rule 3 from practice-phase data on policy runs. The pilot only makes the fused detector the candidate.

**A13. False-alarm calibration needs tightening before the final test.**
- With 40 successful runs per job, measured false-alarm rates in the pilot ranged from 0% to 16% against a 5% target.
- Step 3 fixes one of two remedies on practice-phase data: more calibration runs per job, or a stricter quantile. The choice is frozen at pre-registration.

### 2026-11-10, from the demo check on the CPU simulator

Numbers are in `experiments/step1_detect/results/check_demos.json`: 100 demos per job, converted on the CPU simulator. Step 0 on the GPU simulator confirms or changes each choice.

**A14. LiftPegUpright's demos are RL-generated.**
- §4.1 listed motion-planning demos for it. ManiSkill hosts only RL demos for LiftPegUpright, as for PokeCube, PushT and RollBall.
- Six jobs have motion-planning demos: PickCube, PushCube, StackCube, PullCubeTool, PegInsertionSide and StackPyramid.
- ManiSkill has a motion-planning script for LiftPegUpright. If its policy fails the demo gate, generating demos with that script comes before replacing the job.

**A15. Demos are converted on the CPU simulator, then replayed on the GPU simulator.**
- ManiSkill's replay tool can change a demo's control mode only on the CPU simulator.
- A control mode is usable when at least 90% of demos succeed at the conversion and again at the GPU replay.
- Preliminary choices, from the CPU conversion alone:

| Job | Demos | Control mode | Converted | Time limit (control steps) |
|---|---|---|---|---|
| PickCube | motion planning | pd_ee_delta_pos | 100 of 100 | 155 |
| PushCube | motion planning | pd_ee_delta_pos | 100 of 100 | 138 |
| StackCube | motion planning | pd_ee_delta_pos | 99 of 100 | 217 |
| LiftPegUpright | RL | pd_ee_delta_pose | recorded in this mode | 82 |
| PullCubeTool | motion planning | pd_ee_delta_pose | 100 of 100 (71 in pd_ee_delta_pos) | 501 |
| PokeCube | RL | pd_ee_delta_pos | recorded in this mode | 82 |
| PegInsertionSide | motion planning | pd_ee_delta_pose | 90 of 100 (1 in pd_ee_delta_pos) | 307 |
| StackPyramid | motion planning | pd_ee_delta_pose | 100 of 100 (12 in pd_ee_delta_pos) | 385 |
| PushT | RL | pd_ee_delta_pos | recorded in this mode | 195 |
| RollBall | RL | pd_ee_delta_pos | recorded in this mode | 71 |

- PegInsertionSide sits exactly on the 90% line.
- The RL demos are short, so their time limits are short. Step 1 checks that a learned policy can finish inside them.

**A16. Details of the policy recipe, read from the pinned script.**
- **diffusers** is pinned to 0.31.0. The recipe leaves it unpinned, and the newest release fails on older PyTorch.
- **Final weights.** The script saves weights only at a best evaluation or at `--save_freq`. Training uses `--save_freq` set to the last iteration, so the final weights are always saved and no checkpoint is picked on evaluation episodes (§4.2).
- **Policy inputs on PickCube** include the simulator's `is_grasped` flag and the goal position, beside the camera image and joint state. That is ManiSkill's standard observation; the write-up says so.

### 2026-11-10, from the closed-loop pilot on the laptop

Evidence is in `experiments/step1_detect/results/policy/REPORT.md`.

**A17. A closed-loop stage on the laptop comes before any cloud GPU.**
- **Why:** the user asked to get results on the laptop first and to use a cloud GPU only if they look good.
- **What the laptop can't do:** the GPU simulator does not start under Windows or WSL, and training the camera policy either reaches 86–87 °C within seconds or, held at 75–78 °C, would take about 18 hours per policy.
- **What it does instead:** ManiSkill ships trained PPO policies with the practice jobs' demos. They read the simulator's state and run on the CPU. `experiments/step1_detect/policy_record.py` records them with the mishaps, and `experiments/step1_detect/policy_eval.py` scores the detectors on them.
- **Limits:** these policies are not the camera policies of §4.2. They see the object's pose and a grasp flag, so they recover from mishaps that a camera policy may not. Nothing from this stage counts as a Phase 1 result.

**A18. Thresholds use 100 successful runs per job.**
- This settles A13 for the practice phase: with 100 calibration runs, false alarms in the closed-loop pilot stayed between 0% and 7% for every detector and error level.

**A19. A drop is also scored as an event.**
- A reacting policy often picks the object up again, so few drops end in failure. Each drop that lands is therefore also scored on whether an alarm came within 0.5 s of it, whatever happened next.

**A20. The camera pilot runs on Colab with the CPU simulator.**
- **What it is:** one Colab run (`notebooks/catch_colab.ipynb`, `experiments/step1_detect/camera_pilot.py`) trains PickCube's camera policy, applies the demo gate and records the closed-loop pilot's runs with the recorder.
- **CPU simulator, not GPU.** The recorder reads per-contact data that only the CPU simulator gives, and the recipe's demos come from the CPU simulator. The GPU trains the policy, runs it and renders the camera. §4.3's rule that every result comes from the GPU simulator still holds for the final test; a recorder for the GPU simulator is still to be built.
- **50 demos at once.** The pilot trains with 50 demos, the top of §4.2's ladder, because one unattended run should end with a working policy. The full study still starts at 10.
- **The recipe's own evaluation is switched off** (A16 and `experiments/step1_detect/train_policy.py`). Success is measured by our runs, with the spec's rule that success must hold for 1 s.
- **If no policy passes the 60% gate,** the pilot records the best one anyway and says so. Its failures are still data for the detectors.

### 2026-11-10, from the first Colab run and a review

Evidence is in `experiments/step1_detect/results/policy/REPORT.md`, "Three checks after a review".

**A21. The Colab notebook brings its own Python environment.**
- **What happened:** the first Colab run failed in its first cell. Colab runs Python 3.13; ManiSkill 3.0.1 requires `mplib==0.1.1`, which has no build for 3.13, so nothing was installed.
- **Rule:** the notebook builds a Python 3.12 environment from `notebooks/colab_requirements.txt`, the 129 package versions the scripts were tested with, and ignores Colab's own packages and installer settings. It stops in its first cell if that environment is incomplete or has no GPU.
- **Rendering:** the first cell tries the NVIDIA libraries libGLX and libEGL with a real camera image and uses the first that renders. If neither does, the pilot renders on the CPU, and the GPU-simulator checks report errors.

**A22. A training seed fixes a detector exactly.**
- The seed is set before the network is built, and the detector networks run on one thread. Two separate runs give identical numbers. Before this, the same seed gave different detectors from run to run.
- `experiments/step1_detect/results/policy` was re-run. `experiments/step1_detect/results/pilot` (the replay pilot) was not; its numbers predate the fix.

**A23. What "5% false alarms" means (replaces the claim in A18).**
- The conformal threshold keeps false alarms at 5% on average over calibration sets. With 100 calibration runs, one threshold's own rate lies between 1.6% and 10%, and is above 5% for 44% of calibration sets. Redrawing the calibration set from 2,362 normal runs of the pilot's policy gives the same (1.6–10%, 43%).
- Results state which of the two is meant. `catch.calibrate.confident_threshold` gives a threshold that keeps to 5% with 95% confidence (the 99th of 100); it costs about 10 points of catch rate with 100 calibration runs.
- **Open:** which threshold the final test uses, and with how many calibration runs. To be decided before the final test.

**Open from the review, no amendment yet.**
- **Train with nominal sensor noise whatever the sensor.** Without noise the per-job expectation network overfits its 50 runs and the catch rate falls from 88% to 43%. Training on noisy signals removes this, also when the test signals are perfect. Pending a decision.
- **Actionable warnings.** In the pilot the fused alarm comes while a retry is still geometrically possible in 41–44 of 61 failures. Showing that an alarm lets the robot recover is Phase 2.
