# Catch Step 0L (laptop stage) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and validate Catch's sensing pipeline on the laptop's CPU simulator, measure the grip margin, and run a feasibility pilot of expect-vs-feel detection on demo replays.

**Architecture:** One recorder logs signals and truth at 100 Hz from ManiSkill's CPU simulator. Everything a detector reads is computed offline from those logs: motor effort, a momentum observer built on our own rigid-body model, and the force at the hand. Scripts write JSON results that the report reads.

**Tech Stack:** Python 3.11, uv, mani_skill 3.0.1, SAPIEN 3.0.3, torch (CPU build on Windows), NumPy, h5py, pytest.

**Spec:** `docs/superpowers/specs/2026-11-10-catch-phase1-design.md`, amendments A1–A4.

**Decision on plan format:** Jaya asked for the build to run overnight without check-ins. This plan fixes files, interfaces, tests and pass criteria for each task. Code is written test-first during execution and is not duplicated here.

---

## Verified facts this plan uses (laptop, 2026-11-10)

- `mani_skill==3.0.1`, `sapien==3.0.3` and CPU `torch` install on Windows with uv. The CPU simulator runs at about 600 control steps per second.
- `pin` (Pinocchio) fails to build on Windows. `create_pinocchio_model()` is unavailable in SAPIEN on Windows.
- Arm joints: stiffness 1000, damping 100, force limit 100, drive mode `force`, joint friction 0, armature 0.
- SAPIEN gives each link's `mass`, `inertia` (principal), `cmass_local_pose`, and each joint's `pose_in_parent`, `pose_in_child`, `global_pose`. Revolute joints turn about the x-axis of the joint frame.
- `scene.px.get_contacts()` returns contacts with `bodies`, and `points` holding `impulse` and `position`. The impulse acts on `bodies[0]`. Robot self-contacts appear in the list and must be filtered out.
- Rigid bodies and links accept `add_force_at_point`.
- Demos: `~/.maniskill/demos/<env>/motionplanning/trajectory.h5` with `actions` (T, 8) and `env_states`; control mode `pd_joint_pos`; 1,000 PickCube episodes with mean length 78 steps.

## Laptop limits

- CPU only. `torch.set_num_threads(4)`. One simulator process at a time.
- No GPU use: the Windows torch build is CPU-only.
- Each script prints the GPU temperature from `nvidia-smi` at the start and end, as a check that nothing heated the machine.

## File structure

| File | Responsibility |
|---|---|
| `pyproject.toml`, `.gitignore`, `.python-version` | uv project `catch` |
| `catch/world.py` | job table, seed ranges, pins, constants (rates, thresholds) |
| `catch/sim.py` | make a CPU env for a job; find task objects; set mass and friction |
| `catch/sense/model.py` | `ArmModel`: extract from the simulator, save and load JSON, FK, RNEA, Jacobian |
| `catch/sense/panda_model.json` | the extracted model, committed |
| `catch/sense/observer.py` | motor effort, momentum observer, force at the hand |
| `catch/sense/errors.py` | the §6.3 error model |
| `catch/record.py` | 100 Hz recorder: signals and truth |
| `catch/truth.py` | contact state from recorded truth |
| `catch/replay.py` | load demos; replay one with the recorder and an optional mishap |
| `catch/stress/mishaps.py` | bump and drop for replays |
| `catch/detectors/features.py` | causal feature windows for the two networks |
| `catch/detectors/catch_net.py` | networks F and E, score, name |
| `catch/detectors/physics_checks.py` | the four channels |
| `catch/calibrate.py`, `catch/score.py` | conformal threshold; in-time catch rate, reaction time, bootstrap |
| `scripts/step0_laptop.py` | step-0 checks and grip margin → `results/step0_laptop.json` |
| `scripts/pilot_record.py`, `scripts/pilot_eval.py` | feasibility pilot → `results/pilot/*.json` |
| `tests/` | one test file per module |

## Tasks

### Task 1: Project scaffold

- [ ] `pyproject.toml` with dependencies `mani_skill==3.0.1`, `torch`, `numpy`, `h5py`, `pytest`; `.python-version` 3.11; `.gitignore` for `.venv/`, `data/`, `__pycache__/`.
- [ ] `uv sync`, then `uv run pytest -q` runs with zero tests collected.
- [ ] Commit.

### Task 2: `catch/world.py`

- [ ] Tests: seed ranges for every use are disjoint for all jobs; `seed(use, job, i)` is deterministic; every job in the spec's table is present with its role.
- [ ] `JOBS` (10 entries: env id, role, `grasp` flag), `PRACTICE`, `NEW`, `SPARES`, `SEED_BASE` (gate, det_train, calib, practice, labeler, final, pilot), `seed(use, job, i)`, constants `SIM_HZ=100`, `CTRL_HZ=20`, `CONTACT_N=0.5`.
- [ ] Commit.

### Task 3: `catch/sense/model.py`

Interface:
- `ArmModel.from_sim(env) -> ArmModel`, `.save(path)`, `ArmModel.load(path=None)`.
- `.fk(q) -> dict` with link rotations and positions, joint axes and origins in the base frame; `q` is (T, 9).
- `.rnea(q, qd, qdd) -> tau` (T, 7), gravity off, fingers frozen.
- `.mass_times(q, v) -> M(q)·v` (T, 7).
- `.jacobian(q) -> J` (T, 6, 7) at `panda_hand_tcp`, rows ordered force then torque.
- `.perturbed(rng, k) -> ArmModel` with each link's mass and inertia scaled by `1 ± 0.1·k`, capped at ±50%.

- [ ] Tests without the simulator, on the saved JSON:
  - `M` is symmetric and positive definite at 20 random poses (build it column by column with `mass_times`).
  - Power balance: `qd · (rnea(q, qd, qdd))` equals the time derivative of kinetic energy `½ qdᵀ M qd` along a smooth random trajectory, within 1%.
  - `jacobian` matches finite differences of `fk` at the tcp within 1e-5.
- [ ] Test with the simulator (marked `sim`): `fk` matches the simulator's link poses within 1e-5 at 5 random poses.
- [ ] Commit, including `panda_model.json`.

### Task 4: `catch/sense/observer.py`

Interface:
- `motor_effort(q, qd, target, kp=1000, kd=100, limit=100) -> tau_m` (T, 7).
- `momentum_observer(model, q, qd, tau_m, dt, gain) -> tau_ext` (T, 7). Uses `p = M·qd` and `Cᵀ·qd = Ṁ·qd − C·qd`, with `Ṁ·qd` from a central difference of `mass_times` along `qd`.
- `hand_wrench(model, q, tau_ext) -> F` (T, 6), through the dynamically consistent pseudoinverse of `Jᵀ`.

- [ ] Tests: on a trajectory integrated from the model's own forward dynamics with a known step of external torque, the observer converges to that torque within 5% after 5 time constants and reads below 0.01 Nm before the step. `hand_wrench` recovers a known force applied at the tcp within 1%.
- [ ] Commit.

### Task 5: `catch/sim.py`, `catch/record.py`, `catch/truth.py`

Recorder output for one episode, at 100 Hz unless noted:
- signals: `q`, `qd`, `target` (9 each), `width`;
- ablation: `finger_effort` (2), `fingertip_force` (2);
- truth: `tau_ext_true` (7) from contact points on robot links, `hand_force_true` (6) on hand and fingers about the tcp, `robot_contact_n` (sum of contact force magnitudes between robot and non-robot bodies), `grasp` (one flag per task object), `obj_contact_n` (per task object, against non-robot bodies), `obj_pose` (7 per task object);
- at 20 Hz: `action`, `success`, `state` (the flat snapshot).

- [ ] Tests for `truth.contact_state` on hand-built arrays: free, touching, holding, holding-and-touching, and the 0.5 N threshold.
- [ ] Simulator test (marked `sim`): a 20-step PickCube episode records arrays of the right shapes with 5 rows per control step.
- [ ] Commit.

### Task 6: `catch/replay.py` and step-0 checks

`scripts/step0_laptop.py` writes `results/step0_laptop.json`. Checks and pass criteria:

| Check | Pass |
|---|---|
| Demo replay success, 50 demos per practice job | ≥ 90% |
| Determinism: 20 replays run twice | reported (bit-identical or max difference) |
| Free motion: observer `tau_ext` over the pre-contact part of 50 PickCube replays | RMS ≤ 0.1 Nm per joint |
| Contact: observer vs `tau_ext_true` during contact | median relative error ≤ 10% where the true torque exceeds 1 Nm |
| Weight: vertical hand force after lift vs cube weight | within 10% |
| Snapshot: restore mid-episode and replay 20 steps | max state difference ≤ 1e-5 |
| Grip margin on PickCube and StackCube | reported, with the A1 factors |
| Speed with the recorder on | control steps per second, reported |

- [ ] The effort alignment (start-of-step or end-of-step state) and the observer gain are chosen on the first 20 PickCube replays and then frozen in `world.py`.
- [ ] Commit results.

### Task 7: Feasibility pilot (amendment A4)

- [ ] `catch/stress/mishaps.py`: `bump` (teleport the first object 3–5 cm when the hand is within 10 cm, before contact) and `drop` (a downward pull at 0.3 m/s, force capped at 200 N, from when the object is held 3 cm up until it leaves both fingers or 0.3 s pass).
- [ ] `scripts/pilot_record.py`: per practice job, replay demos with the recorder: 200 clean for training, 40 clean for calibration, 100 clean for test, 100 with a drop where the job has a grasp, 100 with a bump. Demo indices are split by a fixed rule so no demo is in two sets.
- [ ] `catch/sense/errors.py`, `catch/detectors/*`, `catch/calibrate.py`, `catch/score.py`, each with unit tests, including the past-only test for every detector.
- [ ] `scripts/pilot_eval.py`: for each left-out job, train F and E on the other two jobs' clean training replays, calibrate on the left-out job's 40 clean replays, and test on its clean, drop and bump replays. Repeat at error levels k ∈ {0, 1, 2, 4}. Report contact-state accuracy, in-time catch rate, false-alarm rate, reaction time and naming accuracy, for Catch and the physics checks.
- [ ] Commit results and a short report `results/pilot/REPORT.md`.

### Task 8: Hand-off

- [ ] `notebooks/step0_colab.ipynb`: installs the pinned versions, runs the GPU versions of the step-0 checks, and times recording.
- [ ] `README.md`: what the repo is, how to run tests and scripts, and what Jaya does next.
- [ ] Commit.

## Self-review

- **Spec coverage:** step 0 checks (a)–(d) and A1–A4 map to tasks 3–7. Check (e) (Colab timing) and GPU demo replay are in task 8's notebook and need Jaya's Google account.
- **Not in this plan:** policies, cameras, the labeler, the remaining mishaps and conditions, the camera baselines. They get their own plans after step 0.
