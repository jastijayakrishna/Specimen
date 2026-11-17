# Research review: learning from failure, human error learning, and what Catch can claim (2026-11-11)

Five web-research passes, each reading primary sources where it could. "Read" means the page or paper was opened that day. Anything else is marked. Nothing here has been re-checked since.

## 1. Where Catch stands

**Already published, so not a novelty claim**

| Part of Catch | Who did it first | Status |
|---|---|---|
| Alarm thresholds from successful runs only | Sentinel (Stanford/NVIDIA, CoRL 2024, [arXiv 2410.04640](https://arxiv.org/abs/2410.04640)); FAIL-Detect (TRI, RSS 2025, [2503.08558](https://arxiv.org/abs/2503.08558)); FIPER ([2510.09459](https://arxiv.org/abs/2510.09459)); Rewind-IL ([2604.16683](https://arxiv.org/abs/2604.16683)) | read |
| Expected sensor traces, then switching behaviour | Kappler et al., RSS 2015 ([paper](https://www.roboticsproceedings.org/rss11/p44.html)) | search summary |
| Deliberately injected failures | AHA / FailGen (NVIDIA/UW, [2410.00371](https://arxiv.org/abs/2410.00371)), which releases the gripper after a grasp; FailSafe ([2510.01642](https://arxiv.org/abs/2510.01642)), on a Franka in ManiSkill with PickCube, PushCube and StackCube; FLARE ([2608.26645](https://arxiv.org/abs/2608.26645)) | read (FLARE: abstract) |
| A recovery move, then hand back to the unchanged policy | RecoveryChaining (CMU/MERL, [2410.13979](https://arxiv.org/abs/2410.13979)); Rewind-IL | read |
| A bandit over manipulation strategies with haptic context | Gordon et al., ICRA 2021 ([2011.02604](https://arxiv.org/abs/2011.02604)) | search summary |
| Bayesian trial and error to recover from damage | Cully et al., Nature 2015 ([1407.3501](https://arxiv.org/abs/1407.3501)) | read |
| "Must beat doing nothing with 95% probability" | High-confidence policy improvement (Thomas et al., ICML 2015, [paper](https://proceedings.mlr.press/v37/thomas15.html)); SPIBB (Laroche et al., ICML 2019, [1712.06924](https://arxiv.org/abs/1712.06924)) | read |

**Open problems the field admits, and where Catch has an opening**

| Bottleneck | Who states it | Catch |
|---|---|---|
| Camera and language-model monitors miss contact failures and are slow | Code-as-Monitor: "less effective for force-direction-related failures" ([2412.04455](https://arxiv.org/abs/2412.04455)); Sentinel: 14 s per query; Predictive Red Teaming cannot see friction or mass ([2502.06575](https://arxiv.org/abs/2502.06575)) | The clearest opening. No 2024–26 runtime monitor for a learned policy built on joint torque and gripper width was found. |
| No assurance that a self-made update helps; no stopping rule | DeepMind's Self-Improving Embodied Foundation Models: pushing past the peak "can degrade success rates" ([2509.15155](https://arxiv.org/abs/2509.15155)); π*0.6 relies on human rewards, interventions and resets ([2511.14759](https://arxiv.org/abs/2511.14759)) | The 95% rule and the protected-memory gate address it. Many failure-by-move cells means multiple comparisons. |
| Monitors stop at the alarm | Sentinel, FAIL-Detect, SAFE ([2506.09937](https://arxiv.org/abs/2506.09937)), FIPER | Catch closes the loop with three fixed moves. |
| Injected failures are not natural failures | LIBERO-Recover: models lose over half their performance on naturally occurring failures ([2609.05178](https://arxiv.org/abs/2609.05178)) | Partly: the test uses mishaps never practised, but they are still injected. |
| Needs failed rollouts to train the monitor | SAFE (Toronto, Shkurti): "does require collecting successful and failed rollouts" | Catch needs none for the alarm. |
| False alarms rise under changed conditions | FAIL-Detect, Foresight ([2606.23085](https://arxiv.org/abs/2606.23085)) | Not yet measured in the changed worlds. |

**Two warnings**

- Bedi (2026, [2606.03134](https://arxiv.org/abs/2606.03134)) reports that proprioceptive separability of failures "is a simulation artifact" when no sensor noise is added. Catch's noise sweep is the answer and must stay in every result.
- A small GitHub pilot (NatalyaLeshchenko/recovery-state-selection, search snippet only) reports no benefit from choosing recovery by failure type over choosing by uncertainty.

**The claim that holds:** a force-and-gripper-only runtime monitor for a learned policy, combined with a per-failure, statistically gated choice among recovery moves learned from self-practice, tested on mishaps never practised, at laptop cost. That is an integration-and-evaluation claim, not a new-method claim. About 15 searches found no paper with the full combination; that is absence of evidence, not proof.

## 2. What to build next, in order

1. **Placebo controls on natural failures.** Unchanged policy in hard changed worlds with no injected mishap, until it fails by itself. Paired by seed: no recovery; Catch; a fix at a random time; an alarm-timed fix with a random move. Exact McNemar tests; report failures recovered and successes harmed. Shows whether timing and choice each matter.
2. **A generic anomaly score on the same signals, with the noise sweep.** A density or random-network score on torque and gripper windows from the same 100 successes. If expected-versus-felt does not beat it, the detector adds nothing; if it wins only without noise, it is a simulator artifact.
3. **A formal test for accepting an update.** A paired lower bound on the change in held-out success with a stated chance δ of accepting a worse update, δ split across the planned updates, and a count of "old right, new wrong" flips.
4. **The false-alarm rate in each changed world,** with intervals, then recalibrated on a mix of worlds.
5. **Lessons weighted by whose fault the outcome was,** and a fast and a slow table. Human evidence is replicated (Wei & Körding 2009; Smith et al. 2006); the benefit here is unproven.
6. **The alarm on real Franka data** (section 4).

Not worth building: a latent world model (the outcome predictor already predicts before acting; long rollouts add model error and GPU cost), elastic weight consolidation, caution after errors, distributional reward codes.

## 3. What not to claim

| Do not say | Say instead |
|---|---|
| conscious, aware, sentient, self-aware | self-monitoring; learned self-model of expected contact sensing |
| "feels its own mistakes" | detects failures from the mismatch between predicted and measured contact signals |
| "knows right lessons from wrong" | accepts an update only if it passes a held-out test at a stated confidence |
| "learns the way humans do" | inspired by error-based motor learning |
| "imagines", "world model" (for a one-step predictor) | outcome predictor |
| guaranteed safe, never forgets | state α, δ and the assumptions |

Basis: Butlin, Long et al. 2023 ([2308.08708](https://arxiv.org/abs/2308.08708), read) find no current AI system a strong candidate for consciousness and say meeting their indicators is not sufficient. A 2025 adversarial test in Nature challenged both theories it examined. On wording: Lipton & Steinhardt 2018 ([1807.03341](https://arxiv.org/abs/1807.03341)).

## 4. Real-robot data

No public dataset lets the alarm run unchanged, and none can test the self-learning as built (none records an alarm, a randomly chosen recovery move and its outcome).

| Dataset | Fits | Does not fit |
|---|---|---|
| REASSEMBLE (TU Wien, RSS 2025; [data](https://researchdata.tuwien.ac.at/records/0ewrv-8cb44), CC BY 4.0, 55 GB) | Franka FR3; `joint_positions`, `joint_velocities`, `joint_efforts`, `gripper_positions`, wrist force and torque; 4,551 action segments with a success flag and times, 516 failed | Not a Panda; no commands logged; teleoperated; rates undocumented |
| DROID raw ([site](https://droid-dataset.github.io/droid/the-droid-dataset), CC BY 4.0) | Franka; `motor_torques_measured` (link-side) and commands; about 16,000 failed episodes | About 15 Hz; Robotiq gripper; free-form play; one label per episode |
| voraus-AD ([repo](https://github.com/vorausrobotik/voraus-ad-dataset)) | 500 Hz machine signals; 948 normal and 755 anomalous runs of one pick-and-place | Different robot, vacuum gripper |

REASSEMBLE is the one to use: swap in FR3 inertial parameters, confirm what `joint_efforts` is and its rate, infer "commanded closed" from the finger trace, score per segment. Its wrist sensor gives ground truth for the hand-force estimate. Days to two weeks; not started.

## 5. Human error learning: what maps onto Catch

| Finding | Evidence | Catch |
|---|---|---|
| The brain predicts the sensory result of its commands; the mismatch drives learning (Wolpert et al. 1995) | replicated | the alarm |
| People learn to predict before they learn to control (Flanagan et al. 2003) | single study | detector built before recovery |
| Large errors are learned from less, as less likely self-caused (Wei & Körding 2009; Marko et al. 2012) | replicated | missing: every outcome counts equally |
| A fast process that forgets and a slow one that keeps (Smith et al. 2006) | behaviour replicated, interpretation debated | missing: one table that never forgets |
| A slip raises grip force within 60–80 ms and the change persists (Johansson & Westling 1984) | classic, replicated | missing: no lasting change after a slip |
| Replay favours rare and weakly learned items (Kumaran et al. 2016; Mattar & Daw 2018) | theory strong, prioritisation single studies | partly: memory is picked by position |

Six of that pass's sources were read in full; most others as abstracts.
