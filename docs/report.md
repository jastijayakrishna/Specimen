# Catch: an alarm that carries over between robots, and responses each robot must earn

Jaya Krishna J · November 2026 · simulation only · code and every number: this repository

![The same push at the same instant, twice: left the robot does nothing, right it uses the response it proved in practice.](push_pair.gif)

## Summary

A robot can notice that something has gone wrong from its own body signals, without a camera, by comparing what it expects to sense with what it senses. I built such an alarm for a robot arm and for two walking humanoids, then asked what the robot should do when it fires.

Three findings hold on runs that played no part in building anything:

1. **The alarm is fast and carries over.** On a walking humanoid it fires a median 0.06 s after a push, and no robot fell without an alarm first. The same rule, untuned, works on a second humanoid with a different body, and still works with the sensor noise the walking policy was trained with.
2. **A response cannot be copied between robots.** A one-second response that cut the first humanoid's falls after a push by a third made the second humanoid fall more (190 falls became 236 of 450).
3. **Each robot can earn its own response.** Practising 1,500 pushes with one try per alarm, and adopting a response only with statistical proof that it beats doing nothing, each humanoid found its own response and cut its falls by about a third on fresh pushes (184 to 122, and 180 to 125, of 450).

Going deeper into what was left, I found that the first humanoid's remaining falls were mostly after pushes from the side, and that taking quicker steps on top of its proven response catches many of them: on 600 fresh pushes falls went from 275 doing nothing to 125.

Much of what I tried did not work, and section 6 lists it. Everything is in simulation.

## 1. Method

**Alarm.** The robot predicts a signal from what it is doing and compares it with what its sensors report. A threshold is set from runs where nothing went wrong, so that about 5% of such runs raise a false alarm; no failed run is needed to set it. An alarm needs three readings in a row above the threshold.

- *Arm* (Franka Panda in ManiSkill 3, a ready-made policy picking up a cube): a small network predicts the contact state (free, touching, holding) from the commands; another reads it from joint torques and gripper width. The score is their disagreement, joined with simple physics checks.
- *Humanoid* (Unitree G1 and H1 with their released walking policies, in MuJoCo): the pelvis velocity is estimated from joint angles, joint speeds, the gyro and which feet are down. The score is how far that velocity is from one gait cycle earlier.

**Response.** When the alarm fires the robot may do one fixed thing for a short time and then hand back to its unchanged policy. For the arm: lift, or return to the start pose. For the humanoid: seven one-second changes to the walking command, the gait clock or the joint stiffness.

**Proof.** A response is adopted only if practice shows it beats doing nothing with 95% confidence, shared among the candidates so that seven candidates do not get seven chances to look good by luck. Otherwise the robot does nothing.

**Paired tests.** The simulator can be restored to the exact state at an alarm. Every comparison below runs each choice from the same states, so a difference is caused by the choice. Intervals are 95% paired bootstrap; p-values are exact McNemar tests. Each test's plan, including what would count as success, was committed before the test ran.

## 2. The alarm

| | Result |
|---|---|
| Arm, bump failures caught in time (61 failures, sensor error at its nominal level, three training seeds) | 87–92% at 4% false alarms |
| Same detector in a second physics engine (MuJoCo, 70 failures) | 94–96% at 3–4% false alarms |
| Humanoid G1, delay after a push | median 0.06 s (the old contact-based alarm: 0.24 s) |
| Humanoid G1, falls with no alarm before, 1,200 fresh mishap runs | 0 |
| Humanoid G1, false alarms in 150 mishap-free runs | 7 |
| Humanoid H1, untuned: delay; false alarms | 0.06 s; 7 of 150 |
| Humanoid G1 at the policy's full training noise | 287 of 300 pushes alarmed, median 0.12 s |

Three cautions. On the arm, a generic anomaly score on the same gripper signals caught fewer bump failures (61–79%), but one that was also given the arm's torques matched the detector (93–95%) and noticed more drops, so expected-against-sensed is not better overall on this task. In the second engine the detector noticed far fewer drops within 0.5 s (5–8%, against 25–33% in the first), and the physics checks alone caught 39% of bump failures there against 67%, so the expected-against-sensed half carries the second engine's result. And the alarm says "something hit me", not "I will fall": it also fires on nearly every push the robot survives.

## 3. Acting on the alarm

**Arm.** Of 164 runs where a bump landed, the policy alone succeeded in 102. Lifting on the alarm gave 148 (+28 points, 21 to 35), and returning to the start pose on the alarm beat the same move at a fixed time without an alarm (132 against 110). On runs with nothing wrong the responses changed almost nothing (294 to 296 of 300). After a drop, lifting lost 5 of 261 runs.

**Humanoid G1.** With every candidate tried on the same alarm states, one response stood out: walk with the push at half speed and stiffen the legs for one second. On 1,125 fresh alarm states over three kinds of mishap, falls went from 625 to 519; after pushes from 211 to 127 (97 saved, 13 caused). A dummy response changed nothing (629). On a slippery floor and with a weakened joint no fixed response helped.

**Sensor noise.** With the walking policy's own training noise in every reading, at 0, 25, 50 and 100% strength, falls after a push went from 133 to 85, 133 to 85, 132 to 85, and 126 to 97 (300 fresh pushes per level).

## 4. Responses do not carry over; the method does

| 450 fresh pushes per robot | G1 | H1 |
|---|---|---|
| Falls doing nothing | 184 | 180 |
| Falls with a dummy response | 183 | 181 |
| Falls with the robot's own proven response | **122** (76 saved, 14 caused) | **125** (73 saved, 18 caused) |
| Falls with the other robot's response | 159 | 233 |

Each robot practised 1,500 pushes, trying one response per alarm as a real robot would have to. The G1 proved "walk with the push at half speed, stiffer legs", the same response found earlier by trying everything on rewound states. The H1 proved a different one: "walk with the push, quicker steps". On the H1 every response that stiffens the legs adds falls.

One detail mattered. A practice that always tries what looks best so far soon stops trying "do nothing", and then cannot prove that anything beats it; on the G1 it proved nothing. Giving "do nothing" every fifth run fixed this on both robots. That change was written into the plan before any practice ran, and both versions are reported in the notes.

## 5. What was left: pushes from the side

Sorting the first humanoid's test pushes by direction showed where its proven response failed. After pushes from the front or back it left few falls; after pushes from the side, many. Choosing a different one of the seven responses for each direction did not help, so I wrote six variants of the proven response aimed at a side push or at the hand-back, and let practice decide among them.

Practice proved one: the same response with the walking rhythm at twice its pace.

| 600 fresh pushes on the G1 | All | From the side (295) | Front or back (305) |
|---|---|---|---|
| Falls doing nothing | 275 | 176 | 99 |
| Falls with the earlier proven response | 157 | 110 | 47 |
| Falls with quicker steps added | **125** | **84** | 41 |

The gain over the earlier response is beyond chance (66 falls saved, 34 caused, p 0.002), and it is not worse for pushes from the front or back. Following the sideways motion more strongly did not help. Of the falls that remain, most are after the strongest pushes and come within a second.

## 6. What did not work

- **Learning which response to use, state by state.** A network that chooses among the responses from the robot's state was no better than always using the one proven response (541 falls against 519), and worse after pushes. Its one gain was on the slippery floor, where it held back more often (221 falls against 246 doing nothing).
- **Carrying over to a mishap that was never practised.** With a mishap left out of practice, the humanoid's rules gained nothing on it. The arm did better: four learners that practised only on mishaps they caused themselves recovered some failures after the simulator's bump, which they had never seen (110 to 141 successes against 102), but all four stayed below the hand-picked best response (148), and their practice had collapsed onto one scenario.
- **The arm's own failures in changed conditions.** With a slippery or heavy object or a weak joint, and no injected mishap, acting on the alarm did not beat doing nothing (339 successes against 330 of 600, p 0.23). The alarm's timing still mattered: the same move at a blind moment, made equally often, did harm (304). False alarms rose to 55 of 330 successful runs until the thresholds were set again in those conditions.
- **The first humanoid attempt.** With a slower alarm and three weak responses, a learned rule did not beat doing nothing. The cause turned out to be the responses and the alarm's delay, not the learning.
- **Hard cases.** A joint with no torque cannot be saved by any command. On a slippery floor acting at once does harm.
- **Real robot data.** On a public Franka dataset (REASSEMBLE) the arm's body model fits (hand force error 2.5 N on a 7.8 N signal), but the simple physics checks flagged only 16 of 133 failures.
- **Perfect sensors.** With no sensor error at all, the arm's contact detector alone caught only about a third of bump failures (70% when joined with the physics checks); it leans on small disturbances in the signal.

## 7. Limits

- Simulation only. One arm task. Two humanoids, each with one released walking policy.
- The humanoid's results are for pushes, and the side-push result is for one robot with practice that rewound the simulator. Foot contact is taken as known, and sensor noise is independent from step to step, with no bias, delay or drift.
- Each practice was run once per robot; whether a practice ends in a proof is partly luck.
- Practice costs falls: 540 to 700 of 1,500 practice pushes ended in one. On hardware that means a harness, or practice in simulation first.
- The seven candidate responses were written by hand. A response is one second long and then hands back; when the G1's response was used on the H1, 59 of the 69 falls it caused came after the hand-back.

## 8. Related work

Runtime monitors for learned robot policies that set thresholds from successful runs exist (Sentinel, FAIL-Detect, SAFE), as do recovery by a fixed move followed by handing back (RecoveryChaining), trial-and-error recovery after damage (Cully et al., 2015), and accepting a change only with statistical confidence (Thomas et al., 2015). Humanoid work on stopping safely and falling safely exists too. I do not claim any of these parts as new. What I have not found elsewhere is the paired evidence that a body-signal alarm carries over between humanoids while the response does not, and that a proof-gated practice lets each robot find its own. Sources, and how each was checked, are in [research-review.md](research-review.md).

## 9. Reproduce

Each step is a folder in `experiments/` with its code, its tests and its results; the [README](../README.md) gives the commands. The humanoid's full record, stage by stage with each plan and each result, is in [experiments/step7_humanoid/NOTES.md](../experiments/step7_humanoid/NOTES.md). All of it runs on a laptop CPU.
