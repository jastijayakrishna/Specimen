# REASSEMBLE as a real-robot test for Catch: what was checked (2026-11-11)

Everything below was read or run that day. "Original" means the TU Wien record; "port" means a third party's 30 Hz copy on Hugging Face.

## Getting the data

| Fact | How it was checked |
|---|---|
| Record [0ewrv-8cb44](https://researchdata.tuwien.ac.at/records/0ewrv-8cb44), DOI 10.48436/0ewrv-8cb44, version 1.0.0. Licence field: `cc-by-4.0`, "Creative Commons Attribution 4.0 International". Access open. | Record API `/api/records/0ewrv-8cb44` |
| Files: `data.zip` 58,881,334,586 bytes (54.8 GiB), `poses.zip`, `splits.zip`, `README.txt`. The zip holds 149 recordings, 245.9 GiB unpacked, 0.1 to 3.3 GB each. | Record API and its zip listing, `/files/data.zip/container` |
| A recording is one session with many actions, not one trial: 3 to 55 segments and 0.4 to 11.4 minutes each. | Segment lists of all 149 (port) |
| Single recordings can be fetched: the server lists the zip, serves members, and answers byte-range requests. | `experiments/step6_real_robot/fetch.py` reads the zip's directory and one member by range requests; zipfile verified each CRC |
| The server is slow: 73 kB/s on one connection (200 MB in 45 min); 558 MB over eight connections in about 40 min. The whole zip would take two to three days. | Timed |
| Robot signals start 70% of the way into a file, after video, audio and events, and the zip is compressed. A recording has to be downloaded whole to get them. | Dataset offsets in the one full file inspected |
| Ten recordings fetched (558 MB sent, 2.4 GB unpacked, 212 MB kept). They hold 48 action segments, 9 failed. | `data/reassemble/*.h5` |
| The port, [robot-lev/reassemble](https://huggingface.co/datasets/robot-lev/reassemble) revision `37d242d`, has all 149 recordings' robot signals in 450 MB. Every one of its 15,757 frames for our ten recordings equals one original row in all 23 joint and gripper numbers, and all 68 segments match in text, outcome and length. | Compared against the ten originals |
| The port keeps about one original row in 32, the one nearest each tick of an even 30 Hz clock. The kept rows sit within 2 ms of the ticks 99% of the time (0.9 ms RMS, 22 ms at worst), with no drift. | Original timestamps of the 3,938 port frames that match exactly one original row |

## What a recording holds

| Fact | How it was checked |
|---|---|
| `joint_positions`, `joint_velocities`, `joint_efforts` (N×7) and `gripper_positions` (N×2) share one clock at 969 to 976 Hz (median step 1.0 ms, longest gap 48 ms). | Timestamps of ten recordings |
| `measured_force`, `measured_torque` (N×3; the README's "N×7" is a slip): 1000 Hz. `compensated_base_force`, `compenseted_base_torque`: 463 to 563 Hz. `pose`, `velocity`: 575 to 594 Hz, gaps up to 0.68 s. | Same |
| `joint_efforts` is Franka's `tau_J`, the torque measured on the link side of each joint, gravity included. | Code: `reassemble_state_controller.cpp` fills `effort` from `robot_state_.tau_J` and `reassemble_control.launch` merges it into `/joint_states`, the topic recorded. Data: over 3,282 rows at rest, joints 2, 3 and 4 read −27.2, −9.0 and +19.4 Nm on average; gravity alone gives −24.6, −7.8 and +17.5 Nm with the published model and −27.0, −8.7 and +19.7 Nm once the flange load is fitted |
| The arm's geometry is the published FR3's. The recorded hand pose is 0.174 m along the flange axis and −45° about it, within 5 mm and 0.023 rad over 15,313 rows. | Our forward kinematics against `pose` (x, y, z, qw, qx, qy, qz) |
| `gripper_positions` is the two finger positions in metres. They are always equal and their sum is the width: 0.0800 open, 0 closed. A moving gripper reports a new width only every 0.17 to 0.33 s. `gripper_efforts` and `gripper_velocities` are all zero. | Ten recordings |
| `measured_force` and `measured_torque` are the raw wrist sensor (AIDIN AFT200-D80-C between flange and hand), in the sensor's frame, which is the flange frame turned −135° about its axis. They include a constant offset (about 2, 0, −20 N) and the hand's weight. | Rebuilding the compensated force from them, 0.07 to 0.46 N RMS off the stored one |
| `compensated_base_force` is that force with offset and hand weight removed, in the base frame, positive when the world pushes the hand. `compenseted_base_torque` is the moment about the base origin. | `aidin_ros/scripts/force_2_base.py`; sign from its agreement with our estimate |
| The wrist sensor weighs the hand at 5.9 to 6.9 N (0.65 kg). Franka's description gives the hand alone 0.71 kg, and a camera rides on it. | Fit of raw force to gravity direction on free rows, per recording |
| Segments: `segments_info/<n>/{start, end, success, text}`, the text being "No action." or verb, object, full stop. The operator marked boundaries by key press and outcomes by hand; `low_level` holds skills (Grasp, Lift, Pull, ...) with their own flags. No commanded targets are stored. | The files; paper section III-D |
| Failures: 516 of 4,551 in the paper, per action only as a figure. The port's labels give 515 of 4,546: insert 246 of 1,163, remove 147 of 1,100, pick 100 of 1,192, place 22 of 1,091. | Paper abstract; count over the port |
| The dataset's split lists 111 training and 37 test recordings; one is in neither. | `splits.zip` |

## The arm model

`experiments/step6_real_robot/fr3.py` builds Catch's `ArmModel` from Franka's own numbers ([franka_description](https://github.com/frankarobotics/franka_description) at `7aeeddc`: `robots/fr3/inertials.yaml`, `robots/fr3/kinematics.yaml`, `end_effectors/franka_hand/inertials.yaml`) and adds gravity without touching `catch/sense/model.py`.

Between flange and hand sit a mounting plate, the force sensor and a second plate, and a camera rides on the hand. No source gives their masses. They enter as one point mass in the flange frame, fitted so that the outside torque vanishes in free motion.

**Free motion, original recordings at 100 Hz.** Fitted on five recordings, judged on the other five: 18,131 rows (181 s) where the wrist sensor reads under 2 N for a quarter second either side. RMS of the outside torque the observer reports, in Nm:

| Joint | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Published model alone | 0.47 | 2.83 | 1.45 | 1.94 | 0.26 | 0.50 | 0.17 |
| With the fitted mass (0.651 kg at −16, 11, −36 mm) | 0.49 | 0.64 | 0.47 | 0.52 | 0.28 | 0.17 | 0.17 |

Requiring an open gripper as well changed these by under 0.05 Nm on six recordings. Joint 1 feels no gravity, so its 0.5 Nm is the torque sensing itself. The simulated error model assumes 0.2 Nm of friction and 0.05 Nm of noise at level 1.

At the hand this error is a force of 2.2, 1.3 and 1.6 N RMS (x, y, z) when nothing is there; its size passes 6.7 N in 1% of free rows.

**Contact, same five recordings.** 3,044 rows where the wrist sensor reads over 5 N. Our hand force against the sensor's, x, y, z:

| | Correlation | RMS error, N | Sensor RMS, N |
|---|---|---|---|
| All rows | 0.57, 0.90, 0.90 | 6.3, 2.3, 4.7 | 2.6, 2.3, 7.9 |
| Without 55 rows where a joint passed 1 rad/s | 0.86, 0.94, 0.96 | 2.8, 1.9, 2.7 | 2.5, 2.3, 7.9 |

One snap during a failed BNC insertion (72 N at the sensor, 117 N by our estimate) accounts for the first row's errors. In slow contact our force is larger than the sensor's: 1.35, 1.54 and 1.14 times, x, y, z. About joint 7, in the one recording with a real twisting load (2.2 Nm RMS), the two sensors agree to 0.04 Nm.

**The same check on the port, all 149 recordings.** Fitted on 75, judged on the other 74: 1,795,034 free rows and 216,209 contact rows. The fitted mass is 0.642 kg at −14, 0, −37 mm.

| Joint | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Published model alone | 0.52 | 3.45 | 1.87 | 1.87 | 0.26 | 0.45 | 0.19 |
| With the fitted mass | 0.54 | 0.66 | 0.48 | 0.54 | 0.27 | 0.19 | 0.19 |

Hand force against the sensor in contact, x, y, z: correlation 0.80, 0.76, 0.97; RMS error 2.8, 1.9, 2.5 N; sensor RMS 1.8, 1.5, 7.8 N. Sideways, the error is larger than the force being measured; only the vertical force is read well. The correlations pool both directions of each axis, which inflates them most on the vertical one, where pushes and pulls form two clusters. Within one direction (sensor force below zero, above zero) they are 0.72 and 0.60 on x, 0.64 and 0.59 on y, 0.72 and 0.81 on z (`touch_force_correlation_xyz_sensor_below_and_above_zero` in `results/model_check_port.json`, added 2026-11-12; the other numbers did not change).

## The detection test

The ten original recordings hold too few segments to test anything: remove 21 (5 failed), place 18 (0), pick 5 (1), insert 4 (3). A 5% threshold alone needs 19 successes per action. So `experiments/step6_real_robot/detect.py` runs on the port, which has every recording, and that is a departure from the plan of using original files only.

What ran: Catch's `PhysicsChecks`, unchanged, once per action. Scales come from the successful segments of 56 training recordings, the 5% threshold (`catch.calibrate.conformal_threshold`) from those of the other 55, and the 37 test recordings are scored once.

Alarms at the 5% threshold, test recordings, with exact 95% intervals:

| Action | Failed segments that raised an alarm | Successful segments that raised one |
|---|---|---|
| Pick | 1 of 24 (0.1% to 21%) | 5 of 224 (0.7% to 5.1%) |
| Insert | 0 of 42 (0% to 8.4%) | 11 of 192 (2.9% to 10%) |
| Remove | 12 of 57 (11% to 34%) | 1 of 269 (0% to 2.1%) |
| Place | 3 of 10 (6.7% to 65%) | 2 of 293 (0.1% to 2.4%) |
| All | 16 of 133 (7.0% to 19%) | 19 of 978 (1.2% to 3.0%) |

Failed segments of the training recordings, which set neither scales nor threshold: 13 of 76, 14 of 204, 11 of 90 and 4 of 12, together 42 of 382 (8.0% to 15%). Of the 16 test alarms on failures, 13 came from the drop check and 3 from the bump check. The missed-grasp check raised none: it scores exactly 1 and every threshold is 1 or higher.

So the checks as built catch about one failure in eight here, against 95% or more of drops in the simulated pilot.

The signal is in the data all the same. Two plain gripper signs, counted on the same test segments (no threshold, not a detector with a false-alarm promise):

| Action | Sign | Failed segments | Successful segments |
|---|---|---|---|
| Pick | gripper shut on nothing at some point | 18 of 24 | 24 of 224 |
| Pick | not holding at the end | 21 of 24 | 56 of 224 |
| Insert | still holding at the end | 26 of 42 | 1 of 192 |
| Remove | gripper shut on nothing at some point | 18 of 57 | 20 of 269 |
| Remove | not holding at the end | 54 of 57 | 23 of 269 |
| Place | either sign | 0 of 10 | 11 of 293 |

One successful pick in nine contains a miss the operator repaired, which alone is over the 5% allowance. The clearest sign, an insert that ends with the part still in the gripper, is a mismatch between the state the action should end in and the state felt. That is Catch's idea, and the physics checks have no channel for it.

**How this differs from the simulated detector**

- No commands were recorded. "Commanded closed" is read off the width trace (under 78 mm). Without arm targets the jam check is silent, and Catch's expectation network, which predicts contact from the robot's own commands, cannot be built at all. Only the physics checks ran: half of the pilot's best detector.
- One decision per segment, from its highest held score. Segments begin and end where the operator pressed a key. There is no moment of onset, so "caught within 0.5 s" cannot be scored.
- The label is the outcome of the whole action as the operator judged it, not a physical event. A missed grasp that the operator repaired inside the segment counts as a success.
- A person drove the arm through a haptic device and felt the forces. Motion differs from run to run far more than a scripted policy's.
- "Normal" is learned per action over 17 objects, not per job.
- The hand force comes from a real arm: gravity modelled, one mass fitted, about 3 N RMS of error in free motion. No fingertip sensor. No lag is added, since the signals are real.
- Rows are single 30 Hz samples joined by straight lines onto the 100 Hz grid, where the original gives the mean of ten samples per row. Against the original rows of three recordings, the outside torque differed by 0.2 to 0.6 Nm RMS on joints 1 to 4.
- The gripper reports width every 0.2 s, so "holding" needs half a second without movement where the simulator needs 0.1 s.
- One insert segment three rows long is left out.

## Not determined

- Whether the timestamps are the messages' own or the recorder's arrival times.
- The masses of the sensor, plates and camera. The fitted 0.65 kg is whatever makes the torques balance, and it also soaks up errors in the arm's published link masses.
- Which force is right in contact. Our estimate reads 14 to 54% above the wrist sensor; the wrist sensor weighs the hand 9% below Franka's figure for the hand without its camera. No known weight appears in the data to settle it.
- Whether cables along the arm load the joints.
- The paper's failure counts per action (figure only), and why the port has five segments fewer than the paper.
- Four recordings the dataset's README flags (force sensor invalid, gripper broken, or pose missing for the last action) were not treated differently.
