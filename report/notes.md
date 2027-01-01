# Lab notebook: robots that read their own wear

Every stage in date order: its question, method, goals and expected result, each committed before its simulations ran, then what came out. Failures stay. "Exploratory" marks what was worked out afterwards.

The stages before AG, and Stage AM (healthy arms on worn legs), are in the [full notebook on the `safety-study` branch](https://github.com/jastijayakrishna/Specimen/blob/safety-study/report/notes.md). Of those named here: Stage SN2 read each joint's strength and friction from noisy sensors, Stage XF drew robots that all differ and walked them in PhysX. Stage AM tested the correction once more: on 32 new G1s, each with its own pushes, it removed 76% (66 to 86) of the falls that wear adds. Its fourth goal was missed: on corrected robots, arms moved by a network trained on healthy robots were not clearly better than arms put straight out (−1.0 points, −2.7 to 0.5); one trained on worn robots was (−2.0, −4.0 to −0.3), but that was found afterwards. "The write-up" is a report that is on that branch too.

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

Written 2026-12-23. **Not a small increment:** Stage AG's weakest point is that its wear is chosen. Nobody seems to have published how fast legged robots' joints wear (wrong: one test exists, see `ERRATUM.md`, 2026-12-29), so instead of defending one choice, this stage tries six, one of which feeds on itself.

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

**One bad joint: the reading is right, but correcting helps the G1's ankles little.** In all 32 robots the joint read as most worn, in strength and in friction, was the bad one, already at the first check, a quarter into its life; at the design life the other joints' readings are off by about 0.02. The G1's miss sits in its ankles (8 of its 16 robots): there the correction removes 26% of wear's falls, against 72% at hips and knees. The robot knows which joint needs a repair. (Corrected 2026-12-25: this said that no command could help such an ankle. That was never shown.)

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
- **Heavy friction in a knee is read too small** (Stage AG's saved trials). In the 16 readings of H1 knees to which wear had added 30 N m or more, it had added 39.8 N m on average and the robot read 21.6. It took part of the rest for lost strength: 33% read, 11% true. The 16 come from 13 knees of 9 robots, so they are not independent. Whether these knees got too little help in all was not measured. Stage SN2's older reader had the same fault. Up to 20 N m the H1's knees are read right on average.
- **Real motors may take much of the benefit away** (settled since by Stage RM, below: they take a part of it). With late and noisy joint speeds, limited torque bandwidth, Unitree's torque-speed line, stiction and 30% of friction growing with load, all at once, 4 worn G1s fell on 88 of 100 pushes uncorrected and 84 corrected (difference 3, −9 to 16), and correcting their true wear did no better. Which part does it is not known. Alone, 30 Hz of bandwidth and late speeds in the friction term did not remove the benefit. Friction that grows with load is read as lost strength (correlation with the true loss 0.57 instead of 0.90).
- **Turning load away from hot motors may stop the runaway of Stage AH.** Small shifts of the gait, chosen from each motor's heat, took the worst joint from 2.38 to 1.68 design lives on 16 practice G1s in MuJoCo told their true wear (−0.69, −1.13 to −0.31); falls 58 against 57 of 100, too few pushes to call it free. So "one trades falls now against wear later" holds for a correction that leaves the gait alone.
- **Pushes from the front are survived far more often** than from the side (corrected G1s at the design life: 18 falls in 100 within 45 degrees of the front, 39 over all directions).
- **Turning towards a push seen 1.5 s ahead: dropped, by the line fixed before the run.** 16 practice G1s at the design life, 48 pushes each: 31.9 falls per 100 walking on, 27.9 turning (−4.0, −9.5 to 1.2 over robots and pushes, where at least 8 fewer were needed), 36.8 standing still, and 27.9 walking towards the push without turning. So turning is no better than the simpler move. The cause: 1.5 s at the turning speed it was trained for is too short. The push then came from 61 degrees off the front (median) instead of 92, and falls become rare only within 45 degrees (9 to 13 per 100, against 25 to 43 between 45 and 135). The H1 was not run: missing the line on one walker is enough.
- **The reader does not say when it could not read.** One of those 16 robots was read for the first time at the design life, with no correction before. Its walks gave no usable sample, `ageing.read` then keeps the last reading, and the robot counted as new. It fell before the push in 45 to 47 of 48 runs. The published robots are read from their first day, but there too a robot that corrects itself silently kept its last reading in 16 of 1,392 checks: 15 on the H1, 14 of the 16 where heat speeds up wear, 13 at an age at which it was then pushed. Mostly every walk of the check had fallen; in one case none had, and why is not known. The published falls are what these robots really did, so no number changes. But a robot must be able to say "I could not read myself": the next change to the reader.

## Stage RM: does correcting still help with realistic motors? Question, goals and practice plan, fixed 2026-12-25 before any of its seeds ran

**The question.** In every stage so far a motor gives the torque it is asked for at once, up to one limit. In a small practice test with more realistic motors, 4 worn G1s no longer clearly fell less when corrected. Is that true, which part does it, and can the correction be repaired?

**The mix**, the same as in that practice test, all at once; it is not softened if it proves hard:

| Part | Level | From |
|---|---|---|
| Speed noise, in the correction and the reader | ± 0.26 rad/s | what a real G1's logged speed carries above 40 Hz: an upper bound |
| Speed arrives late, in the correction | 4 ms | assumed for a 500 Hz loop |
| Torque follows the command with limited bandwidth | 60 Hz | a similar actuator measured at 62 Hz (arXiv 2004.00467) |
| Torque-speed line | Unitree's own, speeds × 0.83 | an empty battery, assumed at 3.0 V a cell |
| Sticking friction | 1.3 × sliding, 0.1 rad/s | assumed |
| Friction carried by load | 30% | assumed |

**Practice** (seeds 400,000,000 to 409,999,999; robots used freely). First the cause, on G1s told their true wear, so that the reader cannot be to blame: the whole mix, no part of it, each part left out in turn, and the speed line and the load friction alone; new, worn and corrected robots on the same pushes. The cause is the part whose removal gives back the most of the correction's benefit. Then repairs of the correction or the reader, chosen on practice robots only. Then the chosen version goes into `robot/`, is written down here and pushed, and only then the test runs.

**Test** (seeds from 500,000,000 for the H1 and 510,000,000 for the G1, read once): 24 robots a walker, 48 pushes at 0, 0.5, 1 and 1.5 design lives, under the whole mix, each robot reading itself under the mix too. Intervals cover robots and pushes.

- **RM1, it still helps:** over the three worn ages, robots correcting their own wear fall less than uncorrected ones, with the 95% interval below 0, on both walkers.
- **RM2, it still removes most of it:** it removes at least half of the falls that wear adds, on both walkers.
- **RM3, no harm when new:** new robots that correct themselves fall at most 5 points more often than those that do not.
- **RM4, the repair is worth having:** the repaired correction falls less than the published one, with the 95% interval below 0, on both walkers. Without a repair there is no RM4.

**Expected:** RM1 and RM3 met, RM2 missed: near its speed limit a motor has nothing left to give, whatever it is asked. **If RM1 is missed,** the README says that the benefit is not shown for realistic motors, in the first paragraph about results and not only among the limits.

### Practice for Stage RM, and the version that is tested, fixed 2026-12-25 before any test seed ran

All on practice robots under the whole mix, falls per 100 pushes at the design life; intervals over robots and pushes.

- **The cause is friction that grows with load.** On 13 G1s told their true wear (12 pushes each), the published correction saves 32 falls without the mix and 14 with it (4 to 26). Without the load's part it saves 28; without any one of the other five, 11 to 15. Those five hardly matter.
- **Why.** A push loads a joint far beyond quiet walking, and its friction rises with it. The torque added against friction causes more friction itself. A correction that counts this saved 26 (14 to 41) on the same robots, an impossible motor without torque or speed limit 35 (20 to 50). Only counting the friction of the torque first asked, without that of the torque added, did not help (14).
- **Reading.** Every part spoils the reading a little; reading with four times more walking did not make it more exact, so what is left is bias, not noise. It costs few falls: robots that read themselves did about as well as those told the truth. The share of friction carried by load, found on new robots' first walks, comes out as 0.25 on both walkers; it is 0.30.
- **Tried and left out:** friction fed forward 1.2, 1.5, 2 or 3 times, more friction at rest, a lower floor, more walking.
- **Chosen:** the reader knows that friction grows with load; the correction counts the friction its own torque causes; and worn joints get up to 15% more torque. That last part was the best of six ideas on the first 13 robots, so it was checked by a rule fixed beforehand on 13 new G1s and 13 H1s:

| Falls per 100 | uncorrected | published | repaired, no extra torque | repaired |
|---|---|---|---|---|
| G1, design life | 84 | 56 | 56 | **47** |
| H1, design life | 74 | 54 | 51 | **51** |
| G1 / H1, new | 29 / 21 | 30 / 21 | 28 / 23 | 27 / 22 |

- **What to expect from that.** The published correction already helps under the mix; the 4 robots of the first practice test were too few to see it. Knowing about load alone gains little on these new robots (0 and 3), the extra torque most of it, and only on the G1.

The test runs as registered above (`ageing_motors.py`): the arms are no correction, the published reader and correction, and the repaired ones, each living its own life. RM1, RM2 and RM3 are judged on the repaired robot; the published one's numbers are given beside it. **Expected now:** RM1 and RM3 met, RM2 close, RM4 missed on the H1.

## Stage RM results (`results/ageing-motors.json`), read once, 2026-12-26: three of four verdicts met

24 new robots of each walker with realistic motors, 48 pushes at each age. Falls per 100 pushes when new and at 0.5, 1 and 1.5 design lives:

| | G1 | H1 |
|---|---|---|
| Uncorrected | 24, 49, 79, 97 | 22, 31, 78, 97 |
| Published reader and correction | 20, 31, 52, 76 | 23, 25, 39, 65 |
| **Repaired** | 21, 25, 41, 68 | 23, 26, 39, 58 |

Intervals over robots and pushes, in falls per 100 pushes over the three worn ages.

- **RM1, it still helps: met.** Repaired less uncorrected: −29.9 (−35.6 to −24.6) on the G1, −27.7 (−34.6 to −21.1) on the H1.
- **RM2, it still removes at least half: met.** 59% (48 to 74) of wear's falls on the G1, 60% (50 to 71) on the H1. The goal was on the value; the G1's interval reaches just below half.
- **RM3, no harm when new: met.** −3.3 (−12.3 to 3.4) on the G1, +0.9 (−1.7 to 3.6) on the H1.
- **RM4, the repair is worth having on both walkers: missed.** On the practice robots the extra torque gave most of the repair's gain, knowing about load little. Repaired less published: −8.2 (−12.8 to −3.8) on the G1, −2.4 (−5.6 to 0.7) on the H1, as expected.

So the published correction, unchanged, also helps with these motors: −21.7 (−25.9 to −17.5) and −25.3 (−31.5 to −19.5). With ideal motors (Stage AG, other robots) it removed 71% and 89%; realistic motors take a part of the benefit away, most of all on the H1. The load's share of friction was found as 0.25 on both walkers; it is 0.30.

**What a second check found, 2026-12-26.** The numbers were computed again from the trials, and an arm whose correction knows nothing falls as often as the uncorrected one (163 against 161 of 192 pushes on the G1, 160 against 157 on the H1; 8 robots each at the design life), so that one is not handicapped. Three things are less realistic than the table above says:

- **Braking is too kind.** Unitree's code also lowers the braking limit to nothing between the two speeds; `motors.py` keeps all of it. With it lowered, 8 of the robots with 12 pushes each at the design life fell on (lowered against as tested, of 96) 80 and 81 uncorrected, 39 and 42 published, 34 and 30 repaired on the G1, and 82 and 82, 53 and 47, 45 and 46 on the H1. The result does not hang on it in this small check.
- **Only the correction gets late speeds, and only the correction and the reader get the ± 0.26 rad/s.** The motors' own position loop has exact speeds, in every arm.
- **The repaired reader and correction know the shape of the simulated friction** and find only its load share. Real friction will not have that shape exactly. The published ones do not know it, and still help.

**Not tested here:** harsher motors than this mix, motors that heat up, and a real robot. The mix's noise is an upper bound, but its bandwidth, sticking and load share are taken from other machines or assumed.

**Exploratory, worked out after the data were read:**

- **Does correcting ever harm a robot?** Here no robot of the 48 fell more over its three worn ages together because it corrected itself; at single ages 10 of the H1s' 72 cases were worse, by at most 10.4 falls per 100, and none of the G1s'. Of 3,456 pushes on each walker, the correction prevented 1,211 falls and caused 177 on the G1, 1,099 and 142 on the H1. In Stage AG it was 0 of 24 G1s and 2 of 24 H1s, by at most 4.9 falls per 100. Those two had hardly suffered from their wear, so there was little to win.
- **A joint with heavy friction is read as a weak motor.** Joints to which wear had added at least 1.5 quiet torques of friction (2.0 on average) were read by the repaired robots as 0.6 (G1) and 0.9 (H1), and their loss as 0.69 and 0.62 where 0.13 and 0.15 were true. The cause was found on practice robots: such a joint is stuck most of the time, its jitter counts as movement, and friction that holds a stuck joint cancels a share of the motor's effort exactly as weakness does. The next stage repairs this.

## Stage EL: everyday life. Question, practice, the version that is tested and its goals, fixed 2026-12-26 before any of its seeds ran

**The question.** So far a robot was read with empty hands, corrected with a reading made that same day, and pushed with one strength. A robot at work carries things, is read now and then, and is bumped lightly and hard. Does it still read its own wear, and does correcting still help, with all of that at once and with the realistic motors of Stage RM?

**What practice showed** (practice robots, seeds 420,000,000 to 449,999,999, used freely):

- **A box is read as wear.** With 3 kg in front, the published reader sees wear on new G1s that have none: its loss is off by 0.25 (root mean square) and its friction by 0.81 quiet torques; on new H1s with 8 kg by 0.34 and 0.81. A load only changes the trunk's own balance, so one load at one place explains it in all joints at once. A reader that fits this load beside the wear brings the errors to 0.05 and 0.04, and 0.06 and 0.03.
- **A stuck joint is read as a weak one.** Late in life the errors came back. A joint with heavy friction hardly moves; its jitter was counted as movement, and friction that holds a stuck joint cancels a share of the motor's effort as weakness does. In the few moments when such joints did move, their friction was right (2.2 where 2.3 was true). So the new reader learns only from real movement, and a stuck joint only says how much friction it has at least. On the 16 robots used to find this, the loss read at 1.25 design lives was off by 0.07 and 0.08 instead of 0.24 and 0.29, the friction by 0.22 and 0.23 instead of 0.71 and 0.63. The values were chosen from 36 settings; the neighbours do about as well.
- **On 16 other practice robots** (24 pushes each, the whole mix; falls per 100 at 0.5, 1 and 1.5 design lives): G1 uncorrected 53, 90, 100; published 32, 56, 82; the new reader 36, 53, 73; told the truth 37, 58, 71. H1: 34, 75, 80; 20, 35, 56; 11, 29, 52; 11, 24, 55. So in practice it does about as well as the truth, and on the H1 better than the published reader (6.4 falls fewer, 0.7 to 13.0; on the G1 2.4, −3.5 to 8.2). These are too few robots to be sure.
- **"Unread" is a modest flag.** It marks joints with under 30 samples of real movement. On the first 16 robots 10 of 1,056 joint readings were badly wrong, and it had marked one of them. It says "this joint hardly moved", not "this reading is wrong". It does cure the silence found before: a check without usable walking marks every joint. In front of a G1, 8 kg made it fall in every walk, and all joints were marked.

**The test** (`ageing_everyday.py`; seeds from 520,000,000 for the H1 and 530,000,000 for the G1, read once): 24 robots a walker; motors as in Stage RM. At every check and at every age's pushes the robot carries a load of its own, 0 to 3 kg on the G1 and 0 to 8 kg on the H1, anywhere in a box around its trunk, 0.2 m behind to 0.35 m in front, 0.15 m to each side and up to 0.4 m high. It is not told of the load. When new it is read with empty hands. The reading is a quarter of a design life old when the pushes come. 48 pushes at 0, 0.5, 1 and 1.5 design lives, of 0.75 to 1.5 m/s. Four arms, all with the reflex: uncorrected; Stage RM's reader; the new reader; told the true wear. The last three use Stage RM's correction. Intervals cover robots and pushes; each goal must hold on both walkers.

- **EL1, it helps:** with the new reader robots fall less over the three worn ages than uncorrected ones, the 95% interval below 0.
- **EL2, most of it:** it removes at least half of the falls that wear adds.
- **EL3, no harm when new:** at most 5 falls per 100 more than uncorrected.
- **EL4, the new reader is worth having:** fewer falls than with Stage RM's reader, the interval below 0.
- **EL5, reading is no longer the limit:** at most 5 falls per 100 more than when told the truth, the whole interval.
- **EL6, it is rarely badly wrong:** at most 3 in 100 joint readings are off by more than 0.2 in loss or 0.75 quiet torques in friction.

**Expected:** EL1, EL3, EL5 and EL6 met; EL2 missed on the G1, where in practice even the truth removed only 40%; EL4 met on the H1 and missed on the G1.

**Not in it:** a load in a swinging hand, a load picked up during a walk, and wear faster than the checks.

**Made clearer on 2026-12-26 after a second check of the frozen code, while the test ran and before any of its results were read.** No goal and no code changed.

- EL2, EL3 and EL6 are judged on the value, EL1, EL4 and EL5 on the interval; so the frozen code has it.
- EL5 compares with a robot told its true wear, as old as the reading and used by the same correction. That is no ceiling: that robot knows nothing of the day's temperature, of gear play or of the friction's exact load share, and in Stage AG the G1 did better with its own reading than with the truth. Meeting EL5 means that the reading does about as well as the true wear in this correction, not that nothing better is possible.
- The reader knows the load's form, one mass fixed to the trunk, and that the hands were empty when it was new. It is told neither the mass nor the place. A shifting backpack does not have that form.
- EL6 averages over all ages, and young robots have little wear to misread. A reader that always said "no wear" would be badly wrong in 17% of the readings. The share at each age will be given too.
- The loads stop at 8 and 3 kg because the walkers, which were never trained to carry, start to fall by themselves with more in front: with 8 kg the G1 fell in every walk.

## Stage EL results (`results/ageing-everyday.json`), read once, 2026-12-26: four of six verdicts met

24 new robots of each walker, realistic motors, a load of their own at every check and every age's pushes, readings a quarter of a design life old, 48 pushes of 0.75 to 1.5 m/s at each age. Falls per 100 pushes when new and at 0.5, 1 and 1.5 design lives:

| | G1 | H1 |
|---|---|---|
| Uncorrected | 27, 48, 82, 95 | 12, 28, 88, 98 |
| Stage RM's reader | 23, 30, 39, 58 | 15, 21, 36, 60 |
| **New reader** | 25, 36, 48, 65 | 13, 17, 35, 64 |
| Told its true wear | 27, 37, 45, 61 | 12, 14, 33, 60 |

Intervals over robots and pushes, in falls per 100 pushes over the three worn ages.

- **EL1, it helps: met.** New reader less uncorrected: −25.4 (−31.1 to −20.2) on the G1, −32.5 (−37.5 to −28.0) on the H1.
- **EL2, at least half: met.** 53% (44 to 64) of wear's falls on the G1, 55% (48 to 62) on the H1. Both intervals reach below half.
- **EL3, no harm when new: met.** −1.6 (−5.2 to 1.9) and +1.0 (−1.7 to 3.6).
- **EL4, fewer falls than with Stage RM's reader: missed on both.** On the G1 the new reader does worse, clearly: +7.0 (3.6 to 10.7). On the H1 there is no difference: −0.1 (−3.3 to 2.9). The gain expected on the H1 did not come.
- **EL5, within 5 falls of being told the truth: missed on the H1.** +2.0 (−0.8 to 5.0) on the G1, +3.0 (0.8 to 5.4) on the H1.
- **EL6, rarely badly wrong: met.** 0.6% and 0.3% of the joint readings, where Stage RM's reader has 14% and 18%. By age, from new to 1.25 design lives: 0, 0, 0, 0.7, 1.4, 1.7% on the G1; 0, 0, 0, 0, 0, 1.7% on the H1.

**What went as hoped (exploratory).** Joints to which wear had added at least 1.5 quiet torques of friction, 1.96 on average on the G1 and 1.90 on the H1, were read as 1.76 and 1.63; Stage RM's reader read 0.84 and 1.01 on the same robots and took the rest for lost strength (0.64 and 0.60, where 0.11 and 0.13 were true). No robot of the 48 fell more over its worn ages together because it corrected itself; at single ages 2 of the G1s' 72 cases were worse and 4 of the H1s'. 146 of 3,168 joint readings were marked unread, and 2 whole checks.

**Falls in ordinary walking.** With a load and no push, robots using the new reader fell by themselves in 5 of 96 check walks at 1.25 design lives on the G1 and in 28 on the H1, at 1.0 in 2 and 11. With Stage RM's reader it was 3 and 27 at 1.25. Uncorrected robots were not walked, so this says nothing about the correction, but a robot worn that far should not carry 8 kg.

**Why the better reader does not save more falls.** On the G1 the old reader did better than the truth itself (−5.0 falls per 100, −8.5 to −1.7), on the H1 worse (+3.2, 0.6 to 5.8). Its mistake drives nearly every robot harder than the new reader does. On the G1 the robots driven harder gained more (rank correlation −0.4 or −0.5, by two ways of estimating it), on the H1 they did not. So a guess, for the G1 only: the correction is too gentle there, and the old reader makes up for it by accident. On the H1 reading still costs a few falls against the truth. The next stage tests the guess.

**How harsh may the motors be? (practice, seeds 450,000,000 and 455,000,000; no goals.)** 16 robots of each walker at the design life, told their true wear, 24 pushes, empty hands; all six parts of Stage RM's mix scaled together. Share of wear's falls removed with motors 0 (ideal), 0.5, 1 (Stage RM), 1.5, 2 and 3 times as harsh: 82, 72, 56, 39, 27, 6% on the G1; 81, 65, 53, 28, 22, 12% on the H1. Falls saved per 100 at three times: 5 (0 to 11) and 7 (1 to 14). So the benefit fades steadily and is nearly gone at three times. The trials are practice runs and are not kept in the repository.

## Stage SC: is a stronger correction better? Question, practice and goals, fixed 2026-12-26 before any of its seeds ran

**The question.** In Stage EL a reader that was wrong made G1s fall less than one that was right, and less than the truth. The guess: the correction is too gentle, and a wrong reading made up for it by accident. If so, a right reading with a stronger correction should do at least as well. And the hostile question behind it: if more torque helps, why read the wear at all, and not simply make the robot stiffer?

**Practice** (seeds 460,000,000 to 479,999,999, robots told their true wear a quarter of a life late, Stage EL's loads, pushes and motors, 24 pushes each). "Strength b" drives joints harder by b for each 20% of strength lost and each quiet torque of friction gained.

- **How strong.** 24 robots of each walker at the design life, falls per 100. G1: present correction 59; b = 0.3, 0.5, 0.8, 1.2: 49, 43, 42, 43. H1: 41; 37, 39, 42, 40. So 0.5 is about where the G1 stops gaining, and the H1 gains nothing that can be told from luck.
- **Which joints get the extra torque made no difference that could be seen at that age.** Spread over all joints, by their average wear, it did as well as in the worn joints only: 43 on the G1, 40 on the H1 (worn joints less all joints −0.2, −5.7 to 5.4, and −0.7, −6.9 to 4.7). What each joint has lost is still given back to that joint.
- **Checked on 12 other robots of each walker over the worn ages.** On the G1 the extra torque in the worn joints saved 8.5 falls per 100 against the present correction (2.5 to 14.3), and spreading it over all joints saved another 4.9 (0.2 to 9.6). H1: no gain, 1.2 and 2.5 more falls. Spread over all joints it also loads the most loaded motor less than in the worn joints only (14.7 against 17.5 on the G1, 10.9 against 16.5 on the H1, in squares of the quiet torque; present correction 18.3 and 10.5). So it is spread over all joints.
- **A rehearsal of the whole test** on 8 other practice robots of each walker, each reading itself, 16 pushes: strength 0.5 fell less than the present correction by 7.0 (−0.5 to 14.6) on the G1 and 2.1 (−6.0 to 10.4) on the H1, and less than the stiffer robot by 7.5 (−1.6 to 16.7) and 8.3 (0.0 to 17.2).
- **A stiffer robot that reads nothing.** Every torque times 1.25, 1.5 or 2, all life long. At its best (1.5, or 2 on worn robots) it still fell on 5 to 11 pushes more per 100 over the worn ages than strength 0.5 in the worn joints (the version in the test spreads it over all joints), and at 2 new robots fell clearly more (38 against 26 on the G1, 32 against 7 on the H1). 1.5, Stage AR's value, is the rival in the test.

**The test** (`ageing_stronger.py`; seeds from 540,000,000 for the H1 and 550,000,000 for the G1, read once): 24 new robots a walker, everything as in Stage EL. Five arms, all with the reflex: uncorrected; Stage RM's reader; the new reader with the present correction; **the new reader with every joint driven harder by 0.5 times the average wear**; stiffer by 1.5, without a reading. Every robot that reads lives its own life with its own correction. Intervals cover robots and pushes.

- **SC1, stronger is better on the G1:** fewer falls over the worn ages than with the present correction, the interval below 0.
- **SC2, and no loss on the H1:** at most 5 falls per 100 more, the whole interval.
- **SC3, reading is worth having:** fewer falls than the stiffer robot that reads nothing, the interval below 0, on both walkers.
- **SC4, no harm when new:** at most 5 falls per 100 more than uncorrected, the value, on both.
- **SC5, a right reading is no longer a handicap:** at most 5 falls per 100 more than with Stage RM's reader, the whole interval, on both.
- **SC6, it does not burn the motors:** at the design life each robot's most loaded motor carries at most 1.25 times the squared torque it carries with the present correction (medians over robots, value), on both.

**Expected:** all met; SC2 and SC5 are the closest on the H1, where practice saw no gain at all.

**Not in it:** whether more torque wears joints out faster. Stage AH showed that heat can run away; SC6 only looks at the load on the motors.

### After a review of the frozen code: one more rival and what the goals cannot show, fixed 2026-12-26 while the test ran and before any of its results were read

**The calendar rival** (`ageing_calendar.py`). A robot 1.5 times stiffer all its life is not the strongest robot that does not read itself: a maker could add torque by age. So the same stronger correction is also told not what the robot reads, but the average of what all 24 robots read at that age, joint by joint. It is the same dose, without knowing this robot. Same robots, days and pushes.

- **SC7, its own reading is worth more than the calendar:** fewer falls over the worn ages with its own reading, the interval below 0, on both walkers. Expected: met. In Stage AG a robot's own reading beat the average one by 10.9 and 13.5; the reviewer tried a simpler calendar on 8 of Stage EL's G1s, where robots with their own reading fell 17.7 less (3.6 to 30.7).

**Changed the same day, after a rehearsal and still before any result was read: SC7 is now expected to be missed.** On the 8 practice robots a walker of Stage SC's rehearsal, 16 pushes each, the own reading fell only 0.8 less than the calendar on the G1 (9.6 less to 8.1 more) and 1.0 less on the H1 (7.6 less to 5.0 more). Stage AG's gap of 10.9 and 13.5 was measured with ideal motors, the present correction and full friction repair. The goal stays as it is. If it is missed, the README and the paper must say that with realistic motors and the stronger correction a robot's own reading has not been shown to beat the average reading of all robots of its age.

- **SC8, the same question for the present correction,** added at the same time because Stages RM and EL never had this rival: Stage EL's correction with a robot's own reading falls less over the worn ages than with the average reading, the interval below 0, on both walkers. Expected: not known. No practice was run for it. A miss touches what the README says of realistic motors and of everyday life, and will be said there.

**Also reported, without a goal:** the most loaded motor of the uncorrected, the stiffer and the two calendar robots, in the same walks as SC6. The stiffer robot may well win there: on six robots of Stage EL a walker it loaded its worst motor less than the stronger correction did.

**SC6 may be missed on the H1.** On those six robots the stronger correction loaded the worst motor 1.37 times as much as the present one. The goal stays as it is.

**What the goals cannot show.**
- SC1 alone does not prove the guess about Stage EL: the new correction drives healthy joints harder too, so it would show that more torque helps the G1.
- SC3 is against one fixed stiffness. SC5 shows "not much worse", not "at least as good".
- SC6 looks at the torque asked for, in quiet walks with a load and not in pushes; a walk that falls counts up to the fall, and a median hides the worst robots.
- The stronger correction has no upper limit but the motor's. One badly wrong joint reading now changes the torque in every joint.

## Stage SC results (`results/ageing-stronger.json`), read once, 2026-12-26: five of six verdicts met

24 new robots of each walker, everyday life as in Stage EL, 48 pushes at each age. Falls per 100 pushes when new and at 0.5, 1 and 1.5 design lives:

| | G1 | H1 |
|---|---|---|
| Uncorrected | 26, 50, 82, 96 | 14, 37, 81, 99 |
| Stage RM's reader | 19, 26, 42, 65 | 19, 26, 46, 59 |
| New reader, present correction | 24, 32, 47, 69 | 17, 25, 49, 64 |
| **New reader, stronger correction** | 20, 24, 32, 56 | 16, 23, 44, 55 |
| Stiffer by 1.5, no reading | 19, 20, 49, 72 | 19, 27, 54, 78 |

Intervals over robots and pushes, in falls per 100 pushes over the three worn ages.

- **SC1, better on the G1: met.** Stronger less present: −12.1 (−16.0 to −8.2). It removes 77% of wear's falls (65 to 92), the present correction 53% (42 to 65).
- **SC2, no loss on the H1: met.** −4.8 (−11.5 to 0.3). It reaches 0, so a gain on the H1 is not shown. It removes 54% (42 to 67), the present correction 46% (36 to 58).
- **SC3, better than one fixed extra stiffness: met.** −9.8 (−13.7 to −6.0) on the G1, −12.0 (−16.8 to −7.5) on the H1.
- **SC4, no harm when new: met.** Stronger less uncorrected: −5.4 (−10.7 to 0.2) and +1.9 (−1.4 to 5.6).
- **SC5, not much worse than Stage RM's reader: met.** −7.1 (−10.4 to −4.0) and −2.6 (−5.9 to 0.3).
- **SC6, it does not burn the motors: missed on the H1, narrowly.** The most loaded motor carries 1.05 times what it carries with the present correction on the G1 and 1.26 times on the H1, where 1.25 was allowed.

**The cause of the miss, and why it is not worth another stage.** The stronger correction asks for more torque; that is all it does. On the H1 it buys no gain that is shown, so an H1 has no reason to use it: the present correction is enough there.

**Robot by robot (exploratory).** Over its worn ages together every one of the 24 G1s fell less with the stronger correction than with the present one. Of the H1s 9 of 24 fell more, by at most 7.6 per 100. No robot of the 48 fell more than uncorrected.

**The guess of Stage EL** is not proved: more torque everywhere helps the G1, which is not the same as knowing why the old reader did well.

**On the G1 the present correction does no better than a plain stiffer robot (exploratory; found in a second check).** Present correction less stiffer by 1.5, over the worn ages: +2.2 (−1.7 to 6.6) on the G1, and at half a life clearly worse, +11.9 (5.7 to 19.1); −7.2 (−12.1 to −2.3) on the H1. The stiffer G1 loses 58% (46 to 73) of wear's falls. So Stage AR's win over stiffness, with ideal motors, holds here on the G1 only for the stronger correction. Stage RM and Stage EL did not have this rival.

**Extra stiffness is not clearly bad for a new robot here (exploratory).** Stiffer less uncorrected when new: −6.6 (−15.9 to 2.4) on the G1 and +4.8 (−0.6 to 10.2) on the H1. In Stage AR, with ideal motors and hard pushes only, it more than doubled a new G1's falls.

### The calendar rival (`results/ageing-calendar.json`), read once, 2026-12-26: both goals missed

The same robots, days and pushes. Each correction is told the average of what all 24 robots read at that age, joint by joint, instead of the robot's own reading. Falls per 100 pushes when new and at 0.5, 1 and 1.5 design lives:

| | G1 | H1 |
|---|---|---|
| Stronger correction, average reading | 21, 24, 41, 63 | 15, 25, 45, 58 |
| Present correction, average reading | 22, 34, 54, 73 | 15, 25, 50, 71 |

- **SC7, own reading better than the average one, stronger correction: missed, because of the H1.** Own less average: −5.4 (−8.9 to −1.9) on the G1, −1.6 (−4.8 to 1.6) on the H1. The rehearsal had shown no gain on the G1 either; with more robots and pushes there is one.
- **SC8, the same with the present correction: missed on both,** on the G1 by very little: −4.3 (−8.5 to 0.1) and −3.2 (−7.7 to 2.2).

**What it means.** In Stage AG, with ideal motors, no loads and fresh readings, a robot's own reading beat the average by 10.9 and 13.5. In everyday life with realistic motors the gap is less than half of that, and only on the G1 with the stronger correction is it clear. Most of the help there comes from a correction of the right size for the age, and knowing which joints of this robot are worn adds a little. The average still has to come from somewhere: here from robots that read themselves. The average reading with the stronger correction also falls less than the stiffer robot that reads nothing: −4.4 (−8.7 to −0.3) and −10.4 (−14.7 to −6.3) (exploratory).

The size of the correction matters more than whose reading it uses: on the G1 the stronger correction with the average reading falls less than the present one with the robot's own, −6.6 (−11.7 to −1.9); on the H1 −3.2 (−9.6 to 2.1), not clear (exploratory).

**Limits.** The rival knows each robot's age as a share of its design life exactly. A company knows hours, not wear, and here all robots wear at the same average speed; if some worked harder than others, the average would fit them less. That was not tested, so it is no excuse for the miss. Why the gap shrank is not known: the motors, the loads, the older readings and the mixed pushes all changed together.

**The most loaded motor at the design life** (median, squares of the quiet torque; own reading: present 13.9 and 11.3, stronger 14.7 and 14.2): uncorrected 19.7 and 12.8, stiffer 12.1 and 8.4, average reading with the present correction 10.9 and 8.4, with the stronger one 13.0 and 9.5. So a robot that corrects by its own reading works its worst motor harder than the stiffer robot and than one told the average. That is a cost of repairing the worn joint, and heat may wear it out faster (Stage AH).

**When this was fixed.** SC7 was committed before Stage SC had saved its G1 results; its lower expectation and SC8 a few minutes after, with the G1's results on disk but not read, and the H1's not yet finished.

**No further stage on this laptop.** Finding which of the four changes shrank the gap is a small step beside the open question, which is how a really worn robot falls and reads.

## Stage TL: does a controller fall less if it is told which joints are worn? (`informed.py`), fixed 2026-12-27 before either network was trained

**Why one more stage.** The notes said "no further stage on this laptop". This one changes the method, not a detail. So far the walking controller never knew that a joint was worn; the correction only asked that joint for more torque, which works the worst motor harder, and a robot's own reading was worth little more than the average of all robots. A controller that knows which joint is weak could walk differently: lean, shorten its steps, spare that joint. It is the last simulated stage, whatever it shows.

**Not a new idea.** Joint health as an input is known: arXiv 2610.41348 (a simulated four-legged robot) and 2606.24466 (a real one with an arm). ShadowMimic (2612.29589) retrains a G1 for its measured wear; with the wrong leg's wear it completed 26% of the motions, with the right one 69%. In a short search I found nobody who tests a measured reading of gradual wear against the average of all robots, on a humanoid that is pushed.

**Method.** G1 only. Unitree's whole network gets 24 more inputs: each leg joint's lost strength (in fifths) and friction (in quiet torques), as read. Their weights start at zero, so it starts as Unitree's. It is trained further with Stage WR's PPO: 120 rounds of 960 practice robots; every tenth round is scored on the same 400 others, and the best is kept. A second network is trained in exactly the same way, on the same practice robots, with zeros in these inputs. Both practise in Stage EL's everyday life, with realistic motors, loads and pushes from soft to hard, and with Stage SC's stronger correction from the robot's own reading.

- **Practice readings are as wrong as real ones.** A practice robot is told its wear of a quarter of a life ago plus the errors that one of Stage SC's 24 robots made at about that age, all joints together. Stage SC's robots are therefore practice from now on. In the test the robots read themselves, with the unchanged reader.
- **The worst motor costs pay.** On top of Stage WR's pay, each row loses 0.01 times the squared torque of the most loaded motor (in quiet torques, averaged over a step cycle, at most 50). Both networks have this.
- **Practice is in MuJoCo, the test in PhysX**, because PhysX needs twice the time. Practice has no gear play. MuJoCo's dry friction creeps: a knee with 1,000 N m of friction still turned 0.19 rad in 0.4 s. Made firmer, it holds, and on 150 throwaway robots at the design life the two simulators then agreed on 81% of the falls instead of 74%; MuJoCo's robots still fell less (65% against 79%). Stage WR's rival was trained with the soft friction.

**Test.** 24 new G1s (seeds from 560,000,000), Stage SC's ages, loads, readings and 48 pushes. Each network's alarm is set by Stage WR's rule.

| Arm | Network | What the network is told | What the correction is told |
|---|---|---|---|
| none | Unitree's | | nothing: no correction |
| today | Unitree's | | its own reading |
| **own** | told | its own reading | its own reading |
| wrong leg | told | its own, left and right swapped | its own reading |
| average | told | the average of all 24 | the average of all 24 |
| untold | untold | nothing | its own reading |
| untold average | untold | nothing | the average of all 24 |
| untold none | untold | nothing | nothing: no correction |

*Untold* is the hard rival: it gets the same torque help and can feel a weak knee through its memory. *Untold average* is there because the told network never practised with averages, which could make *average* look worse than it should.

**Goals**, over the three worn ages, 95% intervals over robots and pushes, upper end below 0 unless said otherwise:
- **TL1, the rival is real:** *untold* falls less than *today*. If missed, the training was too weak and nothing may be concluded from TL2.
- **TL2, telling helps:** *own* falls less than *untold*.
- **TL3, the robot's own reading matters:** *own* falls less than *average* and less than *untold average*.
- **TL4, the network listens:** *own* falls less than *wrong leg*.
- **TL5, better than today:** *own* falls less than *today*.
- **TL6, no harm when new:** *own* falls at most 5 per 100 more than *today*, the value.
- **TL7, easier on the motors:** in the check walks at the design life the most loaded motor of *own* (median over robots) carries no more than that of *today*.

**The line.** If TL2 or TL3 is missed, telling the controller is dropped and the README says that it did not help. No second try with other settings.

**Also reported:** *untold none*, a company that trains on worn robots and reads nothing (it practised with a correction, so this is not its best); how well both networks follow the command; and the course of both trainings. If the validation score still rises at the end, training was not finished, and that is said next to the result, won or lost.

**Expected:** TL1, TL4 and TL5 met. TL2 open, perhaps missed: the network's memory may feel a weak joint by itself. TL3 open: *own* beat *average* by 5.4 in Stage SC. TL6 and TL7 met.

**Limits known now.** One training run of each network, one walker, about half of Stage WR's practice robots. It gives up "no retraining": a company would train once for all its robots.

**Seen before this was fixed:** speed runs and a miniature of the whole stage (2 throwaway robots, 4 pushes, 4 rounds of 68 robots), and the 150 throwaway robots above. The settings of the training are Stage WR's; the price of the worst motor was chosen from the loads seen in one round, not tuned.

## Stage TL results (`results/informed.json`), read once, 2026-12-28: four of seven goals met, telling the controller is dropped

24 new G1s, everyday life as in Stage SC, 48 pushes at each age. Falls per 100 pushes when new and at 0.5, 1 and 1.5 design lives:

| Arm | Falls |
|---|---|
| none | 29, 57, 85, 97 |
| today | 28, 39, 41, 54 |
| **own** | 18, 28, 33, 49 |
| wrong leg | 17, 27, 34, 51 |
| average | 18, 29, 36, 51 |
| untold | 17, 28, 32, 49 |
| untold average | 20, 30, 35, 52 |
| untold none | 20, 46, 80, 95 |

Intervals over robots and pushes, in falls per 100 pushes, over the three worn ages unless said otherwise.

- **TL1, the rival is real: met.** Untold less today: −8.7 (−12.1 to −5.4).
- **TL2, telling helps: missed.** Own less untold: +0.6 (−1.8 to 3.4).
- **TL3, the robot's own reading matters: missed.** Own less average: −1.9 (−5.9 to 2.1). Own less untold average: −2.3 (−6.0 to 1.8).
- **TL4, the network listens: missed.** Own less wrong leg: −0.5 (−2.5 to 1.6).
- **TL5, better than today: met.** Own less today: −8.0 (−11.0 to −5.2).
- **TL6, no harm when new: met.** Own less today: −9.0 (−14.0 to −4.4).
- **TL7, easier on the motors: met, by almost nothing.** The most loaded motor carries 13.46 with own and 13.58 with today (squares of the quiet torque); 13.56 with untold.

**The line holds.** TL2 and TL3 are missed, so telling the controller is dropped. No second try. TL4 was expected to be met and was not.

**What went wrong: this training hardly taught the network to use the reading (exploratory).** The message arrived: with the wrong leg's wear 12% of the pushes ended differently, about as often for the better as for the worse. But on ten practice robots, replacing the message by zeros moved the joint targets by only 0.006 rad (root mean square; the network's whole action is 0.26 rad, and the untold network differs by 0.014; these practice runs are not kept, so no test rebuilds the three numbers). The new inputs' weights started at zero and reached 0.014, against 0.88 for Unitree's own inputs. So it is not shown that a reading is useless to a controller, only that this training got nothing from it. Three likely reasons, not tested: the small steps of the training, starting from zero; the correction already gives the joints back most of what they lost; and the network's memory may feel the rest. The line above says that there is no second try.

**What did help: training with the correction on.** Both trained networks fall less than Unitree's with the same correction, at every age (TL1, TL5 and TL6; age by age exploratory). The training does not replace the correction: without it, *untold none* falls 28.8 (23.2 to 34.3) per 100 more often than *today* (exploratory). It practised with a correction, so this is not the best that training alone can do.

**Own reading or average, in the correction only (exploratory).** Untold less untold average: −2.9 (−6.5 to 1.0), not clear. In Stage SC, with Unitree's network, it was −5.4.

**Training.** Of the 400 validation robots 29% fell at the start. Round 100 was kept for the told network (19.75%) and round 90 for the untold one (19.0%). Neither score rose after that, but the pay in practice still rose slightly (from 1.381 to 1.395 and from 1.386 to 1.397 between rounds 81 to 100 and 101 to 120), so more training might help a little. In 60 quiet walks each, no robot fell; the errors in following the command are 0.102 (told) and 0.097 (untold).

**Limits.** One training run of each network, on the G1 only, so a gain of a few falls per 100 from telling is not ruled out: the interval of TL2 reaches −1.8. The rule for the size of the training steps was the same, but it gave the told network smaller ones (0.000068 against 0.000090 on average up to the kept round), which works against telling. The run was stopped once between two rounds of the second training and resumed from the saved round.

## Stage TR: does training with the correction on help again, from another random start? (`repeated.py`), fixed 2026-12-28 before the training

**Why.** In Stage TL, a network trained on worn robots with the correction on fell less than Unitree's with the same correction: 41 falls per 100 became 32 at the design life. That is one training run, and the first thing an expert would ask is whether it was luck. Stage TL was to be the last simulated stage; this one tests no new idea, it repeats that result. The dropped idea, telling the controller its wear, stays dropped.

**Method.** Stage TL's untold training once more, with the same settings, 120 rounds of 960 practice robots, but other practice robots, pushes and validation robots (seeds from 590,000,000) and another starting critic. The best of the validated rounds is kept, and its alarm is set by Stage WR's rule. The start of the network itself is Unitree's again.

**Test.** 24 new G1s (seeds from 580,000,000) in PhysX, with Stage SC's ages, loads, readings and 48 pushes. Three arms, all with the stronger correction from the robot's own reading: *today* (Unitree's network), *first* (Stage TL's untold network, unchanged) and *second* (the new one).

**Goals**, 95% intervals over robots and pushes:
- **TR1, the training helps again:** *second* falls less than *today* over the three worn ages, upper end below 0.
- **TR2, the first network was not lucky with its test robots:** *first* falls less than *today* over the worn ages, upper end below 0.
- **TR3, no harm when new:** *second* falls at most 5 per 100 more than *today*, the value.

**Also reported:** *second* less *first*, how well the new network follows the command, and the course of the training.

**The line.** If TR1 is missed, the README says that the gain from training did not repeat. No third training to turn the result.

**Expected:** all three met, with a gain of 5 to 10 falls per 100.

**Limits known now.** Two trainings show whether the gain comes back, not how much it varies from training to training; the intervals do not cover that. One walker, the G1, in simulation. Both trainings draw the misreadings in practice from the same 24 robots of Stage SC.

**Seen before this was fixed:** Stage TL's results, and a miniature of this stage on throwaway robots.

## Stage TR results (`results/repeated.json`), read once, 2026-12-29: all three goals met

24 new G1s, 48 pushes at each age. Falls per 100 pushes when new and at 0.5, 1 and 1.5 design lives:

| Arm | Falls |
|---|---|
| today | 23, 30, 40, 63 |
| first | 16, 21, 32, 55 |
| second | 15, 23, 31, 54 |

Intervals over robots and pushes, in falls per 100 pushes, over the three worn ages unless said otherwise.

- **TR1, the training helps again: met.** Second less today: −8.4 (−11.0 to −5.8).
- **TR2, the first network was not lucky with its test robots: met.** First less today: −8.5 (−11.4 to −5.6). In Stage TL it was −8.7.
- **TR3, no harm when new: met.** Second less today when new: −7.6 (−12.2 to −2.8).

**Second less first:** +0.1 (−2.7 to 2.7). The two trainings gained the same, but they are not the same network: 16% of the pushes ended differently, and the changes that they made to Unitree's weights point in almost unrelated directions (cosine 0.05). The gain was there on 24 of 24 robots with the first network and on 23 with the second (exploratory).

**The training is not shown to help against wear itself (exploratory, found in review).** New robots gain as much as worn ones. The falls that wear adds, the mean of the worn ages less new, are 21.7 per 100 for *today*, 20.2 for *first* and 20.8 for *second*. Less *today* that is −1.5 (−6.5 to 3.6) and −0.9 (−6.0 to 4.2), and +2.3 (−3.4 to 7.8) for Stage TL's *untold*. So this training makes the G1 steadier against these pushes, loads and motors at every age. No network was trained on unworn robots, so it is open whether practising on worn ones mattered. The same holds for "What did help" in Stage TL's results above.

**The motors** work about as hard: at the design life the most loaded one carries 15.46 with *today*, 15.69 with *first* and 15.28 with *second* (squares of the quiet torque, median over robots).

**Training.** Of the 400 new validation robots 29% fell at the start and 19.5% at the end. The last round, 120, was the best and was kept. Most of the late gain came in that last check: the three before it were flat, at 21 to 22% falls, and one check of 400 robots is uncertain by about 2 points. The pay in practice still rose slightly (from 1.382 to 1.389 between rounds 81 to 100 and 101 to 120), so more training might help a little. In 60 quiet walks no robot fell; the error in following the command is 0.095.

**Limits.** Two trainings show that the gain comes back, not how much it varies between trainings; the intervals do not cover that. Both start from Unitree's network, use the same settings and draw their misreadings from the same 24 robots. G1 only, in simulation.

## Stage NW: does it matter that the practice robots were worn? (`unworn.py`), fixed 2026-12-29 before the training. The last simulated stage

**Why.** Stages TL and TR trained a network on worn robots with the correction on, and it fell less, but on new robots by as much as on worn ones. So the training may only have made a better walker, and practising on *worn* robots may have added nothing. The only way to know is a network that never met a worn robot.

**Method.** Stage TR's training once more, with everything equal: the same start of network and critic, practice robots, floors, loads, pushes, batch order and settings, 120 rounds of 960. One thing differs: every practice robot is met on its first day, with none of its wear, and with the reading errors that Stage SC's robots made when new. Differences between units, warm motors and the correction stay on. Its validation robots are unworn too, because someone who practises only on new robots would choose the network so. The alarm is set by Stage WR's rule.

**Test.** 24 new G1s (seeds from 600,000,000) in PhysX, with the ages, loads, readings and 48 pushes of Stage SC. Four arms, all with the stronger correction from the robot's own reading: *today* (Unitree's network), *first* and *second* (Stages TL and TR, unchanged) and *unworn* (the new one).

**Goals**, 95% intervals over robots and pushes:
- **NW1, training without wear helps too:** *unworn* falls less than *today* over the three worn ages, upper end below 0.
- **NW2, practising on worn robots matters:** *first* and *second* each fall less than *unworn* over the worn ages, both upper ends below 0.
- **NW3, it helps against wear itself:** the falls that wear adds (the mean of the worn ages less new) are fewer for the mean of *first* and *second* than for *unworn*, upper end below 0.

**What will be said, whatever comes.**
- NW2 met: practising on worn robots mattered. Only if NW3 is met too: it protects against wear itself.
- NW2 missed, and the interval of the mean of *first* and *second* less *unworn* over the worn ages lies wholly within 3 falls per 100 either way: practising on worn robots made no difference of 3 or more, and the gain is that of a better walker.
- NW2 missed and that interval is wider or off to one side: not decided. It is written so, and no further run is made to decide it.

**Expected:** NW1 met. NW2 and NW3 open, NW3 probably missed: Stages TL and TR saw no sign of it.

**The line.** This is the last simulated stage, whatever it shows. No other training, setting or seed after it.

**Limits known now.** One training without wear against two with it, so a difference of a few falls can still be the luck of one training; the intervals do not cover that. The correction is on in every arm, so this says nothing about training that replaces it. G1 only, in simulation.

**Seen before this was fixed:** the results of Stages TL and TR, and a miniature of this stage on throwaway robots.

**Never run (decided 2026-12-29, before any training).** Whatever it showed, no main result would change, only a few sentences about the G1's second training. And it could easily have ended "not decided": the intervals of Stage TR were about ±2.7 falls per 100, so an equal result would have had to land almost on zero to fit within ±3. So it is not known whether practising on worn robots matters, and nothing here says that it does. The code and its tests stay (`unworn.py`).

## Stage RL: does the everyday reader work on a real G1's signals? (`real_g1_loads.py`), fixed 2026-12-29 before the test robot was read this way

**Why.** Stage EL's reader, which tells wear from a load, was only ever used on simulated robots. The recordings of Stage RG are here, and nothing needs to be simulated, so this is no exception to the line drawn under Stage NW.

**Method.** Stage RG3's recordings, checks and treatment of the ankles. To the real signals are added, by calculation: nothing; a load of 0 to 3 kg on the torso at one of eight places; the wear of Stage AG's 24 G1s at 0.5, 1 and 1.5 design lives; or both. The motors are taken to have been asked for all of it while the robot made the same motion. The load moves with the torso, while the reader takes it to be fixed to the pelvis. Friction is read as constant, which is how it is added. Three readers: *first* (Stage AG's), *everyday* (Stage EL's, unchanged) and *repaired*.

**What practice showed (robots 10708 and 11083).** The everyday reader fails. On a robot that carries nothing it reads a load of −6.9 and −8.8 kg, and at hips and knees a loss that is wrong by 0.15 and 0.17 (the first reader: 0.07 and 0.08). **Cause:** the maker's model is wrong about the real robot by more than about our simulated ones. The first reading has no load in it, so it puts that error into the joints; the later ones move it into a load, and the difference looks like wear. **Repair:** the load is fitted in the first reading too, and only changes since then count. That takes the false loss back to 0.07 on both.

With wear and a load added, the repaired reader is still no better than the first: 18% and 13% of the hip and knee readings badly wrong against 10% and 12%. It hardly sees the load (it reads 0.2 and 0.7 kg more where 1.6 kg was added) and takes some friction for load.

**Test:** robot 10871, the session of Stage RG2, once. **It is not a fresh robot:** the first reader has been read on it three times. No reader with a load in it has.

- **RL1, no false wear:** with nothing added, the repaired reader is off by at most 0.10 in loss and 0.15 in friction at hips and knees (root mean square; RG1's lines).
- **RL2, wear is read back beside a load:** with wear and load added, its loss correlates at least 0.5 and its friction at least 0.8 with what was added (RG2's lines).
- **RL3, it is worth having:** with wear and load added, fewer of its hip and knee readings are badly wrong than of the first reader's.

**Expected:** RL1 met; RL2 open, one practice robot missed it on loss (0.48); RL3 missed, as on both practice robots. If RL3 is missed, the README will say that the better reader of Stage EL is better in simulation only.

## Stage RL results (`results/real-g1-loads.json`, "registered"; read once, 2026-12-29): all three goals missed

Robot 10871, 43 later checks as recorded, 72 with something added to each of the other cases. Hips and knees; loss / friction.

| | First reader | Everyday reader | Repaired |
|---|---|---|---|
| Nothing added: false wear | 0.09 / 0.10 | 0.23 / 0.14 | 0.10 / 0.16 |
| Nothing added: load read | – | −8.5 kg | +0.9 kg |
| Wear and load: correlation with what was added | 0.23 / 0.46 | 0.18 / 0.31 | 0.17 / 0.28 |
| Wear and load: readings badly wrong | 8.3% | 43.4% | 12.7% |

- **RL1 missed**, on friction by little (0.16, at most 0.15 allowed).
- **RL2 missed** (0.17 and 0.28; 0.5 and 0.8 were needed). The first reader misses these lines too.
- **RL3 missed:** 12.7% badly wrong against the first reader's 8.3%.

**The cause of the low correlations: sensor glitches, and a flaw in this test.** In a few samples the measured accelerations jump, and the motion seems to need up to 4,791 N m from joints whose motors give at most 139. The load added by calculation is multiplied by the same jump, so the motors were taken to have been asked for torques that no motor was ever asked for. Two of the 72 readings with a load are off by 4 and 6 because of it.

**Repair, after the test robot was seen (exploratory; "possible only").** Samples whose motion needs more than some motor's peak torque are left out; this needs no knowledge of wear. It drops 1.0% of the test robot's samples (539 of 54,892) and 3.4% and 1.8% of the practice robots'. Not all of them need be glitches: the model or the contact point can be wrong too. Same table:

| | First reader | Everyday reader | Repaired |
|---|---|---|---|
| Nothing added: false wear | 0.07 / 0.09 | 0.21 / 0.09 | 0.06 / 0.12 |
| Nothing added: load read | – | −7.9 kg | +1.4 kg |
| Wear and load: correlation with what was added | 0.67 / 0.93 | 0.52 / 0.96 | 0.76 / 0.92 |
| Wear and load: readings badly wrong | 6.2% | 40.3% | 9.0% |

RL1 and RL2 would then be met on all three robots, and RL3 still missed on all three.

**Where the repaired reader wins (exploratory).** With a load and no wear it is badly wrong less often than the first: 4.7% against 8.2% as registered, 0.0% against 5.9% without impossible samples. So it gives fewer false alarms on a loaded robot that is not worn.

**What it means.** On real signals the simple first reader is the one to use. The everyday reader as it is in Stage EL would do harm: it takes the maker's wrong body model for 7 to 9 kg that are not there. With the load fitted in the first reading too that is cured, but it then reads friction worse than the first reader (off by 0.33 against 0.21, wear and load added). It cannot weigh a light load either: where 1.6 kg was added on average, it read 0.5 to 0.7 kg more than without. In simulation the same reader was badly wrong in under 1% of the readings, probably because the simulated robots differ from the maker's model by less than a real one does. **A reader that wins in simulation has not won.**

**Not taken further.** The rule against glitches should be used from now on. A better body model of the robot at hand would attack the cause itself; it needs a robot.

## A demonstration, and what it showed about the reader (`demo.py`), 2026-12-30, exploratory

`python -m robot.demo` shows one robot of the everyday test with seeds that no experiment uses (from 950,000,000). It is no experiment and has no goals.

Its first version read the robot once when new and once at the design life. An H1's right knee with 38.5 N m of added friction then read 5.2. On seven robots (H1 seeds 1 to 5, G1 seeds 1 and 2) the single check missed about half or more of the friction of the most worn joint, in N m, on five. The seed was never changed, but the way of reading was, after its output had been seen: the falls of the corrected robot went from 7 to 4 of 24 (G1) and from 19 to 5 (H1).

**The cause, measured on the two stiffest knees** (true friction 38.5 and 55.4 N m):

| How the robot was read | Seed 1 | Seed 2 |
|---|---|---|
| Single check | 5.2 | 0.6 |
| Single check, almost no hold on the last reading (`TRUST` 0.01) | 9.8 | 7.3 |
| Check at every quarter, never corrected | 18.2 | 7.1 |
| Single check, walking with the correction for its true wear | 36.3 | 41.8 |
| Check at every quarter, corrected in between, as in the experiments | 35.2 | 20.9 |

What helps most is the correction: a nearly stuck joint hardly moves, so it can hardly be read until it is helped. The hold on the last reading is the smaller part here. A first draft of this entry had it the other way round; the review found that.

**Does it change a result?** Every simulated experiment with this reader checks at every quarter and corrects in between. Stage RL read real signals once from new, so there the hold could have cost the reader its win. It did not: with almost no hold it is wrong more often, not less (with wear and a load added and impossible samples left out: 12.2% of the test robot's joints instead of 9.0%, against 6.2% for the first reader; worse on the other two robots too), and RL3 stays missed.

## Stage UL: one wear layer under other people's controllers (`layer.py`, `brains.py`), fixed 2026-12-31 before any of its robots ran

**The question.** Every controller assumes that a joint gives the torque it is asked for, and wear breaks that whoever wrote the controller. Can one layer beneath the controller, with no training and the same settings each time, make worn robots fall less under controllers it was never made for? And does a robot need to read its own wear for that, or would one average correction or stiffer joints do as well?

**The controllers**, frozen, each as its own project runs it: two of Amazon's for the Unitree G1 and two for the Booster T1 (holosoma), Unitree's newer walker (unitree_rl_lab), DeepMind's (MuJoCo Playground), FALCON's and OpenTrack's. Every G1 controller drives the same G1 body.

**The robots.** 64 designs, 32 with each kind of wear, each under every controller: its own masses (± 5%), motor strengths (± 5%) and joint frictions. *Even*: Stage AG's wear, every leg joint, most a little and a few a lot. *Two*: two of the twelve leg joints wear badly (strength −20 to −50%, friction 1.5 to 2 usual torques by the design life), the others not at all. Tested new, at half a design life, at one and at one and a half, each time with three walks of 10 s: no push, a sudden 0.5 m/s, a sudden 1 m/s. In MuJoCo, with dry friction made hard, because as shipped it gave a light ankle only 0.6 of the friction set. A worn motor gives its share of what is asked, and what is asked never passes the new motor's limit.

**The arms**, on the same robots and pushes: *none*; *stiffer* and *stiffest* (every gain 1.5 and 2 times as high, nothing read); *one for all* (stiffer, and one correction for every robot: the true average wear over all robots tested, new ones too); *average* (stiffer, and the true average of this kind of wear at this very age, which no real robot would be told); *self* (its own reading: three walks when new, then one walk at every quarter of a life); ***self, stiffer***, the method; *true, stiffer* (told its true wear, a ceiling).

**Practice**, on seeds 0 to 8,005 and none after: the numbers in the README. It fixed three things. The reader takes a foot for lifted at 6 mm instead of 20 mm, because it could read nothing under OpenTrack's walker. The gains: on 16 robots, 1.5 suited the average correction best (57 falls of 384, against 59 to 98 at the other four), the true one nearly (34, best 31), and 2 the robot that only stiffens (68, against 70 to 153), so that rival gets 2. And everything measured with the soft friction was thrown away.

**Goals.** Falls counted over all eight controllers; 95% intervals from 10,000 resamples of the robots within each kind of wear, with all that a robot went through kept together. The comparisons are paired: every arm has the same robots, commands and pushes.

- **UL1** On worn robots the method removes at least half of the falls (lower end of the interval at least 40%).
- **UL2** It falls less than no correction under each of the eight controllers (counts, worn robots).
- **UL3, the main one** Over every robot and age, new ones too, it falls less than *one for all* (interval above 0).
- **UL4** With two bad joints it falls less than *average* (interval above 0).
- **UL5** On new robots it does no harm: at most 3 more falls per 100 walks than none (upper end of the interval).
- **UL6** On worn robots it falls less than *stiffest* (interval above 0).

**Reported without a goal:** the method against *average* with even wear, where practice showed a tie (68 falls against 72 of 640), what the gains alone add, the motors' heat (in the rehearsal 31% more than with no correction), how well each controller's walk could be read, and falls during the check walks.

**Expected.** UL1, UL3, UL5 and UL6 met. UL2 is the least sure: under the Booster's two controllers practice showed small gains. UL4 met, but not by much (practice: 23 falls of 640, 2 to 50). DeepMind's walk hardly uses the ankle motors, so their strength is read badly, and robots will fall in their check walks there.

**What it cannot show.** No loose gears, realistic motors, unknown loads or heat, which the everyday test (Stage EL) had. The two kinds of wear are chosen, not measured. The reader is given the maker's exact model apart from each robot's own masses. ReTone (arXiv 2612.38709), which is trained for each controller and robot, is not compared.

**Result, 2026-12-31, run once.** All six goals met.

- **UL1 met.** Worn robots fell 1,071 times in 4,608 walks with no correction and 318 times with the method: 70% fewer (67 to 74).
- **UL2 met.** Fewer falls under each of the eight controllers, from 63 against 6 (Amazon's first on the G1) to 94 against 72 (FALCON).
- **UL3 met.** 373 falls against 522 for *one for all* in 6,144 walks: 2.4 fewer per 100 walks (1.7 to 3.2).
- **UL4 met.** With two bad joints 175 against 244 for *average* in 2,304 walks: 3.0 fewer per 100 (1.6 to 4.6).
- **UL5 met.** New robots fell 55 times with it and 55 without; upper end of the interval 0.8 per 100.
- **UL6 met.** 318 against 518 for *stiffest*: 4.3 fewer per 100 (3.5 to 5.3).

**Without a goal.** Even wear: 143 against 165 for *average*, not a clear difference (-0.1 to 2.2 per 100). The gains alone take falls from 1,071 to 579; the reading alone to 466; both to 318; the true wear, told, to 245. The worn motors ran 27% hotter than with no correction, and 23% with *stiffest*. The robots fell in 157 of their 3,584 check walks, 126 of them under DeepMind's controller; those falls are part of a real life and are not in the counts above. Strength was read there at a correlation of only 0.27, against 0.72 to 0.92 elsewhere.

**Exploratory, asked after reading the result.** With any one controller left out, UL3, UL4 and UL6 still hold. Up to half a design life the reading is no better than either average (new and half-worn robots: 107 falls against 99 for *one for all*); at one design life 77 against 111, at one and a half 189 against 312. Under DeepMind's controller *stiffest* fell less than the method (87 against 98), and under Unitree's the reading alone did (44 against 75), so one stiffness does not suit every controller. Eight of the 512 lives, one per controller, were run again and came out identical.

**After a second check, 2026-12-31.** Every goal was counted again from the saved walks with separate code, and the numbers are the same. What was wrong or missing:

- **A torque limit was wrong for one joint.** The protocol says that what is asked never passes the new motor's limit. The G1's model holds two limits for the hip rolls, 139 N m for the joint and 88 for its motor. The layer used 139 and MuJoCo then cut at 88, so a hip roll that had lost up to 37% of its strength could still give the full 88. Every arm had this. Run again on practice robots with 88 in both places (six G1 controllers, eight robots, ages 1 and 1.5, 288 walks per number), falls went from 125 to 124 with no correction, 58 to 60 for *stiffest*, 50 to 50 for *one for all*, 43 to 43 for *average* and 36 to 34 for the method. The test's numbers stay as they were run.
- **FALCON** belongs with Unitree: the reading alone fell less there than with stiffer joints (61 against 72, and 76 for the true wear with stiffer joints).
- **The intervals are for these eight controllers.** If the controllers too are treated as drawn by chance, the 67 to 74% of UL1 becomes 51 to 83%.
- **Friction is read too small**, by 11 to 26% of its true size, depending on the controller.
- **The stiffness of 1.5** was chosen on the average and the true correction, never on the robot's own reading.
- **Practice tables** named above are in the README of commit `a785878`. A ninth walker, GMT, was only used in practice: 24 G1s, 96 runs; new, worn, average, own reading, true wear: 6, 89, 45, 29, 34 falls with even wear and 5, 75, 55, 37, 43 with two bad joints. TWIST was downloaded and never run.
- **All G1 controllers walk holosoma's G1**, not each project's own model, and OpenTrack's one-second start of its command is left out.

## Stage UL again, with slow motors, one corrected limit and no extra damping: fixed 2026-12-31 before any of its robots ran

**Why again.** Two faults of the first test, the second one serious. The G1's hip rolls had a wrong limit (above). And its motors gave their torque at once, while the method made every joint not only 1.5 times as stiff but 1.5 times as damped. Practice with late motors shows what that hides:

- **New robots, three walks each, with torque 4 ms late:** with stiffness and damping at 1.5 all three fell under Unitree's and under OpenTrack's controller; with the controllers' own gains one and none. With torque 10 ms late every controller fell with its own gains, so that says nothing about the layer.
- **Worn robots** (8 a controller, ages 1 and 1.5, pushes of 0.5 and 1 m/s; falls of 256):

| | ideal motors | 60 Hz and 2 ms late | 4 ms late |
|---|---|---|---|
| no correction | 103 | 97 | 115 |
| only 1.5 times as stiff and damped | 59 | 49 | 99 |
| only 1.5 / 2 times as stiff | 46 / 38 | 45 / 35 | 63 / 83 |
| *average* / own reading, own gains | 55 / 37 | 50 / 29 | 78 / 57 |
| *average* / own reading, 1.25 times as stiff | 31 / 27 | 36 / 23 | 62 / 45 |
| *average* / own reading, 1.5 times as stiff | 30 / 24 | 33 / 24 | 52 / 45 |
| *average* / own reading, 1.5 times as stiff and damped | 45 / 31 | 30 / 25 | 98 / 93 |

Damping is what a delay turns into shaking, so the damping now stays as each controller's authors set it. 1.5 times as stiff is best for the average correction and as good as anything for the robot's own reading; only stiffening does best at 2, except 4 ms late. So **every correction, the rivals' and the method's, is 1.5 times as stiff**, and *stiffest* is 2.

**The test.** The same code, arms and ages and **the same six goals, word for word** (UL1 to UL6 above), on 64 new designs (seeds from 22,000 and 23,000, read once). They are judged with *slow* motors: each torque comes 2 ms late and through a bandwidth of 60 Hz, which was measured on a similar actuator (Stage RM). The hip rolls' limit is 88 N m everywhere. **Reported without a goal,** on the first 16 of these robots: the same with ideal motors, and with torque 4 ms late.

**Expected.** UL1, UL2, UL3 and UL5 met. UL4 and UL6 are less sure than before: without the extra damping, the average correction and the stiffest robot both got better in practice (30 and 38 falls of 256 with ideal motors, where they had 45 and 59 at 1.5 with it). Practice had *average* against the method at 33 against 24, too few to be sure.

**What it still leaves out:** loose gears, the motors' speed limit, friction that grows with load, loads, and late joint speeds in the correction itself. The first test's result stays in this notebook, with its trials in `results/layer-first*`; the README will give this one, whatever it is.

**Result, 2026-12-31, run once (`results/layer.json`).** All six goals met, with slow motors.

- **UL1 met.** Worn robots fell 1,022 times in 4,608 walks with no correction and 237 times with the method: 77% fewer (73 to 80).
- **UL2 met by its letter:** fewer falls under each of the eight controllers. Under the T1's two it is 43 against 40 and 45 against 36, which may be chance.
- **UL3 met.** 278 falls against 445 for *one for all* in 6,144 walks: 2.7 fewer per 100 (2.0 to 3.5).
- **UL4 met.** With two bad joints 153 against 265 for *average* in 2,304 walks: 4.9 fewer per 100 (3.2 to 6.6).
- **UL5 met.** New robots fell 41 times with it and 41 without; upper end of the interval 0.8 per 100.
- **UL6 met.** 237 against 419 for *stiffest*: 3.9 fewer per 100 (3.0 to 4.9).

**Without a goal.** Even wear: 84 against 110 for *average* (0.1 to 2.3 fewer per 100). The stiffness alone takes the falls from 1,022 to 437; the reading alone to 347; both to 237; the true wear, told, to 202. The worn motors ran 32% hotter, and 34% with *stiffest*. The robots fell in 112 of their 3,584 check walks, 81 of them under DeepMind's controller.

| 16 robots, worn / new falls | no correction | *stiffer* | *stiffest* | *one for all* | *average* | reading alone | the method |
|---|---|---|---|---|---|---|---|
| ideal motors | 300 / 10 | 132 / 6 | 102 / 22 | 112 / 11 | 100 / 6 | 135 / 10 | 71 / 7 |
| torque 4 ms late | 345 / 22 | 155 / 19 | 287 / 127 | 156 / 19 | 130 / 19 | 153 / 29 | 93 / 22 |

*Stiffest* harms new robots with slow motors too: 91 falls against 41 with no correction. *Stiffer*, 1.5 times, does not (36), and the method beats it as well: 237 against 437 on worn robots.

With torque 4 ms late the method did no better than nothing under FALCON and one T1 controller (16 against 16, 12 against 12). New robots under Unitree's fell 9 times of 48 with it, 8 without and 17 with the reading alone. New robots' motors ran 23% hotter with it than without, and 22% with slow motors.

**The joints do tremble more** (practice, seeds 6700 to 6703, new robots, no push, nothing corrected; joint speed above 15 Hz in the legs, rad/s, median of four walks). With torque 4 ms late, own stiffness against 1.5 times: 0.49 against 1.07 and 0.48 against 1.04 on the T1, 1.80 against 2.39 under OpenTrack, 0.43 against 0.68 under FALCON, 0.80 against 0.90 under Unitree's, no clear change under the other three. With slow motors it is 1.0 to 1.7 times as much. None of these walks fell because of it, but a real gearbox would feel it.

**Exploratory, asked after reading the result.** With any one controller left out, UL3, UL4 and UL6 still hold. The interval of UL1 is for these eight controllers; with the controllers too drawn by chance it is 47 to 89%. Without DeepMind's the falls drop by 66% (61 to 71), and the reading alone does as well as the method (192 against 199). On the G1 alone they drop by 83% (80 to 85). On the T1 alone by 14% (11% more to 33% fewer): nothing is shown there. The T1 hardly falls before one and a half design lives, and told its true wear it falls as often (69), so there is little to win. The reading alone also did better under Amazon's second G1 controller (6 against 11). FALCON's authors train it against outside forces, which may be why more stiffness hurts it; not tested.

**The run stopped once.** With torque 4 ms late a new robot fell within two seconds of its first walk, and the code could not read a walk that short. All robots of the goals and of the ideal motors were done by then. Such a walk is now left out; 14 finished lives were run again with the change and came out identical, and the last 70 followed.

## Stage SS: does the wear layer know when to stop? Question, goals and practice plan, fixed 2027-01-01 before any of its robots ran

**Why.** The layer of Stage UL limits its torque but never asks whether its reading still makes sense. A company would ask first what it does when it is wrong. In Stage UL the worn robot also walked in the same physics engine that the reader's model uses (the stages before it used PhysX).

**Question.** Can the layer tell, from the robot's own sensors, that its correction is wrong, and turn itself down, without losing what it gains when it is right?

**The test.** Stage UL's eight controllers, wear, ages and pushes, slow motors, in **PhysX**, while the reader keeps the maker's MuJoCo model. New robot designs, seeds from 24,000 (*even*) and 25,000 (*two*), read once. Each robot lives five times:

- *right*: as in Stage UL;
- *load*: from the first check after it was new it carries a load on its trunk that nobody tells it about;
- *model*: the maker's model has wrong link masses and centres of mass;
- *late*: its torque comes 4 ms late;
- *mixed up*: its readings are given to the wrong joints, a fault in the software.

The size of each fault, and how many robots, are fixed after practice and before the test. If a fault turns out harmless to the unchecked layer in practice it stays in the test, at the largest size that the robots can walk with at all.

**Arms:** *none*; *stiffer* (1.5 times, no reading); *unchecked* (Stage UL's method); *half* (always half of that correction, the simplest careful rival); *checked* (the method with its check).

**Goals** (worn robots are those at 0.5, 1 and 1.5 design lives; 95% intervals over robots, each robot's walks kept together):

- **SS1, it does no harm when it is wrong:** over the four faults together *checked* falls at most 1 per 100 walks more than *none*, by the upper end of the interval, and at most 3 more under each fault alone. New robots included.
- **SS2, the check is needed:** over the four faults together *checked* falls less than *unchecked*, the interval above 0.
- **SS3, it keeps the gain:** with *right* readings *checked* removes at least 80% as many worn falls as *unchecked* does, by its value.
- **SS4, the layer works in another engine:** with *right* readings *unchecked* removes at least half of worn robots' falls, the lower end above 40%.
- **SS5, better than simply being careful:** over *right* and the four faults together *checked* falls less than *half*, the interval above 0.

**What would make this fail.** The stiffness alone helps worn robots, so a wrong reading may still fall less than nothing; then SS2 is missed and the check is not needed, which is worth knowing. Nothing here can show that the layer is safe in general: only that it did no harm under these faults.

**Practice plan** (throwaway seeds from 6,800; any number of robots, used freely). First, does each controller walk in PhysX at all, and how much does the unchecked layer harm under each fault and size. Then three checks, the simplest that works wins:

1. *explained*: each joint's correction is scaled by how much of the change in its missing torque since it was new the wear explains;
2. *tremble*: the whole correction is turned down when the joints shake more above 15 Hz than they did without it;
3. *outcome*: the robot walks with and without its correction and keeps it only as far as it brings the joints' tracking back towards what it was when new.

### Practice for Stage SS, and the version that is tested, fixed 2027-01-01 before any test seed ran

All of it in PhysX, with throwaway robots (seeds 6,799 to 6,841). Every controller walks there: none fell in four quiet walks.

- **Wrong readings hurt worn robots little.** 32 worn robot lives for each fault, 128 pushes: no correction, only stiffer and *unchecked* fell 49, 19 and 13 times with right readings; 71, 28 and 23 with 5 kg on the trunk; 107, 46 and 43 with 10 kg; 49, 19 and 13 with a model wrong by 20%; 52, 18 and 14 with torque 4 ms late; 49, 19 and 26 with the readings mixed up.
- **They hurt healthy robots under some controllers.** 72 healthy robot lives for each fault, 216 walks: with 5 kg on the trunk no correction fell 20 times, only stiffer 6 and the robot's own reading 24, 16 of these under DeepMind's controller. With another robot's readings and torque 4 ms late: 17, 9 and 29.
- **Whether a reading is right shows in what it explains.** For joints that are really worn, a right reading explains 85 to 100% of what the joint feels now and did not feel when new (10th to 90th percentile). For healthy joints that a load makes look worn it is about half, and with the readings mixed up it is mostly below zero.

**The check** (*explained*, the first and simplest of the three; the other two were not needed): each joint's correction is multiplied by its trust, which is 0 when its reading explains 70% or less of that, 1 from 90%, and a straight line between. The extra stiffness stays. Nothing was tuned after its first trial: 32 lives for each fault, 288 walks; falls of no correction, *stiffer*, *half*, *unchecked*, *checked*:

| right | 10 kg | model 20% | 4 ms late | mixed up |
|---|---|---|---|---|
| 53, 14, 13, 13, 10 | 163, 53, 73, 66, 54 | 53, 14, 15, 14, 12 | 74, 28, 21, 14, 21 | 53, 14, 18, 20, 13 |

**The size of the test.** 32 new robot designs, 16 of each kind (seeds from 24,000 and 25,000), under eight controllers: 256 robots, each living five times, at four ages with three pushes. The faults: 10 kg on the back of the trunk; masses wrong by up to 20% and centres of mass by up to 2 cm; 4 ms; the legs' readings exchanged. All arms of a life share its readings, which are taken while the checked correction acts; that favours *unchecked*, whose own wrong correction would make its check walks worse.

**Two goals more,** because practice showed who the real rival is. Only making the joints stiffer does nearly as well as any reading when the readings are wrong:

- **SS6, the reading is worth having in this engine too:** with *right* readings *checked* falls less than *stiffer* on worn robots, the interval above 0.
- **SS7, a wrong reading costs nothing against not reading at all:** over the four faults together *checked* falls at most 1 per 100 walks more than *stiffer*, by the upper end of the interval.

**Expected.** SS1, SS3, SS4, SS5 and SS7 met. SS2 and SS6 uncertain: in practice *checked* fell 0.8 per 100 walks less than *unchecked* over the faults (5 kg among them), more often on two of four designs and less on the other two, and four times less than *stiffer* with right readings.

### Stage SS: results (`results/stop.json`, run once and read once, 2027-01-01): all seven goals met

256 robot lives, 32 designs under eight controllers, in PhysX. Falls over all four ages, 3,072 walks per number:

| | no correction | *stiffer* | *half* | *unchecked* | ***checked*** |
|---|---|---|---|---|---|
| right readings | 638 | 260 | 247 | 155 | **153** |
| 10 kg it is not told about | 1783 | 658 | 817 | 651 | **535** |
| maker's model wrong by up to 20% | 638 | 260 | 255 | 179 | **164** |
| torque 4 ms late | 820 | 349 | 359 | 226 | **224** |
| the legs' readings exchanged | 638 | 260 | 349 | 346 | **266** |

- **SS1 met.** Over the four faults *checked* fell 21.9 times less per 100 walks than no correction (20.4 to 23.3), and less under each fault alone.
- **SS2 met.** 1,189 falls against 1,402 for *unchecked* in 12,288 walks: 1.7 fewer per 100 (1.2 to 2.2).
- **SS3 met.** With right readings *checked* removes 77.0% of worn robots' falls and *unchecked* 77.2%: the check costs no extra falls that show.
- **SS4 met.** The layer works in another engine than the reader's model: 77% fewer falls of worn robots (72 to 82).
- **SS5 met.** 1,342 falls against 2,027 for *half* in 15,360 walks: 4.5 fewer per 100 (3.9 to 5.0). **But *half* was not a fair careful rival:** it also had only half the extra stiffness (1.25 times, not 1.5), which the goal does not say. It fell more than *stiffer*, which reads nothing (2,027 against 1,787), so much of this gap is stiffness. That the check beats simply being careful is not shown by this test; Stage FH below asks it fairly.
- **SS6 met.** With right readings worn robots fell 143 times with *checked* and 250 with *stiffer* in 2,304 walks: 4.6 fewer per 100 (3.2 to 6.1).
- **SS7 met.** Over the faults 1,189 falls against 1,527 for *stiffer*: 2.8 fewer per 100 (1.9 to 3.6).

**What weakens it** (all worked out after the data were read, so exploratory):

- **Doing better than no correction needs no check.** *Unchecked* fell 1,402 times over the faults and no correction 3,879: the extra stiffness does most of that. What the check adds is small, and it shows under two faults only: 10 kg (3.8 fewer per 100, 2.3 to 5.3) and exchanged readings (2.6, 1.2 to 3.9). With a wrong model (0.5, −0.2 to 1.2) and late torque (0.1, −0.6 to 0.7) it is not shown to help.
- **Late torque hardly spoils the reading,** so there was little to catch: its error was 0.17 in strength and 0.30 in friction, against 0.18 and 0.27 with right readings. *Late* (4 ms, every fast signal passed on) is another kind of motor than the usual *slow* one (2 ms and 60 Hz), not that one with 4 ms more.
- **The easy kind of mix-up was tested.** The finished readings were exchanged, and then checked against signals with the right names. If the signals themselves had the wrong names, reading and check would agree with each other and the wrong correction would be trusted.
- **With exchanged readings the best it does is nothing:** 266 falls against 260 for *stiffer*. That is what a check is for, but it is not a gain.
- **New robots with a fault fell slightly more often than with stiffness alone:** 101 falls against 86 in 3,072 walks, 0.5 more per 100 (0.1 to 0.9). No correction fell 337 times and *unchecked* 126.
- **Much of it is DeepMind's controller:** 62 of the 107 falls saved against *stiffer* in SS6. Without it, *checked* still falls less than *unchecked* over the faults (1.2 per 100, 0.8 to 1.6) and less than *stiffer* with right readings (2.2, 0.9 to 3.6). SS2, SS6 and SS7 hold whichever controller is left out.
- **On the T1 there is no gain** over stiffness with right readings: worn ones fell 53 times with *stiffer* and 53 with *checked*, 59 with no correction.
- **WARNING: without samples the check says "trust it".** 1,388 of the 46,080 readings of worn robots' joints (3.0%) were trusted this way, because nothing in the walk could contradict them. 1,220 are single joints that hardly move. The other 168 are 14 whole readings under DeepMind's controller with 10 kg, where no joint gave a sample. Wrong readings do get through here: with exchanged readings these joints hold 38% of all the trust that was given. Not changed: a joint stuck in its own friction needs the correction most, so refusing it may cost falls, and that needs a new test.
- **10 kg is still dangerous:** 535 falls in 3,072 walks with the check, 153 without a load.

- **The intervals are for these eight controllers.** And *none* and *stiffer* do not use the reading, so their rows for right readings, a wrong model and exchanged readings are the same walks.

**What it costs.** This test did not record heat or shaking. In Stage UL, with slow motors, the worn motors ran 32% hotter with the method and 12% with *stiffer*, so **the reading is not the cooler choice**. Practice in PhysX afterwards (seeds 6900 and 6901, 32 robot lives, quiet walks, ages 1 and 1.5 for worn; the change against no correction, in walks where neither fell; shaking is the median of the legs' joint speed above 15 Hz):

| | new: heat | new: shaking | worn: heat | worn: shaking |
|---|---|---|---|---|
| 1.5 times as stiff | +16% | +34% | +18% | +29% |
| 2 times as stiff | +45% | +71% | +41% | +65% |
| reading alone | 0% | −2% | +27% | +13% |
| *checked* | +16% | +34% | +44% | +47% |

So why read at all? In Stage UL more stiffness soon stops helping: 437 falls at 1.5 times and 419 at 2. The reading alone has 347 and costs a new robot nothing; both together have 237, for about the heat of 2 times.

**What it does not show.** That the layer is safe: four faults at one size each were tried, one at a time, in simulation. A fault that looks like wear to the joint itself would be trusted. A robot whose reading is refused keeps the extra stiffness, so the layer turns down its correction, never that.

**The layer in C++** (`robot/wear_layer.cpp`, one file, nothing to link): the correction of each step and the check, for a robot's own control loop. A test gives the same numbers to it and to the Python code that was tested, and fails if an answer differs by more than 1e-10. A correction that is not a number never reaches the motor: such a reading gets no trust, and such a correction gives way to the torque that the controller asked for, which must be a number itself. It refuses to build with `-ffast-math`, which would remove this protection. The reading itself (the fit, and the torque each joint needed, which takes the maker's model) is still in Python only.

**Second check, 2027-01-01.** Another AI agent, which had not written the code, reviewed it against the saved trials. No published number changed. It found what is said above about *half*, late torque, the mix-up, heat, the trust without samples, and values that are not numbers in the C++ file.

## Stage FH: does the check beat a fair careful rule? Goals and rule of decision, fixed 2027-01-01 before any of its robots ran (`stop.py`)

**Why.** In Stage SS the careful rival, *half*, had half of the correction and by mistake only half of the extra stiffness too. So nobody knows yet whether the check is worth having, or whether always using half of the reading does as well. In a small trial by the reviewer, on robots of Stage SS, a fair *half* fell as often as *checked*.

**The test.** Stage SS again, with the same five lives, controllers, ages and pushes, on 32 new designs (seeds from 26,000 and 27,000, read once). One thing changes: *half* is now 1.5 times as stiff, like every other arm. New and recorded: each arm's heat (mean squared share of the torque limit) and shaking (the legs' joint speed above 15 Hz) in the walks without a push. The changed code gives eight robots of Stage SS their saved falls and readings again, in two lives, for every arm but *half*.

**Goals** (95% intervals over robots, as in Stage SS):

- **FH1, the check is worth having:** over the five lives together, new robots included, *checked* falls less than the fair *half*, the interval above 0.
- **FH2, SS2 again:** over the four faults *checked* falls less than *unchecked*, the interval above 0.
- **FH3, SS7 again:** over the four faults *checked* falls at most 1 per 100 walks more than *stiffer*, by the upper end of the interval.

**What is used afterwards, decided now.** If FH1 is met, the check stays. If it is missed, the check is dropped, and the simpler rule is *half* if that falls less than *unchecked* over the five lives (interval above 0), and *unchecked*, the method of Stage UL, if not.

**Reported without a goal:** *half* against *checked* in each life, and with right readings on worn robots; the heat and shaking of every arm against no correction, and of *half* against *checked*, in walks in which neither fell.

**Expected.** FH2 and FH3 met. FH1 uncertain: *half* should lose with right readings, where it gives up half of a good correction, and may win under a load. *Half* should run cooler than *checked* on worn robots. It does not close the hole of the joints that give no samples: it follows half of every reading, a wrong one too.

### Stage FH: results (`results/stop-fair.json`, run once and read once, 2027-01-02): all three goals met, the check stays

Falls over all four ages, 3,072 walks per number, *half* now 1.5 times as stiff:

| | no correction | *stiffer* | *half* | *unchecked* | ***checked*** |
|---|---|---|---|---|---|
| right readings | 547 | 207 | 146 | 126 | **129** |
| 10 kg it is not told about | 1678 | 546 | 507 | 575 | **477** |
| maker's model wrong by up to 20% | 547 | 207 | 156 | 137 | **126** |
| torque 4 ms late | 747 | 279 | 222 | 211 | **187** |
| the legs' readings exchanged | 547 | 207 | 190 | 225 | **187** |

- **FH1 met, by little.** *Checked* fell 1,106 times and the fair *half* 1,221 in 15,360 walks: 0.7 fewer per 100 (0.3 to 1.2). In Stage SS, against the unfair *half*, it was 4.5.
- **FH2 met.** 977 falls against 1,148 for *unchecked* over the faults: 1.4 fewer per 100 (1.0 to 1.8).
- **FH3 met.** 977 against 1,239 for *stiffer*: 2.1 fewer per 100 (1.2 to 3.1).
- **By the rule fixed before the run the check stays.** *Half* was not clearly better than *unchecked* either (0.3 per 100, −0.1 to 0.8).
- **Stage SS's other results came back on new robots:** with right readings worn robots fell 519 times with no correction, 186 with *stiffer* and 108 with *checked*, 79% fewer than with none.

**What weakens it.** The gain over *half* is about one fall in 130 walks. 53 of the 115 falls saved are under Unitree's controller; without it the gain is 0.5 per 100 and its interval starts just above 0. With exchanged readings the two do alike (187 and 190), and new robots fell 152 times with *checked* and 149 with *half*.

**What each arm costs** (against no correction, in quiet walks in which neither fell; not a goal):

| | *stiffer* | *half* | *unchecked* | *checked* |
|---|---|---|---|---|
| heat, worn, right readings | +16% | +24% | +35% | +33% |
| heat, new, right readings | +23% | +23% | +23% | +23% |
| shaking, worn, right readings | +27% | +32% | +41% | +38% |
| shaking, worn, with 10 kg | 1.3 times | 3.0 times | 4.5 times | 2.0 times |
| shaking, worn, readings exchanged | 1.3 times | 1.5 times | 2.1 times | 1.3 times |

*Half* runs 7% cooler than *checked* on worn robots with right readings. **When a reading is wrong the check keeps the joints calmer than *unchecked*,** under all eight controllers, with 10 kg and with exchanged readings. Against *half* it is not that clear: with 10 kg the check is calmer under four controllers and *half* under the other four. And stiffness alone is calmer than both. The row with 10 kg holds six controllers only, because no worn robot stayed up without a correction under DeepMind's or FALCON's. Joints that shake twice as much would be felt by a real gearbox.

**Also seen again** (worked out after the data were read): new robots with a fault fell 131 times with *checked* and 121 with *stiffer*, and 1,377 of the 46,080 readings of worn robots' joints were trusted without a sample to judge by, with 38% of all the trust given to exchanged readings. The intervals are for these eight controllers.

The practice table in Stage SS had shown more heat and shaking for *checked*; this one has eight times as many robot lives and replaces those two rows.
