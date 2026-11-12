# Step 8: picking things the robot was not trained on (started 2026-11-12)

The question: the arm has a policy that picks one cube well. It then meets new things, heavier, more slippery, larger or smaller, is told nothing about them and gets no new data. Can it work out by itself how to pick each, and does it get quicker at this as it meets more of them?

## Pilot: is there anything to learn? (scratch runs, 10 tries per cell unless stated; not in the bank)

Successes of 10 with the unchanged policy. Columns: friction × 1, × 0.3, × 0.1, × 0.04.

| Mass | Half side 0.015 m | 0.02 m (the trained cube) | 0.03 m |
|---|---|---|---|
| × 1 | 9, 9, 7, 6 | 10, 10, 10, 10 | 4, 7, 10, 2 |
| × 8 | 10, 10, 6, 0 | 10, 10, 0, 0 | 6, 2, 0, 0 |
| × 20 | 10, 10, 0, 0 | 10, 1, 0, 0 | 0, 0, 0, 0 |
| × 40 | 10, 1, 0, 0 | 6, 0, 0, 0 | 0, 0, 0, 0 |

- Heavier alone and more slippery alone are absorbed. Together they fail outright. A larger cube fails for another reason, even when light.
- Squeeze dial, 6 tries each, successes at × 1, × 3, × 10: mass × 8 with friction × 0.1: 0, 5, 1. Mass × 20 with friction × 0.3: 2, 5, 0. Mass × 20 with friction × 0.1: 0, 0, 0. Half side 0.03 with mass × 8: 3, 1, 0.
- So a dial can rescue a thing, too much squeeze is as bad as too little, and the setting that rescues one thing harms another. No single setting can be right for all.
- A fault found on the way: the first squeeze dial raised only the fingers' force limit, which they never reach, so it changed nothing (two settings gave identical outcomes). The dial now scales the fingers' stiffness. A simulator test holds it.

## The experiment, fixed before the learner was run on any recorded try

- **Things:** 40, drawn once: mass × 1 to 40 and friction × 0.04 to 1 (both on a log scale), half side 0.015 to 0.03 m (`things.things`).
- **Dials:** squeeze × 1, 2, 3 or 5; arm speed after closing × 1 or 0.5; wait 0 or 10 control steps before moving on. 16 settings; the first is the unchanged policy.
- **Bank:** every setting on every thing, 20 tries, each try's start seeded by thing and try and the same for every setting. 12,800 tries. Learners draw from it in a random order and never use a try twice, so every learner meets the same recorded tries.
- **The learner (`learn.py`), per thing:** 5 unchanged tries; with 4 or 5 successes it changes nothing. Otherwise it searches the other settings by Thompson sampling, at most 40 tries and at most 5 of any one setting; a setting is its find once it has worked 3 times and more often than not. The find is then tried afresh against the unchanged way, checked at 5, 10 and 15 tries of each with a one-sided exact test and the 5% shared among the three looks. Only a proven find is adopted.
- **Memory:** after each thing the robot stores what its first unchanged tries felt like (finger gap after closing, rise in arm torque, final finger gap, length of the try) and how often each setting worked. For a new thing, settings that worked on things that felt alike get a head start worth at most 3 tries. The proof does not use memory.
- **What the robot is told:** whether each try succeeded (the simulator's check). What the thing is like, it has to feel.
- **Compared, 300 random orders of the 40 things each:** no memory; memory; a wrong memory (filled beforehand with lessons filed under shuffled feelings). Beside them: the unchanged policy, the one setting that is best over all things (chosen with hindsight), and the best setting for each thing (hindsight).
- **Success, stated before looking.** With memory: (1) search tries per hard thing (unchanged success under 70%) in the last fifth of the sequence are fewer than in the first fifth and fewer than without memory in the last fifth; (2) adoptions that are no better than the unchanged way stay at or under 5% of meetings, with memory, without, and with the wrong memory; (3) success after learning is above the one best setting for all.
- **Known weak points before running:** "no better than unchanged" is judged from 20 recorded tries per setting, which is noisy. The lesson signal is the simulator's success check, not yet the robot's own alarm. A fixed setting is not the only simple rival: a reflex that squeezes harder when it feels a slip is not in the bank. Everything is one simulator, one policy, cube-shaped things.

## First result on the recorded bank (`results/learned.json`): the pass rule is NOT met

| | No memory | Memory | Wrong memory |
|---|---|---|---|
| Search tries per hard thing, first to last fifth of the sequence | 30.5, 30.8, 30.0, 30.5, 31.2 | 31.4, 30.3, 30.4, 30.4, 30.0 | 29.9, 30.4, 29.6, 30.1, 30.0 |
| Hard things with an adoption | 23% | 24% | 27% |
| Adoptions no better than the unchanged way | 0% | 0% | 0% |
| Success after learning (all things) | 0.67 | 0.67 | 0.67 |

Beside them: unchanged policy 0.617; the one best setting for all things (squeeze × 2) 0.622; the best setting for each thing 0.722.

- **(1) fails.** Memory does not cut the tries: the curve is flat and equal to no memory.
- **(2) holds.** No adoption was worse than or equal to the unchanged way, with any memory.
- **(3) holds narrowly:** 0.67 against 0.62 for the one best setting.

**Why it fails (thing by thing, from the bank):**
- Of the 15 hard things only 6 can be rescued by any setting (gain of 0.5 to 0.65), all by squeeze × 2 or × 3. For the other 9, mostly 15 to 36 times heavier and slippery, no setting helps at all, so the search spends its 40 tries and adopts nothing.
- The slow and wait dials help nowhere on average and usually harm. So the settings hold one useful direction, the squeeze, and a search over 15 settings is mostly wasted.
- What the robot felt does not tell a thing that can be rescued from one that cannot: the four numbers mostly say "this try failed". So memory has nothing to sort by.
- With 6 learnable things in 40, a sequence holds 6 lessons. There is little to remember.

This is the same fault as the humanoid's stage B: the levers are too weak, and the learner cannot fix that. What it calls for:
1. Dials that change the way of gripping, not only its strength: where on the thing the fingers close (lower, higher), and from which side. A first check of "grip lower" on the things nothing rescued is being run.
2. A search that gives up early on a thing where nothing looks promising, and a memory that learns which things are like that. Knowing what not to try is also learning.
3. A feeling that carries the thing's weight and slipperiness: how the arm's torques change while it lifts, and when the fingers start to slide.
4. A family of things without so many that nothing can pick.

## Second version: what changed after the first result, and the plan for the 300-thing bank (fixed before the learner met any of its tries)

**Checks made between the two versions (scratch runs, 6 tries per cell):**
- Gripping lower or higher (the policy is shown the thing 6 or 12 mm off in height) changes almost nothing: 0, 0, 0, 0 of 6 on two things nothing rescued; 3, 3, 3, 4 on one that the squeeze rescues. Where the fingers close is not what fails.
- "Touch gently, then clamp": the fingers close as they are and stiffen 0.4 s after the close command. Clamp × 1, 3, 6, 12: a light, very slippery thing 1, 5, 3, 1; a 13 times heavier slippery thing 0, 4, 3, 1; the trained cube 6, 6, 6, 3; a small slippery cube 6, 5, 4, 5 (the first squeeze dial took it from 0.9 to 0.3). So it rescues what the first dial rescued and harms the easy things much less. Five things 15 to 25 times heavier and very slippery stay at 0 of 6 at every clamp: this hand cannot hold them.
- What an unchanged try feels like gives back the thing's size fairly (leave-one-thing-out R2 0.58), its weight weakly (0.40) and its slipperiness not at all (0.05). So feel alone cannot say what a thing needs. How its own tries go has to be used as well.

**What is new in this version:**
- **Dials:** clamp × 1, 2, 3, 5 or 8 (gentle, then clamp) and a pause of 0 or 10 control steps before the arm moves on. 10 settings; the first is the unchanged policy. The slow dial and the squeeze-while-closing dial are gone.
- **Things:** 300, mass × 1 to 20 and friction × 0.08 to 1 on a log scale, half side 0.015 to 0.03 m. The corner nothing can hold is mostly left out; some of it remains on purpose.
- **Bank:** every setting on every thing, 16 tries: 48,000 tries (`data/pick/bank2`).
- **Memory:** for every earlier thing the robot keeps how each setting went there. For a new thing it works out which remembered thing it is like, from its feel and from how its own tries have gone so far, and lets a share stand for "like nothing I remember". It tries first what worked on the things it is like.
- **Giving up:** after at least 3 search tries the search stops when the chance that any setting beats the unchanged way by 0.2 is under 0.1. Without memory that rarely happens; with memory it happens on things that resemble those nothing could help.
- **Proof:** unchanged, with looks at 4, 8 and 12 tries of each way and the 5% shared among the three.
- Checked on made-up things first (`test_learn.py`): memory halves the search on later things, a wrong memory brings no bad adoption, and where nothing helps a setting is adopted in at most about one meeting in twenty.

**Success, stated before looking (300 things, 100 random orders):**
1. With memory, search tries per hard thing in the last fifth of the sequence are fewer than in the first fifth and fewer than without memory in the last fifth.
2. Adoptions no better than the unchanged way stay at or under 5% of meetings, with memory, without it and with a wrong memory.
3. Success after learning with memory is above the one best setting for all things, and not below the learner without memory.
4. With a wrong memory, tries per thing are at most one and a half times those without memory.

**Known weak points:** as before (success is told by the simulator; "no better" is judged from 16 recorded tries; one policy, cube-shaped things), and one new one: giving up can lose a thing that could have been rescued, which shows as a lower share of hard things with an adoption; it is reported.

## A fault in the clamp, found by looking inside the failures (after 32 things of the second bank were recorded; that bank is abandoned)

Replays of single tries, reading the fingers' gap, the cube's height and the finger forces, showed that the policy gives its first "close" command about 0.15 s into the run, while the hand is still on its way. The clamp and the pause counted from that command, so the fingers stiffened in mid-air and then struck the cube (it was pushed up to 36 cm). The pilot numbers above for "touch gently, then clamp" were therefore of a clamp that did not wait for the touch.

**Fix.** The clamp and the pause now start when the robot feels that it holds something: the fingers are sent further shut than they are by more than 4 mm and have stopped (`Thing.touching`). A simulator test checks that the fingers stay soft until then and that the felt touch comes within 0.15 s of the simulator's own grasp flag. A second fault met on the way: fingers shut on nothing counted as a touch, because they are sent to a point past shut; the point is now held at shut, and a test holds it.

**Re-check with the fixed clamp** (6 tries per cell; clamp × 1, 3, 6, 12 with no pause, then the same with a pause of 10 steps):

| Thing (mass ×, friction ×, half side) | No pause | Pause |
|---|---|---|
| 1, 1, 0.02 (the trained cube) | 6, 5, 4, 0 | 5, 5, 4, 0 |
| 1, 0.1, 0.015 | 5, 1, 2, 0 | 4, 3, 3, 1 |
| 8, 0.1, 0.02 | 2, 3, 4, 2 | 2, 3, 3, 1 |
| 12, 0.1, 0.02 | 0, 2, 3, 1 | 0, 4, 3, 1 |
| 20, 0.1, 0.02 | 0, 1, 1, 1 | 0, 2, 1, 1 |
| 40, 0.3, 0.02 | 1, 2, 2, 0 | 0, 1, 1, 1 |
| 24.7, 0.07, 0.025 | 0, 1, 0, 0 | 0, 0, 0, 0 |
| 18, 0.05, 0.022 | 0, 0, 0, 0 | 0, 0, 0, 0 |
| 1, 1, 0.03 | 4, 2, 1, 1 | 4, 2, 2, 1 |
| 1, 0.04, 0.03 | 2, 3, 4, 0 | 1, 1, 3, 0 |
| 8, 1, 0.03 | 3, 1, 1, 1 | 2, 1, 1, 1 |
| 20, 1, 0.03 | 0, 0, 0, 0 | 0, 0, 0, 0 |

- The fault was real, but it was not the main limit: with the clamp waiting for the touch the picture is much the same. A clamp of × 3 to × 6 rescues heavy, slippery things of the trained size in part (12 times heavier: 0 to 3 or 4 of 6). A clamp of × 12 fails even on the trained cube, so a very hard clamp is harmful in itself, not only when it comes early. Larger cubes are made worse by any clamp. The heaviest and most slippery things, and large heavy ones, are still not picked by anything tried.
- Not yet understood: why a hard clamp loses a cube it already holds, and what larger cubes need. Both are for the next look inside the failures.
- The 300-thing bank is recorded again with the fixed dial (`data/pick/bank3`). The plan and pass rule above stand unchanged.
