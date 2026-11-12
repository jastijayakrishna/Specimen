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

## Third version: live, continuous, neural; fixed before any outcome

The owner's three objections to the second version, all correct: it chose among ten fixed settings; its memory was a table, not a network that keeps learning; and it learned from recorded tries, not live ones. This version answers each. The 300-thing bank stays as a cheap rehearsal and a source of baselines.

**Motions.** A motion is one point in a box of five continuous knobs round the unchanged policy (`motion.py`): clamp (the fingers stiffen × 1 to × 10, log scale) and its delay after the felt touch (0 to 12 control steps); grip height (the policy is shown the thing 15 mm lower to 15 mm higher); approach angle (the wrist turns the hand until the fingers' line is within 45 to 0 degrees of square to the thing's faces, the arm waiting while it is far off); close speed (the gripper's command goes from open to shut over 1 to 10 control steps, the arm waiting). The neutral point moves the robot exactly as the unchanged way, and each knob acts when and how it says; simulator tests hold both.

**Knob pilot** (touch timing corrected; 8 things, 6 tries per cell on the same 6 starts, practice seed indices 99,540 to 99,545). Rule, fixed before it ran: a knob value is a candidate if it changes some thing's successes by 3 or more of 6 against its reference (the neutral motion; for the delays, clamp × 3 at no delay).

| Thing (mass ×, friction ×, half side) | neutral | clamp 3 | clamp 8 | clamp 3, delay 6 | clamp 3, delay 12 | pause 6 | pause 12 | height −15 mm | height +12 mm | square 20 | square 0 | lift 0.7 | lift 0.4 | close 4 | close 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8, 0.1, 0.02 | 0 | 4 | 3 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 20, 0.3, 0.02 | 1 | 6 | 1 | 3 | 2 | 1 | 1 | 1 | 0 | 2 | 1 | 2 | 2 | 2 | 1 |
| 1, 1, 0.03 | 5 | 0 | 0 | 0 | 0 | 5 | 5 | 5 | 4 | 5 | 6 | 5 | 5 | 6 | 5 |
| 8, 0.3, 0.03 | 1 | 3 | 0 | 2 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 2 | 2 | 1 | 0 |
| 8, 0.1, 0.015 | 3 | 5 | 3 | 2 | 3 | 3 | 3 | 5 | 3 | 5 | 6 | 5 | 4 | 2 | 2 |
| 20, 0.1, 0.015 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4, 0.15, 0.025 | 3 | 5 | 3 | 3 | 3 | 3 | 4 | 6 | 2 | 5 | 5 | 4 | 4 | 6 | 5 |
| 1, 1, 0.02 (trained cube) | 6 | 6 | 4 | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 4 | 6 |

- Kept: clamp (+4, +5, −5), its delay (it only harms: the search can keep it short), height (+3), approach angle (+3), close speed (+3). Dropped: pause and lift, which changed nothing by 3. The rule's second stage, confirming candidates on 12 fresh starts, was not run; the live search is where they meet the test.
- Clamp × 3 lifts heavy things of the trained size (0 to 4, 1 to 6 of 6) and ruins the large light cube (5 to 0). No one setting is right for every thing: that is what the memory is for.

**Faults found and fixed before any live run.**
- The touch rule in `things.py` came on with the policy's close command, the fingers still open; found in 36 runs, which my own test could not see. The touch is now read from finger positions alone (two steps short of where they were sent, little ground covered in between). The simulator test requires the touch never to come before the simulator's own grasp flag and the fingers to be on the cube by then.
- The proof reused the 4 unchanged tries that had decided to search. Those tries went badly by selection, so they flattered the find. Both learners (`learn.py`, `live.py`) now try both ways afresh in the proof. On made-up things the fix leaves the memory's gain as it was (late search tries per thing over 200 sequences: 6.09 with it, 6.08 without), and where nothing beats the unchanged way a find is adopted in at most 5% of meetings (a test in each learner).
- With the fresh proof a meeting can take 68 tries, and 3 sequences of 120 things no longer fit in the free part of the practice seed block. Live learning has its own block (`catch.world.SEED_BASE["live"]`).

**The learner (`live.py`), live, for each new thing.**
1. 4 tries of the unchanged way. With 3 or 4 successes it changes nothing.
2. Otherwise a search: 8 candidate motions; each try goes to the one with the highest draw from its Beta posterior; every 8 tries the worse half is replaced by changed copies of the better half (each knob moved by a normal step of 0.15 of its range). The find is the first candidate to have worked 3 times and more often than not. The search ends after 40 tries, or after 3 when the memory gives under 0.1 chance that any motion beats the unchanged way by 0.2.
3. Proof on fresh tries of both ways, looked at after 4, 8 and 12 tries of each; one-sided exact test, 5% shared among the looks. Only a proven find is adopted. The memory never enters the proof.
4. Memory: five small networks (32 hidden units, each on its own resample of the rows), trained again after every thing on all of the robot's tries so far. Input: what the thing felt like in its first unchanged tries (finger gap once closed; rise in shoulder and elbow load) and the motion's five knobs. Output: the chance that the try works. With memory the search starts from 6 motions the networks rate best for this feel (each picked by one network drawn at random) and 2 random ones.
5. An adopted motion is measured on 12 further tries from the thing's own measuring starts, which teach nothing; the unchanged way is measured on the same starts.

**Arms and scale.** No memory; memory; wrong memory (every thing's tries filed under another thing's feel). 3 sequences per arm, 120 things each, one process per sequence. Sequence k meets the things in the same order in every arm, and try n of thing t starts from the same seed in every arm, so the arms are compared thing by thing.

**Pass rule, fixed before any live outcome.**
1. (Main.) With memory, search tries per hard thing in the last third of a sequence are fewer than in the first third, and the thing-by-thing difference against no memory over the late hard things has a 95% interval entirely below zero. A hard thing: fewer than 3 of its own first 4 unchanged tries worked (the same in every arm).
2. Adopted motions no better than the unchanged way on the measuring tries are at most 5% of meetings in every arm.
3. Success after learning in the last third is higher with memory than without (its thing-by-thing interval is reported).
4. The wrong memory takes at most 1.5 times the tries of no memory, and keeps rule 2.

**Expected weak points.** The feel tells size and weight but not slipperiness, so a slippery thing may at first feel like a grippy one; 12 measuring tries judge "no better" noisily; one policy, cube-shaped things; practice costs failed tries.

## Third version: results (`results/live.json`): the main test is NOT met

Nine live sequences, 16:54 to 18:06 on 2026-11-12: 3 arms × 3 sequences × 120 things, every try a fresh simulator run. One sequence died at start-up when the laptop ran out of memory and was started again from nothing; no other run was interrupted. The unchanged way picks the live things 79% of the time on their measuring tries.

| | No memory | Memory | Wrong memory |
|---|---|---|---|
| Search tries per hard thing, first, middle, last third | 24.1, 22.6, 20.0 | 20.8, 16.5, 18.1 | 19.7, 21.7, 25.2 |
| Late hard things, against no memory, thing by thing (21) | | −1.9 tries (−8.2 to +3.4) | +5.2 (−0.9 to +10.9) |
| Hard meetings (the same 68 in every arm) ending with a find / adopted | 49 / 7 | 46 / 8 | 45 / 4 |
| Searches given up before 40 tries / using all 40 | 0 / 21 | 11 / 11 | 5 / 19 |
| Adopted and no better than unchanged, of 360 meetings | 1 (0.0% to 1.5%) | 0 (0% to 1.0%) | 0 (0% to 1.0%) |
| Success after learning, first, middle, last third | 0.79, 0.78, 0.82 | 0.78, 0.78, 0.83 | 0.78, 0.78, 0.82 |
| Late things, success against no memory (120) | | +0.015 (0.000 to 0.033) | +0.007 (0.000 to 0.017) |
| All tries | 4,070 | 3,768 | 4,006 |

Against the pass rule: 1 fails (the interval includes zero); 2, 3 and 4 hold.

**Why, from the per-thing records:**
- **Half the "hard" things were not hard.** The 68 hard meetings came from 32 things. 16 of them are picked by the unchanged way 50% to 100% of the time on their measuring tries; their first 4 tries were unlucky. On these there is nothing to find: 63 proofs, finds at 71% against the unchanged way's 74%, 1 adopted. Every search there is wasted, and it dilutes the main test.
- **The proof is too small for the gains the search finds.** On the 16 truly hard things (unchanged way at most 25%), the finds picked the thing 42% of the time in their proofs against 9% for the unchanged way, yet 18 of 77 were adopted, and 46 that worked at least a quarter of the time were turned down. With 12 fresh tries a side and the 5% shared among three looks, a find needs about 6 of 12 against 0 of 12.
- **Few things carry the test.** 16 truly hard things in 120, and 21 late hard meetings in the paired test.
- **What the memory did learn:** to stop early on things like those nothing had helped (11 searches given up, none without memory; things 63, 78, 118 among them). The wrong memory did not.
- **Safety held throughout:** one adoption in 1,080 meetings was no better than the unchanged way.

**What this calls for (a fourth version, on fresh things and fresh seeds, planned before it runs):** confirm that a thing is hard before searching; a proof large enough to confirm a find at about 40% against 10%; and more truly hard things, so the main test has the power to show what the memory does.

## Fourth version: fixed before any outcome

Each change answers a bottleneck measured in the third version. Everything else is as there: the five knobs, the search, the memory, the three arms, 3 sequences of 120 things, 12 measuring tries.

1. **Confirm before searching.** A thing with fewer than 3 of its first 4 unchanged tries working gets 4 more, and is searched on only if at most 4 of the 8 worked. (Third version: 16 of the 32 things searched on were picked by the unchanged way 50% to 100% of the time.) The confirming tries are the same in every arm, so a thing is hard in all arms or in none.
2. **A larger proof.** Up to 24 fresh tries of each way, looked at after 8, 16 and 24, the 5% shared among the three looks. (Third version: finds at 42% against 9% were turned down in 46 of 77 proofs.) In made-up worlds a motion at 50% against 10% is now adopted in 60% of hard meetings, against 28% with the third version's proof; where nothing helps, a find is adopted in at most 5% of meetings (tests).
3. **More truly hard things.** 120 fresh things, none shared with the bank or the third version: mass × 3 to 20 and friction × 0.08 to 0.4 on a log scale, half side 0.015 to 0.03 m. This is the heavy and slippery side of the bank's family, where the unchanged way fails; it was chosen after the third version showed only 16 truly hard things in 120. Fresh seeds: indices from 30,001 of the live block.

**Pass rule:** the same four parts as the third version. A hard thing is one the learner searched on after confirming (the same in every arm).

**Known remaining limit, before running:** the search's find rule (a candidate that has worked 3 times and more often than not) can miss a motion that works about 40% of the time: in made-up worlds a 40% motion against 10% is adopted in 28% of hard meetings.

## Fourth version: results (`results/live4.json`): the pass rule is met

Nine live sequences, 18:17 to 20:58 on 2026-11-12: 3 arms × 3 sequences × 120 fresh things, every try a fresh simulator run, none interrupted. The unchanged way picks these things 39% of the time on their measuring tries (third version's things: 79%).

| | No memory | Memory | Wrong memory |
|---|---|---|---|
| Search tries per hard thing, first, middle, last third | 25.7, 21.6, 23.9 | 21.7, 17.7, 19.7 | 22.6, 19.8, 22.4 |
| Late hard things, against no memory, thing by thing (76) | | −4.1 tries (−6.0 to −2.6) | −1.4 (−3.5 to +0.6) |
| Hard meetings (the same 223 in every arm) ending adopted | 44% | 49% | 52% |
| Adopted and no better than unchanged, of 360 meetings | 2 (0.1% to 2.0%) | 0 (0% to 1.0%) | 0 (0% to 1.0%) |
| Success after learning, first, middle, last third | 0.50, 0.54, 0.52 | 0.52, 0.57, 0.56 | 0.53, 0.58, 0.56 |
| Late things, success against no memory (120) | | +0.041 (+0.007 to +0.075) | +0.042 (+0.012 to +0.074) |
| All tries | 13,572 | 12,183 | 12,788 |

Against the pass rule: all four parts hold. With memory the late searches are shorter than the early ones and than those without memory (interval entirely below zero); bad adoptions stay under 5% in every arm; late success is higher with memory; the wrong memory costs fewer tries than no memory and adopts nothing bad.

**Memory against wrong memory** (added after the outcome, not part of the pass rule; `late_*_against_wrong_memory` in the result file). Late hard things: −2.7 search tries (−4.8 to −0.6). Late success: −0.001 (−0.040 to +0.033).

**Reading.**
- **Two different things were learned.** The shorter search is the memory of each thing's feel: the right memory beats the wrong one by 2.7 tries. The higher success is not: a wrong memory raises it just as much, so it comes from what any memory learns about this family of heavy, slippery things, not from recognising the thing. Which motions carry it was not looked at.
- **The changes the third version called for worked.** Confirming before searching gave 223 hard meetings instead of 68, and the larger proof adopted a motion in 44% to 52% of them instead of 6% to 12%.
- **Safety held:** 2 adoptions in 1,080 meetings were no better than the unchanged way, both without memory.
- **The robot is still far from picking these things.** Success after learning is 52% to 58% against 39% unchanged; half the hard meetings end with nothing adopted.

**Limits.** One policy, cube-shaped things, one simulator, no sensor noise beyond the simulator's. The family was chosen after the third version to hold more hard things. The memory-against-wrong-memory comparison was chosen after seeing the result. The feel tells size and weight but not slipperiness. Each thing costs 34 to 38 tries, failed ones included.

## Fourth version: results (`results/live4.json`): the pass rule is met

Nine live sequences, 18:17 to 20:59 on 2026-11-12, none interrupted: 3 arms × 3 sequences × 120 fresh things, 38,543 live tries in all. The unchanged way picks these things 39% of the time on their measuring tries; 223 of the 360 meetings in each arm were confirmed hard (the same 223 in every arm).

| | No memory | Memory | Wrong memory |
|---|---|---|---|
| Search tries per hard thing, first, middle, last third | 25.7, 21.6, 23.9 | 21.7, 17.7, 19.7 | 22.6, 19.8, 22.4 |
| Hard meetings with an adoption | 99 (44%) | 110 (49%) | 117 (52%) |
| Adopted motions, measured success / unchanged way on the same things | 0.56 / 0.10 | 0.63 / 0.11 | 0.63 / 0.12 |
| Searches given up before 40 tries / using all 40 | 0 / 72 | 16 / 52 | 11 / 55 |
| Adopted and no better than unchanged, of 360 meetings | 2 (0.1% to 2.0%) | 0 (0% to 1.0%) | 0 (0% to 1.0%) |
| Success after learning, first, middle, last third | 0.50, 0.54, 0.52 | 0.52, 0.57, 0.56 | 0.53, 0.58, 0.56 |
| All tries | 13,572 | 12,183 | 12,788 |

Thing by thing, 95% paired bootstrap intervals (the same things, the same order, the same starts in every arm):

| | First third | Last third | All |
|---|---|---|---|
| Search tries on hard things, memory − no memory | −4.0 (−7.2 to −0.9), 71 | **−4.1 (−6.0 to −2.6), 76** | −4.0 (−5.4 to −2.6), 223 |
| Search tries on hard things, memory − wrong memory | −0.9 (−4.9 to +2.9), 71 | **−2.7 (−4.8 to −0.6), 76** | −1.9 (−3.5 to −0.3), 223 |
| Success after learning, memory − no memory | | +0.041 (+0.007 to +0.075), 120 | |
| Success after learning, wrong memory − no memory | +0.02 (−0.01 to +0.06), 120 | +0.04 (+0.01 to +0.07), 120 | +0.04 (+0.02 to +0.06), 360 |
| Success after learning, memory − wrong memory | | 0.00 (−0.04 to +0.03), 120 | |

Against the pass rule: all four parts hold. Part 1: 19.7 tries late against 21.7 early, and −4.1 (−6.0 to −2.6) against no memory.

**Reading.**
- **The robot finds grips for things it was not trained on, by its own live tries, and keeps them only with proof.** On the hard things where it adopted one, the adopted motion picks the thing 63% of the time against 11% for the unchanged way. Two adoptions in 1,080 meetings were no better than the unchanged way.
- **Experience makes it quicker.** With memory it needs 4 fewer search tries per hard thing than without, and 10% fewer tries in all.
- **Two kinds of learning are in that, and the wrong memory separates them.** The wrong memory keeps which motions work but files them under the wrong feel, so it can only learn what tends to work on things of this family. It already saves some tries and gives the same gain in success as the true memory (+4 points). What only the true memory has is recognising a thing by how it feels: worth nothing in the first third (−0.9 tries, interval across zero) and 2.7 tries in the last (−4.8 to −0.6). That part grows as the robot meets more things.
- The no-memory arm's search tries also change from third to third (25.7, 21.6, 23.9), because the thirds hold different things; the thing-by-thing intervals, not the thirds, are the evidence.

**Limits.** One simulator, one policy, cube-shaped things whose mass, friction and size vary. The family was moved to the heavy and slippery after the third version; the fourth version's design was fixed before it ran and met fresh things on fresh seeds. Practice is costly: 34 tries per thing on average with memory. The feel says size and weight but not slipperiness, which may be why recognition by feel saves only part of the search. Every try was a simulator run that the simulator judged; nothing here ran on hardware.

## Fifth run: replication of the fourth version, fixed before any outcome

The fourth version's code, unchanged in what the robot does, on 120 new things drawn from the same family with fresh seeds (indices from 67,001 of the live block; the third and fourth versions used 1 to 66,000), 2 sequences per arm (the seed block holds no more). Results to `results/live5.json`, data to `data/pick/live5`.

Pass rule: the fourth version's four parts, and a fifth that turns the fourth version's after-the-fact finding into a test stated before looking: with memory, search tries on the hard things of the last third are fewer than with the wrong memory, thing by thing, with a 95% interval entirely below zero (recognition by feel).
