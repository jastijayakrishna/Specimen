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
