# Erratum: what an audit found wrong, and what it changed

An outside audit of this repository on 2026-12-21 found three code errors and several overstated sentences. Every claim was checked against the code and the saved data; all were confirmed. The version before the corrections is tagged `v1-pre-audit`. Each error now has a regression test in [tests/test_audit.py](tests/test_audit.py); details are in the [lab notebook](report/notes.md#audit-of-2026-12-21-three-code-errors-fixed-and-stages-tw2-tm2-tp2-tx-fit-and-tx-sim-fixed-before-any-of-their-pushes-ran).

## Code errors

| Error | What it did | What it changed |
|---|---|---|
| **Stale mass constants (C1).** After a payload or mass change, MuJoCo's constants derived from the masses (`body_subtreemass`, constraint and actuator weights) kept their unloaded values. | Loaded robots were simulated with part of their physics unloaded. The push used the unloaded mass, so every push was a fixed force per walker; that is now the explicit convention. | Robots with a fault and no load: nothing, bit for bit. Loaded robots: a few pushes of 160. Rerun as Stage TW2: one H1 payload-and-fault robot drops below the danger line (Δ 0.106 → 0.081). |
| **Rounding at the threshold (C2).** 16 more falls in 160 is 0.09999999999999998 in floating point and failed `Δ ≥ 0.10`. | Robots exactly on the danger line were labelled safe. | Recorded results regenerated from saved runs. Finding 1 on the H1: 36 of 63 (57%) → 39 of 66 (59%). Stage MX's single-fault test on the H1 no longer passes (13 of 17, 76%, against an 80% bar). |
| **A simulator-only quantity in the identification (C3).** The "sensed" identification subtracted the floating base's dry-friction force (`efc_force`), which no real robot measures. | The twin was fitted with one input a real robot does not have. | Rerun without it as Stage TW2: Spearman with true danger 0.85 → 0.83 (H1), 0.89 → 0.87 (G1); every pre-set verdict still met. |

Smaller fixes, none of which changed a recorded result: a missing value can no longer pass a verdict; non-finite states count as falls; a failed fit gives no fit; trial files are written atomically and reject NaN; tied fitness gives no update in the evolution strategy; training state saves both random generators atomically.

## What the corrected reruns changed

Stages TW, TM and TP were rerun with all three fixes, on the same robots and seeds, as Stages TW2, TM2 and TP2 (pre-registered before any of their pushes ran).

| | Before | After |
|---|---|---|
| Twin, exact model: Spearman H1 / G1 | 0.85 / 0.89 | 0.83 / 0.87; all four verdicts still met |
| Twin, exact model: precision of a flag | 59% / 51% | 55% / 52% |
| Twin, wrong masses and floor: Spearman | 0.84 / 0.89 | 0.83 / 0.87; all three verdicts still met |
| Twin, wrong physics as well: Spearman | 0.81 / 0.76 | 0.81 / 0.78 |
| Twin, wrong physics: verdicts | G1 ranking missed | G1 ranking missed again; **H1 flag verdict now missed**: 7 of 48 safe robots on a different floor or slope flagged (15%, against 10% allowed), none dangerous |

The H1's new miss is a bias that was there before: the wrong physics reads floor and slope robots too dangerous (+0.024 before, 2 robots over the line; +0.035 after, with refitted twins, 7 over). Those robots' own pushes are unchanged, and none carries a load. Most of the bias comes from identifying with the wrong physics, not from simulating with it ([split](report/notes.md#stages-tx-fit-and-tx-sim-results-resultstwin-physics-fitjson-resultstwin-physics-simjson-read-once-2026-12-22)); twin push noise decides which robots cross ([diagnosis](report/notes.md#stages-tm2-and-tp2-results-resultstwin-mismatch2json-resultstwin-physics2json-read-once-2026-12-21)).

## Wording corrected

- **Coin flips.** The text quoted the wrong arm of Stage CF (14% H1, 18% G1). The danger measure's arm gives 34% (H1) and 23% (G1) of alarmed pushes.
- **"Best possible" agreement** was one even/odd split of the pushes. It is now the label reliability, the median over 500 random half splits (0.92 on both walkers), a guide and not a bound.
- **Flags.** "Found" was given without precision. About half the robots the twin flags meet the strict danger rule (55% H1, 52% G1); most of the rest are faulted robots just below the line.
- **Pre-registration** is narrowed: the twin stages reuse Stage SN2's robots and fits, which had been read.
- **Model error** is one draw per walker, not a distribution.

## Second audit, 2026-12-22

| Error | What it did | What it changed |
|---|---|---|
| **Robots without a twin were counted as zero.** From Stage TW2 on, a robot with no fit is given the prediction 1.0, and `no_fit` counted missing predictions after that. | `twin2.json` and the text said every robot had a fit. Four had none (H1 3, G1 1). | No scored number: all four fell in quiet walking, so none is scored. `no_fit` is now 3 and 1. |
| **Old numbers in the write-up.** It gave 193 scored and 34 dangerous H1 robots, and the look-up as 0.86 and 0.38. | They were Stage TW's. | Stage TW2's: 194 and 33; 0.85 and 0.39. |

Wording: "cannot be seen in normal walking" is now "passes a walk test", because every dangerous robot scored has a larger estimated change than any healthy one. The label reliability no longer "limits any ranking": a prediction with no push noise could reach about 0.96. The missed stiff joints are a limit on reading the *size* of a friction, not on ranking its danger: a linear model trained on other robots' pushes flags 4 of the 5.

Added: the healthy fall rate (47% and 46%), that the 24 healthy robots are one model, and the [baselines](report/notes.md#baselines-for-the-twin-twin_baselinespy-exploratory-2026-12-22) the twin should have been compared with from the start.

## Checked and unchanged

Benjamini-Hochberg correction over each walker's robots removes one hidden-fragility label per walker (59.1% → 58.5% on the H1, 86.0% → 85.9% on the G1) and none of the twin's.

## Third check, 2026-12-23

- **A number rounded twice.** The twin's Spearman with danger on the H1 is 0.83498. It was saved as 0.8350 and then quoted as 0.84; it is 0.83, and is corrected here, in the README, the write-up and the paper. No verdict depends on it. A test now compares the numbers quoted in the README and the paper with the saved trials.
- **The same mistake once more.** The correlation at which added loss is read back from the real G1 (hips and knees, repaired reader) is 0.73496, saved as 0.7350 and given as 0.74 in the write-up, the paper and the lab notebook (Stage RG3); it is 0.73, as the figure beside it said. No verdict depends on it. Of the 87 numbers the paper prints from the results this was the only one; correlations are now saved with six digits, and a test refuses any printed number whose last rounding is a tie.
- **A trap that no result fell into.** In one process that simulated a G1 in PhysX, then an H1 in MuJoCo, then a G1 in PhysX again, the engine kept the first G1's gear play, so new gear play was silently ignored. Every experiment gives each pool of processes a single robot model, so none could meet it. It was found by running the tests in another order; it is fixed and tested.

## Code review of Stages AM and WR, 2026-12-24

No fall, verdict or number in the README, the write-up or the paper changes. Two side results of Stage AM in the lab notebook were wrong:

| Error | Published | Correct |
|---|---|---|
| **Two different networks compared.** "Do the arms help more once the legs are corrected?" set the network trained on healthy robots (corrected legs) against the one trained on worn robots (worn legs). | 2.3 points more help on worn legs (−1.0 to 5.5) | Corrected minus worn, same arms in both: straight out 1.8 (−0.6 to 4.2), *healthy* 0.7 (−2.1 to 3.7), *trained* −1.3 (−4.4 to 1.9). Still no clear difference. |
| **Power counted from the torque asked for,** not from what a slightly weak or limited motor gives. | Legs 53.1 W with the arms held, 52.7 W swung | 51.6 W and 51.2 W. Swinging the arms still saves nothing. |

Two traps that no result fell into, both now errors with a test: training could go on from a state saved under other settings, and a retrained walker that fell in four or more of its 60 quiet walks would have been tested with its reflex off (the G1's fell in none).

## Fifth check, 2026-12-25: a hostile audit of the ageing results

No published number was found wrong. Several sentences said more than the numbers do. They are corrected in the README, the write-up, the paper and the lab notebook.

| Said | What the data say |
|---|---|
| From the design life on, reading the wear beats the walker trained on worn robots; "it is not the simulator". | True in PhysX. The trained walker was trained in MuJoCo without gear play, which the README and the paper did not say. Tested there it also loses over the three worn ages, but at the design life itself the difference is not clear: −6.4 points (−13.9 to 1.2). |
| At the G1's ankles a motor with half its strength cannot give the push that is needed, "however it is asked", so the reading removes 78% on the H1 but 49% on the G1. | The two are not alike: 8 of the 16 G1s drew a bad ankle and no H1 did. The G1 loses 72% of wear's falls at hips and knees and 26% at ankles. Those joints also had added friction, and that nothing could help them was never shown. |
| Added friction is read back from real signals at a correlation of 0.96 and 0.90. | True, but it reads 15% too small at hips and knees and 27% too large at ankles, and the README did not say that the reader had been repaired after this robot was seen. |
| Every robot needs its own reading, in six kinds of wear. | Each robot's wear was drawn independently, which favours its own reading. All six kinds consist of lost strength, constant friction and gear play, the terms the reader knows and one it does not; friction that grows with load or speed was not tested. |

**The motor limit is not the same in every arm.** A correction never asks for more than the current that gave the peak torque when new. A robot without one, the trained walker included, may ask a weak motor for more than that, so it can still reach the full torque of a new motor. This favours the robots that the correction is compared with. The runs have not been repeated with one limit for all.

**The sensors are not the same either.** The correction gets joint speeds with 0.02 rad/s of noise, the walkers 1.5 rad/s. The paper now says so.

**Seven of nine deliberate errors passed the fast tests.** Tests now catch five of them: the friction term removed, turned round or halved, the robot's own arm told its true wear, and arms pushed differently. A reader given noise-free sensors, and the trained walker's correction dropped, are not caught by them yet.

## Outside review, 2026-12-25

The review read the version of 2026-12-22. What held is corrected here. No verdict changes and nothing was simulated again.

| Error | Published | Correct |
|---|---|---|
| **A rival made weaker by our scaling.** The linear model tested without the robot's kind of damage divided by a spread that was only noise. | 0.16 (H1) and −0.09 (G1), "it fails" | 0.60 and 0.16. The twin still ranks better, by 0.23 (0.13–0.34) and 0.71 (0.57–0.84), and better than the best of 36 settings (0.64 and 0.41). |
| **A bias of the G1's twin that is mostly luck.** Stage TC's note said a healthy G1's twin falls 3 points too often because a twin keeps only the positive part of each estimated change. | +3.1 points (2.6 to 3.6) | A healthy G1 falls 3.3 points more on that same sensor noise. On equal noise the twin is off by −0.2 (−3.3 to 2.6). The old interval left out the pushes and the noise. For some hours on 2026-12-25 the working branch gave this bias in the README as a fact. |
| **The G1's clean flags under wrong physics (Stage TP2) were partly luck** of the same kind, in its favour. | 0% of healthy and of safe changed robots flagged | Without it 7 of 24 and 13 of 48, but roughly: other draws of the pushes give 4–79% of the healthy ones. The stage's flag verdict was already missed, on the H1. |
| **The same luck in the split stages (TX-FIT, TX-SIM).** Wrong identification alone was said to flag healthy robots on both walkers, and the G1's two errors to cancel. | 17% (H1) and 13% (G1) of healthy robots flagged | On equal noise 25% and 0%. The G1's errors do not cancel: −0.9 and +2.9 points alone, +4.5 together. |
| **Robots with a payload flatter the ranking.** | 0.83 and 0.87 | True for the whole set. On faults alone 0.71 and 0.80, now beside it. |
| **Shares without intervals.** | "100%" | 40 of 40, 95% interval 91–100%; the others likewise. |
| **"Every number above is rebuilt" by a test.** | | Not so: the 59% and 86% of hidden danger were not. Their trials are now saved and a test rebuilds them; the sentence says what is not rebuilt. |
| **Stage XF's "I don't know" score was capped at 9** when ranked, which tied the strangest robots. | Spearman on unrepresentable damage 0.37 (H1), 0.21 (G1) | 0.41 and 0.28. It still measures strangeness more than danger. |
| **Old counts in `healthy-baseline.json`.** The number of dangerous robots before averaging was from before the first audit's rounding fix. | For example 29 (H1, fresh faults) | 32. Nothing after averaging changes. |

**Checked, and harmless.** Stage XF's rivals took a robot without an estimate as safe; every robot scored had one, so nothing changes, and the code now treats it as dangerous. Its 40 healthy units set both the zero of the estimates and the limits; widening the limits for that clears 2 more harmless H1s and 1 more G1 and changes no verdict.
