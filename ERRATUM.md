# Erratum: what an audit found wrong, and what it changed

An outside audit of this repository on 2026-12-21 found three code errors and several overstated sentences. Every claim was checked against the code and the saved data; all were confirmed. The version before the corrections is tagged `v1-pre-audit`. Each error now has a regression test in [tests/test_audit.py](tests/test_audit.py); details are in the [lab notebook](report/notes.md#audit-of-2026-12-21-three-code-errors-fixed-and-stages-tw2-tm2-tp2-tx-fit-and-tx-sim-fixed-before-any-of-their-pushes-ran).

## Code errors

| Error | What it did | What it changed |
|---|---|---|
| **Stale mass constants (C1).** After a payload or mass change, MuJoCo's constants derived from the masses (`body_subtreemass`, constraint and actuator weights) kept their unloaded values. | Loaded robots were simulated with part of their physics unloaded. The push used the unloaded mass, so every push was a fixed force per walker; that is now the explicit convention. | Robots with a fault and no load: nothing, bit for bit. Loaded robots: a few pushes of 160. Rerun as Stage TW2: one H1 payload-and-fault robot drops below the danger line (Δ 0.106 → 0.081). |
| **Rounding at the threshold (C2).** 16 more falls in 160 is 0.09999999999999998 in floating point and failed `Δ ≥ 0.10`. | Robots exactly on the danger line were labelled safe. | Recorded results regenerated from saved runs. Finding 1 on the H1: 36 of 63 (57%) → 39 of 66 (59%). Stage MX's single-fault test on the H1 no longer passes (13 of 17, 76%, against an 80% bar). |
| **A simulator-only quantity in the identification (C3).** The "sensed" identification subtracted the floating base's dry-friction force (`efc_force`), which no real robot measures. | The twin was fitted with one input a real robot does not have. | Rerun without it as Stage TW2: Spearman with true danger 0.85 → 0.84 (H1), 0.89 → 0.87 (G1); every pre-set verdict still met. |

Smaller fixes, none of which changed a recorded result: a missing value can no longer pass a verdict; non-finite states count as falls; a failed fit gives no fit; trial files are written atomically and reject NaN; tied fitness gives no update in the evolution strategy; training state saves both random generators atomically.

## What the corrected reruns changed

Stages TW, TM and TP were rerun with all three fixes, on the same robots and seeds, as Stages TW2, TM2 and TP2 (pre-registered before any of their pushes ran).

| | Before | After |
|---|---|---|
| Twin, exact model: Spearman H1 / G1 | 0.85 / 0.89 | 0.84 / 0.87; all four verdicts still met |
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

## Checked and unchanged

Benjamini-Hochberg correction over each walker's robots removes one hidden-fragility label per walker (59.1% → 58.5% on the H1, 86.0% → 85.9% on the G1) and none of the twin's.
