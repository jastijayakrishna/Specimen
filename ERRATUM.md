# Erratum: numbers and sentences about wear that were wrong, and what they changed

Newest last. The twin, hidden-danger and arm studies are on the [`safety-study` branch](https://github.com/jastijayakrishna/Specimen/tree/safety-study), and so are [their corrections](https://github.com/jastijayakrishna/Specimen/blob/safety-study/ERRATUM.md), among them three code errors found by an outside audit on 2026-12-21. Those errors were fixed before any experiment on this branch ran; [tests/test_audit.py](tests/test_audit.py) and [tests/test_ageing.py](tests/test_ageing.py) keep them from coming back.

## Third check, 2026-12-23

- **A number rounded twice.** The correlation at which added loss is read back from the real G1 (hips and knees, repaired reader) is 0.73496, saved as 0.7350 and given as 0.74 in the write-up of the time, the paper and the lab notebook (Stage RG3); it is 0.73, as the figure beside it said. No verdict depends on it. Of the 87 numbers the paper prints from the results this was the only one; correlations are now saved with six digits, and a test refuses any printed number whose last rounding is a tie.
- **A trap that no result fell into.** In one process that simulated a G1 in PhysX, then an H1 in MuJoCo, then a G1 in PhysX again, the engine kept the first G1's gear play, so new gear play was silently ignored. Every experiment gives each pool of processes a single robot model, so none could meet it. It was found by running the tests in another order; it is fixed and tested.

## Code review of Stage WR, 2026-12-24

No fall, verdict or number changes. Two traps that no result fell into are now errors with a test: training could go on from a state saved under other settings, and a retrained walker that fell in four or more of its 60 quiet walks would have been tested with its reflex off (the G1's fell in none).

## Fifth check, 2026-12-25: a hostile audit of the ageing results

No published number was found wrong. Several sentences said more than the numbers do. They are corrected in the README, the paper and the lab notebook.

| Said | What the data say |
|---|---|
| From the design life on, reading the wear beats the walker trained on worn robots; "it is not the simulator". | True in PhysX. The trained walker was trained in MuJoCo without gear play, which the README and the paper did not say. Tested there it also loses over the three worn ages, but at the design life itself the difference is not clear: −6.4 points (−13.9 to 1.2). |
| At the G1's ankles a motor with half its strength cannot give the push that is needed, "however it is asked", so the reading removes 78% on the H1 but 49% on the G1. | The two are not alike: 8 of the 16 G1s drew a bad ankle and no H1 did. The G1 loses 72% of wear's falls at hips and knees and 26% at ankles. Those joints also had added friction, and that nothing could help them was never shown. |
| Added friction is read back from real signals at a correlation of 0.96 and 0.90. | True, but it reads 15% too small at hips and knees and 27% too large at ankles, and the README did not say that the reader had been repaired after this robot was seen. |
| Every robot needs its own reading, in six kinds of wear. | Each robot's wear was drawn independently, which favours its own reading. All six kinds consist of lost strength, constant friction and gear play, the terms the reader knows and one it does not; friction that grows with load or speed was not tested. |

**The motor limit is not the same in every arm.** A correction never asks for more than the current that gave the peak torque when new. A robot without one, the trained walker included, may ask a weak motor for more than that, so it can still reach the full torque of a new motor. This favours the robots that the correction is compared with. The runs have not been repeated with one limit for all.

**The sensors are not the same either.** The correction gets joint speeds with 0.02 rad/s of noise, the walkers 1.5 rad/s. The paper now says so.

**Seven of nine deliberate errors passed the fast tests.** Tests now catch five of them: the friction term removed, turned round or halved, the robot's own arm told its true wear, and arms pushed differently. A reader given noise-free sensors, and the trained walker's correction dropped, are not caught by them yet.

## A sentence that said too much, 2026-12-26

"Every robot needs its own reading" (README) and "each robot needs its own reading" (abstract of the paper) were written from tests with ideal motors. Stage SC repeated the comparison with realistic motors, loads and older readings. There a robot's own reading is clearly better than the average of all robots only on the G1 with the stronger correction (5.4 falls per 100, 1.9 to 8.9), and on the H1 a gain is not shown. No number was wrong; both sentences now say this.

**A trap that no result fell into.** After Stage WR's test the G1 in that process kept walking with the trained network, so a later G1 test failed when the tests ran in another order. Stage WR's own runs choose the network anew for every task, and no other experiment loads it. The test now puts Unitree's network back.

## A test we had missed, 2026-12-29

The README and the paper said that no wear rates seem to have been published for the joints of legged robots. There is at least one test: [Urs et al.](https://arxiv.org/abs/2202.12395) ran two 3D-printed joints for 57 hours on a walking robot's recorded torques. Play grew by 0.026 rad over the pair, so by 0.013 rad per joint on average. Efficiency fell by 3.5% in the first 8 to 10 hours and came back (their abstract says 2%). No number of ours changes. `report/results.md` and the paper now name the test; the README no longer makes the claim.
