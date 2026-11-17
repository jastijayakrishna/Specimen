# Humanoid recovery figure data

[`humanoid_recovery_trials.csv`](humanoid_recovery_trials.csv) contains the paired outcomes from the 10-second follow-up to [Stage I](../experiments/step7_humanoid/NOTES.md#stage-i-the-robot-finds-its-own-response-self_foundpy-fixed-before-any-outcome-was-seen). One row represents one test push and its alarm state. Each robot has 600 rows, with 200 at each of three push strengths.

## Columns

| Column | Meaning |
|---|---|
| `robot`, `seed` | Robot model and simulator episode seed. Together they identify a row. |
| `push_m_s` | Magnitude of the step change in horizontal base velocity, in m/s. |
| `push_row`, `alarm_row` | Control-step indices in the episode (50 Hz). Every bundled trial has an alarm. |
| `carry_on`, `dummy_0` | Unchanged walking policy and dummy intervention. |
| `baseline`, `quicker`, `with_it_quick` | Earlier hand-written responses. G1 uses the first two. H1 uses the last. The figure shows `quicker` for G1 and `with_it_quick` for H1. |
| `self_found_0` through `self_found_2` | Finalists from the three independent practices on that robot, in practice order. |

Response cells contain the first fall time in seconds after the alarm. A blank means no fall in the 10-second window for a tested response, or that the response column belongs to the other robot. Each response is evaluated from the same saved alarm state for its row.

## Provenance

- G1 rows came from `data/humanoid/self_found/watched_10_s/test_{1.5,2.0,2.5}.npz`. H1 rows came from `data/humanoid/h1/self_found/watched_10_s/test_{1.0,1.5,2.0}.npz`.
- The export preserves `seed`, `strength`, `mishap_row`, `alarm_row`, and `fall_s` from those six files. Response columns follow the ordering of `ROBOTS` and the three finalists in [self_found.py](../experiments/step7_humanoid/self_found.py). The source recordings and bundled [experiment summary](../experiments/step7_humanoid/results/self_found.json) correspond to commit `ac1176e`.
- During export, seeds, strengths, push rows, and alarm rows were checked against the five-second runs, as were all fall times within the first five seconds. The [figure script](rebuild_recovery_figure.py) checks the 10-second counts and paired outcomes against the experiment summary before plotting.

The CSV supports the figure and a paired outcome analysis. The [simulation entry point](../experiments/step7_humanoid/self_found.py) and [experiment log](../experiments/step7_humanoid/NOTES.md) document how to regenerate the trajectories, practice runs, and original recordings.
