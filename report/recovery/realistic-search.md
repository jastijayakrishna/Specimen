# Stage K: the search rerun under realistic sensing

Stage I's search, box and adoption rule, unchanged, with estimated foot contact, the policy's full training sensor noise, 200 ms forces and the calibrated gyro trigger. Protocol fixed beforehand in [notes.md](../notes.md#stage-k-the-search-under-realistic-sensing-realistic_searchpy-fixed-before-any-outcome-was-seen).

## Practices

| Practice | Finalist's knobs (forward, sideways, clock, torques, hold s, ease s) | Confirmation: finalist / do nothing (no fall of 250) | Fisher p | Adopted | Falls in 2,000 pushes |
|---|---|---|---:|---|---:|
| G1 realistic_0 | 0.18, 0.87, 2.37, 1.41, 1.82, 0.26 | 210 / 135 | 2.8e-13 | yes | 491 |
| G1 realistic_1 | 0.50, 1.37, 2.34, 1.65, 1.91, 0.66 | 209 / 138 | 1.7e-12 | yes | 487 |
| G1 realistic_2 | 0.42, 0.85, 2.21, 1.53, 3.00, 0.06 | 225 / 143 | 4.1e-19 | yes | 437 |
| H1 realistic_0 | 0.24, 0.17, 1.69, 1.11, 2.58, 0.91 | 215 / 150 | 1.5e-11 | yes | 625 |
| H1 realistic_1 | 0.43, 0.64, 1.88, 1.27, 1.56, 0.49 | 202 / 140 | 1.6e-09 | yes | 615 |
| H1 realistic_2 | 1.21, 0.29, 1.61, 1.00, 2.02, 0.83 | 191 / 155 | 0.00042 | yes | 634 |

## Test: falls on fresh forced runs, every choice from the same gyro alarm

**G1**, 256 runs at 1.25 m/s, gyro alarm on 253. Best hand-written (picked on these runs): `quicker`.

| Choice | Falls | vs carry on (prevented / caused, p) | vs `quicker` (p) | vs Stage I `self_found_0` (p) | Quiet falls caused |
|---|---:|---|---|---|---:|
| `carry_on` | 106 |  | 5 / 65, p=2.2e-14 | 6 / 71, p=3.4e-15 | 0 |
| `dummy_0` | 106 | 1 / 1, p=1 | 5 / 65, p=2.2e-14 | 6 / 71, p=3.4e-15 | 0 |
| `baseline` | 50 | 62 / 6, p=8.2e-13 | 15 / 19, p=0.61 | 14 / 23, p=0.19 | 0 |
| `quicker` | 46 | 65 / 5, p=2.2e-14 |  | 10 / 15, p=0.42 | 0 |
| `self_found_0` | 41 | 71 / 6, p=3.4e-15 | 15 / 10, p=0.42 |  | 0 |
| `self_found_1` | 45 | 65 / 4, p=3.1e-15 | 11 / 10, p=1 | 10 / 14, p=0.54 | 0 |
| `self_found_2` | 27 | 80 / 1, p=6.8e-23 | 21 / 2, p=6.6e-05 | 18 / 4, p=0.0043 | 0 |
| `realistic_0` | 23 | 86 / 3, p=3.8e-22 | 28 / 5, p=6.6e-05 | 24 / 6, p=0.0014 | 0 |
| `realistic_1` | 29 | 81 / 4, p=1.1e-19 | 22 / 5, p=0.0015 | 19 / 7, p=0.029 | 0 |
| `realistic_2` | 26 | 83 / 3, p=2.7e-21 | 22 / 2, p=3.6e-05 | 20 / 5, p=0.0041 | 0 |

Success as fixed: **met**. Every adopted response has fewer falls than the best hand-written lever: **yes**. Quiet runs: 1 alarms of 40.

**H1**, 256 runs at 1.5 m/s, gyro alarm on 256. Best hand-written (picked on these runs): `with_it_quick`.

| Choice | Falls | vs carry on (prevented / caused, p) | vs `with_it_quick` (p) | vs Stage I `self_found_0` (p) | Quiet falls caused |
|---|---:|---|---|---|---:|
| `carry_on` | 189 |  | 17 / 61, p=5.7e-07 | 7 / 105, p=1.5e-23 | 0 |
| `dummy_0` | 192 | 2 / 5, p=0.45 | 13 / 60, p=2.3e-08 | 4 / 105, p=1.8e-26 | 0 |
| `with_it_quick` | 145 | 61 / 17, p=5.7e-07 |  | 9 / 63, p=4.2e-11 | 0 |
| `self_found_0` | 91 | 105 / 7, p=1.5e-23 | 63 / 9, p=4.2e-11 |  | 0 |
| `self_found_1` | 101 | 99 / 11, p=7.4e-19 | 64 / 20, p=1.6e-06 | 24 / 34, p=0.24 | 0 |
| `self_found_2` | 88 | 109 / 8, p=8.8e-24 | 75 / 18, p=1.9e-09 | 33 / 30, p=0.8 | 0 |
| `realistic_0` | 81 | 113 / 5, p=1.1e-27 | 70 / 6, p=6.3e-15 | 31 / 21, p=0.21 | 0 |
| `realistic_1` | 111 | 91 / 13, p=1.4e-15 | 53 / 19, p=7.6e-05 | 17 / 37, p=0.0091 | 0 |
| `realistic_2` | 117 | 84 / 12, p=1.8e-14 | 42 / 14, p=0.00023 | 17 / 43, p=0.0011 | 0 |

Success as fixed: **met**. Every adopted response has fewer falls than the best hand-written lever: **yes**. Quiet runs: 2 alarms of 40.

## Secondary: the other screened force levels (128 fresh runs each)

Adopted Stage K responses against carry on and against the main test's best hand-written lever (prevented / caused, exact McNemar p).

- **G1 at 1.15 m/s** (alarm on 125 of 128): `carry_on` 39, `dummy_0` 42, `baseline` 22, `quicker` 12, `self_found_0` 12, `self_found_1` 13, `self_found_2` 11, `realistic_0` 12, `realistic_1` 12, `realistic_2` 10.
  - `realistic_0`: vs carry on 29 / 2, p=4.6e-07; vs `quicker` 5 / 5, p=1.
  - `realistic_1`: vs carry on 30 / 3, p=1.4e-06; vs `quicker` 3 / 3, p=1.
  - `realistic_2`: vs carry on 31 / 2, p=1.3e-07; vs `quicker` 6 / 4, p=0.75.
- **G1 at 1.35 m/s** (alarm on 127 of 128): `carry_on` 80, `dummy_0` 81, `baseline` 40, `quicker` 29, `self_found_0` 23, `self_found_1` 31, `self_found_2` 24, `realistic_0` 30, `realistic_1` 30, `realistic_2` 30.
  - `realistic_0`: vs carry on 53 / 3, p=8.1e-13; vs `quicker` 7 / 8, p=1.
  - `realistic_1`: vs carry on 55 / 5, p=1e-11; vs `quicker` 7 / 8, p=1.
  - `realistic_2`: vs carry on 55 / 5, p=1e-11; vs `quicker` 7 / 8, p=1.
- **H1 at 0.8 m/s** (alarm on 127 of 128): `carry_on` 12, `dummy_0` 12, `with_it_quick` 11, `self_found_0` 9, `self_found_1` 9, `self_found_2` 4, `realistic_0` 4, `realistic_1` 4, `realistic_2` 9.
  - `realistic_0`: vs carry on 8 / 0, p=0.0078; vs `with_it_quick` 8 / 1, p=0.039.
  - `realistic_1`: vs carry on 9 / 1, p=0.021; vs `with_it_quick` 7 / 0, p=0.016.
  - `realistic_2`: vs carry on 8 / 5, p=0.58; vs `with_it_quick` 6 / 4, p=0.75.
- **H1 at 1.15 m/s** (alarm on 128 of 128): `carry_on` 56, `dummy_0` 55, `with_it_quick` 35, `self_found_0` 20, `self_found_1` 23, `self_found_2` 19, `realistic_0` 21, `realistic_1` 25, `realistic_2` 29.
  - `realistic_0`: vs carry on 39 / 4, p=3.1e-08; vs `with_it_quick` 19 / 5, p=0.0066.
  - `realistic_1`: vs carry on 37 / 6, p=1.6e-06; vs `with_it_quick` 22 / 12, p=0.12.
  - `realistic_2`: vs carry on 29 / 2, p=4.6e-07; vs `with_it_quick` 11 / 5, p=0.21.

## Stage L: carry Stage I's response over and only confirm it

500 fresh realistic pushes per response, alternating with doing nothing; Stage I's adoption rule.

| Response | No fall: response / do nothing | Fisher p | Adopted | Falls spent |
|---|---|---:|---|---:|
| G1 `self_found_0` | 218/248 / 129/245 | 2.1e-18 | yes | 146 |
| G1 `self_found_1` | 200/246 / 123/247 | 9.1e-14 | yes | 170 |
| G1 `self_found_2` | 214/247 / 125/248 | 8.4e-19 | yes | 156 |
| H1 `self_found_0` | 212/248 / 151/250 | 1.6e-10 | yes | 135 |
| H1 `self_found_1` | 183/250 / 138/250 | 1.9e-05 | yes | 179 |
| H1 `self_found_2` | 212/250 / 131/250 | 2.2e-15 | yes | 157 |

Reproduce: `python -m robot.recovery.realistic_search --run-dir <dir>`.
