Seeds: 0, 1, 2, 3, 4. Each cell is the mean over seeds, with the lowest and highest seed in brackets.

## Alarm after 30 ms above threshold (the spec's rule)

| Detector | Job | False alarms | Drops caught | Bump failures caught |
|---|---|---|---|---|
| Physics checks | PickCube | 1% (1–1) | 99% (99–99) | 98% (98–98) |
| Physics checks | PushCube | 12% (12–12) | – | 12% (12–12) |
| Physics checks | StackCube | 1% (1–1) | 99% (99–99) | 46% (46–46) |
| Catch, as specified | PickCube | 1% (1–2) | 56% (30–77) | 99% (98–100) |
| Catch, as specified | PushCube | 3% (0–8) | – | 5% (0–12) |
| Catch, as specified | StackCube | 7% (3–10) | 38% (7–64) | 22% (10–31) |
| Catch, job's own expectation | PickCube | 3% (2–3) | 70% (38–92) | 99% (98–100) |
| Catch, job's own expectation | PushCube | 3% (1–5) | – | 7% (2–18) |
| Catch, job's own expectation | StackCube | 5% (2–8) | 3% (0–7) | 54% (31–94) |
| same, gripper signals only | PickCube | 2% (0–3) | 100% (99–100) | 78% (71–91) |
| same, gripper signals only | PushCube | 5% (2–8) | – | 0% (0–0) |
| same, gripper signals only | StackCube | 9% (9–10) | 88% (88–89) | 89% (88–91) |
| same, plus fingertip sensor | PickCube | 3% (3–3) | 100% (99–100) | 100% (100–100) |
| same, plus fingertip sensor | PushCube | 4% (2–10) | – | 3% (0–16) |
| same, plus fingertip sensor | StackCube | 8% (2–10) | 91% (87–99) | 74% (62–94) |
| Catch (own expectation) + physics checks | PickCube | 3% (3–3) | 98% (98–99) | 99% (98–100) |
| Catch (own expectation) + physics checks | PushCube | 8% (7–8) | – | 15% (14–16) |
| Catch (own expectation) + physics checks | StackCube | 3% (1–5) | 97% (94–99) | 49% (44–58) |

## Alarm after 100 ms above threshold

| Detector | Job | False alarms | Drops caught | Bump failures caught |
|---|---|---|---|---|
| Physics checks | PickCube | 6% (6–6) | 97% (97–97) | 94% (94–94) |
| Physics checks | PushCube | 11% (11–11) | – | 0% (0–0) |
| Physics checks | StackCube | 4% (4–4) | 97% (97–97) | 38% (38–38) |
| Catch, as specified | PickCube | 1% (0–1) | 31% (22–45) | 91% (85–95) |
| Catch, as specified | PushCube | 6% (1–12) | – | 11% (0–16) |
| Catch, as specified | StackCube | 7% (1–11) | 25% (11–40) | 12% (2–28) |
| Catch, job's own expectation | PickCube | 3% (1–6) | 71% (38–92) | 96% (94–97) |
| Catch, job's own expectation | PushCube | 4% (0–8) | – | 8% (2–20) |
| Catch, job's own expectation | StackCube | 8% (5–11) | 45% (15–62) | 88% (88–89) |
| same, gripper signals only | PickCube | 6% (0–14) | 94% (86–100) | 77% (64–85) |
| same, gripper signals only | PushCube | 4% (0–7) | – | 0% (0–0) |
| same, gripper signals only | StackCube | 2% (1–4) | 100% (100–100) | 59% (58–60) |
| same, plus fingertip sensor | PickCube | 1% (0–5) | 100% (98–100) | 100% (100–100) |
| same, plus fingertip sensor | PushCube | 4% (1–7) | – | 1% (0–6) |
| same, plus fingertip sensor | StackCube | 7% (4–14) | 97% (95–99) | 89% (79–94) |
