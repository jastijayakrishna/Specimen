# Specimen · Push recovery around a frozen humanoid walker

Jaya Krishna J · Independent robotics research

**Can a humanoid learn a temporary push response while keeping its walking policy frozen?** In MuJoCo, each of three independent searches per robot found a response that reduced falls on paired Unitree G1 and H1 tests.

![Falls within 10 seconds of the alarm. G1: 275 unchanged versus 102, 115 and 92 after search. H1: 253 unchanged versus 102, 120 and 98 after search.](humanoid_recovery.png)

**What I built.** The same velocity-alarm rule transferred after per-robot calibration. It estimates pelvis velocity from encoders, a gyro, and exact simulated foot forces. A bounded search selects six parameters for a temporary change to the walking command, gait clock, and joint torques before handing control back. Each search used 1,500 practice pushes and 500 separate confirmation pushes. The pretrained walking-policy weights stayed frozen.

**What the experiment establishes.** The responses were evaluated from the same saved alarm states on 600 pushes per robot. They reduced falls over the next ten seconds. Each practice incurred 585–829 simulated falls, including its control trials. This test used one walking policy per robot and scripted velocity kicks.

**What I want to study next.** Which alarms are worth acting on when the robot uses estimated contact and faces a finite-duration disturbance? I would compare the same response under different triggers and measure falls prevented, falls caused, and disruption during ordinary walking.

[Watch the 66-second video](push_pairs.mp4). It shows paired successes and failures from earlier experiments using hand-written responses. The figure above reports the later Stage I search.

[Trial data](../results/humanoid_recovery_trials.csv) · [Full report](README.md) · [CPU replay](reproduce.md#replay-one-published-pair-on-a-cpu)
