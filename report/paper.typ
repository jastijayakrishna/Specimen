// Typeset with: typst compile --root . report/paper.typ      (typst 0.15). Every table reads its numbers from results/.
#let ag = json("../results/ageing.json")
#let rg = json("../results/real-g1.json")
#let ah = json("../results/ageing-worlds.json")
#let ar = json("../results/ageing-rivals.json")
#let wr = json("../results/retrained.json")
#let cap = json("../results/ageing-capped.json")
#let rm = json("../results/ageing-motors.json")
#let gb = json("../results/gearbox.json").counts
#let pc(x) = str(calc.round(100 * x))
#let pts(d, key: "ci95_with_pushes") = {
  let f(x) = { let r = calc.round(100 * x, digits: 1); (if r < 0 { "−" } else if r > 0 { "+" } else { "" }) + str(calc.abs(r)) }
  [#f(d.value) (#f(d.at(key).at(0)) to #f(d.at(key).at(1)))]
}
#let share(d, key: "ci95_with_pushes") = {
  let (low, high) = d.at(key).map(x => pc(x).replace("-", "−"))
  [#pc(d.value)% (#low#if d.at(key).at(0) < 0 { " to " } else { "–" }#high)]
}
#let two(x) = { let s = str(calc.round(x, digits: 2)); s + if s.len() == 3 { "0" } else { "" } }
#let pm(x) = (if x < 0 { "−" } else { "+" }) + two(calc.abs(x))
#let lives(d) = [#pm(d.value) (#pm(d.ci95.at(0)) to #pm(d.ci95.at(1)))]

#set document(title: "Robots that feel themselves wearing out", author: "Jaya Krishna J")
#set page(paper: "a4", margin: (x: 2cm, y: 2.1cm), numbering: "1", columns: 2)
#set columns(gutter: 0.7cm)
#set text(font: ("Libertinus Serif", "New Computer Modern"), size: 9.6pt)
#set par(justify: true, leading: 0.56em)
#set heading(numbering: "1.")
#show heading.where(level: 1): it => { v(0.5em); text(size: 11pt, it); v(0.15em) }
#show figure.caption: set text(size: 8.4pt)
#show figure.where(kind: table): set figure.caption(position: top)
#set table(stroke: none, inset: (x: 4pt, y: 2.6pt))
#show table: set text(size: 8.3pt)
#show table: set par(justify: false)
#show link: set text(fill: rgb("#1a56a8"))

#place(top + center, scope: "parent", float: true, clearance: 1.2em)[
  #text(size: 18pt, weight: "bold")[Robots that feel themselves wearing out]
  #v(0.1em)
  #text(size: 11pt)[Reading joint wear from ordinary walking, and correcting it without retraining]
  #v(0.3em)
  Jaya Krishna J · independent research · December 2026 · #link("https://github.com/jastijayakrishna/Specimen")[code, data and lab notebook]
]

*Abstract.* A humanoid that works every day wears: its motors weaken, its joints stiffen, its gears loosen. It can go on walking normally while it becomes far more likely to fall when someone bumps into it. Can it notice its own wear in ordinary walking and correct for it, its walking controller unchanged? Each joint needs two numbers, a loss of strength and an added friction, found by least squares from 40 s of walking against the same robot when new; the motors are then asked for what the wear takes away. In simulation with ideal motors, on 48 robots of two models that differ in their build, the falls that wear adds drop by 71% (Unitree G1) and 89% (H1) over a working life and half as long again. Giving every robot the fleet's average correction does clearly worse, and so do stiffer joints and an integral term, which read nothing. With more realistic motors, on 48 new robots, 59% and 60% of wear's falls still go away; with loads and older readings as well, a robot's own reading beats the fleet's average only a little on the G1, and not clearly on the H1. The method holds in six kinds of wear, but where heat speeds up wear the correction can feed on itself. Training the G1's controller further on 216,000 worn robots does better than reading while joints are fresh, and worse once they are really worn; the two together fall least. On recordings of a real G1 the first reader failed. Repaired after we had seen that robot, it finds wear added to the signals at hips and knees with a correlation of 0.96 for friction and 0.73 for lost strength, and simulated robots that correct from those readings lose half of wear's falls. On a real robot arm whose gearbox failed, a simpler reader mostly missed the damage. How fast real joints wear is not known, and no fall was tested on a real robot.

= The problem

Watching a robot walk hides danger. In #link("https://github.com/jastijayakrishna/Specimen/tree/safety-study")[an earlier study of ours], 59% (H1) and 86% (G1) of the single joint faults that made a robot significantly more likely to fall when pushed never made it fall in 24 quiet walks. Wear is such a fault, in every joint at once and by a different amount in each.

Retraining the controller for each worn robot means validating a new one each time. We leave it alone and give each motor back what it has lost.

*What is new here*, as far as we could find: (i) fall risk measured over a simulated working life, new to 1.5 design lives, with and without correction; (ii) a test of whether each robot needs its own reading, against a fleet-wide update of the same strength and a controller trained on worn robots; (iii) the reader's errors measured on real humanoid signals, and those errors carried back into the fall tests. Noticing wear and adapting to it is *not* new.

= Related work

*Adapting to worn humanoids.* ShadowMimic @shadow identifies actuator changes from a G1's own logs and retrains its motion tracker for them, which it also tests on a real G1 with weakened gains. URA @ura improves motion trackers on a healthy and a heavily used G1 from 5–10 minutes of its experience. Both update a network for each robot. ReTone @retone leaves the controller frozen, as we do, and learns to adapt the joints' stiffness beneath it, on two real humanoids with weakened motors, loads and delay. None shows how the risk of falling grows over a working life, or compares with a fleet-wide correction. RMA @rma adapts a policy online to changed bodies and ground, but has to be trained for it.

*Reading actuators.* Identifying friction is classical; ActuatorTwin @twin does it for robot arms from commands and encoders alone, and wear of an industrial arm's joints has been estimated from its friction @bittencourt.

= Method

#figure(image("paper-frames.png", width: 66%), placement: top, caption: [The same G1 and the same push: when new, worn to the end of its design life, and worn but correcting itself (realistic motors, everyday life). Picked by a fixed rule (video in the repository).]) <frames>

*Reading.* From joint angles, speeds and the pelvis IMU, inverse dynamics on the maker's model gives the torque $tau_"need"$ each joint's motion needed; the robot knows the torque $tau_"ask"$ it asked for. With one foot on the ground the contact force follows from the pelvis's own balance and need not be measured. A weak motor falls short in proportion to its effort; friction works against the motion:
$ tau_"need" - tau_"ask" = - ell thin tau_"ask" - f thin "sign"(dot(q)) + b. $
When the robot is new, 12 walks of 10 s give $ell$, $f$ and $b$ for each joint by least squares. The offset $b$ is the maker's model being wrong about this robot and is kept for life. Each later check, 4 walks, updates $ell$ and $f$ from the last reading. Wear is always the change since the same robot was new, so constant errors of the model cancel.

*Correcting.* At every physics step the torque command $u$ becomes
$ u' = (u + 0.7 f "sign"(dot(q))) / (1 - ell), $
never beyond the current that gave the motor its peak torque when new. No motor is taken for weaker than 30% of new. Friction is fed forward only in part, because too much oscillates, and its sign is smoothed near standstill. A frozen push-recovery reflex from earlier work, triggered by the gyro, runs in every arm unless stated.

= A working life in simulation

*Robots.* 24 G1s and 24 H1s walk with Unitree's own learned controllers, unchanged, in PhysX, with noisy sensors (joint speed: 1.5 rad/s for the controllers, 0.02 for the correction, which reads the motors). Each robot has its own masses, motor strengths, joint friction, encoder zeros and floor. Its wear is read with a MuJoCo model that knows none of this. By the design life every leg joint has lost strength (exponential, mean 10%), gained friction (mean half of the torque it uses in quiet walking) and gear play (mean 0.005 rad, which the reader does not model). Temperature shifts motors and friction afresh for every check and every round of pushes. A push is a 200 ms force on the pelvis, in a random direction, worth 1.25 m/s; when new, the maker's robot falls on half of them.

#figure(image("ageing.png", width: 100%), scope: "parent", placement: top, caption: [Falls as robots wear. 24 robots of each model, 48 pushes each at each age. Bands: 95% intervals over robots and pushes.]) <life>

*Results.* @life and @agtable: without correction, falls climb from 14 to 61 in 100 (G1) and from 22 to 61 (H1) by the end of the design life. Robots that correct their own wear fall on 26 and 24. The fairest rival gives every robot the average of all robots' readings, joint by joint; it leaves 37 and 34. We drew each joint's wear independently, which favours a robot's own reading.

#figure(placement: auto, caption: [All three worn ages together, with 95% intervals over robots and pushes. "Points" are falls per 100 pushes; "removed" is the share of the falls that wear adds.],
  table(columns: 3, align: (left, center, center),
    table.hline(), table.header[][G1][H1], table.hline(stroke: 0.5pt),
    [Wear's falls removed, own reading], share(ag.g1.removed.self), share(ag.h1.removed.self),
    [... fleet's average reading], share(ag.g1.removed.fleet), share(ag.h1.removed.fleet),
    [... true wear], share(ag.g1.removed.perfect), share(ag.h1.removed.perfect),
    [... every joint 1.5 times stiffer], share(ar.g1.removed.stiffer), share(ar.h1.removed.stiffer),
    [... another robot's reading], share(ar.g1.removed.other), share(ar.h1.removed.other),
    [... integral term], share(ar.g1.removed.integral), share(ar.h1.removed.integral),
    [Own − fleet's reading, points], pts(ag.g1.self_minus_fleet), pts(ag.h1.self_minus_fleet),
    [Own − true wear, points], pts(ag.g1.self_minus_perfect), pts(ag.h1.self_minus_perfect),
    [Harm when new, points], pts(ag.g1.self_minus_reflex_new), pts(ag.h1.self_minus_reflex_new),
    table.hline())) <agtable>

*Is a reading needed at all?* We tried the obvious fixes on the same robots, each at its best setting on practice robots. Joints 1.5 times stiffer help a worn robot, but take a new G1 from 14 to 31 falls in 100, and at the worn ages the robot's own reading still falls less: #pts(ar.g1.self_minus.stiffer) points on the G1 and #pts(ar.h1.self_minus.stiffer) on the H1. An integral term does little or harm.

*Why not train on worn robots?* We trained Unitree's whole G1 network further with PPO on 216,000 practice robots, each with its own wear and the test's push, and gave it the same test robots (@rival). On new and half-worn robots it falls less than the reading. From the design life on the order turns, and over the three worn ages the reading wins by #pts(wr.g1.physx.self_minus_trained) points. Together they fall least, #pts(wr.g1.physx.both_minus_trained) points against training alone. The training is one run, on the G1 only, with about a tenth of the steps of Unitree's own recipe, and was still improving when it stopped. It was trained in MuJoCo, without gear play; tested there, it loses clearly only beyond the design life.

#figure(image("trained.png", width: 100%), placement: auto, caption: [The G1 again: Unitree's controller, one trained further on worn robots, each robot correcting its own wear, and both.]) <rival>

On the G1 a robot's own reading beats its true wear. Some friction is read as weakness, so it corrects harder, and that happens to help this robot. Heavy friction in a knee is read too small: where wear had added at least 30 N m to an H1's knee, 40 on average, the robot read 22. The reflex is not what makes this work: without it, the correction still removes #pc(ag.g1.removed.bare.value)% of wear's falls on both robots. In quiet walking at 1.5 design lives, uncorrected robots fell in 61 and 55 of 96 walks, corrected ones in 0 and 5.

*Realistic motors.* On 24 new robots of each model we gave the correction late (4 ms), noisy (0.26 rad/s) speeds, and the motors 60 Hz of torque bandwidth, limits close to Unitree's torque-speed lines on an empty battery, and friction that sticks and grows with load. A correction that knows this friction's shape, and drives worn joints up to 15% harder, removes #share(rm.g1.removed.repaired) and #share(rm.h1.removed.repaired) of wear's falls: 41 in 100 instead of 79 (G1) and 39 instead of 78 (H1) at the design life. Our first version removes #share(rm.g1.removed.self) and #share(rm.h1.removed.self), and only on the G1 is the difference clear.

*Everyday life.* We added unknown loads (up to 3 and 8 kg), readings a quarter of a life old and pushes of 0.75 to 1.5 m/s. A robot that also reads its load, and drives every joint harder by the average wear it reads, loses 77% (G1) and 54% (H1) of wear's falls, on 48 more robots. Told the average reading of all robots of its age instead, it does nearly as well: its own is better by 5.4 falls per 100 (1.9 to 8.9) on the G1, and by an unclear 1.6 on the H1; our goal, a clear gain on both, was missed. With the weaker correction above, a G1 falls as often as one that is simply 1.5 times stiffer (+2.2, −1.7 to 6.6).

*Telling the controller.* We trained the G1's network further in this everyday life, correction on, told the reading or not. At the design life the untold one falls on 32% of 24 new robots' pushes (Unitree's: 41%). A second run from another random start gained as much on 24 more: 8.4 falls per 100 fewer than Unitree's over the worn ages (5.8 to 11.0). New robots gain as much, so this is not shown to reduce the falls that wear adds. Telling did not help: +0.6 falls per 100 (−1.8 to 3.4), and own against average reading is not clear either; both were goals.

= Six ways to wear out

#figure(image("worlds.png", width: 100%), scope: "parent", placement: top, caption: [Falls at the end of the design life in six kinds of wear; 16 new robots for each kind and model, each with its own 48 pushes.]) <worlds>

We chose the rates of wear above, since we found only one wear test of a legged robot's joint, 57 hours on 3D-printed gears @urs. So we tried six kinds, each on new robots (@worlds): the mix above; motors that only weaken; joints that only stiffen; gears four times as loose; one joint that loses half its strength and gains two quiet torques of friction; and wear that speeds up with each motor's heat. In all twelve cases robots that corrected themselves fell less than uncorrected ones and than those told the fleet's average.

*One bad joint.* In all 32 robots the reader named the bad joint at the first check, a quarter into its life. Averaging over a fleet is useless here (2% of wear's falls removed on the G1). The robot's own reading removes 78% on the H1 but 49% on the G1, just short of our target of half: 8 of 16 G1s, but no H1, drew a bad ankle, where it removes 26%, against 72% at the G1's hips and knees.

*Heat, and a runaway.* A corrected joint works harder, runs hotter and may wear faster. Joints got #two(ah.g1.heat.dose_self_minus_never.value) (G1) and #two(ah.h1.heat.dose_self_minus_never.value) (H1) design lives more wear with the correction than without, and one G1 knee got 54. A cap at twice the torque asked for, on 32 new robots of each model, did not cure it: a robot's most worn joint still got #lives(cap.g1.capped.worst_joint_minus_never) (G1) and #lives(cap.h1.capped.worst_joint_minus_never) (H1) design lives more than without a correction. Robots told their exact wear ran away too, so the reading is not to blame.

= The reader on a real G1

No public recording comes with known wear. The recordings @ssio are of three G1s under other controllers than ours. The reader is that of the simulation, but its friction bound for joints that stand still is off: on two practice robots it took sensor error for friction. The third robot is the test.

*It failed first.* All four targets were missed: the test robot seemed to wear within minutes. The cause: in its first recording, torques and motion are 35 ms out of step, against at most 10 ms in its other six. The first reading is kept for life, so one bad recording spoiled all that followed, and correcting from it could do harm. Two repairs followed, after we had seen this robot: recordings more than 20 ms out of step are refused, and the ankles are read only with their foot in the air, since in stance the unknown contact point swamps their friction.

#figure(image("real-g1.png", width: 100%), scope: "parent", placement: top, caption: [Real signals of G1 robot 10871. Wear is added to the recording (the torque its motors would have been asked for, had they made the same motion with worn joints) and read back from 40 s checks. Orange: nothing added.]) <real>

#figure(placement: auto, caption: [The real test robot: as first registered, and repaired. False wear is what is read when nothing has worn (root mean square; friction in units of the joint's quiet torque).],
  table(columns: 3, align: (left, center, center),
    table.hline(), table.header[][first][repaired], table.hline(stroke: 0.5pt),
    [False loss, hips and knees], two(rg.rg.false_wear.own.hips_knees.at(0)), two(rg.rg3.false_wear.own.hips_knees.at(0)),
    [False friction, hips and knees], two(rg.rg.false_wear.own.hips_knees.at(1)), two(rg.rg3.false_wear.own.hips_knees.at(1)),
    [False friction, ankles], two(rg.rg.false_wear.own.ankles.at(1)), two(rg.rg3.false_wear.own.ankles.at(1)),
    [Friction read back, hips and knees (r)], two(rg.rg.read_back.hips_knees.friction.corr), two(rg.rg3.read_back.hips_knees.friction.corr),
    [Friction read back, ankles (r)], two(rg.rg.read_back.ankles.friction.corr), two(rg.rg3.read_back.ankles.friction.corr),
    [... slope: hips and knees; ankles], [#two(rg.rg.read_back.hips_knees.friction.slope); #two(rg.rg.read_back.ankles.friction.slope)], [#two(rg.rg3.read_back.hips_knees.friction.slope); #two(rg.rg3.read_back.ankles.friction.slope)],
    [Loss read back, hips and knees (r)], two(rg.rg.read_back.hips_knees.loss.corr), two(rg.rg3.read_back.hips_knees.loss.corr),
    [Wear's falls removed in simulation], share(rg.rg.removed.at("all joints")), share(rg.rg3.removed.at("all joints")),
    table.hline())) <realtable>

*From real readings to falls.* We gave the simulated G1s the wear readings that the real signals produced, errors and all (@realtable). Half of wear's falls went away. Our target, the lower end of the interval at one half, was missed twice, narrowly. The simulated sensors' readings remove 71% on the same robots. The everyday reader, which also reads a load, does worse here: it took the model's error for −8.5 kg and, repaired, still misread more joints than the simple one (12.7% against 8.3%; all three goals missed). Starting from another robot's first reading triples or quadruples the false loss, so a robot must be its own reference.

= What does not work

*Knowing when to stop.* A simulated twin, worn as read and pushed, was meant to say when a robot should leave service. It is weak: in 13 of 37 cases it kept in service a G1 that already fell at least 10 points more often than new ones.

*Real damage, mostly missed.* On public recordings of a robot arm whose gearbox was run until it failed @mead, a simpler reader of the same kind named the right joint in #gb.named of 15 motions (our target: 12) and gave false alarms in #gb.false_alarm (at most 3 allowed); that joint did raise an alarm near the end in #gb.found.

*Our first intervals were too narrow.* They ignored that all robots shared the same pushes; those here do not. With them, one of seven registered verdicts on the working life falls: that on the H1 a robot's own reading comes within 5 points of its true wear.

= Limits, and the next step

The falls are simulated, most of them with ideal motors. Some motor numbers are assumed; friction that grows with speed is untested. The wear added to the real signals assumes that a worn robot would have made the same motion. The rates of wear are chosen, so an age is a share of a life, not a number of years.

The test that matters next needs one real G1: add known friction to a knee with a brake, let the robot walk for five minutes, read it, correct it, and push.

*Reproducibility.* Protocols, targets and expected outcomes were committed before each run, failures are kept, and tests rebuild the tables from saved trials; the #link("https://github.com/jastijayakrishna/Specimen/blob/main/report/notes.md")[lab notebook] has all of it.

#set text(size: 7.8pt)
#bibliography("paper.yml", title: "References", style: "ieee")
