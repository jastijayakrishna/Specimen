"""Stage WR: a walker trained on worn robots, the strongest rival of a robot that reads its own wear. Protocol in report/notes.md.

Unitree's whole network, its memory included, is trained further with PPO, the algorithm that made it. Every practice episode is a new robot
with wear of its own, drawn exactly as the test robots' is, given the test's push. The trained walker then meets Stage AG's worn robots, ages
and pushes, alone and together with the correction from its own reading.

    python -m robot.retrained --robot g1 --workers 17
"""

import argparse
from collections.abc import Callable, Iterator
from concurrent.futures import Executor, ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from robot import ageing as ag
from robot import simulated
from robot.checkpoint import SIMULATION, Checkpoint, atomic_output, read_json, read_trials, start_worker, write_json, write_trials
from robot.core import HORIZON, PERSIST, GyroAlarm, knob, realistic_walker, steps, tracking_error
from robot.paths import RESULTS
from robot.walker import Episode, fallen

OUT, TRIALS = RESULTS / "retrained.json", RESULTS / "retrained-trials.json.gz"
PRACTICE = {"g1": 230_000_000, "h1": 240_000_000}  # episodes + 0; validation + 5,000,000; quiet walks + 6,000,000
AGES = (0.0, 1.5)                                   # design lives: the ages of the practice robots
ITERATIONS, EPISODES, CHECK, VALIDATION = 150, 1_440, 10, 400
WARMUP = 2                                          # iterations that train the critic alone
EPOCHS, MINIBATCH, CHUNK = 5, 160, 50               # passes; sequences a step, of this many rows each, through which the memory is trained
CLIP, LAMBDA, STD, KL = 0.2, 0.95, 0.12, 0.01       # STD: 0.03 rad of joint-target noise; KL: the step size follows it, as in Unitree's training
RATE, RATES, CRITIC_RATE = 5e-5, (1e-6, 1e-3), 1e-3
TRACKING = 0.25                                     # (m/s)²: Unitree's own reward for following the command
WALKS, ALARMS = 60, 3                               # quiet walks, and how many of them the alarm may disturb: the sensor study's rule

Brain = tuple[np.ndarray, float]                    # a walker's weights and its alarm's threshold


@lru_cache(maxsize=2)
def shipped(robot: str) -> Brain:
    walker, gyro = realistic_walker(robot)
    return torch.cat([p.detach().flatten() for p in walker.policy.parameters()]).numpy().copy(), gyro


def use(robot: str, brain: Brain | None) -> Any:
    """This process's robot walks with these weights, and its reflex waits for this alarm. None: Unitree's own."""
    weights, gyro = brain or shipped(robot)
    walker = simulated.damaged(robot, {})
    with torch.no_grad():
        nn.utils.vector_to_parameters(torch.from_numpy(weights), walker.policy.parameters())
    simulated.worker["reflex"] = robot, knob(robot), gyro
    return walker


class Sampled:
    """The walker's network with noise on its actions. Keeps what it read, its mean action and what it did, and its memory at every CHUNK-th row."""

    def __init__(self, policy: Any, std: np.ndarray, rng: np.random.Generator) -> None:
        self.policy, self.hidden_state, self.cell_state, self.std, self.rng = policy, policy.hidden_state, policy.cell_state, std, rng
        self.seen: list[Any] = []
        self.memory: list[Any] = []

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        if len(self.seen) % CHUNK == 0:
            self.memory.append((self.hidden_state.numpy().ravel().copy(), self.cell_state.numpy().ravel().copy()))
        mean = self.policy(obs).numpy()[0]
        action = (mean + self.std * self.rng.normal(size=mean.shape)).astype(np.float32)
        self.seen.append((obs.numpy()[0].copy(), mean, action))
        return torch.from_numpy(action[None])


def practised(robot: str, seed: int, torque: list[float]) -> dict[str, Any]:
    """A practice robot: a unit of its own, worn as the test robots are, in MuJoCo, which has no gear play."""
    rng = np.random.default_rng([seed, 2])
    worn = ag.aged(ag.life(rng, robot, torque, seed), float(rng.uniform(*AGES)), torque, rng)
    return at_home(worn)


def at_home(condition: dict[str, Any]) -> dict[str, Any]:
    """The same robot in MuJoCo, where the walker is trained: without its gear play."""
    return {k: v for k, v in condition.items() if k != "engine"} | {"faults": [f for f in condition["faults"] if f["kind"] != "play"]}


def reflexed(run: Any, gyro: float) -> Iterator[dict[str, Any]]:
    """The run's rows, with the recovery reflex from the alarm on, as in Stage AG."""
    command, watch = run.walker.cmd.copy(), GyroAlarm(gyro)
    while run.row < HORIZON:
        row = run.step()
        yield row
        if watch.fires(row):
            yield from steps(run, simulated.worker["reflex"][1], row["felt_v"].copy(), command, HORIZON - run.row)


def tried(task: tuple[str, Brain, np.ndarray | None, list[int], list[float]]) -> list[Any]:
    """Practice episodes. Without noise (std None): the return of each. With it: what PPO needs of each."""
    robot, brain, std, seeds, torque = task
    out: list[Any] = []
    for seed in seeds:
        condition, walker = practised(robot, seed, torque), use(robot, brain)
        simulated.damaged(robot, condition)
        policy = walker.policy
        faults = {k: np.array([f[v] for f in condition["faults"] if f["kind"] == k]) for k, v in (("strength", "level"), ("friction", "friction_nm"))}
        own = np.r_[faults["strength"], faults["friction"] / torque, condition["benign"]["floor"]]
        if std is not None:
            walker.policy = Sampled(policy, std, np.random.default_rng([seed, 5]))
        paid, truth, upright = [], [], True
        try:
            run = Episode(walker, seed, simulated.STRENGTH)
            command = walker.cmd.copy()
            for row in reflexed(run, brain[1]):
                upright = not fallen(row["height"], row["tilt"], walker.fall_height)
                paid.append(0.5 * (1 + np.exp(-tracking_error(walker, command) ** 2 / TRACKING)) / HORIZON if upright else 0.0)
                if not upright:
                    break
                if std is not None:
                    d = walker.data
                    truth.append(np.r_[d.xmat[1].reshape(3, 3).T @ d.qvel[:3], d.qpos[2], row["tilt"], walker.stiffness, run.row / HORIZON, np.clip((run.row - run.at) / 50, -1, 3), own])
            seen = walker.policy
        finally:
            walker.policy = policy
        paid[-1] += upright
        if std is None:
            out.append((float(np.sum(paid)), int(not upright)))
            continue
        n = len(paid) - 1                                   # an action is paid for by the next row, so the last one is left out
        obs, mean, action = (np.array(x, np.float32)[:n] for x in zip(*seen.seen, strict=True))
        out.append({"obs": obs, "mean": mean, "action": action, "truth": np.array(truth, np.float32)[:n], "paid": np.array(paid[1:], np.float32),
                    "memory": np.array(seen.memory, np.float32)[: -(-n // CHUNK)], "score": float(np.sum(paid)), "fell": int(not upright)})
    return out


def everyone(pool: Executor, record: Callable[[Any], list[Any]], robot: str, brain: Brain, std: np.ndarray | None, first: int, count: int, torque: list[float]) -> list[Any]:
    tasks = [(robot, brain, std, list(range(first + i, min(first + i + 4, first + count))), torque) for i in range(0, count, 4)]
    return [x for rows in pool.map(record, tasks) for x in rows]


class Net(nn.Module):
    """Unitree's network: a memory of 64 and two layers."""

    def __init__(self, weights: np.ndarray, reads: int, joints: int) -> None:
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(64, 32), nn.ELU(), nn.Linear(32, joints))
        self.memory = nn.LSTM(reads, 64)
        with torch.no_grad():
            nn.utils.vector_to_parameters(torch.from_numpy(weights.copy()), self.parameters())

    def forward(self, obs: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """obs: rows x sequences x numbers; memory: sequences x (hidden, cell) x 64, at each sequence's start."""
        return self.actor(self.memory(obs, (memory[:, 0].contiguous()[None], memory[:, 1].contiguous()[None]))[0])


def advantages(paid: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Generalised advantage estimation without discount: an episode ends within its run."""
    gap, out, running = paid + np.append(value[1:], 0.0) - value, np.zeros(len(paid), np.float32), 0.0
    for t in range(len(paid) - 1, -1, -1):
        out[t] = running = gap[t] + LAMBDA * running
    return out


def cut(x: np.ndarray) -> np.ndarray:
    """An episode's rows as sequences of CHUNK rows, the last one filled up with zeros."""
    return np.concatenate([x, np.zeros((-len(x) % CHUNK, *x.shape[1:]), x.dtype)]).reshape(-1, CHUNK, *x.shape[1:])


class Learner:
    """PPO on the whole network. The critic is told what the robot is not: its true wear, speed and floor."""

    def __init__(self, weights: np.ndarray, reads: int, joints: int, truth: int, seed: int = 0) -> None:
        torch.manual_seed(seed)
        self.net, self.log_std = Net(weights, reads, joints), nn.Parameter(torch.full((joints,), float(np.log(STD))))
        self.critic = nn.Sequential(nn.Linear(reads + truth, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1))
        self.adam = torch.optim.Adam([{"params": [*self.net.parameters(), self.log_std], "lr": RATE}, {"params": self.critic.parameters(), "lr": CRITIC_RATE}])

    def weights(self) -> np.ndarray:
        return nn.utils.parameters_to_vector(self.net.parameters()).detach().numpy().copy()

    def std(self) -> np.ndarray:
        return self.log_std.exp().detach().numpy().copy()

    def learn(self, episodes: list[dict[str, Any]], iteration: int) -> dict[str, float]:
        order = torch.Generator().manual_seed(iteration)
        with torch.no_grad():
            values = self.critic(torch.from_numpy(np.concatenate([np.c_[e["obs"], e["truth"]] for e in episodes])))[:, 0].numpy()
        parts = np.split(values, np.cumsum([len(e["paid"]) for e in episodes])[:-1])
        gain = [advantages(e["paid"], v) for e, v in zip(episodes, parts, strict=True)]
        everything = np.concatenate(gain)
        data = {k: torch.from_numpy(np.concatenate([cut(e[k]) for e in episodes])) for k in ("obs", "truth", "mean", "action")}
        data["target"] = torch.from_numpy(np.concatenate([cut(g + v) for g, v in zip(gain, parts, strict=True)]))
        data["gain"] = torch.from_numpy(np.concatenate([cut((g - everything.mean()) / everything.std()) for g in gain]))
        data["real"] = torch.from_numpy(np.concatenate([cut(np.ones(len(g), np.float32)) for g in gain]))
        data["memory"] = torch.from_numpy(np.concatenate([e["memory"] for e in episodes]))
        before, moved, missed = self.log_std.detach().clone(), [], []
        for _ in range(EPOCHS):
            for pick in torch.randperm(len(data["real"]), generator=order).split(MINIBATCH):
                b = {k: v[pick] for k, v in data.items()}
                total = b["real"].sum()
                loss = ((self.critic(torch.cat([b["obs"], b["truth"]], -1))[..., 0] - b["target"]) ** 2 * b["real"]).sum() / total
                missed.append(loss.item())
                if iteration >= WARMUP:
                    mean = self.net(b["obs"].transpose(0, 1), b["memory"]).transpose(0, 1)
                    new, old = (-0.5 * ((b["action"] - m) / s.exp()) ** 2 - s for m, s in ((mean, self.log_std), (b["mean"], before)))
                    ratio = (new - old).sum(-1).exp()
                    loss = loss - (torch.min(ratio * b["gain"], ratio.clamp(1 - CLIP, 1 + CLIP) * b["gain"]) * b["real"]).sum() / total
                    with torch.no_grad():
                        kl = (self.log_std - before + (before.exp() ** 2 + (b["mean"] - mean) ** 2) / (2 * self.log_std.exp() ** 2) - 0.5).sum(-1)
                        moved.append(float((kl * b["real"]).sum() / total))
                    rate = self.adam.param_groups[0]
                    rate["lr"] = float(np.clip(rate["lr"] / 1.5 if moved[-1] > 2 * KL else rate["lr"] * 1.5 if moved[-1] < KL / 2 else rate["lr"], *RATES))
                self.adam.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*self.net.parameters(), self.log_std], 1.0)
                self.adam.step()
        return {"kl": round(float(np.mean(moved or [0])), 5), "critic": round(float(np.mean(missed)), 5), "rate": self.adam.param_groups[0]["lr"], "std": round(float(self.std().mean()), 5)}


def train(robot: str, torque: list[float], workers: int, folder: Path, learner: Learner, record: Callable[[Any], list[Any]], first: int, name: str, settings: dict[str, Any], iterations: int = ITERATIONS, count: int = EPISODES) -> dict[str, Any]:
    """The best-validated network, Unitree's own included, and the course of the training. A killed run continues where it stood."""
    state, start = folder / f"{name}-{robot}.pt", learner.weights()
    plan = {"simulation": SIMULATION, "torque": torque, "practice": [first, AGES, count, CHECK, VALIDATION, simulated.STRENGTH],
            "ppo": [WARMUP, EPOCHS, MINIBATCH, CHUNK, CLIP, LAMBDA, STD, KL, RATE, RATES, CRITIC_RATE, TRACKING]} | settings
    history: list[dict[str, Any]] = []
    best = {"iteration": -1, "weights": start.tolist()}
    if state.is_file():
        saved = torch.load(state, weights_only=True)
        if saved.get("plan") != plan:
            raise ValueError(f"{state} was trained with other settings: move it away to train again")
        learner.net.load_state_dict(saved["net"])
        learner.critic.load_state_dict(saved["critic"])
        learner.adam.load_state_dict(saved["adam"])
        learner.log_std.data.copy_(saved["log_std"])
        history, best = saved["history"], saved["best"]
    gyro = shipped(robot)[1]
    with ProcessPoolExecutor(workers, initializer=start_worker) as pool:

        def validated(weights: np.ndarray) -> dict[str, float]:
            score, fell = np.mean(everyone(pool, record, robot, (weights, gyro), None, first + 5_000_000, VALIDATION, torque), 0)
            return {"validation": round(float(score), 6), "falls": round(float(fell), 6)}

        if not history:
            history.append({"iteration": -1} | validated(start))
            print(history[-1], flush=True)
        for i in range(len(history) - 1, iterations):
            episodes = everyone(pool, record, robot, (learner.weights(), gyro), learner.std(), first + i * count, count, torque)
            torch.set_num_threads(min(workers, 14))
            row: dict[str, Any] = {"iteration": i, "return": round(float(np.mean([e["score"] for e in episodes])), 5), "fell": round(float(np.mean([e["fell"] for e in episodes])), 5)}
            row |= learner.learn(episodes, i)
            if (i + 1) % CHECK == 0:
                row |= validated(learner.weights())
                if row["validation"] > max(h["validation"] for h in history if "validation" in h):
                    best = {"iteration": i, "weights": learner.weights().tolist()}
            history.append(row)
            with atomic_output(state) as temporary:
                torch.save({"plan": plan, "net": learner.net.state_dict(), "critic": learner.critic.state_dict(), "adam": learner.adam.state_dict(), "log_std": learner.log_std.data, "history": history, "best": best}, temporary)
            print(row, flush=True)
    return best | {"history": history}


def strolled(task: tuple[str, Brain | None, int], use: Callable[[str, Brain | None], Any] = use) -> dict[str, float]:
    """A quiet walk of the maker's robot: the highest alarm threshold it would set off, whether it fell, its error in following the command (m/s)."""
    robot, brain, seed = task
    walker, watch, errors = use(robot, brain), GyroAlarm(np.inf), []
    run = Episode(walker, seed)
    command = walker.cmd.copy()
    for _ in range(HORIZON):
        row = run.step()
        watch.fires(row)
        errors.append(tracking_error(walker, command))
        if fallen(row["height"], row["tilt"], walker.fall_height):
            return {"peak": 1e9, "fell": 1, "error": float(np.mean(errors[100:] or errors))}
    m = np.array(watch.means)
    return {"peak": float(np.max(np.min([m[i : len(m) - PERSIST + 1 + i] for i in range(PERSIST)], axis=0))), "fell": 0, "error": float(np.mean(errors[100:]))}


def calibrated(walks: list[dict[str, float]]) -> float:
    """The alarm's threshold: ALARMS of the quiet walks exceed it. A walker that falls in more of them than that would get no alarm at all."""
    if sum(x["fell"] for x in walks) > ALARMS:
        raise ValueError("the walker falls in quiet walking, so its alarm cannot be set")
    return float(np.sort([x["peak"] for x in walks])[-ALARMS - 1])


def strolls(walks: list[dict[str, float]]) -> dict[str, Any]:
    """How many quiet walks fell, and their mean error in following the command."""
    return {"fell": int(sum(x["fell"] for x in walks)), "error": round(float(np.mean([x["error"] for x in walks])), 4)}


def course(kept: int, history: list[dict[str, Any]]) -> dict[str, Any]:
    """The round whose network was kept, and every validation: round, score, falls."""
    return {"kept": kept, "validation": [[h["iteration"], h["validation"], h["falls"]] for h in history if "validation" in h]}


def lived(task: tuple[Any, ...]) -> dict[str, Any]:
    use(task[0], task[1])
    return ag.lived((task[0], *task[2:]))


def pushed(task: tuple[Any, ...]) -> list[int]:
    robot, brain, c, condition, age, arm, z = task
    use(robot, brain)
    return ag.tried((robot, c, condition, age, "none" if arm == "reflex" else arm, z)).popitem()[1]


def analysed(t: dict[str, Any], aged: dict[str, Any]) -> dict[str, Any]:
    """The trained walker's falls beside Stage AG's on the same robots, ages and pushes, and the same in MuJoCo, where it was trained."""
    falls = {arm: aged["falls"][arm] for arm in ("reflex", "self")} | t["falls"]
    out: dict[str, Any] = {"quiet_walks": {k: strolls(v) for k, v in t["walks"].items()}, "gyro": t["gyro"], "training": course(t["kept"], t["history"])}
    for name, f in (("physx", falls), ("mujoco", t["home"])):
        interval = ag.intervals(f, 6)
        gap = ag.gaps(interval)
        out[name] = {"fall_rate": {arm: np.mean(np.array(x, float), (0, 2)).round(6).tolist() for arm, x in f.items()}, "removed": {arm: interval(ag.removed(arm)) for arm in f if arm != "reflex"},
                     "trained_minus_reflex": gap("trained", "reflex"), "self_minus_trained": gap("self", "trained"), "trained_minus_reflex_new": gap("trained", "reflex", ag.NEW)}
        if "both" in f:
            out[name] |= {"both_minus_trained": gap("both", "trained"), "both_minus_self": gap("both", "self")}
    p = out["physx"]
    out["verdicts"] = {v: p[k]["ci95_with_pushes"][1] < 0 for v, k in (("wr1", "trained_minus_reflex"), ("wr2", "self_minus_trained"), ("wr3", "both_minus_trained"))}
    return out


def run(robot: str, workers: int) -> None:
    old = read_trials(ag.TRIALS)[robot]
    torque, bodies, ages = old["torque"], old["bodies"], (0.0, *ag.PUSHED)
    learner = Learner(shipped(robot)[0], 11 + 3 * len(torque), len(torque), 2 * len(torque) + 9)
    best = train(robot, torque, workers, simulated.ROOT, learner, tried, PRACTICE[robot], "retrained", {})
    weights = np.array(best["weights"], np.float32)
    kept = Checkpoint(simulated.ROOT / f"retrained-{robot}.json", {"robot": robot, "bodies": bodies, "weights": best["weights"]})
    first = PRACTICE[robot] + 6_000_000
    walks = kept.collect_in("walks", [(robot, b, first + i) for b in (None, (weights, 0.0)) for i in range(WALKS)], strolled, workers)
    gyro = calibrated(walks[WALKS:])
    brain = (weights, gyro)
    lives = kept.collect_in("lives", [(robot, brain, c, b, torque) for c, b in enumerate(bodies)], lived, workers)
    print("lives done", flush=True)
    worn = [[ag.aged(b, age, torque, np.random.default_rng([ag.BASE[robot], c, 100 + k])) for k, age in enumerate(ages)] for c, b in enumerate(bodies)]
    cells = [(c, k, age) for c in range(len(bodies)) for k, age in enumerate(ages)]

    def own(arm: str, c: int, age: float) -> ag.Correction | None:
        return ag.correction("self", bodies[c], age, torque, (lives if arm == "both" else old["lives"])[c]) if arm in ("self", "both") else None

    def grouped(arms: tuple[str, ...], rows: list[Any]) -> dict[str, Any]:
        return {arm: [rows[i + a * len(cells) : i + a * len(cells) + len(ages)] for i in range(0, len(cells), len(ages))] for a, arm in enumerate(arms)}

    away, home = ("trained", "both"), ("reflex", "self", "trained")
    falls = kept.collect_in("pushes", [(robot, brain, c, worn[c][k], age, arm, own(arm, c, age)) for arm in away for c, k, age in cells], pushed, workers)
    print("pushes done", flush=True)
    there = kept.collect_in("home", [(robot, brain if arm == "trained" else None, c, at_home(worn[c][k]), age, arm, own(arm, c, age)) for arm in home for c, k, age in cells], pushed, workers)
    trials = (read_trials(TRIALS) if TRIALS.is_file() else {}) | {robot: {"kept": best["iteration"], "weights": best["weights"], "history": best["history"], "gyro": gyro, "walks": {"shipped": walks[:WALKS], "trained": walks[WALKS:]},
                                                                         "lives": lives, "falls": grouped(away, falls), "home": grouped(home, there)}}
    write_trials(TRIALS, trials)
    write_json(OUT, (read_json(OUT) if OUT.is_file() else {}) | {robot: analysed(trials[robot], old)})
    print("done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=("g1", "h1"), default="g1")
    parser.add_argument("--workers", type=int, default=17)
    args = parser.parse_args()
    run(args.robot, args.workers)
