"""Stage Q2: is the add-on better than retraining the walker with PPO, the algorithm that trained it? Protocol in report/notes.md.

Stage Q's first rival again, with the same actor layers, practice pushes, whole episodes, score and budget, but proximal policy
optimisation in place of evolution strategies. The walker's LSTM stays frozen, so the actor's input (the memory's output) is a fixed
function of what the robot sensed and PPO needs no backpropagation through time. The score is paid out row by row, so an episode's
return is Stage Q's score: 0.5 / HORIZON for each row upright, and 1 more if the run ends upright.

    python -m robot.recovery.ppo train | test --workers 10
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from robot.checkpoint import Checkpoint, atomic_output, read_json, write_json
from robot.core import HORIZON, TEST_STRENGTH, alarm, network, realistic_walker, recover
from robot.paths import DATA, RESULTS
from robot.recovery.baselines import actor, quiet, retrain, whole
from robot.recovery.evolve import VALIDATION_N
from robot.recovery.new_moves import OUT as STAGE_P
from robot.recovery.new_moves import practice_seeds, unpack
from robot.recovery.selector import menu
from robot.stats import compare

ROOT, OUT = DATA / "ppo", RESULTS / "ppo.json"
ROBOT, BASE = "h1", "realistic_0"
ITERATIONS, EPISODES, CHECK = 160, 1_440, 20      # 230,400 whole episodes, Stage Q's budget; validated every 28,800, as Stage Q was
EPOCHS, MINIBATCH, CLIP, LR, CRITIC_LR, LAMBDA = 5, 8_192, 0.2, 3e-4, 1e-3, 0.95
INIT_STD = 0.12                 # action units; × the 0.25 action scale, 0.03 rad of joint-target noise, as Stage Q's ES explored
TEST_SEED, TEST_N = 1_030_000, 1_024
ALPHA = 0.05


def save(path: Path, policy: Any, critic: Any, optimiser: Any, log_std: Any, rng: np.random.Generator, history: list[Any]) -> None:
    """Everything training needs to continue exactly, both random generators and the history included, in one atomic file."""
    with atomic_output(path) as temporary:
        torch.save({"policy": policy.state_dict(), "critic": critic.state_dict(), "optimiser": optimiser.state_dict(), "log_std": log_std.data,
                    "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(), "history": history}, temporary)


def restore(path: Path, policy: Any, critic: Any, optimiser: Any, log_std: Any, rng: np.random.Generator, history: list[Any]) -> None:
    """Load what save wrote; a state from before the history was kept restores what it holds."""
    saved = torch.load(path, weights_only=False)
    policy.load_state_dict(saved["policy"])
    critic.load_state_dict(saved["critic"])
    optimiser.load_state_dict(saved["optimiser"])
    log_std.data.copy_(saved["log_std"])
    rng.bit_generator.state = saved["rng"]
    if "history" in saved:
        torch.set_rng_state(saved["torch_rng"])
        history[:] = saved["history"]


class Sampled:
    """The walker's policy with Gaussian action noise. It records what PPO needs: the memory's output, the action, its log-probability."""

    def __init__(self, policy: Any, log_std: np.ndarray, rng: np.random.Generator) -> None:
        self.policy, self.hidden_state, self.cell_state = policy, policy.hidden_state, policy.cell_state
        self.log_std, self.rng, self.record = log_std, rng, []

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out, (h, c) = self.policy.memory.forward__0(obs[None], (self.hidden_state, self.cell_state))
            self.hidden_state.copy_(h)
            self.cell_state.copy_(c)
            feature = out[0]
            mean = self.policy.actor(feature).numpy()[0]
        noise = self.rng.normal(size=mean.shape)
        action = mean + np.exp(self.log_std) * noise
        self.record.append((feature.numpy()[0], action, float(-0.5 * noise @ noise - self.log_std.sum())))
        return torch.from_numpy(action[None].astype(np.float32))


worker: dict[str, Any] = {}


def setup() -> None:
    walker, gyro = realistic_walker(ROBOT)
    worker.update(walker=walker, gyro=gyro, base=menu(ROBOT)[BASE], policy=walker.policy, original=[p.detach().clone() for p in actor(walker)], seeds=practice_seeds(ROBOT))


def rollouts(task: tuple[np.ndarray, np.ndarray, list[int], int]) -> list[dict[str, np.ndarray]]:
    """Whole practice episodes with the knob response at the alarm and the actor's sampled actions: per row, the feature, the action,
    its log-probability, the reward, the time and whether the alarm has fired."""
    delta, log_std, ids, seed = task
    w = worker["walker"]
    retrain(w, worker["original"], delta)
    sampled = Sampled(worker["policy"], log_std, np.random.default_rng(seed))
    w.policy = sampled
    out = []
    try:
        for i in ids:
            sampled.record = []
            fell, _ = whole(w, worker["gyro"], worker["base"], *worker["seeds"][i])
            features, actions, logps = map(np.array, zip(*sampled.record, strict=True))
            rewards = np.full(len(logps), 0.5 / HORIZON)
            rewards[-1] += 0 if fell else 1
            out.append({"feature": features.astype(np.float32), "action": actions.astype(np.float32), "logp": logps, "reward": rewards,
                        "time": np.arange(len(logps)) / HORIZON})
    finally:
        w.policy = worker["policy"]
    return out


def validate(task: tuple[np.ndarray, list[int]]) -> list[float]:
    """Stage Q's score of the deterministic actor on the given practice pushes."""
    delta, ids = task
    w = worker["walker"]
    retrain(w, worker["original"], delta)
    return [(0.0 if fell else 1.0) + 0.5 * share for fell, share in (whole(w, worker["gyro"], worker["base"], *worker["seeds"][i]) for i in ids)]


def network_from(original: list[torch.Tensor]) -> torch.nn.Sequential:
    net = torch.nn.Sequential(torch.nn.Linear(64, 32), torch.nn.ELU(), torch.nn.Linear(32, 10))
    with torch.no_grad():
        for p, o in zip(net.parameters(), original, strict=True):
            p.copy_(o)
    return net


def train(workers: int) -> dict[str, Any]:
    torch.manual_seed(0)
    torch.set_num_threads(workers)
    setup()
    original = worker["original"]
    policy, critic = network_from(original), torch.nn.Sequential(torch.nn.Linear(65, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    log_std = torch.nn.Parameter(torch.full((10,), float(np.log(INIT_STD))))
    optimiser = torch.optim.Adam([{"params": [*policy.parameters(), log_std], "lr": LR}, {"params": critic.parameters(), "lr": CRITIC_LR}])
    state_path, progress = ROOT / "state.pt", Checkpoint(ROOT / "train.json", {"iterations": ITERATIONS, "episodes": EPISODES, "lr": LR, "init_std": INIT_STD})
    history = progress.rows.setdefault("iterations", [])
    rng = np.random.default_rng([TEST_SEED, 7])
    if state_path.is_file():
        restore(state_path, policy, critic, optimiser, log_std, rng, history)
    train_ids, validation = np.arange(VALIDATION_N, len(worker["seeds"])), list(range(VALIDATION_N))

    def delta() -> np.ndarray:
        return torch.cat([(p - o).flatten() for p, o in zip(policy.parameters(), original, strict=True)]).detach().numpy().astype(np.float64)

    with ProcessPoolExecutor(workers, initializer=setup) as pool:

        def check() -> float:
            parts = [validation[i::workers] for i in range(workers)]
            return float(np.mean([s for chunk in pool.map(validate, [(delta(), p) for p in parts]) for s in chunk]))

        if "original_validation" not in progress.rows:
            progress.rows["original_validation"] = [check()]
            progress.save()
        for it in range(len(history), ITERATIONS):
            ids = rng.choice(train_ids, EPISODES).tolist()
            parts = [ids[i::workers] for i in range(workers)]
            seeds = rng.integers(2**63, size=workers).tolist()
            episodes = [e for chunk in pool.map(rollouts, [(delta(), log_std.detach().numpy().astype(np.float64), p, s) for p, s in zip(parts, seeds, strict=True)]) for e in chunk]
            feature = torch.from_numpy(np.concatenate([e["feature"] for e in episodes]))
            critic_in = torch.cat([feature, torch.from_numpy(np.concatenate([e["time"] for e in episodes])).float()[:, None]], 1)
            with torch.no_grad():
                values = critic(critic_in)[:, 0].numpy()
            advantages, at = [], 0
            for e in episodes:                                   # generalised advantage estimation, gamma 1; each episode ends there
                v = np.append(values[at : at + len(e["reward"])], 0.0)
                delta_t = e["reward"] + v[1:] - v[:-1]
                adv = np.zeros_like(delta_t)
                running = 0.0
                for t in range(len(delta_t) - 1, -1, -1):
                    running = delta_t[t] + LAMBDA * running
                    adv[t] = running
                advantages.append(adv)
                at += len(e["reward"])
            adv = torch.from_numpy(np.concatenate(advantages)).float()
            returns = adv + torch.from_numpy(values).float()
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            action = torch.from_numpy(np.concatenate([e["action"] for e in episodes]))
            old_logp = torch.from_numpy(np.concatenate([e["logp"] for e in episodes])).float()
            n, losses = len(adv), []
            for _ in range(EPOCHS):
                for batch in torch.randperm(n).split(MINIBATCH):
                    mean = policy(feature[batch])
                    logp = (-0.5 * ((action[batch] - mean) / log_std.exp()) ** 2).sum(1) - log_std.sum()
                    ratio = (logp - old_logp[batch]).exp()
                    actor_loss = -torch.min(ratio * adv[batch], ratio.clamp(1 - CLIP, 1 + CLIP) * adv[batch]).mean()
                    critic_loss = ((critic(critic_in[batch])[:, 0] - returns[batch]) ** 2).mean()
                    optimiser.zero_grad()
                    (actor_loss + critic_loss).backward()
                    optimiser.step()
                    losses.append(actor_loss.item())
            row: dict[str, Any] = {"iteration": it, "mean_return": float(np.mean([e["reward"].sum() for e in episodes])), "std": log_std.exp().mean().item(), "delta": delta().tolist()}
            if (it + 1) % CHECK == 0:
                row["validation"] = check()
            history.append(row)
            save(state_path, policy, critic, optimiser, log_std, rng, history)
            progress.save()
            print(it, row["mean_return"], row["std"], row.get("validation"), flush=True)
    original_row = {"iteration": -1, "validation": progress.rows["original_validation"][0], "delta": [0.0] * len(delta())}
    best = max([original_row, *(h for h in history if "validation" in h)], key=lambda h: h["validation"])
    return {"original_validation": original_row["validation"], "best": {k: best[k] for k in ("iteration", "validation")}, "delta": best["delta"],
            "curve": [(h["iteration"], h["mean_return"], h["std"], h.get("validation")) for h in history]}


def es_delta() -> list[float]:
    """Stage Q's retrained walker: the evolution-strategies delta it kept."""
    rows = read_json(DATA / "baselines/finetune.json")["rows"]["generations"]
    best = read_json(RESULTS / "baselines.json")["finetune"]["best"]["generation"]
    return rows[best]["delta"]


def test_case(task: tuple[int, dict[str, Any]]) -> dict[str, Any]:
    seed, plan = task
    if "tuned" not in worker:
        setup()
        worker["tuned"] = {}
        for name in ("ppo", "es"):
            worker["tuned"][name] = realistic_walker(ROBOT)[0]
            retrain(worker["tuned"][name], [p.detach().clone() for p in actor(worker["tuned"][name])], np.array(plan[name]["delta"]))
        worker["moves"] = network(unpack(np.array(plan["theta"]), ROBOT), worker["walker"])
    strength = TEST_STRENGTH[ROBOT]
    row: dict[str, Any] = {"seed": seed} | {name: whole(w, plan[name]["gyro"], worker["base"], seed, strength)[0] for name, w in worker["tuned"].items()}
    case = alarm(worker["walker"], worker["gyro"], seed, strength)
    if case is None:
        fell = whole(worker["walker"], np.inf, worker["base"], seed, strength)[0]
        return row | {"alarm": None, "knob": fell, "moves": fell}
    return row | {"alarm": case.row, "knob": recover(case, worker["base"], None)[0], "moves": recover(case, worker["base"], worker["moves"])[0]}


def tested(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The verdict from the test rows: the learned moves against the PPO-retrained walker (the rule), the ES one and the knob response."""
    fell = {k: np.array([r[k] for r in rows]) for k in ("knob", "moves", "ppo", "es")}
    against = {k: compare(fell["moves"], fell[k], np.random.default_rng(0)) for k in ("ppo", "es", "knob")}
    c = against["ppo"]
    return {"test": {"pushes": len(rows), "alarmed": sum(r["alarm"] is not None for r in rows), "falls": {k: int(v.sum()) for k, v in fell.items()}, "moves_vs": against, "rows": rows},
            "verdict": "add-on better" if c["difference_in_fall_rate"] < 0 and c["mcnemar_p"] < ALPHA else "PPO better" if c["difference_in_fall_rate"] > 0 and c["mcnemar_p"] < ALPHA else "neither"}


def test(workers: int) -> None:
    result = read_json(OUT)
    with ProcessPoolExecutor(2) as pool:
        walking = dict(zip(("ppo", "es"), pool.map(quiet, [result["training"]["delta"], es_delta()]), strict=True))
    plan = {"theta": read_json(STAGE_P)[ROBOT]["theta"], "ppo": {"delta": result["training"]["delta"], "gyro": walking["ppo"]["gyro"]}, "es": {"delta": es_delta(), "gyro": walking["es"]["gyro"]}}
    seeds = list(range(TEST_SEED, TEST_SEED + TEST_N))
    progress = Checkpoint(ROOT / "test.json", {"seeds": [seeds[0], len(seeds)]})
    rows = progress.collect_in("rows", [(s, plan) for s in seeds], test_case, workers)
    result |= {"quiet_walking": walking | {"original": read_json(RESULTS / "baselines.json")["quiet_walking"]["original"]}} | tested(rows)
    write_json(OUT, result)
    print(result["test"]["falls"], result["verdict"], {k: v["tracking_error_m_s"] for k, v in walking.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "test"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.phase == "train":
        write_json(OUT, {"training": train(args.workers)})
    else:
        test(args.workers)
