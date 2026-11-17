from types import SimpleNamespace

import numpy as np

from experiments.step3_learn.sabotage import KINDS, Sabotage


class Still:
    """A policy that always asks for no arm motion and a half-open gripper."""
    def reset(self, seed):
        self.seed = seed

    def __call__(self, obs):
        return np.array([[0.0] * 7 + [0.5]])


def run(seed, steps=60, fix=range(0)):
    """The actions of 60 control steps. During `fix` something else drives the robot and the policy is not asked."""
    rec = SimpleNamespace(ctrl={"action": []})
    policy = Sabotage(Still(), KINDS[seed % len(KINDS)], np.random.default_rng(seed), rec)
    policy.reset(seed)
    actions = np.full((steps, 8), np.nan)
    for step in range(steps):
        if step not in fix:
            actions[step] = policy(None)[0]
        rec.ctrl["action"].append(0)
    return policy, actions


def test_only_the_spoiled_stretch_differs_from_the_inner_policy_and_only_in_the_part_it_spoils():
    seen = set()
    for seed in range(32):
        policy, actions = run(seed)
        log = policy.log()
        spoiled = np.arange(len(actions))
        spoiled = (spoiled >= log["sabotage_start"]) & (spoiled < log["sabotage_end"])
        assert (actions[~spoiled] == Still()(None)).all()
        if log["sabotage"] == "none":
            assert (actions == Still()(None)).all()
        elif log["sabotage"] == "jerk":
            assert (actions[spoiled, 7] == 0.5).all() and (actions[spoiled, :7] != 0).all()
        else:
            assert (actions[spoiled, :7] == 0).all()
            assert (actions[spoiled, 7] == (1 if log["sabotage"] == "open" else -1)).all()
        seen.add(str(log["sabotage"]))
    assert seen == set(KINDS)


def test_a_fix_in_the_middle_does_not_move_the_spoiled_stretch_from_the_steps_its_log_names():
    for seed in range(32):
        log = run(seed)[0].log()
        fix = range(int(log["sabotage_start"]) + 1, int(log["sabotage_start"]) + 6)
        whole, cut = run(seed)[1], run(seed, fix=fix)[1]
        asked = ~np.isnan(cut[:, 0])
        assert asked.sum() == 55 and (cut[asked] == whole[asked]).all()


def test_the_same_generator_spoils_the_same_run_the_same_way():
    assert (run(3)[1] == run(3)[1]).all()
