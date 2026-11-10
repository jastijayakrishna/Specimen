from catch import world


def test_spec_jobs_present_with_roles():
    assert world.PRACTICE == ["PickCube-v1", "PushCube-v1", "StackCube-v1"]
    assert world.NEW == ["LiftPegUpright-v1", "PullCubeTool-v1", "PokeCube-v1",
                         "PegInsertionSide-v1", "StackPyramid-v1"]
    assert world.SPARES == ["PushT-v1", "RollBall-v1"]
    assert world.JOBS["PushCube-v1"].grasp is False
    assert world.JOBS["PickCube-v1"].grasp is True


def test_seed_is_deterministic():
    assert world.seed("gate", "PickCube-v1", 3) == world.seed("gate", "PickCube-v1", 3)


def test_seed_ranges_never_overlap():
    seen = {}
    for use in world.SEED_BASE:
        for job in world.JOBS:
            for i in (0, world.SEEDS_PER_JOB - 1):
                s = world.seed(use, job, i)
                assert s not in seen, (use, job, i, seen.get(s))
                seen[s] = (use, job, i)


def test_seed_rejects_out_of_range_index():
    import pytest
    with pytest.raises(ValueError):
        world.seed("gate", "PickCube-v1", world.SEEDS_PER_JOB)


def test_motion_planning_demos_are_declared_only_where_maniskill_hosts_them():
    # Checked 2026-11-10 by downloading every job's demos: LiftPegUpright and PokeCube come with RL demos only.
    hosted = {"PickCube-v1", "PushCube-v1", "StackCube-v1", "PullCubeTool-v1", "PegInsertionSide-v1", "StackPyramid-v1"}
    assert {j for j, job in world.JOBS.items() if job.demo_source == "motionplanning"} == hosted


def test_the_large_normal_sample_for_false_alarms_has_its_own_seed_range():
    assert world.seed("false_alarms", "PickCube-v1", 0) not in {world.seed(use, "PickCube-v1", 0)
                                                               for use in world.SEED_BASE if use != "false_alarms"}
