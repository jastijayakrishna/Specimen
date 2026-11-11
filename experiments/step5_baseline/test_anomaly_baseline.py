import numpy as np
import pytest

from experiments.step5_baseline.anomaly_baseline import RND, Mahalanobis

ROWS, ODD_ROW = 150, 100


def run(seed):
    """Made-up sensed signals of a normal run: noise around a half-open gripper and a slowly moving hand."""
    rng = np.random.default_rng(seed)
    return {"width": rng.normal(0.04, 0.002, ROWS), "grasped": rng.random(ROWS) < 0.5,
            "force": rng.normal(0, 1, (ROWS, 6)), "tau_ext": rng.normal(0, 1, (ROWS, 7)),
            "cmd_pos": rng.normal(0, 0.001, (ROWS, 3)).cumsum(axis=0), "close_cmd": rng.random(ROWS) < 0.5}


TRAIN = [run(i) for i in range(20)]


@pytest.fixture(scope="module", params=[Mahalanobis(use_arm=False), RND(use_arm=False, seed=0)], ids=["mahalanobis", "rnd"])
def detector(request):
    return request.param.fit(TRAIN)


def test_each_detector_scores_an_obviously_abnormal_row_above_every_normal_row(detector):
    normal, odd = run(50), run(50)
    odd["width"][ODD_ROW] = 0.5
    assert detector.score(odd)[ODD_ROW] > detector.score(normal).max()


def test_changing_a_later_row_does_not_change_earlier_scores(detector):
    a, b = run(51), run(51)
    for key in b:
        b[key][ODD_ROW:] = run(52)[key][ODD_ROW:]
    assert np.array_equal(detector.score(a)[:ODD_ROW], detector.score(b)[:ODD_ROW])
    assert not np.array_equal(detector.score(a)[ODD_ROW:], detector.score(b)[ODD_ROW:])


def test_the_same_seed_gives_the_same_rnd_detector():
    first, second = RND(use_arm=False, seed=3).fit(TRAIN), RND(use_arm=False, seed=3).fit(TRAIN)
    assert np.array_equal(first.score(run(53)), second.score(run(53)))


def test_only_the_arm_feature_set_feels_a_push_on_the_arm():
    normal, pushed = run(54), run(54)
    pushed["force"][ODD_ROW] += 30.0
    gripper, arm = Mahalanobis(use_arm=False).fit(TRAIN), Mahalanobis(use_arm=True).fit(TRAIN)
    assert np.array_equal(gripper.score(pushed), gripper.score(normal))
    assert arm.score(pushed)[ODD_ROW] > arm.score(normal).max()
