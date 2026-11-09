import numpy as np
import pytest

from catch.sense.model import ArmModel

RNG = np.random.default_rng(0)
LO = np.array([-2.5, -1.5, -2.5, -2.8, -2.5, 0.2, -2.5])
HI = np.array([2.5, 1.5, 2.5, -0.3, 2.5, 3.5, 2.5])


def random_q(n):
    q = np.zeros((n, 9))
    q[:, :7] = RNG.uniform(LO, HI, size=(n, 7))
    q[:, 7:] = RNG.uniform(0.0, 0.04, size=(n, 1))
    return q


@pytest.fixture(scope="module")
def model():
    return ArmModel.load()


def mass_matrix(model, q):
    cols = [model.mass_times(q, np.tile(np.eye(7)[j], (len(q), 1))) for j in range(7)]
    return np.stack(cols, axis=2)


def test_mass_matrix_is_symmetric_positive_definite(model):
    M = mass_matrix(model, random_q(20))
    assert np.allclose(M, M.transpose(0, 2, 1), atol=1e-9)
    assert np.linalg.eigvalsh(M).min() > 1e-4


def test_power_equals_rate_of_kinetic_energy(model):
    """With no gravity and no outside force, joint power must equal d(KE)/dt."""
    t = np.linspace(0.0, 1.0, 2001)
    q0, amp = random_q(1)[0, :7] * 0.5, RNG.uniform(0.2, 0.5, 7)
    w, ph = RNG.uniform(2.0, 6.0, 7), RNG.uniform(0, 6.28, 7)
    q = np.zeros((len(t), 9))
    q[:, :7] = q0 + amp * np.sin(w * t[:, None] + ph)
    q[:, 7:] = 0.02
    qd = amp * w * np.cos(w * t[:, None] + ph)
    qdd = -amp * w * w * np.sin(w * t[:, None] + ph)
    power = np.sum(qd * model.rnea(q, qd, qdd), axis=1)
    ke = 0.5 * np.sum(qd * model.mass_times(q, qd), axis=1)
    dke = np.gradient(ke, t)
    inner = slice(5, -5)
    assert np.abs(power[inner] - dke[inner]).max() < 0.01 * np.abs(dke[inner]).max()


def test_jacobian_matches_finite_differences_of_tcp_position(model):
    q = random_q(5)
    J = model.jacobian(q)
    eps = 1e-6
    for j in range(7):
        dq = np.zeros_like(q)
        dq[:, j] = eps
        num = (model.fk(q + dq)["tcp_pos"] - model.fk(q - dq)["tcp_pos"]) / (2 * eps)
        assert np.allclose(J[:, :3, j], num, atol=1e-5)


def test_perturbed_changes_masses_within_bounds(model):
    m2 = model.perturbed(np.random.default_rng(1), k=1.0)
    ratio = m2.mass[model.mass > 0] / model.mass[model.mass > 0]
    assert np.all(np.abs(ratio - 1) <= 0.1 + 1e-9) and np.any(np.abs(ratio - 1) > 0.01)
    m8 = model.perturbed(np.random.default_rng(1), k=8.0)
    ratio8 = m8.mass[model.mass > 0] / model.mass[model.mass > 0]
    assert np.all(np.abs(ratio8 - 1) <= 0.5 + 1e-9)


def test_every_job_has_a_model_for_its_robot():
    from catch.sense.model import model_for_job
    from catch.world import JOBS
    for job in JOBS:
        assert model_for_job(job).mass.sum() > 10.0, job
    assert model_for_job("StackCube-v1").mass.sum() > model_for_job("PickCube-v1").mass.sum() + 0.5   # wrist camera


@pytest.mark.sim
@pytest.mark.parametrize("job", ["PickCube-v1", "StackCube-v1"])
def test_fk_matches_simulator_link_poses(job):
    from catch.sense.model import model_for_job
    from catch.sim import make_env
    model = model_for_job(job)
    env = make_env(job)
    env.reset(seed=0)
    art = env.unwrapped.agent.robot._objs[0]
    base = art.links[0].pose
    for q in random_q(5):
        art.set_qpos(q.astype(np.float32))
        fk = model.fk(q[None])
        for i, link in enumerate(art.links):
            rel = base.inv() * link.pose
            assert np.allclose(fk["pos"][i][0], rel.p, atol=1e-5), link.name
            assert np.allclose(fk["rot"][i][0], rel.to_transformation_matrix()[:3, :3], atol=1e-5), link.name
    env.close()
