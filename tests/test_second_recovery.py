import pytest

from robot.core import realistic_walker, respond
from robot.new_moves import alarm
from robot.second_recovery import recover
from robot.selector import menu


@pytest.mark.sim
def test_without_a_second_recovery_the_run_is_the_first_recovery_exactly() -> None:
    walker, gyro = realistic_walker("h1")
    levers = menu("h1")
    for seed in (900_970, 900_971, 900_972):
        at = alarm(walker, gyro, seed, 1.5)
        assert at is not None
        for name in ("realistic_0", "self_found_0"):
            assert recover(at, levers[name], levers["realistic_0"], None) == respond(at, levers[name])
