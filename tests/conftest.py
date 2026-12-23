"""Without Unitree's downloaded walkers the tests that need them are skipped with the reason; in CI, where they must be there, they fail."""

import os
from collections.abc import Generator

import pytest

from robot.walker import NoWalkers


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call() -> Generator[None, None, None]:
    try:
        return (yield)
    except NoWalkers as missing:
        if os.environ.get("CI"):
            raise
        pytest.skip(str(missing))


pytest_runtest_setup = pytest_runtest_call      # fixtures need them too
