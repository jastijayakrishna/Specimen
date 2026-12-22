"""Cross-platform file locks to bound concurrent MuJoCo walkers and prevent overlapping cell runs."""

import os
from pathlib import Path
from typing import Any

from robot.paths import DATA

CLAIM_DATA = DATA / "claim"


def walker_slots() -> int:
    """Return how many walkers may load concurrently (controlled by CLAIM_SLOTS, default 1)."""
    try:
        return max(1, int(os.environ.get("CLAIM_SLOTS", "1")))
    except ValueError:
        return 1


def _lock_file(path: Path) -> Any:
    """Acquire an exclusive non-blocking lock on `path`; returns open file handle or None."""
    path.parent.mkdir(parents=True, exist_ok=True)
    file = path.open("a+b")
    if file.seek(0, os.SEEK_END) == 0:
        file.write(b"\0")
        file.flush()
    file.seek(0)
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        file.close()
        return None
    return file


def _unlock_file(file: Any) -> None:
    """Release a lock acquired by `_lock_file` and close its handle."""
    try:
        file.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(file.fileno(), fcntl.LOCK_UN)
    finally:
        file.close()


class one_walker:
    """Context manager limiting concurrent MuJoCo walker processes to CLAIM_SLOTS."""

    def __init__(self, directory: Path | None = None) -> None:
        self.directory = CLAIM_DATA if directory is None else directory
        self.file: Any = None

    def __enter__(self) -> "one_walker":
        for slot in range(walker_slots()):
            file = _lock_file(self.directory / f".walker.{slot}.lock")
            if file is not None:
                self.file = file
                return self
        raise SystemExit(
            "A recording is already running in every slot. Start the next piece when one exits. "
            "Several at once ran out of memory and lost the unsaved runs."
        )

    def __exit__(self, *args: Any) -> None:
        _unlock_file(self.file)


class job_lock:
    """Per-cell exclusive lock preventing two processes from writing the same checkpoint."""

    def __init__(self, directory: Path, part: str, arg: Any) -> None:
        name = f".{part}-{arg if arg is not None else 'none'}.lock"
        self.path = directory / name
        self.file: Any = None

    def __enter__(self) -> "job_lock":
        self.file = _lock_file(self.path)
        if self.file is None:
            raise SystemExit(f"A recording is already running for {self.path.stem}.")
        return self

    def __exit__(self, *args: Any) -> None:
        _unlock_file(self.file)
