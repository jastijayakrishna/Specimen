"""Atomic JSON persistence and resumable checkpoints for deterministic research runs."""

import gzip
import hashlib
import json
import os
import sys
import tempfile
import threading
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from importlib.metadata import version
from multiprocessing import parent_process
from pathlib import Path
from time import sleep
from typing import Any

import numpy as np

SIMULATION = 2   # raised by hand when a code fix changes simulated numbers (2: the 2026-12-21 audit's C1-C3)


def read_json(path: Path) -> Any:
    """Read and parse a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def read_trials(path: Path) -> Any:
    """Read a gzipped JSON archive of trials."""
    return json.loads(gzip.decompress(path.read_bytes()))


def write_trials(path: Path, trials: Any) -> None:
    """Atomically write a gzipped JSON archive of trials (rejecting NaN/Infinity): the same trials give the same bytes."""
    data = gzip.compress(json.dumps(trials, allow_nan=False).encode(), mtime=0)
    with atomic_output(path) as temporary:
        temporary.write_bytes(data)


def write_json(path: Path, result: Any) -> None:
    """Atomically write JSON (rejecting NaN/Infinity) only if the serialized bytes changed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if path.is_file() and path.read_text(encoding="utf-8") == data:
        return
    with atomic_output(path) as temporary:
        temporary.write_text(data, encoding="utf-8")


def _replace(source: Path, destination: Path) -> None:
    """Retry brief Windows sharing conflicts while keeping an atomic publication boundary."""
    for attempt in range(6):
        try:
            source.replace(destination)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 5:
                raise
            sleep(0.01 * 2**attempt)


@contextmanager
def atomic_output(path: Path) -> Iterator[Path]:
    """Publish a completed output with one rename, using a private sibling per writer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        _replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def unthrottled() -> None:
    """Windows 11 runs windowless processes in efficiency mode, on its efficiency cores only: a pool ran 3.7x slower. Opt out. Changes
    which cores run the work, never its numbers."""
    if sys.platform == "win32":
        import ctypes
        import warnings

        kernel = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel.GetCurrentProcess.restype = ctypes.c_void_p   # a 64-bit handle; the default int cuts it to an invalid one
        state = (ctypes.c_ulong * 3)(1, 0x1 | 0x4, 0)   # version 1; execution speed and timer resolution controlled, neither throttled
        if not kernel.SetProcessInformation(ctypes.c_void_p(kernel.GetCurrentProcess()), 4, ctypes.byref(state), ctypes.sizeof(state)):
            warnings.warn("could not turn off power throttling: this pool may run on the efficiency cores only", stacklevel=1)


def start_worker() -> None:
    """Start of every pool process. When the run that started it is killed it ends too, instead of staying behind with its memory."""
    unthrottled()
    if run := parent_process():
        threading.Thread(target=lambda: (run.join(), os._exit(1)), daemon=True).start()


def code() -> str:
    """A fingerprint of the robot code, line endings aside."""
    files = sorted(Path(__file__).parent.rglob("*.py"), key=lambda f: f.relative_to(Path(__file__).parent).as_posix())
    return hashlib.sha256(b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in files)).hexdigest()[:12]


class Checkpoint:
    """Resumable JSON checkpoint storing a frozen protocol plan and per-cohort row lists."""

    def __init__(self, path: Path, plan: Any) -> None:
        self.path = path
        self.plan = json.loads(json.dumps(plan, allow_nan=False))
        self.rows: dict[str, list[Any]] = {}
        self.made: dict[str, Any] | None = {"simulation": SIMULATION, "mujoco": version("mujoco"), "numpy": np.__version__, "code": code()}
        if path.exists():
            try:
                saved = read_json(path)
                saved["plan"], saved["rows"]
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path} is damaged or not a checkpoint: delete it to start this run again") from error
            if saved["plan"] != self.plan:
                raise ValueError(f"The plan for {path} changed. Choose a new --run-dir.")
            made = saved.get("made")
            if made is None:
                warnings.warn(f"{path} predates recorded code versions: its rows are used as saved", stacklevel=2)
            elif made["simulation"] != SIMULATION:
                raise ValueError(f"{path} was simulated by code version {made['simulation']}, not {SIMULATION}: its rows are stale. Choose a new --run-dir.")
            elif made != self.made:
                warnings.warn(f"{path} was written with {made}, this run has {self.made}", stacklevel=2)
            self.made, self.rows = made, saved["rows"]

    def collect(self, part: str, cases: Sequence[Any] | Iterable[Any], record: Callable[[Any], Any]) -> list[Any]:
        """Collect `record(case)` for remaining items in `cases`, flushing to disk every 8 rows."""
        case_list = list(cases)
        rows = self.rows.setdefault(part, [])
        if len(rows) > len(case_list):
            raise ValueError(f"Checkpoint {self.path} has too many {part} rows")
        if len(rows) == len(case_list):
            return rows
        try:
            for case in case_list[len(rows):]:
                rows.append(record(case))
                if len(rows) % 8 == 0:
                    self.save()
        finally:
            self.save()
        return rows

    def collect_in(self, part: str, tasks: Sequence[Any], record: Callable[[Any], Any], workers: int) -> list[Any]:
        """collect, with the remaining tasks run by `record` in a pool of `workers` processes."""
        with ProcessPoolExecutor(workers, initializer=start_worker) as pool:
            results = iter(pool.map(record, tasks[len(self.rows.get(part, [])):]))
            return self.collect(part, tasks, lambda _: next(results))

    def save(self) -> None:
        """Persist the frozen plan, collected rows and the versions that made them, atomically; a legacy file stays unstamped."""
        write_json(self.path, {"plan": self.plan, "rows": self.rows} | ({} if self.made is None else {"made": self.made}))
