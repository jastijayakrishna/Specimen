"""Atomic JSON, NPZ, and crash-safe CSV persistence helpers for deterministic research runs."""

import gzip
import json
import os
import sys
import tempfile
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from hashlib import file_digest, sha256
from importlib.metadata import version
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


def load_npz(path: Path) -> dict[str, np.ndarray]:
    """Load an NPZ archive into a plain dict while closing the underlying file handle."""
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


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


def save_npz_atomic(path: Path, blob: dict[str, Any]) -> None:
    """Atomically save a dictionary of arrays to an NPZ archive."""
    with atomic_output(path) as temporary, temporary.open("wb") as file:
        np.savez(file, **blob)


def save_rows(path: Path, states: Sequence[dict[str, Any]]) -> None:
    """Atomically save a list of row dicts to `path` as an NPZ archive and log progress."""
    if not states or not states[0] or any(state.keys() != states[0].keys() for state in states):
        raise ValueError(f"Empty or inconsistent checkpoint rows in {path}")
    blob = {key: np.array([state[key] for state in states]) for key in states[0]}
    save_npz_atomic(path, blob)
    print(path, len(states), flush=True)


def stored_rows(path: Path) -> list[dict[str, Any]]:
    """Load rows previously written by `save_rows`, or return an empty list if missing."""
    if not path.exists():
        return []
    saved = load_npz(path)
    if not saved or any(column.ndim == 0 for column in saved.values()):
        raise ValueError(f"Missing row dimension in {path}")
    count = len(next(iter(saved.values())))
    if any(len(column) != count for column in saved.values()):
        raise ValueError(f"Inconsistent column lengths in {path}")
    return [{key: saved[key][i].item() if np.ndim(saved[key][i]) == 0 else saved[key][i] for key in saved} for i in range(count)]


def keep(path: Path, count: int, make: Callable[[int], dict[str, Any]]) -> None:
    """Run `make(i)` for missing rows with 25-row atomic partial checkpoints; no-op once `path` exists."""
    if path.exists():
        return
    partial = path.with_name(path.stem + ".partial.npz")
    states = stored_rows(partial)
    if count <= 0 or len(states) > count:
        raise ValueError(f"Invalid row count for {path}: requested {count}, checkpoint has {len(states)}")
    for i in range(len(states), count):
        states.append(make(i))
        if i % 25 == 0 or i + 1 == count:
            save_rows(partial, states)
    _replace(partial, path)


def append_csv_row(path: Path, values: Iterable[Any]) -> None:
    """Append one comma-separated row and fsync to protect against mid-line crash truncation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(",".join(map(str, values)) + "\n")
        file.flush()
        os.fsync(file.fileno())


def read_csv_rows(path: Path, *, default_width: int, min_commas: int = 1, repair: bool = False) -> np.ndarray:
    """Load complete CSV rows, dropping (and optionally truncating) an incomplete trailing line."""
    empty = np.empty((0, default_width))
    if not path.exists() or path.stat().st_size == 0:
        return empty
    payload = path.read_bytes()
    lines = payload.splitlines(keepends=True)
    complete = [line for line in lines if line.endswith((b"\n", b"\r")) and line.count(b",") >= min_commas]
    if not complete:
        if len(lines) > 1:
            raise ValueError(f"Invalid CSV history in {path}")
        if repair:
            path.write_bytes(b"")
        return empty
    width = complete[0].count(b",") + 1
    bad_tail = not lines[-1].endswith((b"\n", b"\r")) or lines[-1].count(b",") != width - 1
    tail = lines.pop() if bad_tail else b""
    rows = np.loadtxt(lines, delimiter=",", ndmin=2) if lines else np.empty((0, width))
    if rows.shape[1] != width:
        raise ValueError(f"Invalid CSV row width in {path}")
    if repair and tail:
        with path.open("r+b") as file:
            file.truncate(len(payload) - len(tail))
            file.flush()
            os.fsync(file.fileno())
    return rows


def digest(paths: Iterable[Path | str]) -> str:
    """Compute a combined SHA-256 hex digest over all given files in order."""
    hashed = sha256()
    for path in paths:
        with Path(path).open("rb") as source:
            hashed.update(file_digest(source, "sha256").digest())
    return hashed.hexdigest()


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


class Checkpoint:
    """Resumable JSON checkpoint storing a frozen protocol plan and per-cohort row lists."""

    def __init__(self, path: Path, plan: Any) -> None:
        self.path = path
        self.plan = json.loads(json.dumps(plan, allow_nan=False))
        self.rows: dict[str, list[Any]] = {}
        self.made: dict[str, Any] | None = {"simulation": SIMULATION, "mujoco": version("mujoco"), "numpy": np.__version__}
        if path.exists():
            saved = read_json(path)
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
        with ProcessPoolExecutor(workers, initializer=unthrottled) as pool:
            results = iter(pool.map(record, tasks[len(self.rows.get(part, [])):]))
            return self.collect(part, tasks, lambda _: next(results))

    def save(self) -> None:
        """Persist the frozen plan, collected rows and the versions that made them, atomically; a legacy file stays unstamped."""
        write_json(self.path, {"plan": self.plan, "rows": self.rows} | ({} if self.made is None else {"made": self.made}))
