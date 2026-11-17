"""Fetch single recordings out of REASSEMBLE's 55 GiB data.zip by HTTP range requests.

Each recording is 0.1 to 3.3 GB, nearly all of it video, audio and event-camera data. Only the
robot signals, their timestamps and the segment labels are kept; the full file is then deleted.
The server gives a connection under 0.1 MB/s, so a block is read over several connections.

    .venv/Scripts/python.exe -m experiments.step6_real_robot.fetch 2025-01-11-14-43-37 2025-01-10-15-39-56
"""
import io
import shutil
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py

URL = "https://researchdata.tuwien.ac.at/api/records/0ewrv-8cb44/files/data.zip/content"
DATA = Path(__file__).parents[2] / "data" / "reassemble"
CONNECTIONS = 8
PART = 2 << 20          # bytes per request


class RemoteFile(io.RawIOBase):
    """A file on a web server, read by range requests: enough of a file for zipfile."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        self.pool = ThreadPoolExecutor(CONNECTIONS)
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def _part(self, start, end):
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        with urllib.request.urlopen(request) as r:
            return r.read()

    def readinto(self, buffer):
        end = min(self.pos + len(buffer), self.size)
        starts = range(self.pos, end, PART)
        data = b"".join(self.pool.map(self._part, starts, [min(s + PART, end) for s in starts]))
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def keep_robot_signals(full, out):
    """Copy the robot signals, their timestamps and the segment labels from a full recording."""
    with h5py.File(full) as src, h5py.File(out, "w") as dst:
        src.copy("robot_state", dst)
        src.copy("segments_info", dst)
        stamps = dst.create_group("timestamps")
        for name in src["robot_state"]:
            src.copy(f"timestamps/{name}", stamps)


def fetch(names):
    archive = zipfile.ZipFile(RemoteFile(URL))
    for name in names:
        full = DATA / f"{name}.h5.part"
        with archive.open(f"data/{name}.h5") as src, open(full, "wb") as dst:    # zipfile checks the CRC
            shutil.copyfileobj(src, dst, CONNECTIONS * PART)
        keep_robot_signals(full, DATA / f"{name}.h5")
        full.unlink()
        print(name, flush=True)


if __name__ == "__main__":
    fetch(sys.argv[1:])
