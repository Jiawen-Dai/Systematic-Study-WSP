"""Shared validation, locking and socket helpers used by the staged evaluator."""
from pathlib import Path
import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import socketserver
import stat
import struct
import sys
import tempfile
import threading
import zipfile
import numpy as np


MAX_UPLOAD = 64 * 1024 * 1024
MAX_NOTE = 1200
HEX = re.compile(r"[0-9a-f]{64}")
CHUNK = 1024 * 1024


class Rejected(ValueError):
    """A message safe to send to the participant."""


def require(condition, message):
    if not condition:
        raise Rejected(message)


def checked_note(note):
    require(isinstance(note, str) and note.strip() and len(note.encode("utf8")) <= MAX_NOTE,
            "Supply a pre-score note of 1 to 1200 UTF-8 bytes.")
    return note


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(CHUNK), b""):
            h.update(data)
    return h.hexdigest()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_state(file, state):
    with tempfile.NamedTemporaryFile("w", dir=file.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(state, out, allow_nan=False, indent=2)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, file)
        sync_dir(file.parent)
    finally:
        tmp.unlink(missing_ok=True)


def schema_from_template(file):
    with np.load(file, allow_pickle=False) as z:
        return {name + ".npy": z[name].shape for name in z.files}


def validate_npz(path, schema):
    """Bound the ZIP index and inspect NPY headers before allocating any payload."""
    with path.open("rb") as raw:
        raw.seek(0, 2)
        size = raw.tell()
        require(22 <= size <= MAX_UPLOAD, "Invalid archive size.")
        raw.seek(-22, 2)
        sig, disk, cd_disk, per_disk, count, cd_bytes, offset, comment = struct.unpack(
            "<4s4H2IH", raw.read(22))
        require(sig == b"PK\x05\x06" and disk == cd_disk == comment == 0
                and count == per_disk == len(schema) and cd_bytes <= 65536
                and offset + cd_bytes == size - 22, "Invalid ZIP directory.")
        # Check the count in the actual directory as well as the EOCD.
        with zipfile.ZipFile(raw) as z:
            infos = z.infolist()
            require(len(infos) == len(schema) and {i.filename for i in infos} == set(schema),
                    "Archive keys must match the backbone template.")
            for info in infos:
                shape = schema[info.filename]
                nbytes = 4 * math.prod(shape)
                require(info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                        and not info.flag_bits & 1 and nbytes < info.file_size <= nbytes + 4096,
                        "Invalid tensor size or ZIP compression.")
                with z.open(info) as f:
                    version = np.lib.format.read_magic(f)
                    require(version in ((1, 0), (2, 0)), "Unsupported NPY header.")
                    reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                              else np.lib.format.read_array_header_2_0)
                    actual, _, dtype = reader(f, max_header_size=4096)
                    require(actual == shape and dtype.str == "<f4" and f.tell() + nbytes == info.file_size,
                            "Shape or dtype does not match the template.")
                    left = nbytes
                    while left:
                        part = f.read(min(left, CHUNK))
                        require(part and len(part) % 4 == 0 and np.isfinite(np.frombuffer(part, dtype="<f4")).all(),
                                "Invalid or nonfinite tensor.")
                        left -= len(part)
                    require(f.read(1) == b"", "Trailing tensor bytes.")


def checked_score(raw):
    targets = raw["targets"]
    if type(targets) is not int or targets <= 0:
        raise RuntimeError("Scorer returned an invalid target count")
    nll = raw.get("mean_nll")
    ppl = raw.get("ppl")
    overflow = raw.get("score_status", raw.get("status")) == "numeric_overflow"
    if overflow:
        nll = float(nll) if nll is not None and math.isfinite(nll) else None
        return dict(score_status="numeric_overflow", mean_nll=nll, ppl=None, targets=targets)
    if not (isinstance(nll, (int, float)) and math.isfinite(nll) and nll >= 0):
        raise RuntimeError("Missing numerical status from scorer")
    if ppl is None and nll > math.log(sys.float_info.max):
        return dict(score_status="numeric_overflow", mean_nll=nll, ppl=None, targets=targets)
    if not (isinstance(ppl, (int, float)) and math.isfinite(ppl) and ppl >= 1
            and math.isclose(math.log(ppl), nll, rel_tol=1e-6, abs_tol=1e-6)):
        raise RuntimeError("Inconsistent PPL from scorer")
    return dict(score_status="ok", mean_nll=nll, ppl=ppl, targets=targets)


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    request_queue_size = 16

    def __init__(self, endpoint, store, handler):
        self.store = store
        self.slots = threading.BoundedSemaphore(5)
        super().__init__(str(endpoint), handler)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


@contextlib.contextmanager
def exclusive(root):
    with (root / "server.lock").open("a+b") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This run already has a server or organizer operation in progress.")
        yield
