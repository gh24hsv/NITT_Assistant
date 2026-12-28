"""Content-addressed storage of raw source bytes.

Layout: ``<root>/objects/sha256/ab/cd/<sha256>``. Objects are written to a temporary
file in the target directory, fsynced, re-hashed and atomically renamed, so a partial
write is never visible under a final name. Identical bytes share one object.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path


class CorruptObjectError(Exception):
    """A stored object's bytes no longer match its name."""


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class RawStore:
    def __init__(self, data_dir: Path) -> None:
        self.root = data_dir / "objects" / "sha256"

    def path_for(self, sha256: str) -> Path:
        return self.root / sha256[:2] / sha256[2:4] / sha256

    def put(self, data: bytes) -> str:
        """Store bytes and return their sha256. Reuses an existing, verified object."""
        sha256 = sha256_hex(data)
        target = self.path_for(sha256)
        if target.exists():
            self.verify(sha256)
            return sha256
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".tmp-")
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            if _hash_file(tmp) != sha256:
                raise CorruptObjectError(f"write verification failed for {sha256}")
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
        return sha256

    def verify(self, sha256: str) -> None:
        """Raise if the object is missing or its bytes do not hash to its name."""
        path = self.path_for(sha256)
        if not path.is_file():
            raise CorruptObjectError(f"object {sha256} is missing")
        if _hash_file(path) != sha256:
            raise CorruptObjectError(f"object {sha256} is corrupted")

    def read(self, sha256: str) -> bytes:
        path = self.path_for(sha256)
        if not path.is_file():
            raise CorruptObjectError(f"object {sha256} is missing")
        data = path.read_bytes()
        if sha256_hex(data) != sha256:
            raise CorruptObjectError(f"object {sha256} is corrupted")
        return data
