"""Private, single-writer, immutable batch checkpoints on POSIX filesystems."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encoded(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False).encode("utf8")


def write(path, writer):
    # Flush before making a complete file visible. No existing checkpoint is overwritten.
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            writer(tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def put(path, data):
    write(path, lambda f: f.write(data))


def lock_config(path, config):
    data = encoded(config)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(
                "Incompatible checkpoint configuration. Use the same plan or a new directory."
            )
    else:
        put(path, data)


@contextmanager
def exclusive(path):
    path = Path(path)
    path.mkdir(mode=0o700, exist_ok=True, parents=True)
    if path.is_symlink() or path.stat().st_mode & 0o077:
        raise ValueError("Use a private directory with POSIX permissions 0700 for checkpoints.")
    with (path / ".lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Checkpoint already has a writer.") from exc
        yield path


def store_batch(root, index, config, item):
    stats, arrays = item
    meta = dict(index=index, plan=digest(encoded(config)), stats=stats)
    if arrays:
        dest = root / f"{index:08d}.npz"
        if dest.exists():
            # A previous writer may have stopped after the data link and before the metadata.
            with np.load(dest, allow_pickle=False) as z:
                if set(z.files) != set(arrays) or not all(
                    np.array_equal(z[k], v) for k, v in arrays.items()
                ):
                    raise ValueError("Orphaned data disagrees with replay.")
        else:
            write(dest, lambda f: np.savez_compressed(f, **arrays))
        meta["data"] = file_hash(dest)
    payload = encoded(meta)
    put(root / f"{index:08d}.json", encoded(dict(record=meta, checksum=digest(payload))))


def load_batch(root, index, config, arrays=False):
    file = root / f"{index:08d}.json"
    obj = json.loads(file.read_bytes())
    meta = obj["record"]
    if (
        digest(encoded(meta)) != obj["checksum"]
        or index != meta["index"]
        or digest(encoded(config)) != meta["plan"]
    ):
        raise ValueError("Checkpoint damaged or from another plan.")
    if config["panel"]:
        data = root / f"{index:08d}.npz"
        if file_hash(data) != meta["data"]:
            raise ValueError("Panel data checksum mismatch.")
        if arrays:
            with np.load(data, allow_pickle=False) as z:
                return meta["stats"], dict(z)
    return meta["stats"], None
