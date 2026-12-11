"""Atomically edit a local configuration profile."""

import os
import stat
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile


def _read(filename):
    try:
        descriptor = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("Choose a regular TOML config file.")
            return stream.read(), stat.S_IMODE(info.st_mode)
    except FileNotFoundError:
        return b"", 0o600


def update_profile(logical: Path, transform, *, changed_message="The config profile changed. Run the command again.") -> Path:
    import fcntl

    filename = logical.resolve()
    filename.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    directory = os.open(filename.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        original, mode = _read(filename)
        updated = transform(logical, original)
        if updated == original:
            return filename
        temporary = None
        try:
            with NamedTemporaryFile(dir=filename.parent, prefix=".wairu-config-", delete=False) as stream:
                temporary = Path(stream.name)
                os.fchmod(stream.fileno(), mode)
                stream.write(updated)
                stream.flush()
                os.fsync(stream.fileno())
            if logical.resolve() != filename or _read(filename) != (original, mode):
                raise ValueError(changed_message)
            os.replace(temporary, filename)
            os.fsync(directory)
        finally:
            if temporary is not None:
                with suppress(FileNotFoundError):
                    temporary.unlink()
    finally:
        os.close(directory)
    return filename
