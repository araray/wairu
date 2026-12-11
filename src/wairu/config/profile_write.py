"""Atomically edit a local configuration profile."""

import os
import stat
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import NamedTemporaryFile


def _read(filename):
    try:
        if os.name == "nt":
            expected = filename.lstat()
            if expected.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise ValueError("The config profile changed. Run the command again.")
            flags = os.O_RDONLY | os.O_BINARY
        else:
            expected = None
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        descriptor = os.open(filename, flags)
        with os.fdopen(descriptor, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("Choose a regular TOML config file.")
            if expected is not None and not os.path.samestat(info, expected):
                raise ValueError("The config profile changed. Run the command again.")
            return stream.read(), stat.S_IMODE(info.st_mode), info.st_dev, info.st_ino
    except FileNotFoundError:
        return None


@contextmanager
def _lock_directory(path):
    if os.name == "nt":
        from wairu.config.windows_profile import lock_profile_directory

        with lock_profile_directory(path):
            yield None
        return

    import fcntl

    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        yield directory
    finally:
        os.close(directory)


def update_profile(logical: Path, transform, *, changed_message="The config profile changed. Run the command again.") -> Path:
    filename = logical.resolve()
    filename.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with _lock_directory(filename.parent) as directory:
        current = _read(filename)
        original, mode = current[:2] if current is not None else (b"", 0o600)
        updated = transform(logical, original)
        if updated == original:
            return filename
        temporary = None
        try:
            with NamedTemporaryFile(dir=filename.parent, prefix=".wairu-config-", delete=False) as stream:
                temporary = Path(stream.name)
                if directory is not None:
                    os.fchmod(stream.fileno(), mode)
                elif current is not None:
                    from wairu.config.windows_profile import copy_profile_access

                    copy_profile_access(filename, temporary)
                stream.write(updated)
                stream.flush()
                os.fsync(stream.fileno())
            if logical.resolve() != filename or _read(filename) != current:
                raise ValueError(changed_message)
            if directory is None and current is None:
                try:
                    temporary.rename(filename)
                except FileExistsError as exc:
                    raise ValueError(changed_message) from exc
            else:
                os.replace(temporary, filename)
            if directory is not None:
                os.fsync(directory)
        finally:
            if temporary is not None:
                with suppress(FileNotFoundError):
                    temporary.unlink()
    return filename
