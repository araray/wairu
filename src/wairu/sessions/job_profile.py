"""Bind the configuration layers reviewed for a guarded background job."""

import re
from pathlib import Path

from wairu.sessions.journal import contract_digest

_PORTABLE_DEFAULTS = "v2:"
_STAMP = re.compile(r"(?:v2:)?[0-9a-f]{64}")


def valid_job_profile_stamp(stamp):
    return isinstance(stamp, str) and _STAMP.fullmatch(stamp) is not None


def _file_identity(path):
    try:
        revision = path.stat()
    except FileNotFoundError:
        return [str(path), None]
    return [str(path), revision.st_dev, revision.st_ino, revision.st_size,
            revision.st_mtime_ns, revision.st_ctime_ns]


def job_profile_stamp(effective, *, expected=None, legacy=False):
    """Use the receipt's format when rechecking an already approved profile."""
    if expected is not None and not valid_job_profile_stamp(expected):
        raise ValueError("Invalid background job profile stamp")
    portable = not legacy and (expected is None or expected.startswith(_PORTABLE_DEFAULTS))
    identities = [
        ["bundled-default", layer.bundled_sha256] if portable and layer.bundled_sha256 is not None
        else _file_identity(layer.path)
        for layer in effective.layers
    ]
    identities.append(_file_identity(Path.home() / ".config/llmcore/config.toml"))
    try:
        from dotenv import find_dotenv
    except ImportError:
        pass
    else:
        if dotenv_file := find_dotenv(usecwd=True):
            identities.append(_file_identity(Path(dotenv_file)))
    digest = contract_digest({"layers": identities})
    return _PORTABLE_DEFAULTS + digest if portable else digest
