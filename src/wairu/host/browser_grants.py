"""Process-local delegated browser access for a configured HTTPS tunnel."""

from dataclasses import dataclass
from hashlib import sha256
from secrets import token_hex
from time import monotonic, time
from urllib.parse import urlsplit
from uuid import uuid4

_MAX_GRANTS = 32


def share_address(origin: str) -> tuple[str, str]:
    """Validate and normalize one HTTPS origin and its exact HTTP authority."""
    if not origin.isascii() or any(not char.isprintable() or char.isspace() for char in origin):
        raise ValueError("Use an HTTPS origin for --share-origin")
    if any(char in origin for char in "%\\?#"):
        raise ValueError("Use an HTTPS origin without a path, query or fragment")
    try:
        parsed = urlsplit(origin)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Use an HTTPS origin with a valid authority") from exc
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.path not in ("", "/") or port == 0):
        raise ValueError("Use an HTTPS origin for --share-origin")
    host = parsed.hostname
    if ":" in host:
        host = f"[{host}]"
    elif any(not (character.isalnum() or character in ".-") for character in host):
        raise ValueError("Use an HTTPS origin with a DNS name or IP address")
    if parsed.netloc.lower() != (host if port is None else f"{host}:{port}"):
        raise ValueError("Use a canonical authority for the HTTPS origin")
    authority = host if port in (None, 443) else f"{host}:{port}"
    return f"https://{authority}", authority


@dataclass(frozen=True)
class BrowserGrant:
    id: str
    kind: str
    record_id: str
    role: str
    expires_at: int
    deadline: float
    fingerprint: bytes

    def view(self):
        return {field: getattr(self, field) for field in ("id", "kind", "record_id", "role", "expires_at")}


class BrowserGrants:
    def __init__(self):
        self._grants: dict[bytes, BrowserGrant] = {}

    def _prune(self):
        now = monotonic()
        self._grants = {key: grant for key, grant in self._grants.items() if now < grant.deadline}

    def issue(self, kind: str, record_id: str, role: str, minutes: int):
        self._prune()
        if len(self._grants) >= _MAX_GRANTS:
            raise ValueError("Revoke an existing link before creating another")
        secret = token_hex(32)
        key = sha256(secret.encode("ascii")).digest()
        lifetime = minutes * 60
        grant = BrowserGrant(uuid4().hex, kind, record_id, role, int(time()) + lifetime, monotonic() + lifetime, key)
        self._grants[key] = grant
        return grant, secret

    def authenticate(self, secret: str):
        grant = self._grants.get(sha256(secret.encode("ascii")).digest())
        return grant if grant is not None and self.active(grant) else None

    def active(self, grant: BrowserGrant):
        return self._grants.get(grant.fingerprint) is grant and monotonic() < grant.deadline

    def list(self):
        self._prune()
        return [grant.view() for grant in self._grants.values()]

    def revoke(self, grant_id: str):
        for key, grant in self._grants.items():
            if grant.id == grant_id:
                del self._grants[key]
                break
