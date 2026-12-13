"""Security utilities: PBKDF2 password hashing, HMAC tokens, and RBAC checks."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Any

from config.settings import AUTH_SECRET_KEY, ROLES


def hash_password(password: str, salt: bytes | None = None) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a random salt."""
    if salt is None:
        salt = os.urandom(16)
    derived = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"{base64.b64encode(salt).decode()}${base64.b64encode(derived).decode()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 hash."""
    try:
        salt_b64, hash_b64 = stored_hash.split("$", 1)
        salt = base64.b64decode(salt_b64.encode())
        expected = base64.b64decode(hash_b64.encode())
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def create_access_token(username: str, role: str, ttl_seconds: int = 86400) -> str:
    """Create a signed HMAC-SHA256 session token."""
    payload = {
        "sub": username,
        "role": role,
        "exp": int(time.time()) + ttl_seconds,
    }
    payload_bytes = base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8"))
    sig = hmac.new(
        AUTH_SECRET_KEY.encode("utf-8"),
        payload_bytes,
        hashlib.sha256,
    ).hexdigest()
    return f"{payload_bytes.decode('utf-8')}.{sig}"


def verify_access_token(token: str) -> dict[str, Any] | None:
    """Validate an HMAC-SHA256 session token and return its payload if valid."""
    try:
        payload_part, sig_part = token.split(".", 1)
        expected_sig = hmac.new(
            AUTH_SECRET_KEY.encode("utf-8"),
            payload_part.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(sig_part, expected_sig):
            return None
        payload = json.loads(base64.urlsafe_b64decode(payload_part.encode("utf-8")).decode("utf-8"))
        if payload.get("exp", 0) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def get_allowed_pages(role: str) -> list[str]:
    """Return dashboard pages permitted for the given user role."""
    role_info = ROLES.get(role)
    if not role_info:
        return ["AI Command Center"]
    return list(role_info["pages"])


def is_page_allowed(role: str, page_name: str) -> bool:
    """Check whether a role has access to a specific dashboard page."""
    return page_name in get_allowed_pages(role)
