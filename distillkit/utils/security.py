"""Security utilities: secret redaction, safe path resolution, and SSRF protection."""

from __future__ import annotations

import ipaddress
import re
import socket
from pathlib import Path
from urllib.parse import urlparse

from distillkit.core.exceptions import SecurityError

_SECRET_PATTERNS = [
    re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(r"(sk-[A-Za-z0-9]{12,})"),
    re.compile(r"(hf_[A-Za-z0-9]{12,})"),
    re.compile(r"([\"']?(?:api_key|apikey|token|secret|password|authorization)[\"']?\s*[:=]\s*[\"']?)([^\"'\s,}]+)", re.IGNORECASE),
]


def redact_secrets(text: str, extra_secrets: list[str] | None = None) -> str:
    """Redact API keys, bearer tokens, and sensitive credentials from text."""
    if not text:
        return text
    result = text
    if extra_secrets:
        for secret in extra_secrets:
            if secret and len(secret) >= 4:
                result = result.replace(secret, "[REDACTED]")
    result = _SECRET_PATTERNS[0].sub(r"\1[REDACTED]", result)
    result = _SECRET_PATTERNS[1].sub("[REDACTED]", result)
    result = _SECRET_PATTERNS[2].sub("[REDACTED]", result)
    result = _SECRET_PATTERNS[3].sub(r"\1[REDACTED]", result)
    return result


def safe_resolve_path(base_dir: Path, *parts: str) -> Path:
    """Resolve a path strictly inside base_dir, preventing path traversal."""
    base = base_dir.resolve()
    target = base
    for part in parts:
        cleaned = part.strip().replace("\\", "/")
        if ".." in cleaned.split("/"):
            raise SecurityError(f"Path traversal detected in segment: {part!r}")
        target = target / cleaned
    resolved = target.resolve()
    try:
        resolved.relative_to(base)
    except ValueError as exc:
        raise SecurityError(
            f"Resolved path {resolved} escapes base directory {base}."
        ) from exc
    return resolved


def validate_http_url(
    url: str,
    *,
    allow_private_network: bool = False,
    allowed_schemes: tuple[str, ...] = ("http", "https"),
) -> str:
    """Validate an HTTP(S) URL and optionally block private/loopback SSRF targets."""
    parsed = urlparse(url)
    if parsed.scheme.lower() not in allowed_schemes:
        raise SecurityError(
            f"Disallowed URL scheme {parsed.scheme!r}. Allowed: {allowed_schemes}"
        )
    if not parsed.netloc or not parsed.hostname:
        raise SecurityError(f"Invalid URL without hostname: {url!r}")

    if not allow_private_network:
        hostname = parsed.hostname
        try:
            addr_infos = socket.getaddrinfo(hostname, None)
        except socket.gaierror:
            # Allow unresolved hostnames to fail naturally at request time unless literal IP
            addr_infos = []

        ip_candidates: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
        try:
            ip_candidates.append(ipaddress.ip_address(hostname))
        except ValueError:
            pass

        for info in addr_infos:
            raw_ip = info[4][0]
            try:
                ip_candidates.append(ipaddress.ip_address(raw_ip))
            except ValueError:
                continue

        for ip_obj in ip_candidates:
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_reserved
                or ip_obj.is_multicast
            ):
                raise SecurityError(
                    f"Access to private/internal network address {ip_obj} is blocked by policy."
                )

    return url
