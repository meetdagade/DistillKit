"""Security utilities: secret redaction, safe path resolution, and SSRF protection."""

from __future__ import annotations

import ipaddress
import re
import socket
from pathlib import Path
from urllib.parse import urlparse

from distillkit.core.exceptions import SecurityError

_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), r"\1[REDACTED]"),
    # AWS access key IDs (long-term AKIA, temporary ASIA)
    (re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])"), "[REDACTED]"),
    # GitHub tokens: classic (ghp_, gho_, ghu_, ghs_, ghr_) and fine-grained (github_pat_)
    (re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})"), "[REDACTED]"),
    (re.compile(r"(sk-or-[A-Za-z0-9_-]{12,})"), "[REDACTED]"),
    (re.compile(r"(nvapi-[A-Za-z0-9_-]{12,})"), "[REDACTED]"),
    (re.compile(r"(sk-[A-Za-z0-9_-]{12,})"), "[REDACTED]"),
    (re.compile(r"(hf_[A-Za-z0-9]{12,})"), "[REDACTED]"),
    (re.compile(r"(gsk_[A-Za-z0-9]{12,})"), "[REDACTED]"),
    (re.compile(r"(AIza[A-Za-z0-9_-]{12,})"), "[REDACTED]"),
    (re.compile(r"(AQ\.[A-Za-z0-9._-]{12,})"), "[REDACTED]"),
    # Z.ai / Zhipu dot-separated API keys (e.g. 32-hex.16-alnum) without matching hostnames
    (
        re.compile(
            r"(?<![A-Za-z0-9._-])((?=[A-Za-z0-9]*[0-9])[A-Za-z0-9]{16,}\.[A-Za-z0-9_-]{8,})(?![A-Za-z0-9._-])"
        ),
        "[REDACTED]",
    ),
    (
        re.compile(
            r"([\"']?(?:api_key|apikey|x-goog-api-key|token|secret|password|authorization)[\"']?\s*[:=]\s*[\"']?)([^\"'\s,}]+)",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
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
    for pattern, repl in _SECRET_PATTERNS:
        result = pattern.sub(repl, result)
    return result


def safe_resolve_path(base_dir: Path, *parts: str) -> Path:
    """Resolve a path strictly inside base_dir, preventing path traversal."""
    base = base_dir.resolve()
    target = base
    for part in parts:
        if "\x00" in part:
            raise SecurityError(f"Null byte in path segment: {part!r}")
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
