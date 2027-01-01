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
    (re.compile(r"(sk-or-[A-Za-z0-9_-]{12,})"), "[REDACTED]"),
    (re.compile(r"(nvapi-[A-Za-z0-9_-]{12,})"), "[REDACTED]"),
    (re.compile(r"(sk-[A-Za-z0-9_-]{12,})"), "[REDACTED]"),
    (re.compile(r"(hf_[A-Za-z0-9]{12,})"), "[REDACTED]"),
    (re.compile(r"(gsk_[A-Za-z0-9]{12,})"), "[REDACTED]"),
    (re.compile(r"(AIza[A-Za-z0-9_-]{12,})"), "[REDACTED]"),
    (re.compile(r"(AQ\.[A-Za-z0-9._-]{12,})"), "[REDACTED]"),
    (re.compile(r"(?<![A-Za-z0-9])(A(?:K|S)IA[0-9A-Z]{16})(?![A-Za-z0-9])"), "[REDACTED]"),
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


_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")


def _parse_legacy_ipv4(hostname: str) -> ipaddress.IPv4Address | None:
    """Parse canonical and legacy POSIX/Windows IPv4 spellings (decimal, hex, octal, short dotted)."""
    if not hostname:
        return None
    # Strip trailing root dot if any
    host = hostname.rstrip(".")
    parts = host.split(".")
    if not (1 <= len(parts) <= 4):
        return None

    parsed_parts: list[int] = []
    for part in parts:
        if not part:
            return None
        try:
            if part.lower().startswith("0x"):
                if len(part) == 2:
                    return None
                val = int(part, 16)
            elif len(part) > 1 and part.startswith("0") and part.isdigit():
                if any(ch not in "01234567" for ch in part):
                    return None
                val = int(part, 8)
            elif part.isdigit():
                val = int(part, 10)
            else:
                return None
        except ValueError:
            return None
        if val < 0:
            return None
        parsed_parts.append(val)

    # RFC/inet_aton rules: last part holds remaining bytes
    if len(parsed_parts) == 1:
        addr_int = parsed_parts[0]
        if addr_int > 0xFFFFFFFF:
            return None
        return ipaddress.IPv4Address(addr_int)

    for p in parsed_parts[:-1]:
        if p > 255:
            return None
    last = parsed_parts[-1]
    remaining_bits = 8 * (5 - len(parsed_parts))
    if last >= (1 << remaining_bits):
        return None
    addr_int = 0
    for idx, p in enumerate(parsed_parts[:-1]):
        addr_int |= p << (24 - 8 * idx)
    addr_int |= last
    return ipaddress.IPv4Address(addr_int)


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IP (including IPv4-mapped IPv6) targets non-public address space."""
    candidates: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ip_obj]
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        candidates.append(ip_obj.ipv4_mapped)
    for cand in candidates:
        if (
            cand.is_private
            or cand.is_loopback
            or cand.is_link_local
            or cand.is_reserved
            or cand.is_multicast
            or cand.is_unspecified
        ):
            return True
        if isinstance(cand, ipaddress.IPv4Address) and cand in _CGNAT_NETWORK:
            return True
    return False


def validate_http_url(
    url: str,
    *,
    allow_private_network: bool = False,
    allowed_schemes: tuple[str, ...] = ("http", "https"),
) -> str:
    """Validate an HTTP(S) URL and optionally block private/loopback/legacy-IP SSRF targets."""
    parsed = urlparse(url)
    if parsed.scheme.lower() not in allowed_schemes:
        raise SecurityError(
            f"Disallowed URL scheme {parsed.scheme!r}. Allowed: {allowed_schemes}"
        )
    if not parsed.netloc or not parsed.hostname:
        raise SecurityError(f"Invalid URL without hostname: {url!r}")

    if not allow_private_network:
        hostname = parsed.hostname
        ip_candidates: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
        try:
            ip_candidates.append(ipaddress.ip_address(hostname))
        except ValueError:
            legacy_ipv4 = _parse_legacy_ipv4(hostname)
            if legacy_ipv4 is not None:
                ip_candidates.append(legacy_ipv4)

        try:
            addr_infos = socket.getaddrinfo(hostname, None)
        except socket.gaierror:
            addr_infos = []

        for info in addr_infos:
            raw_ip = info[4][0]
            try:
                ip_candidates.append(ipaddress.ip_address(raw_ip))
            except ValueError:
                continue

        for ip_obj in ip_candidates:
            if _is_disallowed_ip(ip_obj):
                raise SecurityError(
                    f"Access to private/internal network address {ip_obj} is blocked by policy."
                )

    return url
