"""SSRF checks for IPv6, link-local, shared-range and cloud metadata addresses."""

import pytest

from distillkit.core.exceptions import SecurityError
from distillkit.utils.security import validate_http_url


@pytest.mark.parametrize(
    "host",
    [
        "127.0.0.1",
        "0.0.0.0",
        "10.0.0.1",
        "169.254.169.254",
        "100.64.0.1",
        "100.100.100.200",
        "[::1]",
        "[fe80::1]",
        "[fd00:ec2::254]",
        "[::ffff:127.0.0.1]",
        "[::ffff:169.254.169.254]",
        "[::ffff:100.100.100.200]",
    ],
)
def test_internal_address_is_blocked(host: str) -> None:
    with pytest.raises(SecurityError):
        validate_http_url(f"http://{host}/latest/meta-data/")


@pytest.mark.parametrize("host", ["8.8.8.8", "[2606:4700:4700::1111]"])
def test_public_address_is_allowed(host: str) -> None:
    url = f"https://{host}/"
    assert validate_http_url(url) == url


def test_private_network_can_still_be_allowed() -> None:
    url = "http://100.100.100.200/"
    assert validate_http_url(url, allow_private_network=True) == url
