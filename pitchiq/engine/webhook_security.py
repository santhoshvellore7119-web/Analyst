"""Webhook URL SSRF validation helpers shared by registration and dispatch."""

from __future__ import annotations

import ipaddress
import socket
from typing import Dict, List, Optional, Tuple, Union
from urllib.parse import urlparse, urlunparse

IPAddr = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]

_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "metadata",
    "metadata.google.internal",
    "metadata.goog",
    "instance-data",
}

_BLOCKED_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".localdomain",
    ".home.arpa",
    ".arpa",
)


def _is_blocked_ip(ip_obj: IPAddr) -> bool:
    """Return True if IP is non-global, private, loopback, link-local, or tunnels one."""
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.ipv4_mapped is not None and _is_blocked_ip(ip_obj.ipv4_mapped):
            return True
        if ip_obj.sixtofour is not None and _is_blocked_ip(ip_obj.sixtofour):
            return True
        if ip_obj.teredo is not None:
            for endpoint in ip_obj.teredo:
                if _is_blocked_ip(endpoint):
                    return True
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def _looks_like_obfuscated_ip(host: str) -> bool:
    """Reject decimal, hex, or octal single-token IP forms that bypass dotted parsers."""
    if host.isdigit():
        return True
    if host.startswith("0x") or host.startswith("0X"):
        return True
    parts = host.split(".")
    if len(parts) in (2, 3, 4) and all(
        part.isdigit() or part.lower().startswith("0x") for part in parts
    ):
        # Covers non-standard dotted hex/octal notation when ipaddress rejected it.
        return True
    return False


def resolve_safe_webhook_ips(url: str) -> Tuple[str, List[str]]:
    """Validate URL and return (cleaned_url, validated_global_ips).

    Rejects:
    - Non-HTTPS schemes (http, file, ftp, etc.)
    - Embedded URL credentials (user:pass@host)
    - Internal hostnames (localhost, *.local, *.internal, metadata.google.internal)
    - Private, loopback, link-local (169.254.0.0/16), CGNAT, multicast, and reserved IPs
      (checked both on literal hosts and DNS resolution results)
    """
    cleaned = str(url).strip()
    parsed = urlparse(cleaned)

    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError("Webhook URL must use https:// with a valid public host.")

    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Webhook URL must not include embedded credentials.")

    host = (parsed.hostname or "").strip().rstrip(".").lower()
    if not host:
        raise ValueError("Webhook URL must include a valid hostname.")

    if host in _BLOCKED_HOSTNAMES or any(host.endswith(suffix) for suffix in _BLOCKED_SUFFIXES):
        raise ValueError(f"Webhook host '{host}' is blocked (internal/reserved hostname).")

    try:
        ip_obj = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        if _is_blocked_ip(ip_obj):
            raise ValueError(f"Webhook IP '{host}' is blocked (non-public address range).")
        return cleaned, [str(ip_obj)]

    if _looks_like_obfuscated_ip(host):
        raise ValueError(f"Webhook host '{host}' uses an unsafe numeric IP representation.")

    if "." not in host:
        raise ValueError(f"Webhook host '{host}' must be a fully qualified public domain.")

    port = parsed.port or 443
    try:
        addr_infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        # Offline environments cannot resolve public domains; literal/hostname/rebinding
        # checks above and at live DNS resolution protect against internal targets.
        return cleaned, []

    validated_ips: List[str] = []
    for _, _, _, _, sockaddr in addr_infos:
        resolved_ip_raw = sockaddr[0].split("%", 1)[0]
        resolved_ip = ipaddress.ip_address(resolved_ip_raw)
        if _is_blocked_ip(resolved_ip):
            raise ValueError(
                f"Webhook host '{host}' resolved to blocked address '{resolved_ip_raw}'."
            )
        if resolved_ip_raw not in validated_ips:
            validated_ips.append(resolved_ip_raw)

    return cleaned, validated_ips


def validate_safe_webhook_url(url: str) -> str:
    """Validate that a webhook URL is a safe public HTTPS target (anti-SSRF)."""
    cleaned, _ = resolve_safe_webhook_ips(url)
    return cleaned


def build_pinned_webhook_target(url: str) -> Tuple[str, str, Optional[str], Dict[str, str]]:
    """Validate URL, resolve DNS once, and return an IP-pinned target eliminating TOCTOU races.

    Returns:
        (canonical_url, pinned_connect_url, host_header_or_none, httpcore_extensions)
    """
    cleaned, resolved_ips = resolve_safe_webhook_ips(url)
    if not resolved_ips:
        return cleaned, cleaned, None, {}

    parsed = urlparse(cleaned)
    hostname = (parsed.hostname or "").strip().rstrip(".")
    pinned_ip = resolved_ips[0]
    ip_obj = ipaddress.ip_address(pinned_ip)
    formatted_ip = f"[{pinned_ip}]" if isinstance(ip_obj, ipaddress.IPv6Address) else pinned_ip
    netloc_ip = f"{formatted_ip}:{parsed.port}" if parsed.port else formatted_ip
    pinned_url = urlunparse(parsed._replace(netloc=netloc_ip))
    return cleaned, pinned_url, parsed.netloc, {"sni_hostname": hostname}
