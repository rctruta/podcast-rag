"""Validated outbound HTTP helpers and XXE-safe XML parsing for podrag."""
from __future__ import annotations

import http.client
import ipaddress
import socket
import urllib.parse
import xml.etree.ElementTree as ET

import defusedxml.ElementTree as DefusedET

_ALLOWED_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_MAX_REDIRECTS = 5


def _is_non_public_ip(host: str) -> bool:
    """Return True if host is a literal or DNS-resolved private/loopback/reserved IP."""
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
        return not ip.is_global
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except OSError:
        return False
    for info in infos:
        addr = info[4][0]
        try:
            if not ipaddress.ip_address(addr).is_global:
                return True
        except ValueError:
            return True
    return False


def validate_public_url(url: str) -> urllib.parse.ParseResult:
    """Validate that a URL is HTTPS/HTTP targeting a public host (blocks SSRF)."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("https", "http"):
        raise ValueError(f"unsupported URL scheme {parsed.scheme!r}; expected https or http")
    host = (parsed.hostname or "").lower()
    if not host or host in _ALLOWED_LOCAL_HOSTS or _is_non_public_ip(host):
        raise ValueError(f"disallowed non-public host {host!r}")
    return parsed


def validate_local_ollama_url(host_url: str, path: str = "/api/tags") -> tuple[str, str, int | None, str]:
    """Validate that an Ollama endpoint targets localhost only."""
    parsed = urllib.parse.urlparse(host_url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported Ollama scheme {parsed.scheme!r}")
    host = (parsed.hostname or "").lower()
    if host not in _ALLOWED_LOCAL_HOSTS:
        raise ValueError(f"Ollama host must be local, got {host!r}")
    base_path = parsed.path.rstrip("/")
    req_path = f"{base_path}{path}" if path.startswith("/") else f"{base_path}/{path}"
    return parsed.scheme, host, parsed.port, req_path or "/"


def _http_get(
    scheme: str,
    host: str,
    port: int | None,
    target: str,
    *,
    timeout: int,
    user_agent: str,
) -> tuple[int, dict[str, str], bytes]:
    conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port=port, timeout=timeout)
    try:
        conn.request("GET", target, headers={"User-Agent": user_agent})
        resp = conn.getresponse()
        body = resp.read()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, headers, body
    finally:
        conn.close()


def fetch_public_bytes(url: str, *, timeout: int = 30, user_agent: str = "podrag/0.1") -> bytes:
    """Fetch bytes from a validated public HTTP(S) URL, re-validating every redirect hop."""
    current = url
    for _ in range(_MAX_REDIRECTS + 1):
        parsed = validate_public_url(current)
        target = parsed.path or "/"
        if parsed.query:
            target = f"{target}?{parsed.query}"
        status, headers, body = _http_get(
            parsed.scheme,
            parsed.hostname or "",
            parsed.port,
            target,
            timeout=timeout,
            user_agent=user_agent,
        )
        if status in (301, 302, 303, 307, 308) and "location" in headers:
            current = urllib.parse.urljoin(current, headers["location"])
            continue
        if status >= 400:
            raise OSError(f"HTTP {status} fetching {current}")
        return body
    raise OSError(f"too many redirects fetching {url}")


def fetch_local_bytes(host_url: str, path: str, *, timeout: int = 2) -> bytes:
    """Fetch bytes from a validated local Ollama endpoint."""
    scheme, host, port, req_path = validate_local_ollama_url(host_url, path)
    status, _headers, body = _http_get(
        scheme,
        host,
        port,
        req_path,
        timeout=timeout,
        user_agent="podrag/0.1",
    )
    if status >= 400:
        raise OSError(f"HTTP {status} fetching local Ollama endpoint")
    return body


def parse_xml_safe(raw: bytes | str) -> ET.Element:
    """Parse XML with defusedxml to block XXE and entity-expansion attacks."""
    return DefusedET.fromstring(raw)
