"""Bounded provider HTTP requests; credentials and upstream errors stay private."""
from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from urllib.parse import unquote, urlsplit

MAX_RESPONSE_BYTES = 32 * 1024 * 1024


class ProviderError(RuntimeError):
    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _decoded_host(hostname: str) -> str | None:
    """The host a client decodes and resolves, or None when it is not a hostname.

    The suffix check has to run on this spelling. `urlsplit` leaves `%00` in the
    host, so `127.0.0.1%00.fal.media` still ends with `.fal.media` while the
    resolver stops at the null and connects to `127.0.0.1`.
    """
    host = unquote(hostname).lower()
    labels = host.split(".")
    for label in labels:
        if (not label or len(label) > 63 or label.startswith("-") or label.endswith("-")
                or not all(c.isascii() and (c.isalnum() or c == "-") for c in label)):
            return None
    return host


def checked_url(url: str, hosts: tuple[str, ...], *, subdomains: bool = False) -> str:
    if not isinstance(url, str) or any(ord(c) <= 0x20 or ord(c) >= 0x7F for c in url):
        raise ProviderError("provider returned an unsupported result URL")
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        raise ProviderError("provider returned an unsupported result URL") from None
    host = _decoded_host(parsed.hostname or "")
    allowed = host is not None and (host in hosts or (
        subdomains and any(host.endswith("." + item) for item in hosts)
    ))
    if (parsed.scheme != "https" or not allowed or parsed.username is not None
            or parsed.password is not None or port is not None):
        raise ProviderError("provider returned an unsupported result URL")
    return url


def request(method: str, url: str, headers: dict[str, str], payload: dict | None = None,
            *, timeout: float = 180) -> bytes:
    body = json.dumps(payload).encode() if payload is not None else None
    outgoing = urllib.request.Request(url, body, {"Content-Type": "application/json", **headers}, method=method)
    try:
        with urllib.request.build_opener(_NoRedirect()).open(outgoing, timeout=timeout) as response:
            data = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        try:
            raise _http_error(exc.code) from None
        finally:
            exc.close()
    except (TimeoutError, OSError, urllib.error.URLError, http.client.HTTPException):
        raise ProviderError("provider connection failed; check its dashboard before retrying a paid request", 504) from None
    if len(data) > MAX_RESPONSE_BYTES:
        raise ProviderError("provider response exceeds the image size limit")
    return data


def _http_error(status: int) -> ProviderError:
    if status in (401, 403):
        return ProviderError("provider rejected this key or account access; check its API dashboard", 401)
    if status == 402:
        return ProviderError("provider requires a positive credit balance; check its billing dashboard and payment status", 402)
    if status == 429:
        return ProviderError("provider quota or rate limit reached; check its billing and limits", 429)
    return ProviderError("provider could not complete this request; check its dashboard before retrying")


def document(data: bytes) -> dict:
    try:
        result = json.loads(data)
    except (ValueError, UnicodeError):
        raise ProviderError("provider returned an unreadable response") from None
    if not isinstance(result, dict):
        raise ProviderError("provider returned an unexpected response")
    return result
