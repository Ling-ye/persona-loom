from __future__ import annotations

import ipaddress
import socket
import time
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx

from .models import AdapterError


class Http:
    """Shared bounded HTTP transport. No browser sessions or hidden platform APIs."""

    def __init__(self, delay=1.0, max_bytes=20_000_000, obey_robots=True, transport=None):
        self.delay, self.max_bytes, self.obey_robots = delay, max_bytes, obey_robots
        self.client = httpx.Client(
            timeout=35, follow_redirects=False, transport=transport,
            headers={"User-Agent": "PersonaData/0.1 (public research corpus; respectful crawler)"},
        )
        self.last = {}
        self.robots = {}
        self.mock = transport is not None

    def _validate(self, url):
        p = urlparse(url)
        if p.scheme not in {"http", "https"} or not p.hostname or p.username or p.password:
            raise AdapterError("invalid_url", "Only public HTTP(S) URLs without credentials are supported")
        if not self.mock:
            try:
                addresses = socket.getaddrinfo(p.hostname, p.port or 443, type=socket.SOCK_STREAM)
            except OSError as exc:
                raise AdapterError("network_error", str(exc), True) from exc
            # Fake-IP DNS used by local proxies maps public hostnames into 198.18.0.0/15.
            # Permit that DNS mapping only for hostnames, never for literal IP URLs.
            fake_net = ipaddress.ip_network("198.18.0.0/15")
            try:
                ipaddress.ip_address(p.hostname)
                literal = True
            except ValueError:
                literal = False
            if any(not ipaddress.ip_address(a[4][0]).is_global
                   and (literal or ipaddress.ip_address(a[4][0]) not in fake_net) for a in addresses):
                raise AdapterError("invalid_url", "Private or loopback network destinations are not supported")

    def _request(self, url):
        host = urlparse(url).netloc
        for attempt in range(3):
            wait = self.delay - (time.monotonic() - self.last.get(host, 0))
            if wait > 0:
                time.sleep(wait)
            self.last[host] = time.monotonic()
            try:
                with self.client.stream("GET", url) as response:
                    if response.status_code == 429 or response.status_code >= 500:
                        if attempt < 2:
                            retry = response.headers.get("retry-after", "")
                            time.sleep(min(float(retry) if retry.isdigit() else 2 ** attempt, 30))
                            continue
                    data = bytearray()
                    for chunk in response.iter_bytes():
                        data.extend(chunk)
                        if len(data) > self.max_bytes:
                            raise AdapterError("too_large", "Response exceeds configured byte limit")
                    return httpx.Response(
                        response.status_code, headers={k: v for k, v in response.headers.items()
                                                      if k.lower() not in {"content-encoding", "content-length"}},
                        content=bytes(data),
                        request=response.request,
                    )
            except httpx.RequestError as exc:
                if attempt == 2:
                    raise AdapterError("network_error", str(exc), True) from exc
                time.sleep(2 ** attempt)
        raise AdapterError("network_error", "Request attempts exhausted", True)

    def _robots_allowed(self, url):
        p = urlparse(url)
        origin = f"{p.scheme}://{p.netloc}"
        if origin not in self.robots:
            response = self._request(origin + "/robots.txt")
            parser = RobotFileParser()
            if response.status_code == 200:
                parser.parse(response.text.splitlines())
            elif response.status_code in {401, 403}:
                parser.disallow_all = True
            elif response.status_code == 429 or response.status_code >= 500:
                raise AdapterError("robots_unavailable", "robots.txt temporarily unavailable", True)
            else:
                parser.allow_all = True
            self.robots[origin] = parser
        return self.robots[origin].can_fetch("PersonaData", url)

    def get(self, url, allowed=None, robots=True):
        for _ in range(6):
            self._validate(url)
            if allowed and not allowed(url):
                raise AdapterError("outside_source", f"URL is outside the selected source: {url}")
            if self.obey_robots and robots and not self._robots_allowed(url):
                raise AdapterError("robots_denied", f"robots.txt disallows {url}")
            response = self._request(url)
            if response.status_code in {301, 302, 303, 307, 308}:
                location = response.headers.get("location")
                if not location:
                    raise AdapterError("bad_response", "Redirect without Location")
                url = urljoin(url, location)
                continue
            code = response.status_code
            if code >= 400:
                status = {401: "needs_auth", 403: "blocked", 404: "not_found", 429: "rate_limited"}.get(
                    code, "remote_error"
                )
                raise AdapterError(status, f"HTTP {code}: {url}", code == 429 or code >= 500)
            return response
        raise AdapterError("redirect_loop", "Too many redirects")

    def close(self):
        self.client.close()
