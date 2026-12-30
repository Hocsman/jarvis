"""How the web tools go out: `get`, which connects to the public web only.

`webSearch` and `fetchWebPage` ask for addresses that somebody else chose.
A check made before the request does not settle where it goes: the
connection looks the name up again, and a DNS server can give it another
answer. So the check is made where the connection opens. The name is looked
up once, every address it has must be public, and what is dialled is one of
them. The name stays with the request, for the site to know which of its
own is wanted and for its certificate to be held to. An address written in
this code is the one exception (`chosen_here`).
"""

from __future__ import annotations

import ipaddress
import socket
from typing import Any, List, Optional
from urllib.parse import urlsplit

import requests
from requests.adapters import HTTPAdapter
from requests.utils import select_proxy
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import ConnectTimeoutError, NewConnectionError
from urllib3.util.connection import create_connection


class NotOnThePublicWeb(Exception):
    """A host has an address off the public web, so nothing was asked of it.

    It is none of `requests`' errors: nothing failed that could be tried
    again.
    """


def is_public_ip(address: str) -> bool:
    """Whether an IP address is one of the public Internet's. Raises
    ValueError when `address` is not an IP address.

    `is_global` is False for private, loopback, link-local and unspecified
    addresses, and for the shared space (100.64.0.0/10) a provider or a
    private network laid over the Internet numbers its machines from. It is
    True for multicast, for the IPv6 blocks held in reserve and for the old
    site-local block (fec0::/10), so those are named here.

    An IPv6 address with a zone (a `%` and what follows) is never public.
    A zone tells this machine's own links apart, and `ipaddress` takes any
    text for one: `2606:4700::1111%x.attacker.example` is an address to it
    and may be a name to the resolver.
    """
    ip = ipaddress.ip_address(address)
    return ip.is_global and not (
        ip.is_multicast or ip.is_reserved
        or getattr(ip, "is_site_local", False) or getattr(ip, "scope_id", None))


def public_addresses(host: str, port: Optional[int] = None) -> List[str]:
    """The addresses `host` has, when all of them are public.

    Raises `NotOnThePublicWeb` when any of them is not, and OSError when it
    has none. One is enough to refuse the name: a hostile DNS can answer
    `[1.1.1.1, 127.0.0.1]`, and a connection tries them in turn.
    """
    found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addresses = [record[4][0] for record in found]
    if not addresses:
        raise OSError(f"{host} has no address")
    for address in addresses:
        if not is_public_ip(address):
            raise NotOnThePublicWeb(f"{host} leads off the public web, to {address}")
    return addresses


class _OpensToThePublicWeb:
    """A urllib3 connection that opens to a public address or not at all."""

    def connect(self) -> None:
        """Closes a connection `_new_conn` did not open, before anything is
        asked through it. That method is private to urllib3, and a version
        that did without it would leave every address unjudged."""
        self._judged = False
        super().connect()
        if not self._judged:
            self.close()
            raise NewConnectionError(
                self, f"The address of {self.host} was not judged, so nothing was asked of it")

    def _new_conn(self) -> socket.socket:
        """Takes the place of urllib3's own method, which looks the host up
        and dials it.

        The addresses are tried in turn, and the last failure is raised as
        one of urllib3's connection errors, for `requests` to say what went
        wrong.
        """
        self._judged = True
        failure = OSError(f"{self._dns_host} has no address this machine can use")
        try:
            for address in public_addresses(self._dns_host, self.port):
                try:
                    return create_connection(
                        (address, self.port), self.timeout,
                        source_address=self.source_address,
                        socket_options=self.socket_options)
                except socket.gaierror:
                    pass  # an IPv6 address, on a machine without IPv6
                except OSError as e:
                    failure = e
            raise failure
        except TimeoutError as e:
            raise ConnectTimeoutError(
                self, f"Connection to {self.host} timed out "
                      f"(connect timeout={self.timeout})") from e
        except OSError as e:
            raise NewConnectionError(
                self, f"Failed to establish a new connection: {e}") from e
        finally:
            # An exception holds the frames it went through. Kept in one of
            # them, it would hold the connection made after it as well.
            failure = None


class _PublicHTTPConnection(_OpensToThePublicWeb, HTTPConnection):
    pass


class _PublicHTTPSConnection(_OpensToThePublicWeb, HTTPSConnection):
    pass


class _PublicHTTPPool(HTTPConnectionPool):
    ConnectionCls = _PublicHTTPConnection


class _PublicHTTPSPool(HTTPSConnectionPool):
    ConnectionCls = _PublicHTTPSConnection


class _PublicWebAdapter(HTTPAdapter):
    """Sends a request to the public web only."""

    def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {
            "http": _PublicHTTPPool, "https": _PublicHTTPSPool}

    def send(self, request: requests.PreparedRequest, stream: bool = False,
             timeout: Any = None, verify: Any = True, cert: Any = None,
             proxies: Any = None) -> requests.Response:
        # Through a proxy, the connection opens to the proxy, which is on
        # this network more often than not, and the proxy looks the name up.
        # What it finds is not seen here, so what is judged is what this
        # machine finds.
        if select_proxy(request.url, proxies):
            try:
                public_addresses(urlsplit(request.url).hostname)
            except OSError as e:
                raise requests.ConnectionError(e, request=request) from e
        return super().send(request, stream, timeout, verify, cert, proxies)


def get(url: str, *, chosen_here: bool = False, **kwargs: Any) -> requests.Response:
    """`requests.get`, for the public web only.

    Raises `NotOnThePublicWeb` instead of connecting to a host that has an
    address anywhere else, be it `url`'s or one a redirect leads to. Through
    a proxy, the addresses judged are those this machine finds, and the proxy
    may find others.

    The exception is `chosen_here`, for an https address written in this
    code. Its own site is asked wherever the DNS places it: nobody proposed
    it, its certificate says who answers, and a VPN that takes every
    connection may give it an address off the public web. A redirect to any
    other site, or to this one without TLS, is judged.
    """
    with requests.Session() as session:
        judged = _PublicWebAdapter()
        session.mount("http://", judged)
        session.mount("https://", judged)
        if chosen_here:
            session.mount(f"https://{urlsplit(url).netloc}/", HTTPAdapter())
        return session.get(url, **kwargs)
