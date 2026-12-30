"""Neither web tool reaches this machine or its network, however the
address is spelt.

`webSearch` and `fetchWebPage` share one guard, `_is_public_url`. What it
has to judge is the host the request connects to, and that is not always
the one the address shows: `requests` rewrites an address before it
connects. It ends the host at a backslash, decodes the percent escapes of
letters and digits, and spells an international name by another standard
than the resolver Python calls. A page that proposes its own address can
use any of the three to have one name checked, which its DNS sends to the
public web, and another one reached.

So the same addresses are given to both tools, as the first address and
as the one a redirect leads to, and the last word is the library's: the
name the guard looks up is the name a real request looks up.
"""

from __future__ import annotations

import io
import socket
from unittest.mock import Mock, patch

import pytest
import requests

from src.jarvis.tools.base import ToolContext
from src.jarvis.tools.builtin import web_search
from src.jarvis.tools.builtin.fetch_web_page import FetchWebPageTool
from src.jarvis.tools.builtin.web_search import WebSearchTool

A_PUBLIC_IP = "93.184.216.34"

# What the attacker's DNS answers for the names a request really looks up.
# Every other name leads to the public web, the ones the addresses below
# read as included.
LEADS_INSIDE = {
    "xn--fa-hia.attacker.example": ["127.0.0.1"],
    "local.attacker.example": ["192.168.1.1"],
    "shared.attacker.example": ["100.64.0.1"],
    "both.attacker.example": [A_PUBLIC_IP, "10.0.0.1"],
}

ADDRESSES_THAT_LEAD_INSIDE = [
    pytest.param("http://127.0.0.1\\.attacker.example/", id="host ended by a backslash"),
    pytest.param("http://faß.attacker.example:11434/api/tags", id="international name"),
    pytest.param("http://loc%61l.attacker.example:8080/", id="percent escape"),
    pytest.param("http://127.0.0.%31:11434/api/tags", id="percent escape in an IP"),
    pytest.param("http://100.64.0.1/", id="shared address space"),
    pytest.param("http://shared.attacker.example/", id="name in shared address space"),
    pytest.param("http://both.attacker.example/", id="name with a private address too"),
    pytest.param("http://[fec0::1]/", id="site-local"),
]

PUBLIC_ADDRESSES = [
    "https://example.com/marie-curie",
    "https://Example.COM:8443/marie-curie?page=1#life",
    "https://93.184.216.34/marie-curie",
    "https://[2606:4700:4700::1111]/marie-curie",
    "https://www.académie.example/marie-curie",
    "https://straße.example/marie-curie",
    "https://example.com/marie\\curie",
]

A_PAGE = "Marie Curie, as the page at the end tells it"


@pytest.fixture
def looked_up(monkeypatch):
    """Every name is answered here, and none by a real resolver, which
    `public_dns` leaves the names beginning like a loopback address to.
    Gives the names asked for, in order."""
    names = []

    def resolve(host, port, *args, **kwargs):
        names.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port or 0))
                for address in LEADS_INSIDE.get(host, [A_PUBLIC_IP])]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    return names


def _answer(body: str) -> requests.Response:
    response = requests.Response()
    response.status_code = 200
    response.encoding = "utf-8"
    response.raw = io.BytesIO(body.encode("utf-8"))
    return response


def _context():
    context = Mock(spec=ToolContext)
    context.user_print = Mock()
    context.language = None
    context.cfg = Mock(web_search_enabled=True, voice_debug=False,
                       brave_search_api_key="", wikipedia_fallback_enabled=False)
    return context


@pytest.fixture(params=["fetchWebPage", "webSearch"])
def read(request, get_like_requests):
    """``read(address, *answers)``: one of the two tools reads the page at
    ``address``, the web giving ``answers`` in order. Returns its reply and
    the addresses it asked for. `webSearch` finds the address in
    DuckDuckGo's list of results."""
    def fetch_web_page(address, *answers):
        with patch("requests.get", side_effect=get_like_requests(*answers)) as get:
            result = FetchWebPageTool().run({"url": address}, _context())
        return result.reply_text, [call.args[0] for call in get.call_args_list]

    def search(address, *answers):
        listed = f'<a href="{address}">Marie Curie, her life and work</a>'
        web = get_like_requests(_answer("{}"), _answer(listed), *answers)
        with patch("requests.get", side_effect=web) as get:
            result = WebSearchTool().run({"search_query": "Marie Curie"}, _context())
        return result.reply_text, [call.args[0] for call in get.call_args_list[2:]]

    return {"fetchWebPage": fetch_web_page, "webSearch": search}[request.param]


@pytest.mark.usefixtures("looked_up")
@pytest.mark.parametrize("address", ADDRESSES_THAT_LEAD_INSIDE)
def test_an_address_that_leads_inside_is_not_asked_for(address, read):
    reply, asked = read(address, _answer(f"<p>{A_PAGE}</p>"))

    assert asked == [], f"a request was made to {address}"
    assert A_PAGE not in reply


@pytest.mark.usefixtures("looked_up")
@pytest.mark.parametrize("address", ADDRESSES_THAT_LEAD_INSIDE)
def test_a_redirect_that_leads_inside_is_not_followed(address, read, hop):
    reply, asked = read("https://example.com/go", hop(address), _answer(f"<p>{A_PAGE}</p>"))

    assert asked == ["https://example.com/go"], f"the redirect to {address} was followed"
    assert A_PAGE not in reply


@pytest.mark.usefixtures("looked_up")
@pytest.mark.parametrize("address", PUBLIC_ADDRESSES)
def test_a_public_address_is_read(address, read):
    reply, asked = read(address, _answer(f"<p>{A_PAGE}</p>"))

    assert asked == [address]
    assert A_PAGE in reply


@pytest.mark.usefixtures("looked_up")
@pytest.mark.parametrize("address", PUBLIC_ADDRESSES)
def test_a_redirect_to_a_public_address_is_followed(address, read, hop):
    reply, asked = read("https://example.com/go", hop(address), _answer(f"<p>{A_PAGE}</p>"))

    assert asked == ["https://example.com/go", address]
    assert A_PAGE in reply


@pytest.mark.parametrize("address", [
    "https://example.com/",
    "https://Example.COM./",
    "https://www.académie.example/",
    "https://straße.example/",
    "https://ΣΊΣΥΦΟΣ.example/",
    "http://ex%61mple.com:8080/",
    "http://exa_mple.example/",
    "http://exa|mple.example/",
])
def test_the_name_checked_is_the_name_the_request_looks_up(address, looked_up):
    """The real library, up to the connection, which the suite refuses. If
    a later version read an address another way, this is where it shows."""
    assert web_search._is_public_url(address)
    checked = list(looked_up)
    looked_up.clear()
    with pytest.raises(requests.exceptions.ConnectionError):
        requests.get(address, timeout=5)

    assert checked == looked_up


@pytest.mark.parametrize("ip", [
    "0.0.0.0", "10.0.0.1", "127.0.0.1", "169.254.169.254", "172.16.0.1", "192.168.1.1",
    # Shared address space: a provider's own network, or a private one laid
    # over the Internet.
    "100.64.0.0", "100.127.255.255",
    # Multicast, "globally reachable" to the registry `ipaddress` follows.
    "224.0.0.251", "239.255.255.250",
    "240.0.0.1", "255.255.255.255",
    "[::]", "[::1]", "[fc00::1]", "[fe80::1]", "[fec0::1]", "[ff02::fb]",
    # An IPv4 address of the same kinds, inside an IPv6 one.
    "[::ffff:127.0.0.1]", "[::ffff:100.64.0.1]", "[64:ff9b::7f00:1]",
])
def test_an_ip_outside_the_public_internet_is_refused(ip):
    assert web_search._is_public_url(f"http://{ip}/") is False


@pytest.mark.parametrize("ip", ["100.63.255.255", "100.128.0.0", "1.1.1.1", "[2606:4700:4700::1111]"])
def test_an_ip_of_the_public_internet_is_not(ip):
    assert web_search._is_public_url(f"http://{ip}/") is True


@pytest.mark.usefixtures("looked_up")
@pytest.mark.parametrize("address", [
    "http://", "http:///marie-curie", "http://*.example/", "http://example.com:99999/",
])
def test_an_address_no_request_can_be_made_to_is_refused(address):
    assert web_search._is_public_url(address) is False


@pytest.mark.usefixtures("looked_up")
@pytest.mark.parametrize("address", [
    "ftp://example.com/marie-curie", "file://example.com/marie-curie", "ws://example.com/",
])
def test_an_address_of_another_scheme_is_refused(address):
    """The host is a public one: the scheme alone refuses it."""
    assert web_search._is_public_url(address) is False


@pytest.mark.usefixtures("looked_up")
def test_a_backslash_does_not_pass_one_public_site_off_as_another():
    """`https://93.184.216.34\\.trusted.example/` reaches the host before the
    backslash and reads as a name of trusted.example's, the disguise
    credentials give with an `@`. A backslash after the host is part of the
    page's path."""
    assert web_search._is_public_url("https://93.184.216.34\\.trusted.example/x") is False
    assert web_search._is_public_url("https://other.example\\.trusted.example/x") is False
    assert web_search._is_public_url("https://trusted.example/a\\b") is True
