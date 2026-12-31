"""The web tools connect to the address they checked.

A name is looked up twice on the way to a page: by the guard, to judge it,
and by the connection, to open. Nothing makes a DNS server give the same
answer to both. One that belongs to whoever proposed the address can send
the first to the public web and the second to this machine, so what has to
be judged is the very address a connection opens to.

The searches themselves go to addresses written in the code, and what can
lead those inside is a redirect they are answered with.

The tools run here on the real `requests`, and the web is one server on
this machine. Three things stand in, all at the edge of the standard
library: the lookup of a name; the opening of a connection, which is led
to that server and noted under the address it was meant for; and the start
of TLS, which is noted and left out.
"""

from __future__ import annotations

import gc
import ipaddress
import json
import socket
import ssl
import threading
import weakref
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Dict, List, Mapping, Optional, Tuple
from unittest.mock import Mock
from urllib.parse import urlsplit

import pytest

from src.jarvis.tools.base import ToolContext
from src.jarvis.tools.builtin import web_search
from src.jarvis.tools.builtin.fetch_web_page import FetchWebPageTool
from src.jarvis.tools.builtin.web_search import WebSearchTool

A_PUBLIC_IP = "93.184.216.34"
ANOTHER_PUBLIC_IP = "1.1.1.1"
A_PUBLIC_IPV6 = "2606:4700:4700::1111"
THIS_MACHINE = "127.0.0.1"
THE_ROUTER = "192.168.1.1"
INSIDE = {THIS_MACHINE, THE_ROUTER}

THE_PROXY = ("127.0.0.1", 3128)

A_PAGE = "Marie Curie, as the page tells it"
A_SECRET = "what a service of this network answers"


def _nobody_listens(_sock) -> None:
    raise ConnectionRefusedError("nobody listens")


def _nobody_answers(sock) -> None:
    """The connection ends with the patience it was given, if any."""
    assert sock.gettimeout(), "the connection would wait for ever"
    raise TimeoutError("timed out")


def _bare(address: str) -> str:
    """``address`` without its scheme, as a request shows it."""
    return address.split("://", 1)[1]


@dataclass(frozen=True)
class _Request:
    """A request as it arrived: the address its connection was opened to,
    or `the proxy`; the site it was meant for; what it asks of it."""

    address: str
    site: str
    path: str
    headers: Mapping[str, str]


class _Web:
    """What the tools find when they go out, and what they did there."""

    def __init__(self) -> None:
        self.opened: List[str] = []
        self.requests: List[_Request] = []
        # The names TLS was told to hold a certificate to; None when it was
        # told to hold it to nothing.
        self.held_to: List[Optional[str]] = []
        self._answers_for: Dict[str, List[List[str]]] = {}
        self._pages: Dict[str, Tuple[int, Dict[str, str], str]] = {}
        self._trouble: Dict[str, Callable] = {}
        self._opened_from: Dict[int, str] = {}
        self._connections = weakref.WeakSet()

    # What the test sets up ------------------------------------------------

    def name(self, host: str, *answers: List[str]) -> None:
        """What the DNS says of ``host``, one lookup after the other. The
        last answer stays, and an empty one is a name it does not know. A
        host never named here is on the public web."""
        self._answers_for[host] = list(answers)

    def page(self, address: str, body: str, status: int = 200, **headers: str) -> None:
        """What is at ``address``, and at every address it is the start of
        that has nothing of its own."""
        self._pages[_bare(address)] = (status, headers, body)

    def redirect(self, address: str, to: str) -> None:
        self.page(address, "", status=302, Location=to)

    def trouble_at(self, ip: str, trouble: Callable) -> None:
        """What a connection to ``ip`` meets instead of the server."""
        self._trouble[ip] = trouble

    # What the tools did ---------------------------------------------------

    @property
    def opened_inside(self) -> List[str]:
        return [address for address in self.opened if address in INSIDE]

    @property
    def still_open(self) -> int:
        return sum(connection.fileno() != -1 for connection in self._connections)

    def asked(self, address: str) -> List[_Request]:
        """The requests that arrived for ``address`` or for one it starts."""
        return [r for r in self.requests if (r.site + r.path).startswith(_bare(address))]

    # What stands in for the standard library ------------------------------

    def look_up(self, host, port, family=socket.AF_UNSPEC, *_args, **_kwargs):
        try:
            addresses = [str(ipaddress.ip_address(host))]
        except ValueError:
            answers = self._answers_for.get(host, [[A_PUBLIC_IP]])
            addresses = answers.pop(0) if len(answers) > 1 else answers[0]
        if family == socket.AF_INET:
            addresses = [address for address in addresses if ":" not in address]
        if not addresses:
            raise socket.gaierror(socket.EAI_NONAME, "name not known")
        # The family is always the server's own: every connection ends there.
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port or 0))
                for address in addresses]

    def open(self, sock, address, really_connect) -> None:
        meant_for = "the proxy" if address == THE_PROXY else address[0]
        self.opened.append(meant_for)
        if meant_for in self._trouble:
            self._trouble[meant_for](sock)
        really_connect(sock, self.server.server_address)
        self._connections.add(sock)
        self._opened_from[sock.getsockname()[1]] = meant_for

    def start_tls(self, context, sock, server_hostname=None, **_kwargs):
        checked = context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED
        self.held_to.append(server_hostname if checked else None)
        return sock

    # The server -----------------------------------------------------------

    def answer(self, request: _Request) -> Tuple[int, Dict[str, str], str]:
        if request.address in INSIDE:
            return 200, {}, f"<p>{A_SECRET}</p>"
        known = [start for start in self._pages if (request.site + request.path).startswith(start)]
        if known:
            return self._pages[max(known, key=len)]
        return 200, {}, f"<p>{A_PAGE}</p>"

    class _Handler(BaseHTTPRequestHandler):
        # As most sites do, it leaves the connection for the browser to close.
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            web = self.server.web
            # A proxy is asked for a whole address, a site for its own path.
            path = self.path.split(self.headers["Host"], 1)[-1]
            request = _Request(web._opened_from[self.client_address[1]],
                               self.headers["Host"], path, dict(self.headers))
            web.requests.append(request)
            status, headers, body = web.answer(request)
            content = body.encode("utf-8")
            self.send_response(status)
            for name, value in {"Content-Length": str(len(content)), **headers}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(content)

        def do_CONNECT(self) -> None:
            """The way through a proxy to a site read over TLS: what follows
            on this connection is for the site."""
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_args) -> None:
            pass


@pytest.fixture
def web(monkeypatch):
    web = _Web()
    web.server = ThreadingHTTPServer(("127.0.0.1", 0), _Web._Handler)
    web.server.web = web
    serving = threading.Thread(target=web.server.serve_forever, kwargs={"poll_interval": 0.01})
    serving.start()
    really_connect = socket.socket.connect
    monkeypatch.setattr(socket, "getaddrinfo", web.look_up)
    monkeypatch.setattr(socket.socket, "connect",
                        lambda sock, address: web.open(sock, address, really_connect))
    monkeypatch.setattr(ssl.SSLContext, "wrap_socket", lambda context, sock, **kwargs:
                        web.start_tls(context, sock, **kwargs))
    yield web
    web.server.shutdown()
    web.server.server_close()
    serving.join()


@pytest.fixture
def proxy(monkeypatch):
    """This machine goes out through a proxy of its own."""
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.setenv(name, "http://{}:{}".format(*THE_PROXY))


def _context(**cfg):
    context = Mock(spec=ToolContext)
    context.user_print = Mock()
    context.language = None
    context.cfg = Mock(**{"web_search_enabled": True, "voice_debug": False,
                          "brave_search_api_key": "", "wikipedia_fallback_enabled": False, **cfg})
    return context


@pytest.fixture(params=["fetchWebPage", "webSearch"])
def read(request, web):
    """``read(address)``: one of the two tools reads the page there, and
    gives its reply. `webSearch` finds the address in DuckDuckGo's list."""
    def fetch_web_page(address):
        return FetchWebPageTool().run({"url": address}, _context()).reply_text

    def search(address):
        web.page("https://api.duckduckgo.com/", "{}")
        web.page("https://lite.duckduckgo.com/lite/",
                 f'<a href="{address}">Marie Curie, her life and work</a>')
        return WebSearchTool().run({"search_query": "Marie Curie"}, _context()).reply_text

    return {"fetchWebPage": fetch_web_page, "webSearch": search}[request.param]


# A page's address ---------------------------------------------------------

A_NAME_THAT_TURNS = "http://turns.attacker.example:11434/api/tags"
BY_HTTP_OR_TLS = pytest.mark.parametrize("address", [
    A_NAME_THAT_TURNS, "https://turns.attacker.example/api/tags"])


def _that_turns(web, honest_answers: int) -> None:
    """The DNS of `A_NAME_THAT_TURNS` says the public web so many times,
    then this machine."""
    web.name("turns.attacker.example", *[[A_PUBLIC_IP]] * honest_answers, [THIS_MACHINE])


@BY_HTTP_OR_TLS
@pytest.mark.parametrize("honest_answers", [1, 2, 3])
def test_a_name_that_changes_its_answer_does_not_lead_inside(honest_answers, address, read, web):
    _that_turns(web, honest_answers)

    reply = read(address)

    assert web.opened_inside == []
    assert A_SECRET not in reply


@BY_HTTP_OR_TLS
@pytest.mark.parametrize("honest_answers", [1, 2, 3])
@pytest.mark.parametrize("hops", [1, 2])
def test_nor_does_one_that_a_redirect_leads_to(hops, honest_answers, address, read, web):
    _that_turns(web, honest_answers)
    web.redirect("https://example.com/go", address if hops == 1 else "/on")
    web.redirect("https://example.com/on", address)

    reply = read("https://example.com/go")

    assert web.asked("https://example.com/go"), "the redirect was never reached"
    assert web.opened_inside == []
    assert A_SECRET not in reply


@BY_HTTP_OR_TLS
def test_nothing_is_asked_through_a_connection_opened_some_other_way(
        address, read, web, monkeypatch):
    """The check takes the place of a method private to urllib3, and a
    version of it may do without that method."""
    def connect(connection) -> None:
        connection.sock = socket.create_connection((connection.host, connection.port))
        connection.is_verified = True

    for kind in ("HTTPConnection", "HTTPSConnection"):
        monkeypatch.setattr(f"urllib3.connection.{kind}.connect", connect)
    _that_turns(web, honest_answers=1)

    reply = read(address)

    assert web.opened_inside, "the connection did not open that way"
    assert web.asked(address) == []
    assert A_SECRET not in reply
    assert web.still_open == 0


def test_one_address_inside_refuses_the_name_when_the_connection_opens(read, web):
    """As when it is checked: whichever of the two would have been tried."""
    web.name("both.attacker.example", [A_PUBLIC_IP], [A_PUBLIC_IP, THE_ROUTER])

    reply = read("http://both.attacker.example/")

    assert web.asked("http://both.attacker.example/") == []
    assert web.opened_inside == []
    assert A_PAGE not in reply


@pytest.mark.parametrize("address", [
    "https://www.example.com/marie-curie",
    "https://www.example.com:8443/marie-curie",
    "http://www.example.com/marie-curie",
])
@pytest.mark.parametrize("ip", [ANOTHER_PUBLIC_IP, A_PUBLIC_IPV6])
def test_a_site_is_asked_by_its_name_at_an_address_of_its_own(ip, address, read, web):
    """What is dialled is a number. The site still learns which of its
    names is wanted, and a certificate is still held to that name."""
    web.name("www.example.com", [ip])

    reply = read(address)

    request = web.requests[-1]
    assert (request.address, request.site, request.path) == (
        ip, urlsplit(address).netloc, "/marie-curie")
    if address.startswith("https"):
        assert web.held_to[-1] == "www.example.com"
    assert A_PAGE in reply


@pytest.mark.parametrize("ip, address", [
    (A_PUBLIC_IP, f"https://{A_PUBLIC_IP}/marie-curie"),
    (A_PUBLIC_IPV6, f"https://[{A_PUBLIC_IPV6}]/marie-curie"),
])
def test_an_address_given_as_a_number_is_the_one_dialled(ip, address, read, web):
    reply = read(address)

    assert web.requests[-1].address == ip
    assert web.held_to[-1] == ip
    assert A_PAGE in reply


def test_the_next_address_is_tried_when_one_does_not_answer(read, web):
    web.name("www.example.com", [ANOTHER_PUBLIC_IP, A_PUBLIC_IP])
    web.trouble_at(ANOTHER_PUBLIC_IP, _nobody_listens)

    reply = read("https://www.example.com/marie-curie")

    assert web.opened[-2:] == [ANOTHER_PUBLIC_IP, A_PUBLIC_IP]
    assert A_PAGE in reply


def test_a_machine_without_ipv6_reads_a_site_whose_ipv6_address_comes_first(
        read, web, monkeypatch):
    monkeypatch.setattr("urllib3.util.connection.HAS_IPV6", False)
    web.name("www.example.com", [A_PUBLIC_IPV6, A_PUBLIC_IP])

    assert A_PAGE in read("https://www.example.com/marie-curie")


def test_a_connection_is_closed_with_the_page_when_an_address_failed_before_it(
        read, web, request):
    """A failure that is kept keeps with it all that came after it, for as
    long as the garbage collector is not run."""
    web.name("www.example.com", [ANOTHER_PUBLIC_IP, A_PUBLIC_IP])
    web.trouble_at(ANOTHER_PUBLIC_IP, _nobody_listens)
    request.addfinalizer(gc.enable)
    gc.disable()

    reply = read("https://www.example.com/marie-curie")

    assert A_PAGE in reply
    assert web.still_open == 0


# What `fetchWebPage` says of it --------------------------------------------

def _what_fetch_web_page_says(address: str) -> str:
    result = FetchWebPageTool().run({"url": address}, _context())
    assert result.success is False
    return result.reply_text


def test_a_refusal_reads_the_same_whenever_it_is_made(web):
    """The model learns that the address is inside, not that a connection
    failed: a failure is there to be tried again."""
    web.name("inside.attacker.example", [THIS_MACHINE])
    web.redirect("https://example.com/to-inside", "http://inside.attacker.example/")
    web.redirect("https://example.com/to-one-that-turns", A_NAME_THAT_TURNS)

    _that_turns(web, 1)
    assert _what_fetch_web_page_says(A_NAME_THAT_TURNS) == (
        _what_fetch_web_page_says("http://inside.attacker.example/"))
    _that_turns(web, 1)
    assert _what_fetch_web_page_says("https://example.com/to-one-that-turns") == (
        _what_fetch_web_page_says("https://example.com/to-inside"))


@pytest.mark.parametrize("answers, trouble, kind", [
    ([[A_PUBLIC_IP], []], None, "ConnectionError"),
    ([[A_PUBLIC_IP]], _nobody_listens, "ConnectionError"),
    ([[A_PUBLIC_IP]], _nobody_answers, "ConnectTimeout"),
], ids=["a name no longer known", "nobody there", "no answer in time"])
def test_a_public_site_that_cannot_be_reached_is_a_failure_and_no_refusal(
        answers, trouble, kind, web):
    web.name("www.example.com", *answers)
    if trouble:
        web.trouble_at(A_PUBLIC_IP, trouble)

    said = _what_fetch_web_page_says("https://www.example.com/")

    assert f"did not go through ({kind})" in said


def test_a_machine_without_ipv6_is_told_of_the_address_it_could_try(web, monkeypatch):
    monkeypatch.setattr("urllib3.util.connection.HAS_IPV6", False)
    web.name("www.example.com", [A_PUBLIC_IP, A_PUBLIC_IPV6])
    web.trouble_at(A_PUBLIC_IP, _nobody_answers)

    said = _what_fetch_web_page_says("https://www.example.com/")

    assert "did not go through (ConnectTimeout)" in said


# The searches -------------------------------------------------------------

INSTANT_ANSWER = "https://api.duckduckgo.com/"
RESULTS = "https://lite.duckduckgo.com/lite/"
BRAVE = "https://api.search.brave.com/res/v1/web/search"
TITLES = "https://en.wikipedia.org/w/api.php?action=opensearch"
FULL_TEXT = "https://en.wikipedia.org/w/api.php?action=query"
SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/Marie%20Curie"
EVERY_SEARCH = [INSTANT_ANSWER, RESULTS, BRAVE, TITLES, FULL_TEXT, SUMMARY]

AN_EXTRACT = "Physicist and chemist, twice awarded the Nobel Prize."
THE_KEY = "a-subscription-of-this-user"


@pytest.fixture
def search(web):
    """``search()``: `webSearch`, with every source it has: DuckDuckGo
    takes it for a robot, Brave finds nothing, and Wikipedia finds the
    article by its full text. Returns the reply."""
    web.page(INSTANT_ANSWER, "{}")
    web.page(RESULTS, '<div class="anomaly-modal"></div>')
    web.page(BRAVE, "{}")
    web.page(TITLES, json.dumps(["Marie Curie", [], [], []]))
    web.page(FULL_TEXT, json.dumps({"query": {"search": [{"title": "Marie Curie"}]}}))
    web.page(SUMMARY, json.dumps({"title": "Marie Curie", "extract": AN_EXTRACT}))

    def run() -> str:
        context = _context(brave_search_api_key=THE_KEY, wikipedia_fallback_enabled=True)
        return WebSearchTool().run({"search_query": "Marie Curie"}, context).reply_text

    return run


@pytest.mark.parametrize("asked", EVERY_SEARCH)
@pytest.mark.parametrize("inside", [
    "http://127.0.0.1:11434/api/tags",
    "http://inside.attacker.example/",
    "https://inside.attacker.example/",
    # A name that starts as the site's own does.
    "https://{site}.attacker.example/",
])
def test_a_search_answered_with_a_redirect_inside_does_not_follow_it(inside, asked, search, web):
    inside = inside.format(site=urlsplit(asked).netloc)
    web.name(urlsplit(inside).hostname, [THE_ROUTER])
    web.redirect(asked, inside)

    reply = search()

    assert web.asked(asked), "the redirect was never reached"
    assert web.opened_inside == []
    assert A_SECRET not in reply


@pytest.mark.parametrize("asked", [asked for asked in EVERY_SEARCH if asked != BRAVE])
def test_the_log_says_where_a_search_was_being_led(asked, search, web, monkeypatch):
    """The user hears of the next source, so only the log can tell. Brave's
    redirects are not followed, and so lead nowhere."""
    lines: List[str] = []
    monkeypatch.setattr(web_search, "debug_log", lambda message, *_: lines.append(message))
    web.redirect(asked, "http://127.0.0.1:11434/api/tags")

    search()

    assert any(THIS_MACHINE in line for line in lines)


@pytest.mark.parametrize("to, moved", [
    ("Marie_Curie", "https://en.wikipedia.org/api/rest_v1/page/summary/Marie_Curie"),
    ("https://www.wikipedia.example/Marie_Curie",) * 2,
], ids=["on the same site", "on another"])
def test_a_search_follows_a_redirect_on_the_public_web(to, moved, search, web):
    """As Wikipedia sends a title to the one its article has."""
    web.redirect(SUMMARY, to)
    web.page(moved, json.dumps({"title": "Marie Curie", "extract": AN_EXTRACT}))

    assert AN_EXTRACT in search()


def test_the_key_to_brave_goes_to_brave_alone(search, web):
    web.redirect(BRAVE, "https://elsewhere.example/search")

    search()

    assert [r.site for r in web.requests if THE_KEY in r.headers.values()] == [
        "api.search.brave.com"]


@pytest.mark.parametrize("asked", [INSTANT_ANSWER, RESULTS])
def test_a_search_sent_to_its_own_site_without_tls_is_judged(asked, search, web):
    """No certificate says who answers there."""
    site = urlsplit(asked).netloc
    web.name(site, [A_PUBLIC_IP], [THE_ROUTER])
    web.redirect(asked, f"http://{site}/")

    search()

    assert web.asked(asked), "the redirect was never reached"
    assert web.opened_inside == []


def test_a_search_is_made_wherever_the_dns_places_its_site(search, web):
    """A VPN that takes every connection can give a site an address of its
    own invention, off the public web. Nobody proposed the address of a
    search, and its certificate says who answers."""
    for asked in EVERY_SEARCH:
        web.name(urlsplit(asked).netloc, ["198.18.0.7"])

    assert AN_EXTRACT in search()
    for asked in EVERY_SEARCH:
        assert web.asked(asked)
        assert urlsplit(asked).netloc in web.held_to


# Behind a proxy -----------------------------------------------------------

@pytest.mark.usefixtures("proxy")
@pytest.mark.parametrize("address", [
    "http://www.example.com/marie-curie", "https://www.example.com/marie-curie"])
def test_a_page_is_read_through_the_proxy_of_this_machine(address, read, web):
    """The proxy is on this network, as proxies are: it is not what the
    address leads to."""
    reply = read(address)

    assert set(web.opened) == {"the proxy"}
    assert web.asked(address)
    assert A_PAGE in reply


@pytest.mark.usefixtures("proxy")
@pytest.mark.parametrize("asked", EVERY_SEARCH)
def test_the_proxy_is_not_asked_for_what_a_redirect_leads_to_inside(asked, search, web):
    web.name("inside.attacker.example", [THE_ROUTER])
    web.redirect(asked, "http://inside.attacker.example/")

    search()

    assert web.asked(asked), "the redirect was never reached"
    assert web.asked("http://inside.attacker.example/") == []


@pytest.mark.usefixtures("proxy")
def test_the_proxy_is_not_asked_for_a_name_without_an_address(read, web, monkeypatch):
    """Resolvers say so with an error, as a rule. This one finds nothing."""
    look_up = socket.getaddrinfo
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *args, **kwargs:
                        [] if host == "nowhere.example" else look_up(host, *args, **kwargs))

    read("https://nowhere.example/")

    assert web.asked("https://nowhere.example/") == []


@pytest.mark.usefixtures("proxy")
def test_a_name_lost_behind_a_proxy_is_a_failure_and_no_refusal(web):
    web.name("www.example.com", [A_PUBLIC_IP], [])

    said = _what_fetch_web_page_says("https://www.example.com/")

    assert "did not go through (ConnectionError)" in said


@pytest.mark.usefixtures("proxy")
def test_a_search_goes_out_through_a_proxy_that_alone_can_look_names_up(search, web):
    for asked in EVERY_SEARCH:
        web.name(urlsplit(asked).netloc, [])

    assert AN_EXTRACT in search()
    for asked in EVERY_SEARCH:
        assert web.asked(asked)
