"""``endpoint_host``: the host a configured URL sends its requests to.

Two guards read a host out of a configured URL: ``is_local_endpoint``
(which settings stay home) and the factory's check that an Anthropic key
goes to api.anthropic.com and nowhere else. The backends then hand the
same URL to ``requests``, whose parser (urllib3's) ends the authority at
a backslash where ``urllib.parse`` does not, and which decodes percent
escapes before it connects. A URL the two read differently must not be
read at all: otherwise the guard approves one host and the request goes
to another.
"""

from __future__ import annotations

from urllib.parse import urlparse

import pytest
import requests

import src.jarvis.config as config


# Each reads as another host to ``urllib.parse`` than the one ``requests``
# reaches. ``requests`` decodes a percent escape of a letter, a digit or
# ``-._~`` before it connects: the zone of the IPv6 literal below ends in
# ``%39`` and becomes the address's leading 9, a public IPv4 address.
_OFF_HOST_URLS = [
    "http://evil.example\\@127.0.0.1:11434",
    "http://evil.example\\.localhost:1234",
    "https://evil.example\\@api.anthropic.com/v1",
    "http://[::ffff:1%393.184.216.34]:8080/v1",
    "http://evil%2eexample.localhost:1234/v1",
    "https://api.anthropic.com ",
]

_ORDINARY_URLS = [
    "http://127.0.0.1:11434",
    "http://localhost:1234/v1",
    "http://192.168.1.42:8000/v1",
    "http://[::1]:8080/v1",
    "http://printer.local:8000",
    "HTTP://Api.Anthropic.com/v1",
    "https://api.anthropic.com/v1/",
    "https://openrouter.ai/api/v1",
    "http://user:secret@127.0.0.1:1234/v1",
    "http://127.0.0.1:11434#@evil.example",
]


def _host_requests_reaches(url: str):
    """The host ``requests`` would open a connection to for a request to
    ``url``, a path appended as the backends append one; None when it
    refuses the URL. Its adapter reads the host from the prepared URL."""
    try:
        prepared = requests.Request("GET", url.rstrip("/") + "/chat/completions").prepare()
    except requests.exceptions.RequestException:
        return None
    return urlparse(prepared.url).hostname


_UNREAD_URLS = [
    "http://127.0.0.1 .evil.example:1234/v1",
    "http://127.0.0.1\t.evil.example:1234/v1",
    "http://127.0.0.1\n.evil.example:1234/v1",
    "http://127.0.0.1\x00.evil.example:1234/v1",
    "http://127.0.0.1　.evil.example:1234/v1",
    "http://127.0.0.1:11434 ",
    "http://[fe80::1%25eth0]:8080/v1",
    "http://[fe80::1%eth0]:8080/v1",
    "http://[::1%41]:8080/v1",
    "http://bücher.example/v1",
]


@pytest.mark.parametrize("url", _OFF_HOST_URLS + _ORDINARY_URLS + _UNREAD_URLS)
def test_a_host_read_is_the_host_requests_reaches(url):
    host = config.endpoint_host(url)

    assert host is None or host == _host_requests_reaches(url)


@pytest.mark.parametrize("url", _ORDINARY_URLS)
def test_an_ordinary_address_is_read(url):
    assert config.endpoint_host(url) == _host_requests_reaches(url)


@pytest.mark.parametrize("url", _OFF_HOST_URLS)
def test_an_address_the_parsers_disagree_on_has_no_host(url):
    assert config.endpoint_host(url) is None


@pytest.mark.parametrize("url", _UNREAD_URLS)
def test_whitespace_a_control_character_or_a_rewritten_host_has_no_host(url):
    """``urllib.parse`` silently drops tab and newline, and ``requests``
    rewrites a percent escape, an IPv6 zone and an internationalised
    name: nothing is guessed."""
    assert config.endpoint_host(url) is None


def test_an_address_without_a_scheme_is_read_as_a_host():
    assert config.endpoint_host("localhost:1234") == "localhost"
    assert config.endpoint_host("127.0.0.1:11434") == "127.0.0.1"


def test_leading_whitespace_is_not_part_of_the_address():
    """``requests`` drops it; trailing whitespace it keeps."""
    assert config.endpoint_host("  http://127.0.0.1:11434/v1") == "127.0.0.1"


@pytest.mark.parametrize("url", ["", "http:///v1", "http://:80/", "http://[::1/", "http://127.0.0.1:99999/"])
def test_an_address_without_a_readable_host_has_none(url):
    assert config.endpoint_host(url) is None


@pytest.mark.parametrize("url", [
    "http://evil.example\\@127.0.0.1:11434",
    "http://evil.example\\.localhost:1234",
    "http://[::ffff:1%393.184.216.34]:8080/v1",
])
def test_an_off_host_address_is_not_local(url):
    assert config.is_local_endpoint(url) is False
