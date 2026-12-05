"""Shared test setup: tests must never reach the internet.

Every real request first looks up the host's address, so blocking non-local lookups
(and direct connects) stops any accidental API call, which would cost money and make
tests flaky. Local addresses stay allowed because asyncio uses them internally.
"""

import socket
from typing import Any

import pytest

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}

_real_getaddrinfo = socket.getaddrinfo
_real_connect = socket.socket.connect


class NetworkBlockedError(OSError):
    """Raised when a test tries to use the network."""


def _host(address: Any) -> Any:
    return address[0] if isinstance(address, tuple) else address


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host not in LOCAL_HOSTS:
            raise NetworkBlockedError(f"Tests must not use the network (looked up {host!r}).")
        return _real_getaddrinfo(host, *args, **kwargs)

    def connect(self: socket.socket, address: Any) -> None:
        if _host(address) not in LOCAL_HOSTS:
            raise NetworkBlockedError(f"Tests must not use the network (connect {address!r}).")
        _real_connect(self, address)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", connect)
