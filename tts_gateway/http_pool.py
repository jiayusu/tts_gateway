"""Shared event-loop-aware HTTP connection pool for TTS provider adapters.

Eliminates per-request TCP/TLS handshakes by reusing persistent `httpx.AsyncClient`
instances with sensible connection limits and clean lifecycle teardown.
"""

from __future__ import annotations

import asyncio
from weakref import WeakKeyDictionary

import httpx


class SharedHTTPClientMixin:
    """Mixin for HTTP-based TTS providers to reuse a persistent `httpx.AsyncClient`.

    If an external `client` is injected (e.g., in tests or a shared app lifespan),
    it is used directly and NOT closed by the provider. Otherwise, the provider
    lazily creates and caches an `httpx.AsyncClient` bound to the current running
    event loop (so switching loops in tests never raises "Event loop is closed").
    """

    _timeout_s: float
    _external_client: httpx.AsyncClient | None

    def _init_http_pool(
        self,
        *,
        timeout_s: float = 30.0,
        client: httpx.AsyncClient | None = None,
        max_connections: int = 100,
        max_keepalive_connections: int = 30,
    ) -> None:
        self._timeout_s = timeout_s
        self._external_client = client
        self._pool_limits = httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_keepalive_connections,
            keepalive_expiry=30.0,
        )
        self._loop_clients: WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = (
            WeakKeyDictionary()
        )

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        loop = asyncio.get_running_loop()
        client = self._loop_clients.get(loop)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout_s, connect=min(10.0, self._timeout_s)),
                limits=self._pool_limits,
            )
            self._loop_clients[loop] = client
        return client

    async def aclose(self) -> None:
        """Close any internally-owned pooled AsyncClient for the current loop."""
        if self._external_client is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        client = self._loop_clients.pop(loop, None)
        if client is not None and not client.is_closed:
            await client.aclose()
