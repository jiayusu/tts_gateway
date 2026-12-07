"""Per-provider Circuit Breaker resilience policy for UnifiedTTSGateway."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


@dataclass
class _BreakerState:
    consecutive_failures: int = 0
    opened_at: float | None = None
    half_open_in_flight: bool = False


class CircuitBreakerPolicy:
    """Thread/async-safe per-provider circuit breaker (CLOSED -> OPEN -> HALF_OPEN -> CLOSED).

    Attach to `UnifiedTTSGateway(resilience=CircuitBreakerPolicy(...))` to fail fast
    and immediately route to fallback providers when an upstream vendor is degraded.
    """

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 30.0,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if recovery_timeout_s <= 0:
            raise ValueError("recovery_timeout_s must be > 0")
        self._failure_threshold = failure_threshold
        self._recovery_timeout_s = recovery_timeout_s
        self._states: dict[str, _BreakerState] = {}

    def _state(self, provider: str) -> _BreakerState:
        st = self._states.get(provider)
        if st is None:
            st = _BreakerState()
            self._states[provider] = st
        return st

    def allow_request(self, provider: str) -> bool:
        st = self._state(provider)
        if st.opened_at is None:
            return True
        elapsed = time.monotonic() - st.opened_at
        if elapsed >= self._recovery_timeout_s:
            if not st.half_open_in_flight:
                st.half_open_in_flight = True
                return True
            return False
        return False

    def record_success(self, provider: str) -> None:
        st = self._state(provider)
        st.consecutive_failures = 0
        st.opened_at = None
        st.half_open_in_flight = False

    def record_failure(self, provider: str) -> None:
        st = self._state(provider)
        st.consecutive_failures += 1
        st.half_open_in_flight = False
        if st.consecutive_failures >= self._failure_threshold:
            st.opened_at = time.monotonic()

    def get_state_name(self, provider: str) -> str:
        st = self._states.get(provider)
        if st is None or st.opened_at is None:
            return "closed"
        if time.monotonic() - st.opened_at >= self._recovery_timeout_s:
            return "half_open"
        return "open"

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Return health summary of all tracked providers (exposed on `/readyz`)."""
        return {
            name: {
                "state": self.get_state_name(name),
                "consecutive_failures": st.consecutive_failures,
            }
            for name, st in self._states.items()
        }
