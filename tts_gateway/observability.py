"""Prometheus observability metrics collector for UnifiedTTSGateway."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest

from .types import SessionMetrics


class PrometheusMetricsObserver:
    """Records per-session TTFA, duration, throughput, cancellations, and failovers."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self.sessions_total = Counter(
            "tts_gateway_sessions_total",
            "Total TTS synthesis sessions completed",
            ["provider", "mode", "cancelled"],
            registry=self.registry,
        )
        self.ttfa_ms = Histogram(
            "tts_gateway_ttfa_ms",
            "Time-to-first-audio (TTFA) latency in milliseconds",
            ["provider", "mode"],
            buckets=(5, 10, 25, 50, 100, 200, 350, 500, 1000, 2500, 5000),
            registry=self.registry,
        )
        self.duration_ms = Histogram(
            "tts_gateway_session_duration_ms",
            "Total TTS session duration in milliseconds",
            ["provider", "mode"],
            buckets=(25, 50, 100, 250, 500, 1000, 2500, 5000, 15000, 30000),
            registry=self.registry,
        )
        self.audio_bytes_total = Counter(
            "tts_gateway_audio_bytes_total",
            "Total audio payload bytes emitted by the gateway",
            ["provider"],
            registry=self.registry,
        )
        self.fallbacks_total = Counter(
            "tts_gateway_fallbacks_total",
            "Total automatic failover transitions between providers",
            ["from_provider", "to_provider"],
            registry=self.registry,
        )

    def record_session(self, metrics: SessionMetrics) -> None:
        provider = metrics.provider_used or "unknown"
        mode = metrics.mode_used.value if metrics.mode_used else "unknown"
        self.sessions_total.labels(
            provider=provider,
            mode=mode,
            cancelled=str(metrics.cancelled).lower(),
        ).inc()
        if metrics.ttfa_ms is not None:
            self.ttfa_ms.labels(provider=provider, mode=mode).observe(metrics.ttfa_ms)
        self.duration_ms.labels(provider=provider, mode=mode).observe(metrics.total_duration_ms)
        if metrics.total_bytes > 0:
            self.audio_bytes_total.labels(provider=provider).inc(metrics.total_bytes)
        for fb in metrics.fallback_history:
            self.fallbacks_total.labels(
                from_provider=fb.get("from_provider", "unknown"),
                to_provider=fb.get("to_provider", "none"),
            ).inc()

    def render_prometheus(self) -> tuple[str, str]:
        """Return (exposition_text, content_type) for HTTP `/metrics`."""
        return generate_latest(self.registry).decode("utf-8"), CONTENT_TYPE_LATEST
