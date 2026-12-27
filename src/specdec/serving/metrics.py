"""Prometheus metrics. Each app has its own registry, so tests do not share counters."""

from __future__ import annotations

from collections.abc import Callable

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from .worker import Job

SECONDS = (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30, 60, 120)


class Metrics:
    def __init__(self, queue_depth: Callable[[], int]) -> None:
        self.registry = registry = CollectorRegistry()
        self.requests = Counter(
            "specdec_requests", "Requests by outcome", ["mode", "outcome"], registry=registry
        )
        self.prompt_tokens = Counter("specdec_prompt_tokens", "Prompt tokens", registry=registry)
        self.cached_tokens = Counter(
            "specdec_prompt_tokens_cached", "Prompt tokens found in the cache", registry=registry
        )
        self.new_tokens = Counter(
            "specdec_generated_tokens", "Generated tokens", ["mode"], registry=registry
        )
        self.rounds = Counter("specdec_rounds", "Target passes", ["mode"], registry=registry)
        self.drafted = Counter("specdec_drafted_tokens", "Drafted", ["mode"], registry=registry)
        self.accepted = Counter(
            "specdec_accepted_tokens", "Drafted tokens that were kept", ["mode"], registry=registry
        )
        self.queued = Histogram(
            "specdec_queue_seconds", "Wait before generation", buckets=SECONDS, registry=registry
        )
        self.first_token = Histogram(
            "specdec_first_token_seconds",
            "From arrival to the first token, waiting included",
            buckets=SECONDS,
            registry=registry,
        )
        self.duration = Histogram(
            "specdec_request_seconds", "From arrival to the end", buckets=SECONDS, registry=registry
        )
        depth = Gauge("specdec_queue_depth", "Waiting requests", registry=registry)
        depth.set_function(queue_depth)

    def observe(self, job: Job, outcome: str) -> None:
        stats, mode = job.stats, job.request.mode
        self.requests.labels(mode, outcome).inc()
        self.prompt_tokens.inc(stats.prompt_tokens)
        self.cached_tokens.inc(stats.cached_tokens)
        self.new_tokens.labels(mode).inc(stats.new_tokens)
        self.rounds.labels(mode).inc(stats.rounds)
        self.drafted.labels(mode).inc(stats.drafted)
        self.accepted.labels(mode).inc(stats.accepted)
        if stats.rounds:
            self.queued.observe(job.queued_s)
            self.first_token.observe(job.queued_s + stats.ttft_s)
            self.duration.observe(job.queued_s + stats.total_s)

    def render(self) -> bytes:
        return generate_latest(self.registry)
