"""
telemetry.py
============
OpenTelemetry setup: traces + metrics exported for Prometheus scraping.

Prometheus metrics are exposed on http://localhost:8000/metrics by default.
Connect a Prometheus instance and point it at that endpoint.
"""

import time
import functools
from contextlib import contextmanager

from opentelemetry import trace, metrics
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.exporter.prometheus import PrometheusMetricReader
from opentelemetry.sdk.resources import Resource
from prometheus_client import start_http_server

# ──────────────────────────────────────────────
# Shared resource identity
# ──────────────────────────────────────────────
RESOURCE = Resource.create(
    {
        "service.name": "langgraph-ollama-pipeline",
        "service.version": "1.0.0",
        "deployment.environment": "development",
    }
)

# ──────────────────────────────────────────────
# Tracing (console + extensible to OTLP)
# ──────────────────────────────────────────────
_tracer_provider = TracerProvider(resource=RESOURCE)
_tracer_provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
trace.set_tracer_provider(_tracer_provider)

TRACER = trace.get_tracer("langgraph.pipeline")

# ──────────────────────────────────────────────
# Metrics → Prometheus
# ──────────────────────────────────────────────
_prometheus_reader = PrometheusMetricReader()
_meter_provider = MeterProvider(resource=RESOURCE, metric_readers=[_prometheus_reader])
metrics.set_meter_provider(_meter_provider)

METER = metrics.get_meter("langgraph.pipeline")

# ---------- individual instruments ----------

# Counts how many times each node was invoked
node_invocation_counter = METER.create_counter(
    name="langgraph_node_invocations_total",
    description="Total number of times each graph node was invoked",
    unit="1",
)

# Tracks latency (ms) for each node
node_latency_histogram = METER.create_histogram(
    name="langgraph_node_latency_milliseconds",
    description="Latency of each graph node in milliseconds",
    unit="ms",
)

# Tracks how many tokens the LLM reported (if available)
llm_token_counter = METER.create_counter(
    name="langgraph_llm_tokens_total",
    description="Total LLM tokens used (prompt + completion)",
    unit="1",
)

# Tracks errors per node
node_error_counter = METER.create_counter(
    name="langgraph_node_errors_total",
    description="Total errors raised inside each graph node",
    unit="1",
)

# Tracks graph-level run outcomes
graph_run_counter = METER.create_counter(
    name="langgraph_graph_runs_total",
    description="Total graph runs by outcome (success / error)",
    unit="1",
)

# Gauge: words in the last LLM response (demo of UpDownCounter as a gauge proxy)
response_word_gauge = METER.create_up_down_counter(
    name="langgraph_last_response_words",
    description="Number of words in the most-recent LLM response per node",
    unit="1",
)

# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def start_prometheus_server(port: int = 8000) -> None:
    """Start the Prometheus metrics HTTP server."""
    start_http_server(port)
    print(f"[Telemetry] Prometheus metrics available at http://localhost:{port}/metrics")


@contextmanager
def node_span(node_name: str, extra_attrs: dict | None = None):
    """
    Context manager that wraps a node execution with:
      - an OTel span
      - invocation counter increment
      - latency histogram recording
      - error counter increment on exceptions
    """
    node_invocation_counter.add(1, {"node": node_name})
    start = time.perf_counter()

    with TRACER.start_as_current_span(f"node.{node_name}") as span:
        span.set_attribute("node.name", node_name)
        if extra_attrs:
            for k, v in extra_attrs.items():
                span.set_attribute(k, str(v))
        try:
            yield span
        except Exception as exc:
            node_error_counter.add(1, {"node": node_name})
            span.record_exception(exc)
            span.set_status(trace.StatusCode.ERROR, str(exc))
            raise
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            node_latency_histogram.record(elapsed_ms, {"node": node_name})
            span.set_attribute("node.latency_ms", elapsed_ms)


def record_llm_usage(node_name: str, response_text: str, token_estimate: int | None = None) -> None:
    # Record token usage and response word count after an LLM call
    words = len(response_text.split())
    # Reset the gauge by subtracting a large number isn't possible with UpDownCounter
    # in a real scenario you'd use an ObservableGauge; here we simply add the delta.
    response_word_gauge.add(words, {"node": node_name})

    if token_estimate is not None:
        llm_token_counter.add(token_estimate, {"node": node_name})