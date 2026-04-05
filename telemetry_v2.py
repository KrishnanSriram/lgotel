import time
import functools
from prometheus_client import start_http_server

from opentelemetry import trace, metrics
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.exporter.prometheus import PrometheusMetricReader
from opentelemetry.sdk.resources import Resource


RESOURCE = Resource.create({
    "service.name":            "langgraph-ollama-pipeline",
    "service.version":         "2.0.0",
    "deployment.environment":  "development",
})

# Tracing
_tracer_provider = TracerProvider(resource=RESOURCE)
_tracer_provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
trace.set_tracer_provider(_tracer_provider)
TRACER = trace.get_tracer("langgraph.pipeline")

# Metrics
_prometheus_reader = PrometheusMetricReader()
_meter_provider    = MeterProvider(resource=RESOURCE, metric_readers=[_prometheus_reader])
metrics.set_meter_provider(_meter_provider)
METER = metrics.get_meter("langgraph.pipeline")

# Instruments
node_invocation_counter = METER.create_counter(
    name="langgraph_node_invocations_total",
    description="Total times each node was invoked",
    unit="1",
)
node_latency_histogram = METER.create_histogram(
    name="langgraph_node_latency_milliseconds",
    description="Latency of each node in milliseconds",
    unit="ms",
)
node_error_counter = METER.create_counter(
    name="langgraph_node_errors_total",
    description="Total errors raised inside each node",
    unit="1",
)
active_nodes_updown = METER.create_up_down_counter(
    name="langgraph_active_nodes",
    description="Nodes currently executing",
    unit="1",
)
graph_run_counter = METER.create_counter(
    name="langgraph_graph_runs_total",
    description="Total graph runs by outcome",
    unit="1",
)
llm_token_counter = METER.create_counter(
    name="langgraph_llm_tokens_total",
    description="Estimated LLM tokens used per node",
    unit="1",
)
llm_response_length_histogram = METER.create_histogram(
    name="langgraph_llm_response_chars",
    description="Character length of each LLM response",
    unit="chars",
)


# Attach attributes to the active span from anywhere in the call stack
def set_span_attrs(**attrs):
    span = trace.get_current_span()
    for key, value in attrs.items():
        span.set_attribute(key, str(value))


# Record LLM response size and token usage after a call_llm()
def record_llm_usage(node_name: str, response: str, token_estimate: int | None = None):
    llm_response_length_histogram.record(len(response), {"node": node_name})
    if token_estimate is not None:
        llm_token_counter.add(token_estimate, {"node": node_name})


def start_prometheus_server(port: int = 8000) -> None:
    start_http_server(port)
    print(f"[Telemetry] Prometheus metrics at http://localhost:{port}/metrics")


# Wraps the function in a span named after the function
def traced(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with TRACER.start_as_current_span(f"node.{fn.__name__}") as span:
            span.set_attribute("node.name", fn.__name__)
            return fn(*args, **kwargs)
    return wrapper


# Records duration in histogram and tracks active node count via UpDownCounter
def timed(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        active_nodes_updown.add(1, {"node": fn.__name__})
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            node_latency_histogram.record(elapsed_ms, {"node": fn.__name__})
            set_span_attrs(node_latency_ms=round(elapsed_ms, 2))
            active_nodes_updown.add(-1, {"node": fn.__name__})
    return wrapper


# Increments the node invocation counter on every call
def counted(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        node_invocation_counter.add(1, {"node": fn.__name__})
        return fn(*args, **kwargs)
    return wrapper


# Marks span as ERROR, records exception, increments error counter, then re-raises
def track_errors(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            span = trace.get_current_span()
            span.set_status(trace.StatusCode.ERROR, str(exc))
            span.record_exception(exc)
            node_error_counter.add(1, {"node": fn.__name__})
            raise
    return wrapper


# Combines @traced, @counted, @timed, @track_errors into a single decorator
def node(fn):
    return traced(counted(timed(track_errors(fn))))