import time
import random
import functools

from opentelemetry import trace, metrics
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.exporter.prometheus import PrometheusMetricReader
from opentelemetry.sdk.resources import Resource
from prometheus_client import start_http_server
from opentelemetry.metrics import Observation

resource = Resource.create({
    "service.name": "hello-otel-decorated",
    "service.version": "2.0.0",
})

tracer_provider = TracerProvider(resource=resource)
tracer_provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
trace.set_tracer_provider(tracer_provider)
tracer = trace.get_tracer("hello-otel-decorated")

prometheus_reader = PrometheusMetricReader()
meter_provider = MeterProvider(resource=resource, metric_readers=[prometheus_reader])
metrics.set_meter_provider(meter_provider)
meter = metrics.get_meter("hello-otel-decorated")

_call_counter = meter.create_counter(
    name="hello_function_calls_total",
    description="Total calls per function",
)
_duration_histogram = meter.create_histogram(
    name="hello_function_duration_ms",
    description="Function duration in milliseconds",
    unit="ms",
)
_active_ops_updown = meter.create_up_down_counter(
    name="hello_active_operations",
    description="Function calls currently in progress",
)
_error_counter = meter.create_counter(
    name="hello_errors_total",
    description="Total errors per function",
)

_last_result = 0.0

def _read_last_result(options):
    yield Observation(_last_result, {"function": "add_numbers"})

meter.create_observable_gauge(
    name="hello_last_addition_result",
    description="Result of the most recent add_numbers() call",
    callbacks=[_read_last_result],
)


def traced(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with tracer.start_as_current_span(fn.__name__) as span:
            span.set_attribute("function.name", fn.__name__)
            return fn(*args, **kwargs)
    return wrapper


def counted(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        _call_counter.add(1, {"function": fn.__name__})
        return fn(*args, **kwargs)
    return wrapper


def timed(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        _active_ops_updown.add(1, {"function": fn.__name__})
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            _duration_histogram.record(elapsed_ms, {"function": fn.__name__})
            _active_ops_updown.add(-1, {"function": fn.__name__})
    return wrapper


def track_errors(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            span = trace.get_current_span()
            span.set_status(trace.StatusCode.ERROR, str(e))
            span.record_exception(e)
            _error_counter.add(1, {"function": fn.__name__})
            raise
    return wrapper


def set_span_attrs(**attrs):
    span = trace.get_current_span()
    for key, value in attrs.items():
        span.set_attribute(key, value)


@traced
@counted
def say_hello(name: str) -> str:
    result = f"Hello, {name}!"
    set_span_attrs(input_name=name, output_message=result)
    print(f"  say_hello({name!r}) → {result!r}")
    return result


@traced
@counted
@timed
def add_numbers(a: float, b: float) -> float:
    global _last_result
    result = a + b
    _last_result = result
    set_span_attrs(input_a=a, input_b=b, output_result=result)
    print(f"  add_numbers({a}, {b}) → {result}")
    return result


@traced
@counted
@timed
def slow_operation(label: str = "work") -> str:
    set_span_attrs(operation_label=label)

    with tracer.start_as_current_span("step_1_prepare"):
        time.sleep(random.uniform(0.1, 0.3))

    with tracer.start_as_current_span("step_2_process"):
        time.sleep(random.uniform(0.2, 0.5))

    with tracer.start_as_current_span("step_3_finalise"):
        time.sleep(random.uniform(0.05, 0.1))

    result = f"Completed '{label}'"
    print(f"  slow_operation({label!r}) → {result!r}")
    return result


@traced
@counted
@timed
@track_errors
def risky_operation(number: int) -> str:
    set_span_attrs(input_number=number, is_odd=number % 2 != 0)
    time.sleep(0.05)

    if number % 2 != 0:
        raise ValueError(f"Odd numbers not allowed: {number}")

    result = f"Processed {number} successfully"
    print(f"  risky_operation({number}) → OK")
    return result


if __name__ == "__main__":
    start_http_server(8000)

    print("=" * 55)
    print("  Hello OTel — decorator pattern")
    print("  Metrics : http://localhost:8000/metrics")
    print("  Traces  : printed below as JSON")
    print("=" * 55)

    run = 0
    while True:
        run += 1
        print(f"\n── Round {run} ──────────────────────────────────")

        say_hello("Alice")
        say_hello("Bob")

        add_numbers(10, 5)
        add_numbers(random.uniform(1, 100), random.uniform(1, 100))

        slow_operation("data sync")

        for n in [2, 3, 4, 7]:
            try:
                risky_operation(n)
            except ValueError:
                pass

        print(f"\n  → Metrics: http://localhost:8000/metrics")
        print(f"  → Waiting 5s...")
        time.sleep(5)