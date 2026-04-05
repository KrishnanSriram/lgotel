

import time
import random

# ─────────────────────────────────────────────────────────────
# STEP 1 — Import OTel
#
# opentelemetry.trace  → for creating spans (traces)
# opentelemetry.metrics → for creating counters, histograms etc.
# ─────────────────────────────────────────────────────────────
from opentelemetry import trace, metrics

# SDK = the actual implementation of the OTel standard
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.exporter.prometheus import PrometheusMetricReader
from opentelemetry.sdk.resources import Resource
from prometheus_client import start_http_server
from opentelemetry.metrics import Observation


# ─────────────────────────────────────────────────────────────
# STEP 2 — Tell OTel who we are (Resource)
#
# A Resource is just a label that gets attached to every single
# span and metric this process emits. It identifies the service.
# Think of it as the "from" field on an envelope.
# ─────────────────────────────────────────────────────────────
resource = Resource.create({
    "service.name": "hello-otel",
    "service.version": "1.0.0",
})


# ─────────────────────────────────────────────────────────────
# STEP 3 — Set up TRACING
#
# TracerProvider  = the factory that creates Tracers
# ConsoleSpanExporter = sends finished spans to stdout as JSON
# BatchSpanProcessor  = collects spans and flushes them in batches
#
# In production you'd swap ConsoleSpanExporter for
# OTLPSpanExporter pointing at Jaeger or Grafana Tempo.
# ─────────────────────────────────────────────────────────────
tracer_provider = TracerProvider(resource=resource)
tracer_provider.add_span_processor(
    BatchSpanProcessor(ConsoleSpanExporter())
)
trace.set_tracer_provider(tracer_provider)

# The tracer is what your code actually calls to create spans.
# The string name ("hello-otel") just labels which part of
# the codebase this tracer belongs to.
tracer = trace.get_tracer("hello-otel")


# ─────────────────────────────────────────────────────────────
# STEP 4 — Set up METRICS
#
# PrometheusMetricReader = starts an HTTP server so Prometheus
#   can scrape metrics at /metrics
# MeterProvider = the factory that creates Meters
# ─────────────────────────────────────────────────────────────
prometheus_reader = PrometheusMetricReader()
meter_provider = MeterProvider(resource=resource, metric_readers=[prometheus_reader])
metrics.set_meter_provider(meter_provider)

# The meter is what your code calls to create instruments.
meter = metrics.get_meter("hello-otel")


# ─────────────────────────────────────────────────────────────
# STEP 5 — Create instruments (the things that record data)
#
# You create these ONCE at startup, then call them anywhere.
# ─────────────────────────────────────────────────────────────

# COUNTER — only ever goes up, counts how many times something happened
call_counter = meter.create_counter(
    name="hello_function_calls_total",
    description="How many times each function was called",
)

# HISTOGRAM — records individual values, lets you compute averages & percentiles
duration_histogram = meter.create_histogram(
    name="hello_function_duration_ms",
    description="How long each function took in milliseconds",
    unit="ms",
)

# UP-DOWN COUNTER — goes up AND down, tracks a current quantity
active_ops_updown = meter.create_up_down_counter(
    name="hello_active_operations",
    description="How many function calls are currently in progress",
)

# OBSERVABLE GAUGE — OTel calls your callback to read a value
# instead of you pushing a value. Good for things that already
# exist somewhere (memory, config values, queue depth).
_last_result = 0.0   # we'll update this inside add_numbers()

def read_last_result(observer):
    # OTel calls this function on a schedule.
    # You just observe() the current value — no add() needed.
    yield Observation(_last_result, {"function": "add_numbers"})

meter.create_observable_gauge(
    name="hello_last_addition_result",
    description="The result of the most recent add_numbers() call",
    callbacks=[read_last_result],
)

# ERROR COUNTER — counts failures per function
error_counter = meter.create_counter(
    name="hello_errors_total",
    description="How many errors each function raised",
)


# ─────────────────────────────────────────────────────────────
# THE FOUR FUNCTIONS
# Each one shows a different OTel pattern.
# ─────────────────────────────────────────────────────────────

def say_hello(name: str) -> str:
    """
    Function 1 — the absolute minimum OTel integration.

    Pattern: open a span, record one counter, done.
    The span captures: when it started, when it ended, its name.
    The counter captures: how many times this function ran.
    """
    # ── TRACE: open a span ───────────────────
    # Everything inside this `with` block is recorded as one span.
    # The span automatically records start time and end time.
    with tracer.start_as_current_span("say_hello") as span:

        # ── TRACE: attach data to the span ───
        # Attributes are key-value pairs stored on the span.
        # They show up in Jaeger/Tempo so you can filter and search.
        span.set_attribute("input.name", name)

        result = f"Hello, {name}!"

        span.set_attribute("output.message", result)

        # ── METRIC: increment the counter ────
        # The label {"function": "say_hello"} lets you filter
        # in Prometheus: hello_function_calls_total{function="say_hello"}
        call_counter.add(1, {"function": "say_hello"})

        print(f"  say_hello({name!r}) → {result!r}")
        return result


def add_numbers(a: float, b: float) -> float:
    """
    Function 2 — shows how to record a value (not just count events).

    Pattern: span + histogram (for duration) + observable gauge (for result).
    """
    global _last_result

    with tracer.start_as_current_span("add_numbers") as span:
        span.set_attribute("input.a", a)
        span.set_attribute("input.b", b)

        start = time.perf_counter()         # start our own timer

        result = a + b
        _last_result = result               # observable gauge will pick this up

        elapsed_ms = (time.perf_counter() - start) * 1000

        span.set_attribute("output.result", result)
        span.set_attribute("duration_ms", elapsed_ms)

        # ── METRIC: counter ──────────────────
        call_counter.add(1, {"function": "add_numbers"})

        # ── METRIC: histogram ────────────────
        # Records elapsed_ms as one data point.
        # After many calls, Prometheus can tell you:
        #   average, p50, p95, p99 duration
        duration_histogram.record(elapsed_ms, {"function": "add_numbers"})

        print(f"  add_numbers({a}, {b}) → {result}  ({elapsed_ms:.3f}ms)")
        return result


def slow_operation(label: str = "work") -> str:
    """
    Function 3 — shows UpDownCounter and child spans.

    Pattern: UpDownCounter tracks in-progress calls.
             Child spans break the work into named steps.
    """
    with tracer.start_as_current_span("slow_operation") as span:
        span.set_attribute("operation.label", label)

        # ── METRIC: signal that we're starting ──
        # add(+1) when work begins ...
        active_ops_updown.add(1, {"function": "slow_operation"})

        start = time.perf_counter()

        try:
            # ── TRACE: child span for step 1 ──
            # This creates a span *inside* the parent "slow_operation" span.
            # In Jaeger you'd see it as an indented child row.
            with tracer.start_as_current_span("step_1_prepare"):
                time.sleep(random.uniform(0.1, 0.3))

            # ── TRACE: child span for step 2 ──
            with tracer.start_as_current_span("step_2_process"):
                time.sleep(random.uniform(0.2, 0.5))

            # ── TRACE: child span for step 3 ──
            with tracer.start_as_current_span("step_3_finalise"):
                time.sleep(random.uniform(0.05, 0.1))

            elapsed_ms = (time.perf_counter() - start) * 1000
            span.set_attribute("duration_ms", elapsed_ms)

            call_counter.add(1, {"function": "slow_operation"})
            duration_histogram.record(elapsed_ms, {"function": "slow_operation"})

            result = f"Completed '{label}'"
            print(f"  slow_operation({label!r}) → {result!r}  ({elapsed_ms:.0f}ms)")
            return result

        finally:
            # ── METRIC: signal that we're done ──
            # add(-1) when work finishes — whether it succeeded or not.
            # The UpDownCounter now reflects the true number of in-flight calls.
            active_ops_updown.add(-1, {"function": "slow_operation"})


def risky_operation(number: int) -> str:
    """
    Function 4 — shows error recording on spans.

    Pattern: if an exception occurs, mark the span as ERROR
             and record the exception so it appears in the trace.
             Also increment an error counter.

    Fails when number is odd (on purpose).
    """
    with tracer.start_as_current_span("risky_operation") as span:
        span.set_attribute("input.number", number)
        span.set_attribute("input.is_odd", number % 2 != 0)

        start = time.perf_counter()

        try:
            time.sleep(0.05)

            if number % 2 != 0:
                # Simulate a failure
                raise ValueError(f"Odd numbers not allowed: {number}")

            result = f"Processed {number} successfully"
            elapsed_ms = (time.perf_counter() - start) * 1000

            span.set_attribute("output.result", result)
            call_counter.add(1, {"function": "risky_operation", "status": "success"})
            duration_histogram.record(elapsed_ms, {"function": "risky_operation"})

            print(f"  risky_operation({number}) → OK")
            return result

        except ValueError as e:
            elapsed_ms = (time.perf_counter() - start) * 1000

            # ── TRACE: mark span as failed ───────────────
            # StatusCode.ERROR turns the span red in Jaeger/Tempo.
            span.set_status(trace.StatusCode.ERROR, str(e))

            # ── TRACE: record the exception on the span ──
            # Attaches the exception type, message, and stack trace
            # directly to the span so you can see it alongside the trace.
            span.record_exception(e)

            # ── METRIC: error counter ────────────────────
            error_counter.add(1, {"function": "risky_operation"})
            call_counter.add(1, {"function": "risky_operation", "status": "error"})

            print(f"  risky_operation({number}) → ERROR: {e}")
            raise


# ─────────────────────────────────────────────────────────────
# MAIN — run each function a few times so you have data to query
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # Start the Prometheus metrics HTTP server
    # Your metrics are now readable at http://localhost:8000/metrics
    start_http_server(8000)

    print("=" * 55)
    print("  Hello OTel — minimal demo")
    print("  Metrics : http://localhost:8000/metrics")
    print("  Traces  : printed below as JSON")
    print("=" * 55)

    # Run the loop so Prometheus has data to scrape
    run = 0
    while True:
        run += 1
        print(f"\n── Round {run} ──────────────────────────────────")

        # Function 1 — basic span + counter
        say_hello("Alice")
        say_hello("Bob")

        # Function 2 — histogram + observable gauge
        add_numbers(10, 5)
        add_numbers(random.uniform(1, 100), random.uniform(1, 100))

        # Function 3 — child spans + updowncounter
        slow_operation("data sync")

        # Function 4 — error recording (alternates success/fail)
        for n in [2, 3, 4, 7]:
            try:
                risky_operation(n)
            except ValueError:
                pass  # expected — already recorded on the span

        print(f"\n  → Prometheus metrics: http://localhost:8000/metrics")
        print(f"  → Waiting 5s before next round...")
        time.sleep(5)