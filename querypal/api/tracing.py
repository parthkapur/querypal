"""OpenInference/OpenTelemetry tracing to Arize Phoenix. Never raises: no Phoenix means no traces, not a crash."""
import logging

log = logging.getLogger("querypal.api")


def setup_tracing(endpoint: str = "http://localhost:6006/v1/traces") -> None:
    try:
        from openinference.semconv.resource import ResourceAttributes
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider = TracerProvider(resource=Resource({ResourceAttributes.PROJECT_NAME: "querypal"}))
        # Batch export runs on a background thread, so a dead collector only logs warnings.
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        trace.set_tracer_provider(provider)
    except Exception:
        log.warning("tracing disabled: could not set up exporter for %s", endpoint, exc_info=True)
