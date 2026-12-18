import io
import logging
import os
import time
from contextlib import asynccontextmanager

import torch
from diffusers import AutoPipelineForText2Image
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from opentelemetry import metrics
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Model config (use sd-turbo for fast 1-step inference; switch to v2 model later)
MODEL_ID = os.getenv("MODEL_ID", "stabilityai/sd-turbo")
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1")
OTEL_ENDPOINT = os.getenv(
    "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT",
    "http://localhost:4318/v1/metrics",
)

pipe = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipe
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    logger.info(f"Loading model '{MODEL_ID}' ({MODEL_VERSION}) on {device}...")
    pipe = AutoPipelineForText2Image.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        variant="fp16" if device == "cuda" else None,
    )
    pipe.to(device)
    logger.info("Model loaded and ready.")
    yield
    pipe = None


app = FastAPI(
    title="Text-to-Image ML Service",
    version="1.0.0",
    lifespan=lifespan,
)

resource = Resource.create({
    "service.name": "text-to-image-api",
    "model.version": MODEL_VERSION,
})
metric_reader = PeriodicExportingMetricReader(
    OTLPMetricExporter(endpoint=OTEL_ENDPOINT),
    export_interval_millis=5000,
)
meter_provider = MeterProvider(resource=resource, metric_readers=[metric_reader])
metrics.set_meter_provider(meter_provider)

meter = metrics.get_meter("text_to_image")
prediction_counter = meter.create_counter("ml_predictions_total", unit="1")
error_counter = meter.create_counter("ml_prediction_errors_total", unit="1")
latency_histogram = meter.create_histogram("ml_inference_duration_ms", unit="ms")

FastAPIInstrumentor.instrument_app(app, excluded_urls="/health")


class GenerateRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=3,
        max_length=500,
        examples=["a cyberpunk cat drinking coffee"],
    )
    num_inference_steps: int = Field(default=1, ge=1, le=50)
    guidance_scale: float = Field(default=0.0, ge=0.0, le=20.0)


@app.get("/health")
def health_check():
    """Used by Kubernetes liveness and readiness probes."""
    if pipe is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return {
        "status": "ok",
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
    }


@app.post("/v1/generate")
def generate_image(req: GenerateRequest):
    if pipe is None:
        error_counter.add(1, {"model_version": MODEL_VERSION, "status": "503"})
        raise HTTPException(status_code=503, detail="Model unavailable")

    start = time.perf_counter()
    try:
        result = pipe(
            prompt=req.prompt,
            num_inference_steps=req.num_inference_steps,
            guidance_scale=req.guidance_scale,
        )
        image = result.images[0]

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        buffer.seek(0)

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        latency_histogram.record(latency_ms, {"model_version": MODEL_VERSION})
        prediction_counter.add(1, {"model_version": MODEL_VERSION, "status": "200"})
        logger.info(f"Generated image in {latency_ms}ms | version={MODEL_VERSION}")

        return StreamingResponse(
            buffer,
            media_type="image/png",
            headers={
                "X-Model-Version": MODEL_VERSION,
                "X-Inference-Latency-Ms": str(latency_ms),
            },
        )
    except Exception as exc:
        error_counter.add(1, {"model_version": MODEL_VERSION, "status": "500"})
        logger.exception("Image generation failed")
        raise HTTPException(status_code=500, detail=str(exc))