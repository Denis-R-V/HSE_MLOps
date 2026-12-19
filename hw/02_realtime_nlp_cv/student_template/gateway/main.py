"""Real-time inference gateway — СКЕЛЕТ.

Готовы /health и /metrics. Остальные ручки реализуйте сами по контракту
(API_CONTRACT.md в корне этого каталога):
    /triton/health, /vllm/health, /metrics/triton, /metrics/vllm, /metrics/node,
    /info (Bearer, с полем gpu), /vision (Bearer, модель вашего варианта — make variant),
    /chat (Bearer, SSE).

Как структурировать код (auth, конфиг, инференс) — на ваше усмотрение.
"""
from __future__ import annotations

import os
import httpx
import jwt
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import tritonclient.http as triton_http
from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from PIL import Image
from prometheus_fastapi_instrumentator import Instrumentator

IMAGENET_CLASSES = Path(__file__).with_name("imagenet_classes.txt").read_text(encoding="utf-8").splitlines()

app = FastAPI(title="Real-time Inference Gateway")

Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)

bearer = HTTPBearer(auto_error=False)


def require_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
) -> None:
    if credentials is None:
        raise HTTPException(status_code=401, detail="Bearer token required")

    try:
        jwt.decode(credentials.credentials, os.environ["JWT_SECRET"], algorithms=["HS256"])
    except jwt.InvalidTokenError as exc:
        raise HTTPException(status_code=401, detail="Invalid bearer token") from exc


def backend_get(url, error_status=503):
    try:
        response = httpx.get(url, timeout=3)
        response.raise_for_status()
        return response
    except httpx.HTTPError as exc:
        raise HTTPException(error_status, "Backend unavailable") from exc


async def stream_chat(url, payload):
    client = httpx.AsyncClient(timeout=60)
    try:
        request = client.build_request("POST", url, json=payload)
        upstream = await client.send(request, stream=True)
    except httpx.RequestError as exc:
        await client.aclose()
        raise HTTPException(502, "vLLM unavailable") from exc

    if not upstream.is_success:
        status = 400 if upstream.is_client_error else 502
        await upstream.aclose()
        await client.aclose()
        raise HTTPException(status, "vLLM request failed")

    async def chunks():
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
        finally:
            await upstream.aclose()
            await client.aclose()

    return StreamingResponse(chunks(), media_type="text/event-stream")


def preprocess_image(data: bytes) -> np.ndarray:
    with Image.open(BytesIO(data)) as source:
        image = source.convert("RGB")

    width, height = image.size
    if width <= height:
        size = (232, height * 232 // width)
    else:
        size = (width * 232 // height, 232)
    image = image.resize(size, Image.Resampling.BILINEAR)

    left = round((image.width - 224) / 2)
    top = round((image.height - 224) / 2)
    image = image.crop((left, top, left + 224, top + 224))

    pixels = np.asarray(image, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    pixels = (pixels - mean) / std

    return pixels.transpose(2, 0, 1)[None, ...]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


# TODO: реализуйте остальные ручки контракта (см. API_CONTRACT.md).
@app.get("/info", dependencies=[Depends(require_token)])
def info() -> dict:
    return {
        "student": {
            "name": os.environ["STUDENT_NAME"],
            "email": os.environ["STUDENT_EMAIL"],
        },
        "models": {
            "vision": os.environ["CV_MODEL"],
            "llm": os.environ["LLM_MODEL"],
        },
        "gpu": os.environ["GPU_NAME"],
        "version": "1.0",
    }


@app.get("/triton/health")
def triton_health():
    backend_get(f"http://{os.environ['TRITON_URL']}/v2/health/ready")
    return {"backend": "triton", "ready": True, "model": os.environ["CV_MODEL"]}


@app.get("/vllm/health")
def vllm_health():
    response = backend_get(f"{os.environ['VLLM_URL']}/v1/models")
    models = [model["id"] for model in response.json()["data"]]
    return {"backend": "vllm", "ready": True, "models": models}


@app.get("/metrics/triton")
def triton_metrics():
    response = backend_get(os.environ["TRITON_METRICS_URL"], error_status=502)
    return Response(content=response.content, media_type="text/plain")


@app.get("/metrics/vllm")
def vllm_metrics():
    response = backend_get(f"{os.environ['VLLM_URL']}/metrics", error_status=502)
    return Response(content=response.content, media_type="text/plain")


@app.get("/metrics/node")
def node_metrics():
    response = backend_get(os.environ["NODE_METRICS_URL"], error_status=502)
    return Response(content=response.content, media_type="text/plain")


@app.post("/chat", dependencies=[Depends(require_token)])
async def chat(request: Request):
    try:
        payload = await request.json()
    except ValueError as exc:
        raise HTTPException(400, "Invalid JSON") from exc

    if not isinstance(payload, dict) or not payload.get("messages"):
        raise HTTPException(400, "messages is required")

    payload["model"] = os.environ["LLM_MODEL"]
    url = f"{os.environ['VLLM_URL']}/v1/chat/completions"

    if payload.get("stream"):
        return await stream_chat(url, payload)

    try:
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(url, json=payload)
    except httpx.RequestError as exc:
        raise HTTPException(502, "vLLM unavailable") from exc

    if 400 <= response.status_code < 500:
        raise HTTPException(400, "vLLM rejected the request")

    if not response.is_success:
        raise HTTPException(502, "vLLM backend error")

    return response.json()


@app.post("/vision", dependencies=[Depends(require_token)])
def vision(file: UploadFile = File(...)):
    try:
        tensor = preprocess_image(file.file.read())
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Invalid image") from exc

    model = os.environ["CV_MODEL"]
    triton_input = triton_http.InferInput("INPUT__0", list(tensor.shape), "FP32")
    triton_input.set_data_from_numpy(tensor)
    triton_output = triton_http.InferRequestedOutput("OUTPUT__0")

    try:
        with triton_http.InferenceServerClient(
            url=os.environ["TRITON_URL"],
            connection_timeout=3,
            network_timeout=10,
        ) as client:
            started = perf_counter()
            result = client.infer(model, [triton_input], outputs=[triton_output])
            latency_ms = (perf_counter() - started) * 1000

        output = result.as_numpy("OUTPUT__0")
    except Exception as exc:
        raise HTTPException(502, "Triton inference failed") from exc

    if output is None or output.shape != (1, len(IMAGENET_CLASSES)):
        raise HTTPException(502, "Unexpected Triton output")

    logits = output[0]
    scores = np.exp(logits - logits.max())
    scores /= scores.sum()
    top5 = np.argsort(scores)[-5:][::-1]

    predictions = [
        {
            "class_id": int(index),
            "label": IMAGENET_CLASSES[index],
            "score": float(scores[index]),
        }
        for index in top5
    ]
    return {"model": model, "predictions": predictions, "latency_ms": latency_ms}
