import asyncio
import json
import logging
from contextlib import asynccontextmanager
from time import perf_counter

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    LengthFinishReasonError,
)
from pydantic import BaseModel, Field

from nimbus.agent.engine import AgentError, ask
from nimbus.agent.history import chat_turn
from nimbus.api.auth import BearerAuth
from nimbus.config import AGENT, domain_url, model_client
from nimbus.tracing import Trace


@asynccontextmanager
async def lifespan(app):
    async with model_client() as llm:
        app.state.llm = llm
        yield


app = FastAPI(
    title="NimbusDesk Agent",
    lifespan=lifespan,
)


class ChatRequest(
    BaseModel,
    extra="forbid",
    str_strip_whitespace=True,
):
    conversation_id: str = Field(
        min_length=1,
        max_length=128,
    )

    question: str = Field(
        min_length=1,
        max_length=2000,
    )


@app.post("/chat")
async def chat(
    body: ChatRequest,
    request: Request,
    auth: BearerAuth,
):
    if auth is None:
        raise HTTPException(401, "Missing token")

    token = auth.credentials

    queue = asyncio.Queue()

    trace = Trace("chat")
    started = trace.started

    async def run():
        rid = None
        chunks = []
        ttft = None
        has_text = False

        async def emit(kind, **data):
            nonlocal ttft, has_text

            if kind == "tool":
                has_text = False

            if kind == "delta":
                chunks.append(data["text"])

                if data["text"].strip():
                    has_text = True

                    if ttft is None:
                        ttft = round(
                            (perf_counter() - started) * 1000,
                            1,
                        )

            if kind in ("done", "error"):
                data["ttft_ms"] = ttft

                data["total_ms"] = round(
                    (perf_counter() - started) * 1000,
                    1,
                )

            trace.observe(kind, data)

            queue.put_nowait(
                (
                    kind,
                    {"request_id": rid, **data},
                )
            )

        try:
            async with chat_turn(
                token,
                body.conversation_id,
                body.question,
            ) as turn:
                rid = str(turn.request_id)

                await emit("start")

                async with httpx.AsyncClient(
                    base_url=domain_url(),
                    headers={
                        "Authorization": f"Bearer {token}",
                    },
                    timeout=AGENT["domain_timeout"],
                    trust_env=False,
                ) as domain:
                    answer = await ask(
                        request.app.state.llm,
                        domain,
                        body.question,
                        token,
                        turn,
                        emit,
                    )

                if not has_text:
                    await emit("delta", text=answer)

                turn.answer = "".join(chunks)

            await emit("done")

        except HTTPException as exc:
            await emit(
                "error",
                code=exc.status_code,
                detail=exc.detail,
            )

        except (
            TimeoutError,
            httpx.TimeoutException,
            APITimeoutError,
        ):
            await emit(
                "error",
                code=504,
                detail="request_timeout",
            )

        except AgentError as exc:
            await emit("error", code=502, detail=exc.code)

        except LengthFinishReasonError:
            await emit(
                "error",
                code=502,
                detail="generation_limit",
            )

        except (APIConnectionError, APIStatusError):
            await emit(
                "error",
                code=502,
                detail="model_unavailable",
            )

        except httpx.RequestError:
            await emit(
                "error",
                code=503,
                detail="domain_unavailable",
            )

        except httpx.HTTPStatusError:
            await emit(
                "error",
                code=502,
                detail="domain_http_error",
            )

        except Exception as exc:  # noqa: BLE001 - SSE must end even on an unexpected error.
            logging.getLogger(__name__).error("Chat %s failed (%s)", rid, type(exc).__name__)
            await emit(
                "error",
                code=500,
                detail="internal_error",
            )

        finally:
            if rid:
                try:
                    trace.save(
                        rid,
                        trace.status,
                        ttft,
                        "".join(chunks),
                    )

                except OSError as exc:
                    print(
                        "Trace write failed",
                        rid,
                        type(exc).__name__,
                    )

    task = asyncio.create_task(run())

    async def events(first):
        kind, data = first

        while True:
            payload = json.dumps(
                data,
                ensure_ascii=False,
            )

            yield f"event: {kind}\ndata: {payload}\n\n"

            if kind in ("done", "error"):
                break

            kind, data = await queue.get()

    class Stream(StreamingResponse):
        async def __call__(self, scope, receive, send):
            try:
                await super().__call__(
                    scope,
                    receive,
                    send,
                )

            finally:
                task.cancel()

                await asyncio.gather(
                    task,
                    return_exceptions=True,
                )

    try:
        first = await queue.get()

    except asyncio.CancelledError:
        task.cancel()
        raise

    if first[0] == "error":
        raise HTTPException(
            first[1]["code"],
            first[1]["detail"],
        )

    return Stream(
        events(first),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
