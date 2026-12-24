import json
import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from . import gemini, rag
from .config import get_settings
from .store import ensure_index

log = logging.getLogger("portfolio-rag")
settings = get_settings()


def client_ip(request: Request) -> str:
    # Behind Render/Vercel proxies the real IP is the first X-Forwarded-For entry.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


limiter = Limiter(key_func=client_ip)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.collection = ensure_index()
    log.info("Index ready: %s chunks", app.state.collection.count())
    yield


app = FastAPI(title="Kuldeep Soni Portfolio RAG API", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=1500)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=settings.max_question_chars)
    history: list[Message] = Field(default_factory=list, max_length=12)

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question must not be blank")
        return v


class Source(BaseModel):
    id: str
    title: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


@app.get("/health")
def health():
    return {"status": "ok", "chunks": app.state.collection.count()}


UNAVAILABLE = "The assistant is temporarily unavailable. Please try again shortly."


def event(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


def stream_answer(collection, question, history):
    try:
        yield event("status", {"stage": "searching"})
        plan = rag.prepare_answer(collection, question, history)
        yield event("status", {"stage": "preparing"})
        has_text = False
        if plan.paragraphs:
            chunks = (("\n\n" if i else "") + line for i, line in enumerate(plan.paragraphs))
        else:
            chunks = gemini.generate_stream(*plan.generation_args)
        for text in chunks:
            if text.strip():
                has_text = True
            yield event("delta", {"text": text})
        if not has_text:
            yield event("delta", {"text": rag.EMPTY_ANSWER})
        yield event("done", {"sources": plan.sources})
    except Exception:
        # Headers have already been sent, so report failure inside the stream.
        log.exception("stream failed")
        yield event("error", {"detail": UNAVAILABLE})


@app.post("/ask", response_model=AskResponse,
          responses={200: {"content": {"text/event-stream": {}}}})
@limiter.limit(settings.rate_limit)
def ask(request: Request, body: AskRequest):
    try:
        history = [m.model_dump() for m in body.history]
        if "text/event-stream" in request.headers.get("accept", ""):
            return StreamingResponse(
                stream_answer(app.state.collection, body.question, history),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
            )
        plan = rag.prepare_answer(app.state.collection, body.question, history)
        answer = "\n\n".join(plan.paragraphs) if plan.paragraphs else gemini.generate(*plan.generation_args)
        return {"answer": answer or rag.EMPTY_ANSWER, "sources": plan.sources}
    except Exception:
        log.exception("ask failed")
        raise HTTPException(
            status_code=502,
            detail=UNAVAILABLE,
        )
