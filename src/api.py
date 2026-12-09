"""The chat's web API, for the chat page in IBOK (ibok.ipbes.net/en/chat).

    PYTHONPATH=src uvicorn api:app --port 8000

Everything is under /chat-api, the path the Application Gateway sends here:

    GET  /chat-api/health       is the process up
    GET  /chat-api/ready        is the search data reachable
    POST /chat-api/chat         a question; the answer as server-sent events
    POST /chat-api/feedback     a thumbs up or down for an answer
    GET  /chat-api/stream-test  one line a second, with STREAM_TEST=1 only:
                                does streaming survive the proxies in front

/chat sends these events, with JSON data, and a comment line as a heartbeat
while nothing happens (proxies close quiet connections):

    status  {"stage": "reading" | "searching"}
    asked   {"question"}       a follow-up, as it was understood
    delta   {"text"}           a piece of the answer
    done    {"answer_id", "answer", "sources", "found", "quotes", "route", "cached"}
    error   {"message", "ref"}

Limits are kept in memory, so this runs as ONE process (one replica, one
uvicorn worker). Questions are never written to the log.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import secrets
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Literal
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from loguru import logger
from pydantic import BaseModel, Field

import combined_rag
import pdf_rag
import ttl_rag
import xml_rag
from assessment_catalogue import catalogue_block
from cache import run_sync
from feedback_store import save_rating
from quote_check import check_dois, check_quotes
from rag_utils import LLM_MODEL, AnswerStream, embed_query
from thesaurus_helper import get_thesaurus

PREFIX = "/chat-api"


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


MAX_QUESTION = 2000
MAX_BODY = 200_000
MAX_AT_ONCE = _int("CHAT_MAX_AT_ONCE", 6)            # answers being written
PER_HOUR = _int("CHAT_ANON_PER_HOUR", 20)            # per visitor
PER_DAY = _int("CHAT_TOTAL_PER_DAY", 1000)           # everyone
# Proxies in front that each add one address to X-Forwarded-For. 0: none
# (local). Too high lets a visitor invent an address, so count them.
PROXY_HOPS = _int("CHAT_PROXY_HOPS", 0)
# Pages allowed to call this (their Origin header); none sent is allowed.
ORIGINS = {o.strip() for o in os.getenv("CHAT_ORIGINS", "").split(",") if o.strip()}
STREAM_TEST = os.getenv("STREAM_TEST", "") == "1"
HEARTBEAT = 10
KEEP_ANSWERS, KEEP_SECONDS = 2000, 24 * 3600

STREAM_HEADERS = {
    "Cache-Control": "no-store, no-transform",   # no-transform: no recompressing on the way
    "X-Accel-Buffering": "no",
}


# ---------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------

class Limits:
    def __init__(self, per_hour: int, per_day: int, clock=time.time):
        self.per_hour, self.per_day, self.clock = per_hour, per_day, clock
        self.visitors: dict[str, deque] = {}
        self.day, self.total = 0, 0
        self.lock = threading.Lock()

    def take(self, visitor: str) -> int | None:
        """None if the question may be asked, else seconds to wait."""
        now = self.clock()
        with self.lock:
            if int(now // 86400) != self.day:
                self.day, self.total = int(now // 86400), 0
            if self.total >= self.per_day:
                return int(86400 - now % 86400) + 1
            if len(self.visitors) > 10_000:
                self.visitors = {k: q for k, q in self.visitors.items() if q and q[-1] > now - 3600}
            times = self.visitors.setdefault(visitor, deque())
            while times and times[0] <= now - 3600:
                times.popleft()
            if len(times) >= self.per_hour:
                return int(times[0] + 3600 - now) + 1
            times.append(now)
            self.total += 1
            return None


_SALT = secrets.token_bytes(16)      # new at every start: not traceable later


def visitor_of(request: Request) -> str:
    address = request.client.host if request.client else ""
    if PROXY_HOPS:
        # Every X-Forwarded-For line, in order: the last PROXY_HOPS entries
        # are the proxies' own, so a visitor cannot invent them.
        chain = [p.strip() for line in request.headers.getlist("x-forwarded-for")
                 for p in line.split(",") if p.strip()]
        if len(chain) >= PROXY_HOPS:
            address = chain[-PROXY_HOPS]
    # An address may carry a port: "203.0.113.7:51234".
    address = re.sub(r"^(\d+\.\d+\.\d+\.\d+):\d+$", r"\1", address)
    return hashlib.sha256(_SALT + address.encode()).hexdigest()[:16]


limits = Limits(PER_HOUR, PER_DAY)
slots = threading.BoundedSemaphore(MAX_AT_ONCE)
executor = ThreadPoolExecutor(max_workers=MAX_AT_ONCE, thread_name_prefix="chat")


# ---------------------------------------------------------------------------
# Answers kept for a while, so a rating is of something we really answered
# ---------------------------------------------------------------------------

class Answers:
    def __init__(self):
        self.items: OrderedDict[str, dict] = OrderedDict()
        self.lock = threading.Lock()

    def add(self, item: dict) -> str:
        answer_id = secrets.token_urlsafe(12)
        with self.lock:
            self.items[answer_id] = {**item, "at": time.time()}
            while len(self.items) > KEEP_ANSWERS:
                self.items.popitem(last=False)
        return answer_id

    def get(self, answer_id: str) -> dict | None:
        with self.lock:
            item = self.items.get(answer_id)
            return item if item and item["at"] > time.time() - KEEP_SECONDS else None


answers = Answers()


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

def source_link(m: dict) -> str | None:
    """The passage's page in IBOK, as a path on the site."""
    xpath = m.get("xpath") or ""
    if m.get("source_type") == "ttl" and xpath.startswith("http://ontology.ipbes.net/"):
        return "/en/resolve?uri=" + quote(xpath, safe="")
    if m.get("source_type") == "xml":
        session = re.fullmatch(r"(\d{4}-\d+)\.xml", m.get("source_file") or "")
        if session:
            # Redirected to the report's address; browsers keep the fragment.
            anchor = "#" + quote(m["eId"], safe="") if m.get("eId") else ""
            return f"/en/meeting?id={session.group(1)}{anchor}"
    return None


KINDS = {"key": "Key message", "subm": "Sub-message", "bgm": "Background message",
         "kg": "Knowledge gap", "sch": "Section", "chapter": "Chapter",
         "il": "Figure, table or box", "person": "Expert", "guidance": "Guidance",
         "intro": "Introduction", "ref": "Reference"}


def source_item(number: int, document: str, m: dict) -> dict:
    """`number` is the [n] the answer cites."""
    if m.get("source_type") == "xml":
        title = m.get("part_of") or m.get("title") or m.get("source_file", "")
        detail = " ".join(filter(None, [m.get("division"), m.get("paragraph")]))
        group = f"IPBES-{m['number']}" if m.get("number") else "Plenary"
    else:
        group = m.get("assessment", "")
        kind = KINDS.get(m.get("chunk_type"), m.get("chunk_type") or "Passage")
        title, detail = f"{kind} {m.get('identifier') or ''}".strip(), m.get("division", "")
    return {"n": number, "group": group, "title": title, "detail": detail,
            "qualifier": m.get("qualifier") or "", "text": document, "link": source_link(m)}


def finish(question: str, output: dict) -> dict:
    """The "done" event: the answer with what it is based on, its quotations
    and DOIs checked against all the text the model was given."""
    results = output["results"]
    used = output.get("context_chunks")
    documents = results["documents"][0][:used]
    metadatas = results["metadatas"][0][:used]
    glossary, definitions = combined_rag._thesaurus_blocks(question, results)
    texts = documents + [catalogue_block(), glossary, definitions]
    quotes_found, quotes_missing = check_quotes(output["answer"], texts)
    dois_found, dois_missing = check_dois(output["answer"], texts)
    answer_id = answers.add({"question": question, "answer": output["answer"],
                             "route": output.get("route"), "sources": len(documents)})
    return {
        "answer_id": answer_id, "answer": output["answer"],
        "sources": [source_item(i, d, m or {}) for i, (d, m) in enumerate(zip(documents, metadatas), 1)],
        "found": len(results["documents"][0]),
        "quotes": {"found": len(quotes_found) + len(dois_found),
                   "missing": list(quotes_missing) + [f"DOI {d}" for d in dois_missing]},
        "route": output.get("route"), "cached": bool(output.get("cached")),
    }


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

def warm_up() -> None:
    """What the first question would otherwise wait for."""
    steps = (("thesaurus", get_thesaurus), ("geography", lambda: pdf_rag.infer_country_names("warm up")),
             ("search", ttl_rag._get_collection), ("catalogue", catalogue_block),
             ("chapter titles", ttl_rag._chapter_titles), ("embedding model", lambda: embed_query("warm up")))
    for name, step in steps:
        try:
            step()
        except (Exception, SystemExit) as exc:  # noqa: BLE001
            logger.warning(f"Warm-up of {name} failed: {type(exc).__name__}")
    logger.info("Warm-up finished.")


@asynccontextmanager
async def lifespan(_app):
    if os.getenv("CHAT_WARM_UP", "1") == "1":
        threading.Thread(target=warm_up, name="warm-up", daemon=True).start()
    yield


app = FastAPI(title="IBOK Chat API", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


@app.middleware("http")
async def guard(request: Request, call_next):
    """Only our pages may post, and only a conversation's worth of text."""
    if request.method == "POST":
        origin = request.headers.get("origin")
        if ORIGINS and origin and origin not in ORIGINS:
            return JSONResponse({"detail": "Not allowed from this page."}, status_code=403)
        if not request.headers.get("content-type", "").startswith("application/json"):
            return JSONResponse({"detail": "Send JSON."}, status_code=415)
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            return JSONResponse({"detail": "Content-Length is needed."}, status_code=411)
        if int(length) > MAX_BODY:
            return JSONResponse({"detail": "Too long."}, status_code=413)
    response = await call_next(request)
    response.headers.setdefault("Cache-Control", "no-store")
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=40_000)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION)
    earlier: list[Message] = Field(default_factory=list, max_length=12)
    scope: Literal["all", "assessments", "plenary"] = "all"


class Rating(BaseModel):
    answer_id: str = Field(max_length=40)
    rating: Literal["up", "down"]


def event(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def answer_question(q: Question, send, stream: AnswerStream) -> dict:
    """In a worker thread, as Streamlit did: the pipelines share one event
    loop (cache.run_sync)."""
    question = q.question.strip()
    if q.earlier:
        send("status", {"stage": "reading"})
        asked = combined_rag.standalone_question(question, [m.model_dump() for m in q.earlier])
        if asked != question:
            question = asked
            send("asked", {"question": question})
    if stream.cancelled.is_set():
        return {}
    send("status", {"stage": "searching"})
    run = {"all": lambda: combined_rag.ask(question, answer_stream=stream),
           "assessments": lambda: combined_rag.ask_ttl(question, answer_stream=stream),
           "plenary": lambda: combined_rag.ask_xml(question, answer_stream=stream)}[q.scope]
    output = run_sync(run())
    return {} if stream.cancelled.is_set() else finish(question, output)


@app.get(PREFIX + "/health")
async def health():
    return {"status": "up"}


@app.get(PREFIX + "/ready")
def ready():
    try:
        ttl_rag._get_collection().count()
    except (Exception, SystemExit) as exc:  # noqa: BLE001
        logger.warning(f"Not ready: {type(exc).__name__}")
        raise HTTPException(503, "The search data cannot be reached.") from None
    return {"status": "ready"}


@app.post(PREFIX + "/chat")
async def chat(q: Question, request: Request):
    if not q.question.strip():
        raise HTTPException(422, "Ask a question.")
    # A free place first, so a refused question does not count.
    if not slots.acquire(blocking=False):
        raise HTTPException(503, "The chat is busy. Please try again in a moment.",
                            headers={"Retry-After": "15"})
    wait = limits.take(visitor_of(request))
    if wait is not None:
        slots.release()
        raise HTTPException(429, "You have reached the limit of questions for now. "
                                 f"Please try again in {max(1, round(wait / 60))} minutes.",
                            headers={"Retry-After": str(wait)})

    loop = asyncio.get_running_loop()
    events: asyncio.Queue = asyncio.Queue()

    def send(name: str, data: dict) -> None:
        loop.call_soon_threadsafe(events.put_nowait, (name, data))

    stream = AnswerStream(lambda piece: send("delta", {"text": piece}))

    def work():
        # The place is given back when the work really ends, not when the
        # visitor leaves.
        try:
            result = answer_question(q, send, stream)
            if result:
                send("done", result)
        except (Exception, SystemExit) as exc:  # noqa: BLE001
            if not stream.cancelled.is_set():
                ref = secrets.token_hex(4)
                # The type and place only: messages can repeat the question.
                where = exc.__traceback__
                while where and where.tb_next:
                    where = where.tb_next
                line = f"{where.tb_frame.f_code.co_filename}:{where.tb_lineno}" if where else "?"
                logger.error(f"Question failed, ref {ref}: {type(exc).__name__} at {line}")
                send("error", {"message": "Sorry, something went wrong while answering. "
                                          "Please try again.", "ref": ref})
        finally:
            slots.release()
            try:
                loop.call_soon_threadsafe(events.put_nowait, None)
            except RuntimeError:
                pass                         # the server is stopping

    try:
        executor.submit(work)
    except RuntimeError:
        slots.release()
        raise HTTPException(503, "The chat is restarting. Please try again.") from None

    async def body():
        try:
            yield ": start\n\n"
            while True:
                try:
                    item = await asyncio.wait_for(events.get(), HEARTBEAT)
                except asyncio.TimeoutError:
                    yield ": still working\n\n"
                    continue
                if item is None:
                    return
                yield event(*item)
        finally:
            stream.cancelled.set()           # also when the visitor leaves

    return StreamingResponse(body(), media_type="text/event-stream", headers=STREAM_HEADERS)


@app.post(PREFIX + "/feedback")
def feedback(r: Rating):
    item = answers.get(r.answer_id)
    if item is None:
        raise HTTPException(404, "That answer is no longer here to rate.")
    try:
        save_rating(rating=r.rating, question=item["question"], answer=item["answer"],
                    source="ALL", route=item["route"], model=LLM_MODEL, sources=item["sources"])
    except Exception as exc:  # noqa: BLE001
        logger.error(f"Rating not saved: {type(exc).__name__}")
        raise HTTPException(503, "Your rating could not be saved.") from None
    return {"saved": True}


@app.get(PREFIX + "/stream-test")
async def stream_test(seconds: int = 60, quiet: int = 0):
    """`seconds` lines, one a second, after `quiet` seconds of heartbeats."""
    if not STREAM_TEST:
        raise HTTPException(404)
    seconds, quiet = max(1, min(seconds, 280)), max(0, min(quiet, 240))

    async def body():
        started = time.time()
        yield ": start\n\n"
        for _ in range(quiet // HEARTBEAT):
            await asyncio.sleep(HEARTBEAT)
            yield ": still working\n\n"
        for n in range(1, seconds + 1):
            await asyncio.sleep(1)
            yield event("tick", {"n": n, "sent_at": round(time.time() - started, 1)})
        yield event("done", {"seconds": seconds})

    return StreamingResponse(body(), media_type="text/event-stream", headers=STREAM_HEADERS)


@app.get(PREFIX + "/stream-test/who")
async def who(request: Request):
    """How many proxies add an address (for CHAT_PROXY_HOPS); no addresses."""
    if not STREAM_TEST:
        raise HTTPException(404)
    lines = request.headers.getlist("x-forwarded-for")
    return {"forwarded_lines": len(lines),
            "forwarded_addresses": sum(len([p for p in x.split(",") if p.strip()]) for x in lines),
            "through_cloudflare": "cf-ray" in request.headers}
