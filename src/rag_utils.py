"""Shared embedding, batching and Chroma helpers for every *_index.py,
*_rag.py and *_query.py script.

Embedding goes through the ollama client directly, with an explicit timeout
and exponential backoff, and the vectors are handed to Chroma. (Chroma's own
OllamaEmbeddingFunction uses a short default timeout, which is what made
large batches fail with httpx.ReadTimeout.)
"""
from __future__ import annotations

import contextlib
import hashlib
import http.client
import inspect
import json
import os
import re
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from urllib.parse import urlparse

import chromadb
import httpx
import ollama
import openai
from chromadb.errors import NotFoundError
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from loguru import logger

import settings  # noqa: F401  (loads .env before the settings below are read)

EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_TIMEOUT = float(os.getenv("OLLAMA_EMBED_TIMEOUT", "300"))  # seconds / request
# Keep the embedding model loaded between batches and between questions
# (Ollama's own default unloads it after 5 minutes).
KEEP_ALIVE = os.getenv("OLLAMA_EMBED_KEEP_ALIVE", "2h")

# A batch ends when EITHER limit would be exceeded.
MAX_BATCH_ITEMS = 64
MAX_BATCH_CHARS = 16_000

# Retries (transport errors, timeouts, Ollama 5xx/429): 5s, 10s, 20s, 40s ...
MAX_RETRIES = 5
RETRY_DELAY = 5
MAX_RETRY_DELAY = 120

GET_PAGE = 5000

# Answers. Every pipeline sends the same num_ctx: Ollama reloads the model
# whenever it changes. Ollama reserves memory for the whole window when it
# loads the model, so 8192 keeps llama3.1 8B inside an 8 GB machine (16384
# made it swap or get killed). Ollama silently drops the START of prompts
# longer than num_ctx (the instructions), so MAX_CONTEXT_CHARS (~5.5k tokens
# of retrieved text) stays well below it. Raise both on a bigger machine.
NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
MAX_CONTEXT_CHARS = int(os.getenv("RAG_MAX_CONTEXT_CHARS", "20000"))
CHAT_KEEP_ALIVE = os.getenv("OLLAMA_CHAT_KEEP_ALIVE", "30m")  # stay loaded between questions

# Answer model. With AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY set,
# answers come from that Azure OpenAI (Microsoft Foundry) deployment;
# otherwise from the local Ollama model. Embeddings always use Ollama.
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
USE_AZURE = bool(AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY)
# GPT-5 models think before answering; "low" keeps answers quick.
AZURE_REASONING_EFFORT = os.getenv("AZURE_OPENAI_REASONING_EFFORT", "low")

LLM_MODEL = (os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.4") if USE_AZURE
             else os.getenv("OLLAMA_MODEL", "llama3.1:latest"))

# Embeddings. With AZURE_OPENAI_EMBED_DEPLOYMENT also set, they come from that
# Azure deployment, shortened to EMBED_DIMENSIONS (768: the size of the
# nomic-embed-text vectors, so existing collections can be re-embedded in
# place and keep their size); otherwise from Ollama. Vectors from different
# models do not mix: re-run the *_index.py scripts after switching.
AZURE_EMBED_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBED_DEPLOYMENT", "")
USE_AZURE_EMBED = USE_AZURE and bool(AZURE_EMBED_DEPLOYMENT)
EMBED_DIMENSIONS = int(os.getenv("AZURE_OPENAI_EMBED_DIMENSIONS", "768"))
if USE_AZURE_EMBED:
    EMBED_MODEL = AZURE_EMBED_DEPLOYMENT

# LOCAL_EMBEDDINGS=1 embeds in this process instead of calling Ollama, with
# the same nomic-embed-text v1.5 weights (ONNX, via fastembed): the vectors
# match Ollama's, so indexes built with Ollama keep working. For a deployed
# app with no Ollama; the model (~550 MB) downloads on first use.
LOCAL_EMBEDDINGS = os.getenv("LOCAL_EMBEDDINGS", "") == "1" and not USE_AZURE_EMBED
LOCAL_EMBED_MODELS = {"nomic-embed-text": "nomic-ai/nomic-embed-text-v1.5"}


# ---------------------------------------------------------------------------
# Ollama clients
# ---------------------------------------------------------------------------

_chroma = None
_chroma_lock = threading.Lock()


def chroma_client():
    """The process's one search client, for the RAG modules: Chroma or, with
    SEARCH_BACKEND=azure, Azure AI Search behind the same interface
    (azure_search_store.py). Chroma can fail ("Could not connect to tenant
    default_tenant") when two threads create clients at the same moment,
    e.g. the app's warm-up and a first question.
    """
    global _chroma
    with _chroma_lock:
        if _chroma is None:
            if search_backend() == "azure":
                from azure_search_store import AzureSearchClient
                _chroma = AzureSearchClient()
            else:
                _chroma = chromadb.PersistentClient(path=str(settings.CHROMA_DIR))
        return _chroma


def search_backend() -> str:
    value = os.getenv("SEARCH_BACKEND", "chroma").strip().lower() or "chroma"
    if value not in ("chroma", "azure"):
        raise SystemExit(f"SEARCH_BACKEND must be chroma or azure, not {value!r}")
    return value


def set_search_backend(backend: str) -> None:
    """Switch backend in this process (search_backend_compare.py)."""
    global _chroma
    with _chroma_lock:
        if search_backend() != backend:
            os.environ["SEARCH_BACKEND"] = backend
            _chroma = None


def map_searches(search, items: list) -> list:
    """[search(item)], in order; at the same time with Azure, where each is a
    network call (a general question makes 28). A failed one gives its
    exception, for the caller to handle."""
    def one(item):
        try:
            return search(item)
        except Exception as exc:  # noqa: BLE001
            return exc
    if search_backend() == "azure" and len(items) > 1:
        with ThreadPoolExecutor(max_workers=min(len(items), 16)) as pool:
            return list(pool.map(one, items))
    return [one(item) for item in items]


class _AzureEmbedClient:
    """Answers embed() like ollama.Client, from the Azure deployment."""

    def embed(self, model: str, input: list[str], **_ollama_only):
        response = azure_client().embeddings.create(
            model=model, input=input, dimensions=EMBED_DIMENSIONS
        )
        data = sorted(response.data, key=lambda d: d.index)
        return {"embeddings": [d.embedding for d in data]}


class _LocalEmbedClient:
    """Answers embed() like ollama.Client, with fastembed in this process."""

    def __init__(self):
        from fastembed import TextEmbedding  # only needed with LOCAL_EMBEDDINGS
        if EMBED_MODEL not in LOCAL_EMBED_MODELS:
            raise SystemExit(f"LOCAL_EMBEDDINGS has no ONNX model for {EMBED_MODEL!r}")
        self.model = TextEmbedding(LOCAL_EMBED_MODELS[EMBED_MODEL])

    def embed(self, model: str, input: list[str], **_ollama_only):
        vectors = []
        for vector in self.model.embed(input):
            # Ollama returns unit-length vectors; fastembed does not here.
            norm = float((vector ** 2).sum()) ** 0.5
            vectors.append([float(x) / norm for x in vector])
        return {"embeddings": vectors}


@lru_cache(maxsize=1)
def embed_client():
    if USE_AZURE_EMBED:
        return _AzureEmbedClient()
    if LOCAL_EMBEDDINGS:
        return _LocalEmbedClient()
    return ollama.Client(host=OLLAMA_URL, timeout=EMBED_TIMEOUT)


@lru_cache(maxsize=1)
def chat_client():
    return ollama.Client(host=OLLAMA_URL)


def _azure_base_url(endpoint: str) -> str:
    """The v1 base URL, also when the endpoint was copied with an API path
    (".../openai/v1/responses" or ".../chat/completions") on the end."""
    endpoint = endpoint.strip().rstrip("/")
    endpoint = re.sub(r"/(responses|chat/completions)$", "", endpoint)
    if not endpoint.endswith("/openai/v1"):
        endpoint += "/openai/v1"
    return endpoint + "/"


# Seconds to wait for Azure's reply. The client default (600s, 5 retries)
# let a connection dropped while the machine slept or went offline block
# for about an hour; long answers take up to about 3 minutes.
AZURE_TIMEOUT = float(os.getenv("AZURE_OPENAI_TIMEOUT", "300"))
AZURE_RETRIES = 2


@lru_cache(maxsize=1)
def azure_client():
    # openai.Timeout, not httpx.Timeout: openai 3.x is built on httpx2, which
    # refuses httpx's class ("Invalid timeout ... got <class 'httpx.Timeout'>").
    return openai.OpenAI(base_url=_azure_base_url(AZURE_OPENAI_ENDPOINT),
                         api_key=AZURE_OPENAI_API_KEY, max_retries=AZURE_RETRIES,
                         timeout=openai.Timeout(AZURE_TIMEOUT, connect=10))


class GenerationCancelled(Exception):
    """The answer was cancelled through its AnswerStream."""


class AnswerStream:
    """Receives a streamed answer, piece by piece, as the model writes it.

    Each piece goes to `on_piece`. Setting `cancelled` stops the request,
    even while Ollama is still reading the prompt (see _stream_chat).
    """

    def __init__(self, on_piece):
        self.on_piece = on_piece
        self.cancelled = threading.Event()

    def put(self, piece: str) -> None:
        if self.cancelled.is_set():
            raise GenerationCancelled()
        self.on_piece(piece)


def chat(model: str, messages: list[dict], answer_stream: AnswerStream | None = None,
         **options):
    """Ask the answer model; returns the reply text.

    With `answer_stream`, the reply is streamed into it as it arrives.
    `options` are Ollama options (temperature, seed ...); Azure ignores them
    (GPT-5 models only accept their default temperature).
    """
    if USE_AZURE:
        return _azure_chat(model, messages, answer_stream)

    if answer_stream is None:
        response = chat_client().chat(
            model=model,
            messages=messages,
            options={"num_ctx": NUM_CTX, **options},
            keep_alive=CHAT_KEEP_ALIVE,
        )
        return response["message"]["content"]

    return _stream_chat(
        {
            "model": model,
            "messages": messages,
            "options": {"num_ctx": NUM_CTX, **options},
            "keep_alive": CHAT_KEEP_ALIVE,
            "stream": True,
        },
        answer_stream,
    )


def _azure_chat(model: str, messages: list[dict],
                answer_stream: AnswerStream | None) -> str:
    request = dict(model=model, messages=messages,
                   reasoning_effort=AZURE_REASONING_EFFORT)
    if answer_stream is None:
        response = azure_client().chat.completions.create(**request)
        return response.choices[0].message.content or ""

    if answer_stream.cancelled.is_set():
        raise GenerationCancelled()
    pieces = []
    # Leaving the with-block (also by GenerationCancelled from put) closes
    # the connection, which stops the generation.
    with azure_client().chat.completions.create(**request, stream=True) as stream:
        for chunk in stream:
            piece = chunk.choices[0].delta.content if chunk.choices else None
            if piece:
                pieces.append(piece)
                answer_stream.put(piece)
    return "".join(pieces)


def _stream_chat(payload: dict, answer_stream: AnswerStream) -> str:
    """POST /api/chat over a connection whose socket we hold.

    Ollama sends nothing until the first token, which on a CPU can be minutes
    of prompt reading, and the ollama/httpx client gives no way to abort a
    request from another thread before then. Shutting the socket down does:
    Ollama cancels the request when the connection drops (after finishing
    the prompt batch it is on).
    """
    if answer_stream.cancelled.is_set():
        raise GenerationCancelled()

    url = urlparse(OLLAMA_URL)
    connection_class = (http.client.HTTPSConnection if url.scheme == "https"
                        else http.client.HTTPConnection)
    conn = connection_class(url.hostname, url.port)
    conn.connect()
    sock = conn.sock          # conn.close() sets conn.sock to None
    finished = threading.Event()

    def cut_on_cancel():
        while not finished.is_set():
            if answer_stream.cancelled.wait(0.5):
                if not finished.is_set():
                    with contextlib.suppress(OSError):
                        sock.shutdown(socket.SHUT_RDWR)
                return

    threading.Thread(target=cut_on_cancel, name="chat-cancel", daemon=True).start()
    try:
        conn.request("POST", url.path.rstrip("/") + "/api/chat",
                     body=json.dumps(payload),
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ollama.ResponseError(
                response.read().decode(errors="replace"), response.status
            )
        pieces = []
        for line in response:                      # one JSON object per line
            if not line.strip():
                continue
            part = json.loads(line)
            if "error" in part:
                raise ollama.ResponseError(part["error"])
            piece = part.get("message", {}).get("content", "")
            if piece:
                pieces.append(piece)
                answer_stream.put(piece)
            if part.get("done"):
                break
        return "".join(pieces)
    except (OSError, http.client.HTTPException):
        if answer_stream.cancelled.is_set():
            raise GenerationCancelled() from None
        raise
    finally:
        finished.set()
        conn.close()


def is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (httpx.TransportError, ConnectionError)):
        return True  # timeouts, connection resets, Ollama restarting
    if isinstance(exc, ollama.ResponseError):
        status = getattr(exc, "status_code", 0) or 0
        return status >= 500 or status == 429
    if isinstance(exc, (openai.APIConnectionError, openai.RateLimitError,
                        openai.InternalServerError)):
        return True
    return False


def embed_texts(client, texts: list[str], model: str = EMBED_MODEL) -> list[list[float]]:
    for attempt in range(MAX_RETRIES):
        try:
            vectors = client.embed(
                model=model, input=texts, keep_alive=KEEP_ALIVE
            )["embeddings"]
            if len(vectors) != len(texts):
                raise RuntimeError(
                    f"Ollama returned {len(vectors)} vectors for {len(texts)} inputs"
                )
            return vectors
        except Exception as exc:  # noqa: BLE001
            if not is_retryable(exc) or attempt == MAX_RETRIES - 1:
                raise
            delay = min(RETRY_DELAY * 2 ** attempt, MAX_RETRY_DELAY)
            logger.warning(f"Embedding failed ({type(exc).__name__}); retry in "
                           f"{delay}s (attempt {attempt + 1}/{MAX_RETRIES})")
            time.sleep(delay)
    raise AssertionError("unreachable")


@lru_cache(maxsize=256)
def embed_query(text: str, model: str = EMBED_MODEL) -> tuple[float, ...]:
    """Embed a query once (cached), with a short retry on transient errors."""
    for attempt in range(3):
        try:
            return tuple(embed_client().embed(
                model=model, input=[text], keep_alive=KEEP_ALIVE
            )["embeddings"][0])
        except (httpx.TransportError, ConnectionError,
                openai.APIConnectionError) as exc:
            if attempt == 2:
                raise
            delay = 2 * 2 ** attempt
            logger.warning(f"Query embedding failed ({type(exc).__name__}); "
                           f"retrying in {delay}s")
            time.sleep(delay)
    raise AssertionError("unreachable")


def embed_chunks(client, batch: list[dict], model: str, skip_failed: bool):
    """Embed a batch. Returns ([(chunk, vector)], [failed chunks]).

    If Ollama rejects the batch itself (a ResponseError that is not a transient
    5xx), retry one chunk at a time to isolate the culprit. Transport errors
    that survive the retries propagate: Ollama is down or too slow.
    """
    try:
        vectors = embed_texts(client, [c["text"] for c in batch], model)
        return list(zip(batch, vectors)), []
    except (ollama.ResponseError, openai.BadRequestError) as exc:
        if len(batch) > 1:
            print(f"  The embedding model rejected a batch of {len(batch)} ({exc}); "
                  "retrying chunk by chunk to isolate it...")
            ok, bad = [], []
            for c in batch:
                o, b = embed_chunks(client, [c], model, skip_failed)
                ok += o
                bad += b
            return ok, bad
        c = batch[0]
        msg = f"Could not embed {c['chunk_id']} ({len(c['text'])} chars): {exc}"
        if not skip_failed:
            raise RuntimeError(msg) from exc
        print(f"  SKIPPING: {msg}")
        return [], [c]


# ---------------------------------------------------------------------------
# Retrieval helpers (shared by pdf_rag.py and ttl_rag.py)
# ---------------------------------------------------------------------------

# Words that describe the whole corpus rather than a topic ("What do IPBES
# assessments say about pollution?"). They match every chunk about equally
# and drown out the topic in the embedding, so they are removed from the
# SEARCH text; the model still gets the question as asked.
_CORPUS_WORDS_RE = re.compile(
    r"\b(?:what\s+(?:do|does|did)\s+(?:the\s+)?"
    r"|according\s+to\s+(?:the\s+)?"
    r"|(?:say|says|said|tell|tells)\s+(?:us\s+)?about"
    r"|ipbes|assessments?|reports?)\b",
    re.IGNORECASE,
)


def strip_corpus_words(question: str) -> str:
    """The question without corpus-generic words (see _CORPUS_WORDS_RE)."""
    cleaned = re.sub(r"\s+", " ", _CORPUS_WORDS_RE.sub(" ", question))
    cleaned = cleaned.strip(" ?.,;:")
    return cleaned if len(cleaned) >= 3 else question


# Assessments named in words: only when followed by "assessment", so that a
# topic ("invasive alien species") still searches every assessment.
_ASSESSMENT_NAMES = {
    "GA1": r"global",
    "IAS": r"invasive alien species|invasive species|IAS",
    "LDR": r"land degradation(?: and restoration)?",
    "SUA": r"sustainable use(?: of wild species)?",
    "VA": r"values?|valuation",
    "TCA": r"transformative change",
    "BBA": r"business(?: and biodiversity)?",
    "PPA": r"pollinat\w*",
    "SCM": r"scenarios(?: and models)?",
    "NXS": r"nexus|interlinkages",
    "AFA": r"africa|african",
    "AMA": r"americas",
    "APA": r"asia[- ]pacific|asia and the pacific",
    "ECA": r"europe(?: and central asia)?|europe-central asia",
}


_ANY_NAME = "|".join(f"(?:{name})" for name in _ASSESSMENT_NAMES.values())
# One or more names joined by "and", "or", "&" or commas, then
# "assessment(s)": "the global and IAS assessments".
_NAMED_RUN = re.compile(
    rf"\b(?:{_ANY_NAME})(?:\s*(?:,|and|or|&)\s*(?:the\s+)?(?:{_ANY_NAME}))*"
    rf"\s+assessments?\b",
    re.IGNORECASE,
)
# Or "assessment(s)" first: "the assessment on pollinators", "the assessment
# report on the sustainable use of wild species". Not "global" here: "an
# assessment of global trends" is not the global assessment.
_NAME_AFTER = "|".join(f"(?:{name})" for code, name in _ASSESSMENT_NAMES.items()
                       if code != "GA1")
_NAMED_AFTER_RUN = re.compile(
    rf"\bassessments?(?:\s+reports?)?\s+(?:on|of|for)\s+(?:the\s+)?(?:{_NAME_AFTER})\b"
    rf"(?:\s*(?:,|and|or|&)\s*(?:the\s+)?(?:{_NAME_AFTER})\b)*",
    re.IGNORECASE,
)


def named_assessments(question: str, available: list[str]) -> list[str]:
    """Assessment ids (GA1, IAS, LDR ...) the question names: as the id
    ("the LDR assessment") or by name ("the global assessment", "the global
    and IAS assessments", "the assessment on pollinators")."""
    words = {w.upper() for w in re.findall(r"\w+", question)}
    runs = " ".join(match.group(0) for pattern in (_NAMED_RUN, _NAMED_AFTER_RUN)
                    for match in pattern.finditer(question))
    by_name = {code for code, name in _ASSESSMENT_NAMES.items()
               if re.search(rf"\b(?:{name})\b", runs, re.I)}
    return [a for a in available if a.upper() in words or a in by_name]


# Questions that ask for reference lists, which PDF and TTL search otherwise
# leave out. "In/with reference to ..." is not one.
ASKS_FOR_REFERENCES = re.compile(
    r"(?<!in )(?<!with )\breferences?\b(?! to)|\bcit(?:e|es|ed|ing|ations?)\b"
    r"|\bbibliograph\w*",
    re.IGNORECASE,
)


# The Chair of IPBES (of the Platform, or of the Plenary in the early
# reports), elected by the Plenary: answered from the meeting reports, not
# to be confused with the co-chairs of an assessment.
IPBES_CHAIR = re.compile(
    r"\bchair(?:person|man|woman)?\s+of\s+(?:the\s+)?(?:IPBES|Platform|Plenary)\b"
    r"|\bIPBES[\s-]+chair(?:person|man|woman)?\b",
    re.IGNORECASE,
)


def empty_results() -> dict:
    return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}


def interleave_results(results_list: list[dict]) -> dict:
    """Merge Chroma results by rank: the best of each, then the second of
    each, ... so a context cut-off never drops a whole assessment."""
    merged = empty_results()
    depth = max((len(r["ids"][0]) for r in results_list), default=0)
    for i in range(depth):
        for r in results_list:
            if i < len(r["ids"][0]):
                for key in ("ids", "documents", "metadatas", "distances"):
                    merged[key][0].append(r[key][0][i])
    return merged


def concat_results(results_list: list[dict]) -> dict:
    """Merge Chroma results one after the other."""
    merged = empty_results()
    for r in results_list:
        for key in ("ids", "documents", "metadatas", "distances"):
            merged[key][0].extend(r[key][0])
    return merged


def select_results(results: dict, order: list[int]) -> dict:
    """The entries of one Chroma result at the positions in `order`."""
    return {key: [[results[key][0][i] for i in order]]
            for key in ("ids", "documents", "metadatas", "distances")}


# ---------------------------------------------------------------------------
# Batching and fingerprints
# ---------------------------------------------------------------------------

def make_batches(chunks, max_items: int = MAX_BATCH_ITEMS,
                 max_chars: int = MAX_BATCH_CHARS):
    """Yield lists of chunks limited by item count AND total characters.

    A single chunk larger than max_chars gets a batch of its own.
    """
    batch, size = [], 0
    for c in chunks:
        n = len(c["text"])
        if batch and (len(batch) >= max_items or size + n > max_chars):
            yield batch
            batch, size = [], 0
        batch.append(c)
        size += n
    if batch:
        yield batch


def text_hash(text: str, model: str = EMBED_MODEL) -> str:
    """Fingerprint of what gets embedded; includes the model name."""
    return hashlib.sha1(f"{model}\n{text}".encode("utf-8")).hexdigest()[:16]


def metadata_hash(md: dict) -> str:
    """Fingerprint of a chunk's metadata (without the fingerprints themselves).
    A change here means the metadata must be rewritten, not re-embedded."""
    body = {k: v for k, v in md.items() if k not in ("text_hash", "meta_hash")}
    raw = json.dumps(body, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def with_fingerprints(md: dict, chunk: dict) -> dict:
    """Add text_hash and meta_hash to the metadata built for a chunk."""
    md = {k: v for k, v in md.items() if v is not None}
    md["meta_hash"] = metadata_hash(md)
    md["text_hash"] = chunk["text_hash"]
    return md


def replacing(new_md: dict, old_md: dict | None) -> dict:
    """Metadata that REPLACES the stored record. Chroma's update/upsert merge
    keys, so keys no longer produced (e.g. a dropped country_KEN flag) are
    set to None, which deletes them."""
    if not old_md:
        return new_md
    return {**{k: None for k in old_md if k not in new_md}, **new_md}


def plan_changes(chunks: list[dict], existing: dict[str, dict], build_metadata):
    """Split chunks into (to_embed, to_retag).

    to_embed: new chunks, or chunks whose text (or embedding model) changed.
    to_retag: same text, different metadata: rewrite metadata, keep vectors.
    """
    to_embed, to_retag = [], []
    for c in chunks:
        old = existing.get(c["chunk_id"])
        if old is None or old.get("text_hash") != c["text_hash"]:
            to_embed.append(c)
        elif old.get("meta_hash") != build_metadata(c)["meta_hash"]:
            to_retag.append(c)
    return to_embed, to_retag


def retag(collection, chunks: list[dict], existing: dict[str, dict],
          build_metadata) -> None:
    """Rewrite the metadata of already-embedded chunks (no re-embedding)."""
    for i in range(0, len(chunks), GET_PAGE):
        page = chunks[i:i + GET_PAGE]
        collection.update(
            ids=[c["chunk_id"] for c in page],
            metadatas=[replacing(build_metadata(c), existing.get(c["chunk_id"]))
                       for c in page],
        )


def check_scalar_metadata(chunks: list[dict], build_metadata) -> None:
    """Fail before anything is written if Chroma would reject any metadata
    (only str/int/float/bool/None are accepted; lists are not)."""
    from collections import Counter
    bad: Counter[str] = Counter()
    for chunk in chunks:
        for key, value in build_metadata(chunk).items():
            if not (value is None or isinstance(value, (str, int, float, bool))):
                bad[f"{key} ({type(value).__name__})"] += 1
    if bad:
        raise SystemExit(
            "ERROR: metadata values Chroma will reject (only str/int/float/bool "
            f"are allowed): {dict(bad)}. Nothing was changed."
        )


# ---------------------------------------------------------------------------
# Chroma helpers
# ---------------------------------------------------------------------------

def make_embedding_function(model: str = EMBED_MODEL):
    """Embedding function attached to a collection (so it records which model
    the collection uses). Only passes arguments this Chroma install supports."""
    params = inspect.signature(OllamaEmbeddingFunction.__init__).parameters
    kwargs = {"model_name": model}
    if "host" in params:
        kwargs["host"] = OLLAMA_URL
    else:
        kwargs["url"] = f"{OLLAMA_URL}/api/embeddings"
    if "timeout" in params:
        kwargs["timeout"] = int(EMBED_TIMEOUT)
    return OllamaEmbeddingFunction(**kwargs)


def delete_collection_if_exists(client, name: str) -> None:
    try:
        client.delete_collection(name=name)
        print(f"  Existing collection '{name}' deleted.")
    except NotFoundError:
        print(f"  Collection '{name}' did not exist.")
    except ValueError as exc:
        if "does not exist" in str(exc).lower():
            print(f"  Collection '{name}' did not exist.")
        else:
            raise


def load_existing(collection) -> dict[str, dict]:
    """id -> stored metadata for everything in the collection."""
    existing: dict[str, dict] = {}
    offset = 0
    while True:
        page = collection.get(include=["metadatas"], limit=GET_PAGE, offset=offset)
        ids = page["ids"]
        if not ids:
            return existing
        for cid, md in zip(ids, page["metadatas"]):
            existing[cid] = dict(md or {})
        offset += len(ids)


def run_embedding_loop(collection, todo: list[dict], build_metadata, *,
                       model: str = EMBED_MODEL,
                       max_items: int = MAX_BATCH_ITEMS,
                       max_chars: int = MAX_BATCH_CHARS,
                       skip_failed: bool = False,
                       existing: dict[str, dict] | None = None) -> list[dict]:
    """Embed `todo` in batches and upsert each batch as soon as it is ready.

    `existing` (from load_existing) lets the upsert drop metadata keys the
    stored record has but the new metadata no longer produces.

    Returns the chunks that could not be embedded (only with skip_failed).
    On Ctrl-C or a fatal error it prints how to resume and exits with 1;
    everything stored so far is kept.
    """
    if not todo:
        return []

    client = embed_client()
    print(f"\nWarming up {model} (timeout {EMBED_TIMEOUT:.0f}s)...")
    try:
        embed_texts(client, ["warmup"], model)
    except Exception as exc:  # noqa: BLE001
        where = "Azure OpenAI" if USE_AZURE_EMBED else f"Ollama at {OLLAMA_URL}"
        raise SystemExit(f"Cannot reach {where}: "
                         f"{type(exc).__name__}: {exc}")

    todo_chars = sum(len(c["text"]) for c in todo)
    batches = list(make_batches(todo, max_items, max_chars))
    print(f"Embedding {len(todo)} chunks in {len(batches)} batches...\n")

    failed: list[dict] = []
    t0, done_chars, stored = time.time(), 0, 0
    try:
        for n, batch in enumerate(batches, 1):
            ok, bad = embed_chunks(client, batch, model, skip_failed)
            failed += bad
            if ok:
                collection.upsert(
                    ids=[c["chunk_id"] for c, _ in ok],
                    documents=[c["text"] for c, _ in ok],
                    metadatas=[replacing(build_metadata(c),
                                         (existing or {}).get(c["chunk_id"]))
                               for c, _ in ok],
                    embeddings=[v for _, v in ok],
                )
                stored += len(ok)
            done_chars += sum(len(c["text"]) for c in batch)
            elapsed = time.time() - t0
            eta = elapsed / done_chars * (todo_chars - done_chars)
            print(f"  batch {n}/{len(batches)}  stored {stored}/{len(todo)}  "
                  f"elapsed {elapsed / 60:.1f}m  ETA {eta / 60:.1f}m")
    except (KeyboardInterrupt, RuntimeError, httpx.TransportError,
            ConnectionError, ollama.ResponseError, openai.OpenAIError) as exc:
        print(f"\nSTOPPED after storing {stored} chunks this run "
              f"({type(exc).__name__}: {exc}).")
        print("Progress is saved. Re-run the same command to resume.")
        sys.exit(1)
    return failed
