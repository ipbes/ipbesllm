"""Azure AI Search behind the parts of Chroma's interface the app reads.

With SEARCH_BACKEND=azure, rag_utils.chroma_client() returns AzureSearchClient
and the pipelines run unchanged: a collection answers query(), get() and
count() as Chroma's does (ids, documents, metadata, cosine distances), so
routing and ranking stay in the pipelines. It only reads: the *_index.py
scripts keep building Chroma, and azure_search_copy.py copies the result,
vectors included, so nothing is embedded again.

One index per collection: <AZURE_SEARCH_PREFIX>-<collection>. Each passage has

    key        the Chroma id, encoded (Azure allows few characters in keys)
    ord        its position in Chroma, for get() in the same order
    document   the text; vector: its embedding
    meta       all its metadata, as JSON, so every type survives
    ...        the fields the pipelines filter on (FILTER_FIELDS)
    countries  Chroma's country_KEN=True flags as a list (there are 133 of
               them, more than some tiers allow as separate fields)
"""
from __future__ import annotations

import base64
import json
import os
import random
import threading
import time

import httpx

import settings  # noqa: F401  (loads .env)

API_VERSION = "2024-07-01"
ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT", "").rstrip("/")
API_KEY = os.getenv("AZURE_SEARCH_API_KEY", "")
PREFIX = os.getenv("AZURE_SEARCH_PREFIX", "ibok")
# Compare with every passage the filter allows (exact) rather than through
# the approximate graph, so results do not depend on the graph.
EXACT = os.getenv("AZURE_SEARCH_EXACT", "1") == "1"

COLLECTIONS = ["ttl_documents", "pdf_documents", "xml_documents", "ipbes_thesaurus"]
FILTER_FIELDS = ["chunk_type", "assessment", "source_file", "number", "xpath", "section"]
PAGE = 1000                     # the most Azure returns at once
RETRIES = 5
RETRY_STATUS = {408, 429, 500, 502, 503, 504}


def index_name(collection: str) -> str:
    return f"{PREFIX}-{collection.replace('_', '-')}"


def encode_key(id_: str) -> str:
    # "k": a key must not start with an underscore.
    return "k" + base64.urlsafe_b64encode(id_.encode("utf-8")).decode().rstrip("=")


class SearchError(RuntimeError):
    """A failed call; the text has no key in it."""


class Http:
    """One connection pool for the process; retries what is worth retrying."""

    def __init__(self, endpoint: str, api_key: str, transport=None):
        if not endpoint or not api_key:
            raise SearchError("Set AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_API_KEY in .env.")
        self.client = httpx.Client(
            base_url=endpoint, headers={"api-key": api_key}, transport=transport,
            params={"api-version": API_VERSION},
            timeout=httpx.Timeout(60, connect=10),
            limits=httpx.Limits(max_connections=40, max_keepalive_connections=40))

    def call(self, method: str, path: str, body=None, ok404: bool = False):
        for attempt in range(RETRIES):
            last = attempt == RETRIES - 1
            wait = 0.4 * 2 ** attempt + random.random() * 0.2
            try:
                r = self.client.request(method, path, json=body)
            except httpx.TransportError as exc:
                if last:
                    raise SearchError(f"Azure AI Search unreachable: {type(exc).__name__}") from exc
            else:
                if r.status_code == 404 and ok404:
                    return None
                if r.is_success:
                    return r.json() if r.content else {}
                if last or r.status_code not in RETRY_STATUS:
                    raise SearchError(f"Azure AI Search {r.status_code} on {method} {path}: {r.text[:400]}")
                try:
                    wait = min(float(r.headers.get("retry-after", "")), 30)
                except ValueError:
                    pass
            time.sleep(wait)


# ---------------------------------------------------------------------------
# Chroma `where` -> OData filter
# ---------------------------------------------------------------------------

def _literal(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


def odata(where: dict | None) -> str | None:
    if not where:
        return None
    parts = []
    for key, cond in where.items():
        if key in ("$and", "$or"):
            inner = [p for p in (odata(w) for w in cond) if p]
            parts.append("(" + f" {key[1:]} ".join(inner) + ")")
        elif key.startswith("country_") and cond is True:
            parts.append(f"countries/any(c: c eq {_literal(key[len('country_'):])})")
        elif key not in FILTER_FIELDS:
            raise ValueError(f"Not a filter field in Azure AI Search: {key!r}")
        elif not isinstance(cond, dict):
            parts.append(f"{key} eq {_literal(cond)}")
        else:
            for op, value in cond.items():
                if op in ("$eq", "$ne"):
                    parts.append(f"{key} {op[1:]} {_literal(value)}")
                elif op == "$in":
                    if not value:
                        raise ValueError(f"Empty $in for {key!r}")
                    parts.append("(" + " or ".join(f"{key} eq {_literal(v)}" for v in value) + ")")
                else:
                    raise ValueError(f"Unsupported operator {op!r}")
    return parts[0] if len(parts) == 1 else "(" + " and ".join(parts) + ")"


def distance(score: float) -> float:
    """Azure's score for cosine vectors, 1 / (1 + distance), undone."""
    return 1.0 / score - 1.0


# ---------------------------------------------------------------------------
# Collection and client
# ---------------------------------------------------------------------------

class AzureCollection:
    def __init__(self, http: Http, name: str):
        self.http, self.name = http, name
        self.path = f"/indexes/{index_name(name)}"

    def _search(self, body: dict) -> list[dict]:
        """All of a reply: Azure may split it and say how to go on."""
        rows: list[dict] = []
        while body:
            reply = self.http.call("POST", self.path + "/docs/search", body)
            rows += reply["value"]
            body = reply.get("@search.nextPageParameters")
        return rows

    @staticmethod
    def _select(include) -> str:
        fields = ["id", "ord"]
        if "documents" in include:
            fields.append("document")
        if "metadatas" in include:
            fields.append("meta")
        return ",".join(fields)

    @staticmethod
    def _columns(rows, include):
        return (
            [r["document"] for r in rows] if "documents" in include else None,
            [json.loads(r["meta"]) for r in rows] if "metadatas" in include else None,
        )

    def query(self, query_embeddings, n_results: int = 10, where=None,
              include=("documents", "metadatas", "distances")) -> dict:
        out: dict = {"ids": [], "documents": [], "metadatas": [], "distances": []}
        for vector in query_embeddings:
            body = {
                "vectorQueries": [{"kind": "vector", "fields": "vector", "k": n_results,
                                   "vector": [float(x) for x in vector], "exhaustive": EXACT}],
                "vectorFilterMode": "preFilter", "top": n_results,
                "select": self._select(include),
            }
            if (f := odata(where)):
                body["filter"] = f
            rows = self._search(body)[:n_results]
            documents, metadatas = self._columns(rows, include)
            out["ids"].append([r["id"] for r in rows])
            out["documents"].append(documents)
            out["metadatas"].append(metadatas)
            out["distances"].append([distance(r["@search.score"]) for r in rows])
        return out

    def get(self, where=None, limit: int | None = None, offset: int = 0,
            include=("documents", "metadatas")) -> dict:
        """Matching passages in Chroma's order, read by `ord` (Azure refuses
        to skip far into a result)."""
        base = odata(where)
        # Without a filter `ord` is the offset; with one, skip while reading.
        after, skip = (offset - 1, 0) if not base else (-1, offset)
        rows: list[dict] = []
        while limit is None or len(rows) < limit:
            want = PAGE if limit is None else min(PAGE, limit - len(rows) + skip)
            f = f"ord gt {after}"
            page = self._search({"search": "*", "filter": f"{base} and {f}" if base else f,
                                 "orderby": "ord asc", "top": want,
                                 "select": self._select(include)})
            if not page:
                break
            after = page[-1]["ord"]
            rows += page[skip:]
            skip = max(0, skip - len(page))
            if len(page) < want:
                break
        rows = rows[:limit]
        documents, metadatas = self._columns(rows, include)
        return {"ids": [r["id"] for r in rows], "documents": documents, "metadatas": metadatas}

    def count(self) -> int:
        return self.http.call("POST", self.path + "/docs/search",
                              {"search": "*", "top": 0, "count": True})["@odata.count"]


class AzureSearchClient:
    def __init__(self, http: Http | None = None):
        self.http = http or Http(ENDPOINT, API_KEY)
        self._known: dict[str, AzureCollection] = {}
        self._lock = threading.Lock()

    def get_collection(self, name: str) -> AzureCollection:
        with self._lock:
            if name not in self._known:
                collection = AzureCollection(self.http, name)
                # A search, not a look at the definition: a query key may
                # not read definitions.
                try:
                    collection.count()
                except SearchError as exc:
                    if "Azure AI Search 404" in str(exc):
                        raise ValueError(f"Index {index_name(name)} does not exist; "
                                         "run azure_search_copy.py") from exc
                    raise
                self._known[name] = collection
            return self._known[name]


# ---------------------------------------------------------------------------
# Index definition and documents (for azure_search_copy.py)
# ---------------------------------------------------------------------------

def index_definition(collection: str, dimensions: int) -> dict:
    def field(name, type_="Edm.String", **on):
        flags = dict(searchable=False, filterable=False, sortable=False,
                     facetable=False, retrievable=True)
        return {"name": name, "type": type_, **flags, **on}
    return {
        "name": index_name(collection),
        "fields": [
            field("key", key=True, filterable=True, sortable=True),
            field("id"),
            field("ord", "Edm.Int32", filterable=True, sortable=True),
            field("document", searchable=True, analyzer="en.microsoft"),
            field("meta"),
            field("fp"),
            *[field(n, filterable=True) for n in FILTER_FIELDS],
            field("countries", "Collection(Edm.String)", filterable=True),
            field("vector", "Collection(Edm.Single)", searchable=True, retrievable=False,
                  stored=False, dimensions=dimensions, vectorSearchProfile="cosine"),
        ],
        "vectorSearch": {
            "algorithms": [{"name": "hnsw", "kind": "hnsw", "hnswParameters": {"metric": "cosine"}}],
            "profiles": [{"name": "cosine", "algorithm": "hnsw"}],
        },
    }


def azure_document(id_: str, ord_: int, document: str, metadata: dict, vector) -> dict:
    return {
        "key": encode_key(id_), "id": id_, "ord": ord_, "document": document,
        # Sorted: Chroma gives the keys in varying order, and a copy run again
        # must see an unchanged passage as unchanged.
        "meta": json.dumps(metadata, ensure_ascii=False, sort_keys=True),
        **{n: metadata.get(n) for n in FILTER_FIELDS},
        "countries": sorted(k[len("country_"):] for k, v in metadata.items()
                            if k.startswith("country_") and v is True),
        "vector": [float(x) for x in vector],
    }
