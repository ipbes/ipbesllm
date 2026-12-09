"""Tests of the Azure AI Search backend against a simulated service.

    PYTHONPATH=src python -m pytest src/azure_search_test.py

FakeAzure answers the REST calls the code makes (no network, no Azure).
"""
import json
import re

import chromadb
import httpx
import numpy as np
import pytest

import azure_search_copy as copier
import azure_search_store as store
import rag_utils


def _predicate(text):
    """A filter in the OData subset the code writes, as a function of a row."""
    tokens = re.findall(r"'(?:[^']|'')*'|\(|\)|[\w/]+/any\(c: c eq '(?:[^']|'')*'\)|-?\d+|\w+", text)
    pos = 0

    def unquote(t):
        return t[1:-1].replace("''", "'")

    def atom():
        nonlocal pos
        t = tokens[pos]
        if t == "(":
            pos += 1
            f = either()
            assert tokens[pos] == ")"
            pos += 1
            return f
        if "/any(" in t:
            pos += 1
            field, value = t.split("/any(")[0], unquote(re.search(r"'.*'", t).group(0))
            return lambda r: value in (r.get(field) or [])
        op, raw = tokens[pos + 1], tokens[pos + 2]
        pos += 3
        value = unquote(raw) if raw.startswith("'") else int(raw)
        return {"eq": lambda r: r.get(t) == value, "ne": lambda r: r.get(t) != value,
                "gt": lambda r: r.get(t) > value}[op]

    def joined(word, part, combine):
        nonlocal pos
        fs = [part()]
        while pos < len(tokens) and tokens[pos] == word:
            pos += 1
            fs.append(part())
        return fs[0] if len(fs) == 1 else (lambda r: combine(f(r) for f in fs))

    def both():
        return joined("and", atom, all)

    def either():
        return joined("or", both, any)

    f = either()
    assert pos == len(tokens), text
    return f


class FakeAzure:
    def __init__(self):
        self.definitions, self.rows, self.busy, self.refuse = {}, {}, 0, 0
        self.vectors = {}

    def transport(self):
        return httpx.MockTransport(self.handle)

    def handle(self, request):
        assert request.headers["api-key"] == "test-key"
        assert request.url.params["api-version"] == store.API_VERSION
        if self.busy:
            self.busy -= 1
            return httpx.Response(503, headers={"retry-after": "0"})
        name = request.url.path.split("/")[2]
        body = json.loads(request.content) if request.content else None
        if request.method == "PUT":
            self.definitions[name], self.rows[name] = body, {}
            return httpx.Response(201, json=body)
        if name not in self.definitions:
            return httpx.Response(404)
        if request.method == "GET":
            return httpx.Response(200, json=self.definitions[name])
        reply = (self.index if request.url.path.endswith("/index") else self.search)(name, body)
        return httpx.Response(200, json=reply)

    def index(self, name, body):
        fields = {f["name"] for f in self.definitions[name]["fields"]}
        assert len(body["value"]) <= 1000
        out = []
        for action in body["value"]:
            key = action["key"]
            assert re.fullmatch(r"[A-Za-z0-9\-=][A-Za-z0-9_\-=]*", key)
            if self.refuse:
                self.refuse -= 1
                out.append({"key": key, "status": False, "statusCode": 503})
                continue
            kind = action.pop("@search.action")
            if kind == "delete":
                self.rows[name].pop(key, None)
            else:
                assert set(action) <= fields, set(action) - fields
                self.rows[name][key] = action
            self.vectors.pop(name, None)
            out.append({"key": key, "status": True, "statusCode": 200})
        return {"value": out}

    def search(self, name, body):
        by_name = {f["name"]: f for f in self.definitions[name]["fields"]}
        assert body.get("top", 50) <= 1000
        rows = list(self.rows[name].values())
        if "filter" in body:
            for field in re.findall(r"\b(\w+)(?:/any\(| (?:eq|ne|gt) )", re.sub(r"c: c eq", "", body["filter"])):
                assert by_name[field]["filterable"], field
            keep = _predicate(body["filter"])
        else:
            def keep(r):
                return True
        if "vectorQueries" in body:
            q = body["vectorQueries"][0]
            if name not in self.vectors:
                m = np.array([r["vector"] for r in rows], dtype=np.float32)
                self.vectors[name] = m / np.linalg.norm(m, axis=1, keepdims=True)
            v = np.array(q["vector"], dtype=np.float32)
            v /= np.linalg.norm(v)
            sims = self.vectors[name] @ v
            chosen = []
            for i in np.argsort(-sims, kind="stable"):
                if keep(rows[i]):
                    chosen.append({**rows[i], "@search.score": 1 / (2 - float(sims[i]))})
                    if len(chosen) == min(q["k"], body["top"]):
                        break
            rows = chosen
        else:
            rows = [r for r in rows if keep(r)]
        reply = {}
        if body.get("count"):
            reply["@odata.count"] = len(rows)
        if "orderby" in body:
            field = body["orderby"].split()[0]
            assert by_name[field]["sortable"]
            rows = sorted(rows, key=lambda r: r[field])
        top = body.get("top", 50)
        wanted = [f for f in body.get("select", "").split(",") if f]
        assert all(by_name[f]["retrievable"] for f in wanted)
        reply["value"] = [{f: r.get(f) for f in wanted} | (
            {"@search.score": r["@search.score"]} if "@search.score" in r else {}) for r in rows[:top]]
        return reply


@pytest.fixture
def data(tmp_path, monkeypatch):
    """(fake service, http, Chroma collection, Azure collection) with 2,300
    passages: more than one page, some ids and values awkward for Azure."""
    monkeypatch.setattr(copier.time, "sleep", lambda s: None)
    monkeypatch.setattr(store.time, "sleep", lambda s: None)
    client = chromadb.PersistentClient(path=str(tmp_path))
    c = client.create_collection("ttl_documents", metadata={"hnsw:space": "cosine"})
    rng = np.random.default_rng(1)
    ids, docs, metas = [], [], []
    for i in range(2300):
        ids.append(f"GA1-sch-1.{i}–é/{i}" if i % 3 else f"_x {i}")
        docs.append(f"Passage {i}: O’Brien's “text”")
        m = {"chunk_type": ["key", "sch", "ref"][i % 3], "assessment": ["GA1", "IAS"][i % 2],
             "xpath": f"/a/b[{i}]'s", "n": i, "flag": True}
        if i % 50 == 0:
            m |= {"country_KEN": True, "country_names": "Kenya"}
        metas.append(m)
    c.add(ids=ids, documents=docs, metadatas=metas, embeddings=rng.normal(size=(2300, 16)).tolist())
    fake = FakeAzure()
    http = store.Http("https://fake.search.windows.net", "test-key", fake.transport())
    copier.copy(http, client, "ttl_documents", dry_run=False)
    return fake, http, client, c, store.AzureCollection(http, "ttl_documents")


def test_copy_is_complete_and_repeatable(data, capsys):
    fake, http, client, c, a = data
    assert a.count() == c.count() == 2300
    capsys.readouterr()
    copier.copy(http, client, "ttl_documents", dry_run=False)
    assert "sent 0, unchanged 2300, removed 0" in capsys.readouterr().out
    last = c.get(limit=1, offset=2299)["ids"]
    c.delete(ids=last)
    first = c.get(limit=1)["ids"]
    c.update(ids=first, documents=["changed"], embeddings=[[1.0] * 16])
    copier.copy(http, client, "ttl_documents", dry_run=False)
    assert "sent 1, unchanged 2298, removed 1" in capsys.readouterr().out
    assert a.get(limit=1)["documents"] == ["changed"]


def test_get_matches_chroma(data):
    _, _, _, c, a = data
    for kwargs in (
        {}, {"limit": 1}, {"limit": 700, "offset": 650}, {"limit": 5000, "offset": 2300},
        {"where": {"chunk_type": "key"}}, {"where": {"assessment": "IAS"}, "limit": 1},
        {"where": {"assessment": "IAS"}, "limit": 5, "offset": 7},
        {"where": {"$and": [{"chunk_type": "key"}, {"country_KEN": True}]}},
        {"where": {"$and": [{"assessment": "GA1"}, {"xpath": {"$in": ["/a/b[4]'s", "/a/b[6]'s"]}}]}},
    ):
        x, y = c.get(include=["documents", "metadatas"], **kwargs), a.get(**kwargs)
        assert (x["ids"], x["documents"], x["metadatas"]) == (y["ids"], y["documents"], y["metadatas"]), kwargs


def test_query_matches_chroma(data):
    _, _, _, c, a = data
    vectors = np.random.default_rng(2).normal(size=(5, 16)).tolist()
    for where in (None, {"chunk_type": {"$ne": "ref"}},
                  {"$and": [{"assessment": "GA1"}, {"chunk_type": {"$in": ["key", "sch"]}}]},
                  {"$and": [{"chunk_type": "key"}, {"$or": [{"country_KEN": True}, {"country_FRA": True}]}]}):
        for v in vectors:
            y = a.query(query_embeddings=[v], n_results=12, where=where)
            # Exact answer from the stored vectors (Chroma's graph is approximate).
            got = c.get(where=where, include=["embeddings", "documents", "metadatas"])
            m = np.array(got["embeddings"])
            d = 1 - (m @ np.array(v)) / np.linalg.norm(m, axis=1) / np.linalg.norm(v)
            order = np.argsort(d)[:12]
            assert y["ids"][0] == [got["ids"][i] for i in order]
            assert y["metadatas"][0] == [got["metadatas"][i] for i in order]
            assert np.allclose(y["distances"][0], d[order], atol=1e-5)


def test_busy_service_and_refused_passages_are_retried(data):
    fake, http, client, c, a = data
    fake.busy = 2
    assert a.count() == 2300
    c.update(ids=c.get(limit=3)["ids"], documents=["x", "y", "z"], embeddings=[[1.0] * 16] * 3)
    fake.refuse = 2
    copier.copy(http, client, "ttl_documents", dry_run=False)
    assert a.get(limit=3)["documents"] == ["x", "y", "z"]


def test_missing_and_foreign_indexes(data):
    fake, http, client, _, _ = data
    azure = store.AzureSearchClient(http)
    with pytest.raises(ValueError, match="does not exist"):
        azure.get_collection("pdf_documents")
    fake.definitions["ibok-ttl-documents"]["fields"].append({"name": "theirs", "type": "Edm.String"})
    with pytest.raises(store.SearchError, match="other fields"):
        copier.copy(http, client, "ttl_documents", dry_run=False)


def test_filters_that_cannot_work_are_refused():
    for where in ({"unknown": "x"}, {"number": {"$in": []}}, {"number": {"$gt": 3}}):
        with pytest.raises(ValueError):
            store.odata(where)


def test_failed_search_keeps_its_place(monkeypatch):
    for backend in ("chroma", "azure"):
        monkeypatch.setenv("SEARCH_BACKEND", backend)
        out = rag_utils.map_searches(lambda n: 10 // n, [1, 0, 5])
        assert out[0] == 10 and isinstance(out[1], ZeroDivisionError) and out[2] == 2
