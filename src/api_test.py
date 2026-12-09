"""Tests of the chat API; the pipelines are replaced, nothing is called.

    PYTHONPATH=src python -m pytest src/api_test.py
"""
import asyncio
import json
import os
import threading
import time

os.environ["CHAT_WARM_UP"] = "0"

import pytest
from fastapi.testclient import TestClient

import api

TTL = {"source_type": "ttl", "chunk_type": "key", "identifier": "D8", "assessment": "GA1",
       "xpath": "http://ontology.ipbes.net/report/key/GA119-D8", "division": "D. Nature"}
XML = {"source_type": "xml", "source_file": "2024-11.xml", "number": "11", "eId": "dvs_I__para_4",
       "division": "I. Opening", "paragraph": "4.", "title": "Report", "xpath": "/x"}


def output(answer="The answer [1]."):
    return {"answer": answer, "route": "both", "cached": False, "context_chunks": 2,
            "results": {"documents": [["text one", "text two", "text three"]],
                        "metadatas": [[TTL, XML, TTL]], "distances": [[0.1, 0.2, 0.3]]}}


@pytest.fixture
def client(monkeypatch):
    async def ask(question, answer_stream=None, **_):
        for piece in ("The ", "answer [1]."):
            answer_stream.put(piece)
        return output()
    monkeypatch.setattr(api.combined_rag, "ask", ask)
    monkeypatch.setattr(api.combined_rag, "_thesaurus_blocks", lambda q, r: ("", ""))
    monkeypatch.setattr(api, "catalogue_block", lambda: "")
    monkeypatch.setattr(api, "limits", api.Limits(5, 100))
    monkeypatch.setattr(api, "slots", threading.BoundedSemaphore(2))
    return TestClient(api.app)


def events(response):
    out = []
    for block in response.text.split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if not line.startswith(":"))
        if "event" in lines:
            out.append((lines["event"], json.loads(lines["data"])))
    return out


def ask(client, **body):
    return client.post("/chat-api/chat", json={"question": "What?", **body})


def test_answer_is_streamed_with_its_sources(client):
    r = ask(client)
    assert r.headers["content-type"].startswith("text/event-stream")
    assert "no-transform" in r.headers["cache-control"]
    got = events(r)
    assert [e[0] for e in got] == ["status", "delta", "delta", "done"]
    done = got[-1][1]
    assert done["answer"] == "The answer [1]." and done["found"] == 3
    assert [s["n"] for s in done["sources"]] == [1, 2]
    assert done["sources"][0]["link"] == (
        "/en/resolve?uri=http%3A%2F%2Fontology.ipbes.net%2Freport%2Fkey%2FGA119-D8")
    assert done["sources"][1]["link"] == "/en/meeting?id=2024-11#dvs_I__para_4"
    assert done["sources"][1]["group"] == "IPBES-11"


def test_follow_up_is_rewritten(client, monkeypatch):
    monkeypatch.setattr(api.combined_rag, "standalone_question", lambda q, e: q + " of GA1?")
    got = events(ask(client, earlier=[{"role": "user", "content": "GA1?"}]))
    assert ("asked", {"question": "What? of GA1?"}) in got


def test_failure_hides_details_and_frees_the_place(client, monkeypatch):
    async def broken(question, answer_stream=None, **_):
        raise RuntimeError("secret endpoint https://x")
    monkeypatch.setattr(api.combined_rag, "ask", broken)
    for _ in range(4):                       # more than the two places
        got = events(ask(client))
        assert got[-1][0] == "error" and "secret" not in json.dumps(got)


def test_missing_collection_is_an_error_not_a_crash(client, monkeypatch):
    async def broken(question, answer_stream=None, **_):
        raise SystemExit("Collection not found")
    monkeypatch.setattr(api.combined_rag, "ask", broken)
    assert events(ask(client))[-1][0] == "error"


def test_visitor_limit(client):
    assert [ask(client).status_code for _ in range(6)] == [200] * 5 + [429]
    r = ask(client)
    assert int(r.headers["retry-after"]) > 3000


def test_busy_does_not_use_up_the_limit(client, monkeypatch):
    api.slots.acquire(), api.slots.acquire()
    assert ask(client).status_code == 503
    assert not api.limits.visitors
    api.slots.release(), api.slots.release()
    assert ask(client).status_code == 200


def test_limits_over_time():
    now = [1000.0]
    limits = api.Limits(2, 3, clock=lambda: now[0])
    assert limits.take("a") is None and limits.take("a") is None
    assert limits.take("a") == 3601
    assert limits.take("b") is None and limits.take("c") > 3600     # the day's total
    now[0] += 86400
    assert limits.take("a") is None


def test_visitor_cannot_invent_an_address(monkeypatch):
    def visitor(forwarded, hops):
        monkeypatch.setattr(api, "PROXY_HOPS", hops)
        request = api.Request({"type": "http", "client": ("10.0.0.1", 1),
                               "headers": [(b"x-forwarded-for", f.encode()) for f in forwarded]})
        return api.visitor_of(request)
    real = visitor(["203.0.113.7, 198.51.100.2"], 2)
    assert visitor(["6.6.6.6, 203.0.113.7, 198.51.100.2"], 2) == real
    assert visitor(["6.6.6.6", "203.0.113.7:555, 198.51.100.2"], 2) == real
    assert visitor(["6.6.6.6"], 0) == visitor(["7.7.7.7"], 0)


def test_posts_are_checked(client, monkeypatch):
    monkeypatch.setattr(api, "ORIGINS", {"https://ibok.ipbes.net"})
    body = {"question": "What?"}
    url = "/chat-api/chat"
    assert client.post(url, json=body, headers={"origin": "https://evil.example"}).status_code == 403
    assert client.post(url, json=body, headers={"origin": "https://ibok.ipbes.net"}).status_code == 200
    assert client.post(url, content="question=x", headers={"content-type": "text/plain"}).status_code == 415
    assert client.post(url, json={"question": "x" * 300_000}).status_code == 413
    assert client.post(url, json={"question": "x" * 2001}).status_code == 422
    assert client.post(url, json={"question": "   "}).status_code == 422


def test_only_our_own_answers_can_be_rated(client, monkeypatch):
    saved = []
    monkeypatch.setattr(api, "save_rating", lambda **row: saved.append(row))
    answer_id = events(ask(client))[-1][1]["answer_id"]
    assert client.post("/chat-api/feedback", json={"answer_id": answer_id, "rating": "up"}).status_code == 200
    assert saved[0]["answer"] == "The answer [1]."
    assert client.post("/chat-api/feedback", json={"answer_id": "x", "rating": "up"}).status_code == 404


def test_stream_test_is_off_unless_asked_for(client, monkeypatch):
    assert client.get("/chat-api/stream-test").status_code == 404
    assert client.get("/chat-api/stream-test/who").status_code == 404
    monkeypatch.setattr(api, "STREAM_TEST", True)
    got = events(client.get("/chat-api/stream-test?seconds=1"))
    assert [e[0] for e in got] == ["tick", "done"]
    assert "203.0.113.7" not in client.get("/chat-api/stream-test/who",
                                           headers={"x-forwarded-for": "203.0.113.7"}).text


def test_leaving_stops_the_answer(client, monkeypatch):
    """Closing the stream cancels the model request and frees the place."""
    seen = {}

    async def slow(question, answer_stream=None, **_):
        seen["stream"] = answer_stream
        answer_stream.put("first")
        while not answer_stream.cancelled.is_set():
            await asyncio.sleep(0.02)
        return output()
    monkeypatch.setattr(api.combined_rag, "ask", slow)

    async def go():
        request = api.Request({"type": "http", "client": ("10.0.0.1", 1), "headers": []})
        response = await api.chat(api.Question(question="What?"), request)
        async for chunk in response.body_iterator:
            if "first" in chunk:
                break
        await response.body_iterator.aclose()
    asyncio.run(go())
    assert seen["stream"].cancelled.is_set()
    deadline = time.time() + 5
    while time.time() < deadline and api.slots._value != 2:
        time.sleep(0.05)
    assert api.slots._value == 2
