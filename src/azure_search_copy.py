"""Copy the Chroma collections to Azure AI Search, vectors included.

    PYTHONPATH=src python src/azure_search_copy.py --dry-run  # count, send nothing
    PYTHONPATH=src python src/azure_search_copy.py --check    # service and key; changes nothing
    PYTHONPATH=src python src/azure_search_copy.py xml_documents
    PYTHONPATH=src python src/azure_search_copy.py            # copy what changed

Needs an admin key in .env (AZURE_SEARCH_API_KEY); reading needs only a query
key. Only indexes named <AZURE_SEARCH_PREFIX>-... are created or changed.
Safe to run again: passages already there with the same text, metadata,
position and vector are skipped, and those no longer in Chroma are removed
last. An index whose fields differ from what is needed is reported, not
replaced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time

import chromadb

import azure_search_store as store
from settings import CHROMA_DIR

READ = 1000
MAX_DOCS, MAX_BYTES = 500, 8_000_000      # Azure: 1,000 documents and 16 MB a request
BUSY = {409, 422, 429, 503}


def passages(collection):
    """(position, id, text, metadata, vector) of everything, in order."""
    offset = 0
    while True:
        page = collection.get(limit=READ, offset=offset,
                              include=["documents", "metadatas", "embeddings"])
        if not page["ids"]:
            return
        for n, (id_, doc, meta, vec) in enumerate(zip(
                page["ids"], page["documents"], page["metadatas"], page["embeddings"])):
            yield offset + n, id_, doc or "", dict(meta or {}), vec
        offset += len(page["ids"])


def with_fingerprint(doc: dict) -> dict:
    rest = {k: v for k, v in doc.items() if k != "vector"}
    h = hashlib.sha256(json.dumps(rest, sort_keys=True, ensure_ascii=False).encode())
    h.update(repr([round(x, 6) for x in doc["vector"]]).encode())
    return {**doc, "fp": h.hexdigest()[:24]}


def existing(http, path: str) -> dict[str, str]:
    """key -> fingerprint of everything in the index, paged by key (positions
    can repeat while a copy is half done)."""
    found: dict[str, str] = {}
    after = ""
    while True:
        rows = http.call("POST", path + "/docs/search", {
            "search": "*", "filter": f"key gt '{after}'", "orderby": "key asc",
            "top": store.PAGE, "select": "key,fp"})["value"]
        if not rows:
            return found
        found.update((r["key"], r["fp"]) for r in rows)
        after = rows[-1]["key"]


def send(http, path: str, actions: list[dict]) -> None:
    """Upload, sending again the passages Azure was too busy for."""
    for attempt in range(6):
        reply = http.call("POST", path + "/docs/index", {"value": actions})
        failed = {r["key"]: r for r in reply["value"] if not r["status"]}
        if not failed:
            return
        hard = [r for r in failed.values() if r["statusCode"] not in BUSY]
        if hard:
            raise store.SearchError(f"Azure refused a passage: {hard[0].get('errorMessage')}")
        actions = [a for a in actions if a["key"] in failed]
        time.sleep(2 ** attempt)
    raise store.SearchError(f"{len(actions)} passages still refused after retries; run again.")


def ensure_index(http, name: str, dimensions: int) -> str:
    """"created" or "there"; raises if the index is not as needed."""
    want = store.index_definition(name, dimensions)
    have = http.call("GET", f"/indexes/{want['name']}", ok404=True)
    if have is None:
        http.call("PUT", f"/indexes/{want['name']}", want)
        return "created"

    def shape(definition):
        return {(f["name"], f["type"], f.get("dimensions")) for f in definition["fields"]}
    if shape(have) != shape(want):
        raise store.SearchError(
            f"Index {want['name']} exists with other fields. Delete it in the portal if it "
            "is ours, or set another AZURE_SEARCH_PREFIX.")
    return "there"


def copy(http, client, name: str, dry_run: bool) -> None:
    source = client.get_collection(name)
    total = source.count()
    if not total:
        raise SystemExit(f"{name}: empty in Chroma; nothing copied.")
    if dry_run:
        print(f"{name}: {total} passages -> {store.index_name(name)} (dry run)")
        return
    path = f"/indexes/{store.index_name(name)}"
    first = source.get(limit=1, include=["embeddings"])
    state = ensure_index(http, name, len(first["embeddings"][0]))
    have = existing(http, path) if state == "there" else {}
    print(f"{name}: {total} in Chroma, {len(have)} in {store.index_name(name)} ({state})", flush=True)

    seen: set[str] = set()
    batch: list[dict] = []
    size = sent = 0

    def flush():
        nonlocal batch, size, sent
        if batch:
            send(http, path, batch)
            sent += len(batch)
            batch, size = [], 0
            print(f"  {sent} sent, {len(seen)}/{total} read", end="\r", flush=True)

    for ord_, id_, doc, meta, vec in passages(source):
        d = with_fingerprint(store.azure_document(id_, ord_, doc, meta, vec))
        seen.add(d["key"])
        if have.get(d["key"]) == d["fp"]:
            continue
        action = {"@search.action": "upload", **d}
        n = len(json.dumps(action))
        if batch and (len(batch) >= MAX_DOCS or size + n > MAX_BYTES):
            flush()
        batch.append(action)
        size += n
    flush()
    if len(seen) != total:
        raise SystemExit(f"{name}: read {len(seen)} of {total}; nothing removed. Run again.")
    gone = [k for k in have if k not in seen]
    for i in range(0, len(gone), MAX_DOCS):
        send(http, path, [{"@search.action": "delete", "key": k} for k in gone[i:i + MAX_DOCS]])
    print(f"  sent {sent}, unchanged {total - sent}, removed {len(gone)}          ")

    if sent or gone:                              # Azure counts with a delay
        collection = store.AzureCollection(http, name)
        for _ in range(30):
            n = collection.count()
            if n == total:
                break
            time.sleep(2)
        note = "" if n == total else f" (expected {total}; check again in a minute)"
        print(f"  Azure now counts {n}{note}")


def check(http) -> None:
    stats = http.call("GET", "/servicestats")["counters"]
    for label, key, unit in (("indexes", "indexesCount", 1), ("storage (MB)", "storageSize", 1e6),
                             ("vector index (MB)", "vectorIndexSize", 1e6)):
        c = stats.get(key) or {}
        limit = f" of {c['quota'] / unit:.0f}" if c.get("quota") else ""
        print(f"{label}: {c.get('usage', 0) / unit:.0f}{limit}")
    for name in store.COLLECTIONS:
        found = http.call("GET", f"/indexes/{store.index_name(name)}", ok404=True)
        print(f"{store.index_name(name)}: {'exists' if found else 'not there yet'}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("collections", nargs="*", metavar="collection",
                    help=f"default: {', '.join(store.COLLECTIONS)}")
    ap.add_argument("--check", action="store_true", help="only check the service and key")
    ap.add_argument("--dry-run", action="store_true", help="count, send nothing")
    args = ap.parse_args(argv)
    unknown = set(args.collections) - set(store.COLLECTIONS)
    if unknown:
        ap.error(f"unknown collection: {', '.join(sorted(unknown))}")
    try:
        http = None if args.dry_run else store.Http(store.ENDPOINT, store.API_KEY)
        if args.check and http:
            check(http)
            return 0
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        for name in args.collections or store.COLLECTIONS:
            copy(http, client, name, args.dry_run)
    except store.SearchError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
