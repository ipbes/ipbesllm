# ttl_rag.py
import json
import os
import re
from pathlib import Path

from chromadb.errors import NotFoundError
from loguru import logger

from cache import CACHE_VERSION, PIPELINE_ID, cache, make_key
# infer_country_names / canonical_country are re-exported for app.py.
from geo import canonical_country, country_code_for_label, infer_country_names
from rag_utils import (
    ASKS_FOR_REFERENCES, EMBED_MODEL, LLM_MODEL, MAX_CONTEXT_CHARS, NUM_CTX, USE_AZURE, chat,
    chroma_client, map_searches,
    concat_results,
    embed_query, empty_results, interleave_results, named_assessments,
    select_results, strip_corpus_words,
)
import quantities
from thesaurus_helper import get_thesaurus
from settings import CHROMA_DIR


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


COLLECTION_NAME = "ttl_documents"

# Manifest written by ttl_index.py listing the assessments it indexed.
# Used by the RAG to fan out one query per assessment so no single
# assessment can dominate the top-k results.
MANIFEST_PATH = Path(CHROMA_DIR) / "assessments.json"

# Weight of the thesaurus-neighborhood signal in post-retrieval re-ranking.
# 0.0 = pure vector search; 0.25 = gentle nudge (recommended).
THESAURUS_RERANK_ALPHA = float(os.getenv("THESAURUS_RERANK_ALPHA", "0.25"))

# A country filter with more codes than this looks like a bug in
# infer_country_names (the largest IPBES region has about 55 countries).
MAX_COUNTRY_FILTER = 100

# Part of the cache keys: bump when retrieval or prompts change so stale
# entries are never served after a code change.
RETRIEVAL_VERSION = "11"
PROMPT_VERSION = "14"

# General questions also take, per assessment, its closest SPM statements
# (key messages, sub-messages, background messages), placed first: they are
# what "IPBES says", and the closest one is often not among the closest
# passages overall (GA1 D8, "Nature-based solutions with safeguards are
# estimated to provide 37 per cent of climate change mitigation ...", is
# GA1's 8th passage for a question on nature-based solutions, but its
# closest SPM statement). 0 turns this off.
SPM_STATEMENTS_K = int(os.getenv("SPM_STATEMENTS_K", "2"))
SPM_CHUNK_TYPES = ["key", "subm"]

# Questions with a share ("up to 30%", "one third"): passages with a near
# share rank higher (see quantities.py), chosen from NUMBER_POOL_FACTOR
# times as many passages. Remembered figures are approximate, so "up to"
# and "more than" are not bounds.
NUMBER_RERANK_WEIGHT = float(os.getenv("NUMBER_RERANK_WEIGHT", "0.08"))
NUMBER_POOL_FACTOR = int(os.getenv("NUMBER_POOL_FACTOR", "4"))

# List questions (all knowledge gaps, key messages, experts ...) need far
# more than the Ollama limit (MAX_CONTEXT_CHARS, sized for an 8 GB machine):
# all 220 knowledge gaps take about 56,000 characters.
TTL_MAX_CONTEXT_CHARS = int(os.getenv(
    "TTL_MAX_CONTEXT_CHARS", 80_000 if USE_AZURE else MAX_CONTEXT_CHARS
))


# ---------------------------------------------------------------------------
# Index state: collection + assessment manifest
# ---------------------------------------------------------------------------
# Both are cached, but dropped whenever ttl_index.py rewrites the manifest
# (it does at the start and end of every run), so a long-lived process such
# as Streamlit never keeps a handle to a collection that was rebuilt.

_STATE: dict = {"stamp": None, "collection": None, "assessments": None}


def _index_stamp() -> int:
    try:
        return MANIFEST_PATH.stat().st_mtime_ns
    except OSError:
        return 0


def _sync_index_state() -> None:
    stamp = _index_stamp()
    if _STATE["stamp"] != stamp:
        _STATE.update(stamp=stamp, collection=None, assessments=None)
        _STATE.pop("chapter_titles", None)


def _get_collection():
    _sync_index_state()
    if _STATE["collection"] is None:
        client = chroma_client()
        try:
            # No embedding function: queries are embedded by embed_query and
            # passed as vectors, so the collection never embeds anything.
            _STATE["collection"] = client.get_collection(name=COLLECTION_NAME)
        except NotFoundError as exc:
            raise SystemExit(
                f"Collection '{COLLECTION_NAME}' not found. "
                f"Run ttl_index.py first. (Original error: {exc})"
            )
        except ValueError as exc:
            if "does not exist" in str(exc).lower():
                raise SystemExit(
                    f"Collection '{COLLECTION_NAME}' not found. "
                    f"Run ttl_index.py first. (Original error: {exc})"
                )
            raise
    return _STATE["collection"]


# ---------------------------------------------------------------------------
# Thesaurus (shared with pdf_rag via thesaurus_helper.get_thesaurus)
# ---------------------------------------------------------------------------

def _get_thesaurus():
    return get_thesaurus()


# ---------------------------------------------------------------------------
# Assessment discovery (from manifest)
# ---------------------------------------------------------------------------

def _get_assessments() -> list[str]:
    """
    Return the assessment IDs recorded by the indexer in the manifest.

    Falls back to an empty list if the manifest is missing (i.e. an index
    produced before this change). Callers must treat an empty list as
    'per-assessment retrieval not available' and fall back to a single
    query.
    """
    _sync_index_state()
    if _STATE["assessments"] is not None:
        return _STATE["assessments"]

    if not MANIFEST_PATH.exists():
        logger.warning(
            f"Assessment manifest {MANIFEST_PATH} not found; "
            f"per-assessment retrieval disabled. Re-run ttl_index.py."
        )
        _STATE["assessments"] = []
        return _STATE["assessments"]

    try:
        data = json.loads(MANIFEST_PATH.read_text())
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(
            f"Could not read assessment manifest {MANIFEST_PATH}: {e}; "
            f"per-assessment retrieval disabled."
        )
        _STATE["assessments"] = []
        return _STATE["assessments"]

    if data.get("complete") is False:
        logger.warning("The index was not completed (ttl_index.py stopped "
                       "early); results may be partial. Re-run ttl_index.py.")
    if data.get("embed_model") not in (None, EMBED_MODEL):
        logger.warning(f"Index was built with {data.get('embed_model')!r} but "
                       f"queries use {EMBED_MODEL!r}; retrieval will be wrong.")

    _STATE["assessments"] = sorted(data.get("assessments", []))
    logger.debug(f"Loaded assessments from manifest: {_STATE['assessments']}")
    return _STATE["assessments"]


# ---------------------------------------------------------------------------
# Countries
# ---------------------------------------------------------------------------

def _country_codes(country_names) -> set[str]:
    """Canonical country names -> ISO alpha-3 codes (unknown names dropped)."""
    codes = set()
    for name in country_names or ():
        code = country_code_for_label(name)
        if code:
            codes.add(code)
    return codes


def _country_text(m: dict) -> str:
    """Display text for a chunk's country, from the indexer's metadata."""
    names = m.get("country_names")
    if isinstance(names, (list, tuple)):
        return ", ".join(names)
    return names or m.get("country_raw") or ""


def _annotate_metadata(results):
    """Add a display-only `country` string to each metadata dict.

    The index stores country_codes / country_names strings; `country` is derived
    so the context builder, app.py and the CLI printout can keep using it.
    It is never used for filtering.
    """
    for m in results["metadatas"][0]:
        if m is not None and "country" not in m:
            text = _country_text(m)
            if text:
                m["country"] = text
    return results


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def _build_where(
    chunk_type: str | None,
    country_codes: set[str] | None,
    assessment: str | None = None,
):
    """Build a Chroma `where` clause from the individual filters.

    Chroma 1.4 rejects list metadata, so the indexer stores one boolean flag
    per country (country_KEN=True); several countries are OR-ed together.
    """
    clauses = []
    if chunk_type:
        clauses.append({"chunk_type": chunk_type})
    else:
        # References (DOI and Zotero links only) unless asked for.
        clauses.append({"chunk_type": {"$ne": "ref"}})
    if country_codes:
        conds = [{f"country_{c}": True} for c in sorted(country_codes)]
        clauses.append(conds[0] if len(conds) == 1 else {"$or": conds})
    if assessment:
        clauses.append({"assessment": assessment})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _query(collection, query_vector, k: int, where):
    return collection.query(
        query_embeddings=[list(query_vector)],
        n_results=k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )


# ---------------------------------------------------------------------------
# Thesaurus-aware re-ranking
# ---------------------------------------------------------------------------

def _rerank(question: str, results, keep: int | None = None):
    """Re-order one result set by vector similarity blended with the
    thesaurus neighbourhood score (THESAURUS_RERANK_ALPHA), plus, when the
    question gives a share ("30%", "one third"), how close the passage's
    shares are to it (NUMBER_RERANK_WEIGHT); keep the first `keep`."""
    docs, dists = results["documents"][0], results["distances"][0]
    if not docs:
        return results
    th = _get_thesaurus()
    alpha = THESAURUS_RERANK_ALPHA if th is not None else 0.0
    wanted = quantities.shares(question)
    scores = [(1.0 - alpha) * max(0.0, 1.0 - d) for d in dists]
    if alpha > 0.0:
        scores = [s + alpha * th.score_chunk(question, doc) for s, doc in zip(scores, docs)]
    if wanted and NUMBER_RERANK_WEIGHT > 0.0:
        scores = [s + NUMBER_RERANK_WEIGHT * quantities.closeness(wanted, doc)
                  for s, doc in zip(scores, docs)]
    order = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
    return select_results(results, order[:keep] if keep else order)


def _pool(question: str, k: int) -> int:
    """How many passages to fetch for `k`: more when the question gives a
    share, so a passage with a near figure further down can move up."""
    return max(k * NUMBER_POOL_FACTOR, k + 8) if quantities.shares(question) else k


# ---------------------------------------------------------------------------
# Retrieve
# ---------------------------------------------------------------------------

def retrieve(
    question: str,
    k: int = 5,
    chunk_type: str | None = None,
    country_names: set[str] | None = None,
    per_assessment: bool = False,
    search_text: str | None = None,
):
    """
    Retrieve chunks.

    `search_text` (default: the question) is what gets embedded; the cached
    wrapper passes a cleaned, thesaurus-expanded version. Re-ranking and the
    choice of assessments use the question itself.

    With `per_assessment=True`, run one query per assessment (`k` results
    each) so no single assessment can crowd out the others; when the question
    names assessments (GA1, IAS, LDR ...) only those are searched. Typed
    results (key messages, persons ...) are concatenated, to be sorted by
    identifier later; general ones are re-ranked with the thesaurus within
    each assessment and interleaved by rank, after each assessment's
    SPM_STATEMENTS_K closest key messages and sub-messages.
    """
    collection = _get_collection()

    codes = _country_codes(country_names)
    if country_names and len(codes) > MAX_COUNTRY_FILTER:
        logger.warning(
            f"country filter has {len(codes)} codes; this looks like a bug "
            f"in infer_country_names. Dropping the filter."
        )
        codes = set()
    elif country_names and not codes:
        # Never fall through to an unfiltered search when the caller asked
        # for specific countries we cannot map to codes.
        logger.warning(f"No ISO codes for countries {sorted(country_names)}; "
                       f"returning no results.")
        return empty_results()

    # Embed once; every per-assessment query reuses the same vector.
    query_vector = embed_query(search_text or question)

    assessments = _get_assessments() if per_assessment else []
    if per_assessment and not assessments:
        # No manifest -> behave like the pre-per-assessment code path.
        logger.warning(
            "per_assessment=True but no assessments available; "
            "falling back to a single query."
        )
    assessments = named_assessments(question, assessments) or assessments

    if not assessments:
        r = _query(collection, query_vector, k if chunk_type else _pool(question, k),
                   _build_where(chunk_type, codes))
        return _annotate_metadata(r if chunk_type else _rerank(question, r, keep=k))

    # All the searches first (at the same time with Azure AI Search), then
    # the ranking, one assessment at a time. General questions also take
    # each assessment's closest SPM statements.
    wanted = [(k if chunk_type else _pool(question, k),
               _build_where(chunk_type, codes, assessment=a)) for a in assessments]
    with_spm = not chunk_type and SPM_STATEMENTS_K > 0
    if with_spm:
        wanted += [(_pool(question, SPM_STATEMENTS_K), {"$and": [
            {"assessment": a}, {"chunk_type": {"$in": SPM_CHUNK_TYPES}}]}) for a in assessments]
    found = map_searches(lambda w: _query(collection, query_vector, *w), wanted)

    per_assessment_results, spm_results, errors = [], [], []
    for i, a in enumerate(assessments):
        try:
            r = found[i]
            spm = found[len(assessments) + i] if with_spm else None
            for res in (r, spm):
                if isinstance(res, Exception):
                    raise res
            if spm:
                spm = _rerank(question, spm, keep=SPM_STATEMENTS_K)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Per-assessment query failed for {a!r}: {e}")
            errors.append(e)
            continue

        # Tag each returned metadata with the assessment so downstream
        # code (and the LLM context) can show where it came from.
        for res in (r, spm) if spm else (r,):
            for m in res["metadatas"][0]:
                m.setdefault("assessment", a)

        if spm and spm["documents"][0]:
            spm_results.append(spm)
        if r["documents"][0]:
            per_assessment_results.append(r if chunk_type else _rerank(question, r, keep=k))

    if not per_assessment_results:
        if errors and len(errors) == len(assessments):
            # Every query failed: surface it instead of returning "no
            # results" (which would also be cached).
            raise errors[-1]
        return empty_results()

    merge = concat_results if chunk_type else interleave_results
    merged = merge(per_assessment_results)
    if spm_results:
        # The SPM statements first (each assessment's best, then its second),
        # then the other passages, without repeating a statement found by both.
        spm = interleave_results(spm_results)
        seen = set(spm["ids"][0])
        merged = concat_results([spm, select_results(
            merged, [i for i, x in enumerate(merged["ids"][0]) if x not in seen])])
    results = _annotate_metadata(merged)
    return _keep_numbered_chapters(results, question) if chunk_type == "chapter" else results


def plan_query(question: str, k: int = 5) -> dict:
    """How to retrieve for `question`: chunk type, countries, and results per
    assessment. Shared by main(), app.py and pdf_ttl_compare.py.

    Every question is searched per assessment. Typed questions (key messages,
    persons ...) list everything, so they fetch far more than `k`.
    """
    chunk_type = _infer_chunk_type(question)
    country_names: set[str] = set()
    if chunk_type == "person":
        country_names = {
            c for c in (
                canonical_country(x) for x in infer_country_names(question)
            ) if c
        }
    if country_names:
        k = 200
    elif chunk_type == "ref":
        k = 30          # the references of the best-matching sections
    elif chunk_type:
        k = 100
    return {
        "chunk_type": chunk_type,
        "country_names": country_names,
        "k": k,
        "per_assessment": True,
    }


# ---------------------------------------------------------------------------
# Chunk-type inference
# ---------------------------------------------------------------------------

# "Figure" meaning a number, not an illustration: "I recall a figure like up
# to 30%", "the figure of 37 per cent", "what figures for funding ...". A
# figure with a number or SPM after it ("Figure SPM.2", "figure 3") is an
# illustration; so are "figures" asked to show or illustrate something.
_FIGURE_AS_NUMBER = re.compile(
    r"\bfigures?\s+(?:like|of|around|such as|close to|near|similar to|up to)\b"
    r"|\bfigures?\b(?:\s+\S+){0,5}?\s+\d[\d.,]*\s*(?:%|per\s*cent|percent|billion|million|trillion)"
    r"|\d[\d.,]*\s*(?:%|per\s*cent|percent|billion|million|trillion)\s+figures?\b",
    re.IGNORECASE,
)


def _infer_chunk_type(question: str) -> str | None:
    q = question.lower()

    if "key message" in q or "key messages" in q:
        return "key"
    if "knowledge gap" in q or "knowledge gaps" in q:
        return "kg"
    if "sub-message" in q or "submessage" in q or "sub message" in q:
        return "subm"
    if "background message" in q:
        return "bgm"
    if "illustration" in q or ("figure" in q and not _FIGURE_AS_NUMBER.search(question)):
        return "il"
    if ASKS_FOR_REFERENCES.search(question):
        return "ref"
    # Only SCM prints guidance points, so plain "guidance" counts only when the
    # question names it: elsewhere the word is general ("guidance on ...").
    if ("guidance point" in q or "guidance for science and policy" in q
            or "guidance for the platform" in q
            or ("guidance" in q and named_assessments(question, ["SCM"]))):
        return "guidance"
    if ("author" in q or "person" in q or "expert" in q
            or "review editor" in q or "co-chair" in q or "fellow" in q):
        return "person"
    if "subchapter" in q or "sub-chapter" in q:
        return "sch"
    if "chapter" in q and _is_chapter_question(question):   # after the sub-chapter test
        return "chapter"

    return None


# Chapter chunks are long (a median of 14,000 characters, the executive summary
# with the authors), and fetching them ignores the topic. So they only answer
# questions about the chapters as such: lists of them, built from their titles,
# or numbered chapters of a named assessment. A topic that merely mentions
# chapters ("which chapters discuss pollinators?") is an ordinary search.
_LISTS_CHAPTERS = re.compile(
    r"\b(?:list|name|show|give)\b.*\bchapters?\b"
    r"|\bwhat\s+(?:are|were)\s+(?:all\s+)?(?:the\s+)?(?:\w+\s+)?chapters?\b"
    r"|\b(?:what|which|how\s+many)\s+chapters\b"
    r"|\bnumber\s+of\s+chapters\b"
    r"|\bchapter\s+(?:titles|names|headings)\b"
    r"|\b(?:titles|names|headings)\s+of\s+(?:all\s+)?(?:the\s+)?chapters\b",
    re.IGNORECASE,
)
# "On" is not a topic in "the assessment (report) on pollinators".
_CHAPTER_TOPIC = re.compile(
    r"(?<!assessment )(?<!assessments )(?<!report )(?<!reports )\bon\b"
    r"|\b(?:about|regarding|concerning|discuss\w*|cover\w*|contain\w*|address\w*"
    r"|mention\w*|deal\w*|say\w*|finding\w*|relat\w+|focus\w*)\b",
    re.IGNORECASE,
)
_CHAPTER_NUMBERS = re.compile(
    r"\bchapters?\s+(\d+(?:\.\d+)?(?:(?:\s*,\s*|\s*&\s*|\s+and\s+)\d+(?:\.\d+)?)*)",
    re.IGNORECASE,
)


def _chapter_numbers(question: str) -> list[str]:
    """The chapters a question numbers: "chapters 2.1 and 3" -> ["2", "3"].
    Only whole chapters have chunks, so 2.1 means chapter 2."""
    return [number.split(".")[0]
            for match in _CHAPTER_NUMBERS.finditer(question)
            for number in re.findall(r"\d+(?:\.\d+)?", match.group(1))]


def _is_chapter_question(question: str) -> bool:
    """Whether chapter chunks answer it (see above). A number means little
    without an assessment, as every assessment has a chapter 1."""
    if _chapter_numbers(question):
        return bool(named_assessments(question, _get_assessments()))
    return bool(_LISTS_CHAPTERS.search(question)
                and not _CHAPTER_TOPIC.search(question))


def _keep_numbered_chapters(results, question: str):
    """Only the chunks of the chapters the question numbers (a long chapter
    has several). All of them if it numbers none."""
    numbers = _chapter_numbers(question)
    if not numbers:
        return results
    return select_results(results, [
        i for i, m in enumerate(results["metadatas"][0])
        if _chapter_key(m.get("identifier", "")).split("-")[0] in numbers
    ])


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------

_IDENTIFIER_RE = re.compile(r"^([A-Za-z]+)\s*(\d+)")


def _identifier_sort_key(identifier: str):
    m = _IDENTIFIER_RE.match(identifier or "")
    if m:
        return (m.group(1).upper(), int(m.group(2)))
    return (identifier or "", 0)


def _gap_sort_key(m: dict):
    """Knowledge gaps as IBOK lists them: newest assessment first, then by
    the gap's number (GA119-2 before GA119-10)."""
    year = int(m["date"]) if str(m.get("date", "")).isdigit() else 0
    number = re.search(r"(\d+)$", m.get("identifier", ""))
    return (-year, m.get("assessment", ""), int(number.group(1)) if number else 0)


def _guidance_sort_key(m: dict):
    """As printed: guidance points 1, 2 ..., then Platform guidance points 1, 2 ...
    (SCM16-GP1, SCM16-PGP1)."""
    identifier = m.get("identifier", "")
    number = re.search(r"(\d+)$", identifier)
    return (m.get("assessment", ""), "PGP" in identifier, int(number.group(1)) if number else 0)


def _reorder_by_identifier(results):
    """Sort by (assessment, identifier) so assessments are not interleaved;
    knowledge gaps by _gap_sort_key, guidance points by _guidance_sort_key."""
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]
    ids = results["ids"][0]

    order = sorted(
        range(len(docs)),
        key=lambda i: (
            _gap_sort_key(metas[i]) if metas[i].get("chunk_type") == "kg" else
            _guidance_sort_key(metas[i]) if metas[i].get("chunk_type") == "guidance" else
            (metas[i].get("assessment", ""),
             _identifier_sort_key(metas[i].get("identifier", "")))
        ),
    )

    results["documents"][0] = [docs[i] for i in order]
    results["metadatas"][0] = [metas[i] for i in order]
    results["distances"][0] = [dists[i] for i in order]
    results["ids"][0] = [ids[i] for i in order]
    return results


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def format_chunk(document: str, m: dict) -> str:
    """One chunk as the prompt shows it: a line of its metadata, then text."""
    # Drop only the document-level preamble lines, keep the rest
    # (Heading / Chapter / Subchapter / Country / Roles ...).
    lines = document.splitlines()
    keep = [
        ln for ln in lines
        if not ln.startswith("Document:")
        and not ln.startswith("Date:")
    ]
    body = "\n".join(keep).strip()

    prefix_parts = []
    if m.get("identifier"):
        prefix_parts.append(f"id={m['identifier']}")
    if m.get("chunk_type"):
        prefix_parts.append(f"type={m['chunk_type']}")
    if m.get("qualifier"):
        prefix_parts.append(f"qualifier={m['qualifier']}")
    if m.get("category"):
        prefix_parts.append(f"category={m['category']}")
    if m.get("assessment"):
        prefix_parts.append(f"assessment={m['assessment']}")
    country = _country_text(m)
    if country:
        prefix_parts.append(f"country={country}")
    if m.get("paragraph"):
        prefix_parts.append(f"part={m['paragraph']}")

    return " ".join(prefix_parts) + "\n" + body


def _build_context(results, max_chars: int = TTL_MAX_CONTEXT_CHARS) -> tuple[str, int]:
    """Return (context text, number of chunks included).

    Chunks are added in order until `max_chars` would be exceeded; the first
    chunk is always included. The caller reports any truncation.
    """
    parts: list[str] = []
    used = 0
    separator = "\n\n---\n\n"

    for i, document in enumerate(results["documents"][0]):
        part = f"[{i + 1}] " + format_chunk(document, results["metadatas"][0][i])

        if parts and used + len(separator) + len(part) > max_chars:
            break
        parts.append(part)
        used += len(separator) + len(part)

    return separator.join(parts), len(parts)


def _build_task(
    question: str,
    chunk_type: str | None,
    country_names: set[str],
) -> str:
    if chunk_type == "key":
        return (
            "The user is asking for the KEY MESSAGES of an IPBES assessment.\n"
            "Every retrieved chunk below is a KeyMessage.\n"
            "\n"
            "List ALL retrieved KeyMessages, in the order given, numbered.\n"
            "For each one output:\n"
            "  - identifier (e.g. A1, B3)\n"
            "  - qualifier (well established / established but incomplete / "
            "unresolved) if present\n"
            "  - the key message text\n"
            "\n"
            "CRITICAL:\n"
            "- Do NOT answer any question that appears inside a key message.\n"
            "- Do NOT invent a heading or rephrase into your own question.\n"
            "- Do NOT summarise; reproduce each key message faithfully.\n"
        )

    if chunk_type == "chapter":
        return (
            "The user is asking about specific CHAPTERS of an IPBES assessment.\n"
            "Every retrieved chunk below is one of those chapters: its title, "
            "authors and executive summary.\n"
            "\n"
            "Give each chapter's number and title, then answer the question "
            "using only these chunks. If the answer is not present, say "
            "'I cannot determine that from the supplied documents.'\n"
        )

    if chunk_type == "guidance":
        return (
            "The user is asking about the GUIDANCE POINTS of an IPBES assessment.\n"
            "Every retrieved chunk below is a guidance point, with its label as the "
            "heading and its section as the Category.\n"
            "\n"
            "If the question asks about one section (such as guidance to the Platform), "
            "cover every point of that section and no other; otherwise cover every point, "
            "grouped by section. If it asks about one point or topic, answer that, "
            "using the points that concern it.\n"
            "Keep the order given. Give each point's label, then its text word for word.\n"
            "\n"
            "CRITICAL:\n"
            "- Do NOT summarise, shorten or rephrase a point.\n"
            "- Keep its examples, lists and section references in braces as printed.\n"
        )

    if chunk_type == "person" and country_names:
        names = ", ".join(sorted(country_names))
        return (
            f"The user is asking about experts from: {names}.\n"
            f"Every retrieved chunk is a Person selected because one of "
            f"their countries (the country= field) is one of those names. "
            f"The Country line in the text may spell it differently "
            f"(e.g. 'Italia') or list other countries too.\n"
            "\n"
            "List ALL retrieved persons by their full name (the heading).\n"
            "For each, also give the country and the role(s) mentioned in "
            "the body, if any.\n"
            "\n"
            "CRITICAL:\n"
            "- List every retrieved person: do not drop anyone because of "
            "how their country is spelled or because they have several.\n"
            "- Do not invent names, countries, or roles.\n"
        )

    if chunk_type == "person":
        return (
            "The user is asking about experts.\n"
            "Each retrieved chunk is a Person. List the persons and the "
            "country and roles mentioned in the body.\n"
        )

    if chunk_type:
        return (
            f"Answer the user's question using ONLY the retrieved "
            f"{chunk_type} chunks below.\n"
            "If the answer is not present, say "
            "'I cannot determine that from the supplied documents.'"
        )

    return (
        "Answer the user's question using ONLY the retrieved chunks below.\n"
        "Say which assessment (the assessment= field) and section (the id= "
        "field) each point comes from, and note where assessments differ or "
        "one says nothing.\n"
        "If the answer is not present, say "
        "'I cannot determine that from the supplied documents.'"
    )


def _select_gaps(question: str, results) -> list[int]:
    """Positions of the retrieved knowledge gaps that answer the question.
    The model only picks identifiers; on any failure, all gaps are kept."""
    metadatas = results["metadatas"][0]
    lines = "\n".join(
        f"{m.get('identifier')} | {m.get('assessment')} | "
        f"{m.get('category') or '-'} | "
        f"{' '.join(document.split(chr(10) * 2, 1)[-1].split())}"
        for document, m in zip(results["documents"][0], metadatas)
    )
    prompt = f"""Question: {question}

Knowledge gaps (identifier | assessment | category | description):
{lines}

Which of these knowledge gaps answer the question? Reply with JSON only,
in one of these forms:
- all of them (the question asks for all knowledge gaps): {{"all": true}}
- all those of some assessments: {{"assessments": ["<assessment>", ...]}}
- otherwise the gaps that answer it: {{"ids": ["<identifier>", ...]}}"""
    try:
        reply = chat(model=LLM_MODEL,
                     messages=[{"role": "user", "content": prompt}])
        choice = json.loads(re.search(r"\{.*\}", reply, re.S).group(0))
        if choice.get("all"):
            return list(range(len(metadatas)))
        if choice.get("assessments"):
            codes = {c.upper() for c in choice["assessments"]}
            chosen = [i for i, m in enumerate(metadatas)
                      if str(m.get("assessment", "")).upper() in codes]
        else:
            wanted = set(choice.get("ids", []))
            chosen = [i for i, m in enumerate(metadatas)
                      if m.get("identifier") in wanted]
        return chosen or list(range(len(metadatas)))
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Knowledge-gap selection failed ({exc}); listing all.")
        return list(range(len(metadatas)))


def _short_title(title: str) -> str:
    """An assessment title without "The" and the Platform's full name."""
    title = re.sub(r"^The ", "", title)
    title = re.sub(r" of the Intergovernmental Science-Policy Platform on "
                   r"Biodiversity and Ecosystem Services", "", title)
    return title[:1].upper() + title[1:]


def _cell(text: str) -> str:
    """Text for a markdown table cell."""
    return re.sub(r"\s+", " ", text).replace("|", "\\|").strip()


def _reference_tables(results) -> str:
    """The retrieved references, a heading per assessment (newest first),
    then # | Section | DOI | Zotero. Built from the data, so no DOI can be
    invented; the TTL data has no titles or authors for references."""
    documents, metadatas = results["documents"][0], results["metadatas"][0]

    def section(i: int) -> str:
        m = metadatas[i]
        return (m.get("subdivision") or m.get("division") or "–").split(" | ")[0]

    # Newest assessment first; within one, sections in order of relevance
    # (the first appearance of each in the results, which are by rank).
    first_seen = {}
    for i in range(len(documents)):
        first_seen.setdefault(section(i), i)
    order = sorted(range(len(documents)), key=lambda i: (
        -int(metadatas[i]["date"]) if str(metadatas[i].get("date", "")).isdigit() else 0,
        metadatas[i].get("assessment", ""),
        first_seen[section(i)], i,
    ))
    groups: dict[str, list[int]] = {}
    for i in order:
        groups.setdefault(metadatas[i].get("assessment", "?"), []).append(i)

    parts = [f"{len(documents)} references cited in the sections closest to the "
             f"question. The assessment data gives each reference's DOI and "
             f"Zotero link, not its title or authors."]
    for code, positions in groups.items():
        first = metadatas[positions[0]]
        count = f"{len(positions)} reference{'s' if len(positions) != 1 else ''}"
        parts.append(f"\n### {first.get('date', '')} – {code}: "
                     f"{_short_title(first.get('title', ''))} ({count})\n")
        parts.append("| # | Section | DOI | Zotero |")
        parts.append("|---|---|---|---|")
        for n, i in enumerate(positions, 1):
            text = documents[i]
            doi = re.search(r"^DOI: (\S+)", text, re.M)
            zotero = re.search(r"^Zotero: (\S+)", text, re.M)
            parts.append(
                f"| {n} | {_cell(section(i))} | "
                + (f"[{doi.group(1)}](https://doi.org/{doi.group(1)})" if doi else "–")
                + " | " + (f"[link]({zotero.group(1)})" if zotero else "–") + " |"
            )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Experts as a table
# ---------------------------------------------------------------------------

ROLE_ORDER = ["Co-chair", "Coordinating Lead Author", "Lead Author",
              "Review Editor", "Fellow", "Contributing Author"]
# "- Lead Author in GA119-ch2.1": a role and where it is held. The files
# write the place differently: "GA119-ch2.1", "SCM16-chch8", "BBA26 Chapter
# 3", "SUA22-SPM", or just "TCA24" for co-chairs.
_ROLE_LINE = re.compile(
    r"^- (.+?)\s+in\s+([A-Z]+\d+\S*(?:\s+Chapter\s+\S+)?)\s*$", re.MULTILINE
)
_ROLES = {role.casefold(): role for role in ROLE_ORDER}
MAX_EXPERT_ROWS = 500


def _chapter_key(text: str) -> str:
    """A chapter number in one form: "GA119-ch2.1", "2-1" -> "2-1";
    "SCM16-chch01", "BBA26 Chapter 1", "01" -> "1"; none ("TCA24") -> ""."""
    text = re.sub(r"^[A-Z]+\d+", "", text.strip())     # the report code
    return "-".join(str(int(n)) for n in re.findall(r"\d+", text))


def _chapter_titles() -> dict[tuple[str, str], str]:
    """(assessment, chapter key) -> "02 Title" from the chapter chunks."""
    if "chapter_titles" not in _STATE:
        got = _get_collection().get(where={"chunk_type": "chapter"},
                                    include=["documents", "metadatas"])
        titles = {}
        for document, m in zip(got["documents"], got["metadatas"]):
            heading = re.search(r"^Heading: (.+)$", document, re.MULTILINE)
            titles[(m.get("assessment", ""), _chapter_key(m.get("identifier", "")))] = (
                heading.group(1).strip() if heading else m.get("identifier", ""))
        _STATE["chapter_titles"] = titles
    return _STATE["chapter_titles"]


def _expert_rows(documents, metadatas) -> list[dict]:
    """One row per expert and role: assessment, name, country, role, chapter."""
    titles = _chapter_titles()
    rows = []
    for document, m in zip(documents, metadatas):
        name = re.search(r"^Heading: (.+)$", document, re.MULTILINE)
        base = {
            "assessment": m.get("assessment", ""), "date": m.get("date", ""),
            "title": m.get("title", ""),
            "name": name.group(1).strip() if name else m.get("eId", ""),
            "country": m.get("country_names") or m.get("country_raw") or "–",
        }
        roles = _ROLE_LINE.findall(document)
        for role, code in roles or [("–", "")]:
            role = re.sub(r"\s+", " ", role).strip()
            role = _ROLES.get(role.casefold(), role)    # "Lead author" -> "Lead Author"
            key = _chapter_key(code)
            rows.append({**base, "role": role, "chapter_key": key,
                         "chapter": titles.get((base["assessment"], key)) or key or "–"})
    return rows


def _select_experts(question: str, assessments: list[str]) -> dict:
    """How to answer an expert question: {"format": "narrative"}, or a table
    filtered by assessments, roles, chapters and names (each optional). The
    model only reads the question; it never lists experts itself."""
    chapters = "\n".join(f"{a} chapter {k}: {t}"
                         for (a, k), t in sorted(_chapter_titles().items())
                         if a in assessments)
    prompt = f"""Question: {question}

Assessments: {", ".join(assessments)}
Roles: {", ".join(ROLE_ORDER)}
Chapters:
{chapters}

The answer lists IPBES experts as a table (name, country, role, chapter),
unless the question needs a narrative (e.g. it asks about one person's
work or background, or to explain or compare). Reply with JSON only:
{{"format": "narrative"}} or
{{"format": "table", "assessments": [...], "roles": [...], "chapters": [...], "names": [...]}}
where each list narrows the table and is left out (or empty) when the
question does not restrict it. Chapters are given as "<assessment> <chapter>",
e.g. "VA 4"."""
    try:
        reply = chat(model=LLM_MODEL, messages=[{"role": "user", "content": prompt}])
        return json.loads(re.search(r"\{.*\}", reply, re.S).group(0))
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Expert question format failed ({exc}); using a table.")
        return {"format": "table"}


def _expert_table(question: str, results, country_names, choice: dict) -> str:
    """The experts the choice selects, from the index itself (not only the
    retrieved ones, so lists are complete), as a table per assessment."""
    retrieved = sorted({m.get("assessment", "") for m in results["metadatas"][0]})
    wanted = {a.upper() for a in choice.get("assessments") or []}
    assessments = [a for a in retrieved if not wanted or a.upper() in wanted] or retrieved
    codes = _country_codes(country_names)
    documents, metadatas = [], []
    for assessment in assessments:
        got = _get_collection().get(where=_build_where("person", codes, assessment),
                                    include=["documents", "metadatas"])
        documents += got["documents"]
        metadatas += got["metadatas"]

    roles = {r.casefold() for r in choice.get("roles") or []}
    chapters = {(c.split()[0].upper(), _chapter_key(c.split(maxsplit=1)[-1]))
                for c in choice.get("chapters") or [] if c.split()}
    names = [n.casefold() for n in choice.get("names") or []]
    rows = [
        r for r in _expert_rows(documents, metadatas)
        if (not roles or r["role"].casefold() in roles)
        and (not chapters or (r["assessment"], r["chapter_key"]) in chapters)
        and (not names or any(n in r["name"].casefold() for n in names))
    ]
    rank = {role: i for i, role in enumerate(ROLE_ORDER)}
    rows.sort(key=lambda r: (
        -int(r["date"]) if str(r["date"]).isdigit() else 0, r["assessment"],
        rank.get(r["role"], len(ROLE_ORDER)),
        [int(n) for n in r["chapter_key"].split("-") if n], r["name"],
    ))
    if not rows:
        return "No experts in the assessment data match the question."

    shown = rows[:MAX_EXPERT_ROWS]
    people = len({(r["assessment"], r["name"]) for r in rows})
    parts = [f"{people} experts ({len(rows)} roles):" if len(rows) == len(shown) else
             f"{people} experts ({len(rows)} roles); the first {len(shown)} roles "
             f"are listed. Name an assessment, role, chapter or country to narrow "
             f"the list."]
    for assessment in dict.fromkeys(r["assessment"] for r in shown):
        group = [r for r in shown if r["assessment"] == assessment]
        first = group[0]
        parts.append(f"\n### {first['date']} – {assessment}: "
                     f"{_short_title(first['title'])}\n")
        parts.append("| # | Name | Country | Role | Chapter |")
        parts.append("|---|---|---|---|---|")
        parts += [f"| {n} | {_cell(r['name'])} | {_cell(r['country'])} | "
                  f"{_cell(r['role'])} | {_cell(r['chapter'])} |"
                  for n, r in enumerate(group, 1)]
    return "\n".join(parts)


def _gap_tables(results, chosen: list[int]) -> str:
    """The chosen knowledge gaps as IBOK lists them: a heading per
    assessment (year, title, count), then # | Identifier | Category |
    Description, numbered within each assessment."""
    documents, metadatas = results["documents"][0], results["metadatas"][0]
    groups: dict[str, list[int]] = {}
    for i in chosen:                    # results are already in IBOK order
        groups.setdefault(metadatas[i].get("assessment", "?"), []).append(i)


    total = len(documents)
    assessments = f"{len(groups)} assessment{'s' if len(groups) != 1 else ''}"
    intro = (f"{len(chosen)} knowledge gaps in {assessments}:"
             if len(chosen) == total else
             f"{len(chosen)} of the {total} knowledge gaps in the assessments "
             f"relate to the question:")
    parts = [intro]
    for code, positions in groups.items():
        first = metadatas[positions[0]]
        count = f"{len(positions)} gap{'s' if len(positions) != 1 else ''}"
        parts.append(f"\n### {first.get('date', '')} – {code}: "
                     f"{_short_title(first.get('title', ''))} ({count})\n")
        parts.append("| # | Identifier | Category | Description |")
        parts.append("|---|---|---|---|")
        for n, i in enumerate(positions, 1):
            m = metadatas[i]
            description = documents[i].split("\n\n", 1)[-1]
            parts.append(f"| {n} | {m.get('identifier', '')} | "
                         f"{_cell(m.get('category') or '–')} | {_cell(description)} |")
    return "\n".join(parts)


def _chapter_tables(results) -> str:
    """The chapters, a heading per assessment (newest first), then their titles
    in order. Built from the data, so the list is complete, however long the
    chapters are."""
    documents, metadatas = results["documents"][0], results["metadatas"][0]
    groups: dict[str, list[int]] = {}
    for i, m in enumerate(metadatas):
        groups.setdefault(m.get("assessment", "?"), []).append(i)

    def year(code: str) -> int:
        date = metadatas[groups[code][0]].get("date", "")
        return int(date) if str(date).isdigit() else 0

    def number(i: int) -> list[int]:
        key = _chapter_key(metadatas[i].get("identifier", ""))
        return [int(n) for n in key.split("-")] if key else []

    def title(i: int) -> str:
        heading = re.search(r"^Heading: (.+)$", documents[i], re.MULTILINE)
        return heading.group(1).strip() if heading else metadatas[i].get("identifier", "")

    parts = []
    for code in sorted(groups, key=lambda c: (-year(c), c)):
        # A long chapter has several chunks, all with its title.
        titles = list(dict.fromkeys(title(i) for i in sorted(groups[code], key=number)))
        first = metadatas[groups[code][0]]
        parts.append(f"\n### {first.get('date', '')} – {code}: "
                     f"{_short_title(first.get('title', ''))} ({len(titles)} chapters)\n")
        parts += [f"- {t}" for t in titles]
    return "\n".join(parts)


def _table_answer(question: str, results, chunk_type: str | None,
                  country_names: set[str] | None) -> str | None:
    """An answer built from the data rather than written by the model, for the
    question types that have one. It covers all the retrieved chunks."""
    if chunk_type == "person":
        assessments = sorted({m.get("assessment", "") for m in results["metadatas"][0]})
        choice = _select_experts(question, assessments)
        if choice.get("format") != "narrative":
            return _expert_table(question, results, country_names, choice)
        return None     # a narrative answer: written by the model
    if chunk_type == "ref":
        return _reference_tables(results)
    if chunk_type == "kg":
        # Structured data: the tables are built here, exactly as stored, so
        # counts, years and descriptions cannot be miscopied. The model only
        # chooses which gaps answer the question.
        return _gap_tables(results, _select_gaps(question, results))
    if chunk_type == "chapter" and not _chapter_numbers(question):
        return _chapter_tables(results)
    return None


def generate_answer(
    question: str,
    results,
    chunk_type: str | None = None,
    country_names: set[str] | None = None,
    answer_stream=None,
) -> tuple[str, int]:
    """(the answer, the number of retrieved chunks it is based on)."""
    table = _table_answer(question, results, chunk_type, country_names)
    if table is not None:
        if answer_stream is not None:
            answer_stream.put(table)
        return table, len(results["documents"][0])

    # Thesaurus re-ranking happens in retrieve(), within each assessment.
    context, used = _build_context(results)
    total = len(results["documents"][0])
    truncation_note = ""
    if used < total:
        logger.warning(f"Context capped at {used} of {total} retrieved chunks "
                       f"(TTL_MAX_CONTEXT_CHARS={TTL_MAX_CONTEXT_CHARS}).")
        truncation_note = (
            f"\nNOTE: the context limit was reached, so only the first {used} "
            f"of {total} retrieved chunks are shown above. Do not claim the "
            f"list is complete.\n"
        )
    task = _build_task(question, chunk_type, country_names or set())

    # -------- Thesaurus glossary + primary definitions --------
    glossary = ""
    thesaurus_primaries = ""
    th = _get_thesaurus()
    if th is not None and not chunk_type:
        try:
            chunk_texts = list(results["documents"][0])
            glossary = th.build_glossary(question, chunk_texts)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Glossary build failed: {e}")
            glossary = ""

        # If the question explicitly names thesaurus concepts, surface
        # their full definitions as an authoritative context block. This
        # matters when the assessment corpus doesn't define the concept
        # itself (e.g. LDR assumes 'NCP' is known to the reader).
        try:
            thesaurus_primaries = th.definitions_block(question)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Thesaurus primary block failed: {e}")

    glossary_block = f"\n{glossary}\n" if glossary else ""
    primary_block = f"\n{thesaurus_primaries}\n" if thesaurus_primaries else ""

    order_note = (" (sorted by identifier)" if chunk_type else
                  " (taken from each assessment in turn, best match first)")

    prompt = f"""
You are answering questions about an IPBES assessment report, represented
as RDF/Turtle using the IPBES ontology.

{task}

Preserve any qualifier (well established / established but incomplete /
unresolved) verbatim. Do not invent facts, dates, names, numbers, or
decisions.

User question:
{question}

Retrieved chunks{order_note}:
{context}
{truncation_note}{primary_block}{glossary_block}"""

    answer = chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer only from the supplied IPBES ontology context. "
                    "Preserve evidence qualifiers. Follow the task "
                    "instructions exactly, including for list questions. "
                    "If a section titled 'Authoritative IPBES definitions' "
                    "is present, treat it as the primary source for any "
                    "concept it defines, and cite that definition rather "
                    "than inferring one from the retrieved chunks. If the "
                    "retrieved chunks do not address the question, say so "
                    "explicitly rather than substituting an unrelated "
                    "topic."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        answer_stream=answer_stream,
    )
    return answer, used

# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

# ---------- retrieval (async) ----------
async def retrieve_cached(
    question: str,
    k: int = 5,
    chunk_type: str | None = None,
    country_names: set[str] | None = None,
    per_assessment: bool = False,
):
    """Cached Chroma retrieval. Only the search text is cleaned of
    corpus-generic words and expanded with the thesaurus."""
    import anyio

    norm_countries = sorted(country_names) if country_names else None

    # --- Search text (only affects what we send to Chroma) -------------
    th = _get_thesaurus()
    search = strip_corpus_words(question)
    if th is not None:
        try:
            search = th.expand_query(search)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Query expansion failed: {e}")

    # --- Cache key uses the ORIGINAL question so caches stay stable ----
    # (otherwise a change to the thesaurus would invalidate every cache
    # entry, and identical user questions would land in different buckets)
    key = make_key(
        CACHE_VERSION,
        PIPELINE_ID,
        "retrieve",
        RETRIEVAL_VERSION,
        EMBED_MODEL,
        COLLECTION_NAME,
        _index_stamp(),            # a re-index invalidates cached retrievals
        question.strip(),
        k,
        chunk_type,
        norm_countries,
        per_assessment,
    )

    hit = await cache.get(key)
    if hit is not None:
        logger.debug(f"ttl retrieve HIT q={question[:50]!r}")
        return hit

    result = await anyio.to_thread.run_sync(
        lambda: retrieve(
            question,
            k=k,
            chunk_type=chunk_type,
            country_names=country_names,
            per_assessment=per_assessment,
            search_text=search,
        )
    )
    # Never cache an empty result: it may just mean the index was missing,
    # incomplete or mid-rebuild, and it would stick for the whole TTL.
    if result["documents"][0]:
        await cache.set(key, result, ttl=3600)
    logger.debug(f"ttl retrieve MISS q={question[:50]!r}")
    return result

async def generate_answer_cached(
    question: str,
    results,
    chunk_type: str | None = None,
    country_names: set[str] | None = None,
    answer_stream=None,
) -> dict:
    """Cache the LLM answer using the retrieved context as part of the key."""
    import anyio

    context, used = _build_context(results)
    total = len(results["documents"][0])

    # Add the glossary and definitions to the key so thesaurus updates
    # (including src/enrichment.ttl) invalidate the cache.
    th = _get_thesaurus()
    glossary_for_key = ""
    if th is not None and not chunk_type:
        try:
            glossary_for_key = (
                th.build_glossary(question, list(results["documents"][0]))
                + th.definitions_block(question)
            )
        except Exception:  # noqa: BLE001
            glossary_for_key = ""

    ctx_hash = make_key("ctx", context + "\n" + glossary_for_key)
    key = make_key(
        CACHE_VERSION,
        PIPELINE_ID,
        "answer",
        PROMPT_VERSION,
        LLM_MODEL,
        NUM_CTX,
        question.strip(),
        chunk_type,
        sorted(country_names) if country_names else None,
        ctx_hash,
    )

    hit = await cache.get(key)
    if hit is not None:
        logger.debug(f"ttl answer HIT q={question[:50]!r}")
        return {**hit, "_cached": True}

    answer, used = await anyio.to_thread.run_sync(
        lambda: generate_answer(
            question,
            results,
            chunk_type=chunk_type,
            country_names=country_names,
            answer_stream=answer_stream,
        )
    )

    payload = {
        "answer": answer,
        "context_chunks": used,
        "context_truncated": used < total,
        "retrieved": [
            {
                "identifier": m.get("identifier"),
                "chunk_type": m.get("chunk_type"),
                "assessment": m.get("assessment"),
                "country": _country_text(m),
                "eId": m.get("eId"),
                "distance": results["distances"][0][i],
            }
            for i, m in enumerate(results["metadatas"][0])
        ],
        "_cached": False,
    }
    await cache.set(key, payload, ttl=6 * 60 * 60)
    logger.debug(f"ttl answer MISS q={question[:50]!r}")
    return payload

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def async_main():
    print(f"LLM: {LLM_MODEL}")
    print(f"Embedding: {EMBED_MODEL}")
    print()

    # Pre-load the thesaurus so the first user query isn't slowed by it.
    th = _get_thesaurus()
    if th is not None:
        print(f"Thesaurus: loaded ({len(th._lexicon)} labels)")  # noqa: SLF001
    else:
        print("Thesaurus: not available (expansion disabled)")

    question = input("Question: ").strip()
    if not question:
        return

    plan = plan_query(question)
    chunk_type, country_names = plan["chunk_type"], plan["country_names"]
    if chunk_type:
        print(f"(Filtering to chunk_type='{chunk_type}')")
    if country_names:
        print(f"(Filtering to countries: {sorted(country_names)})")
    print("(Retrieving per assessment)")
    print()

    results = await retrieve_cached(
        question,
        k=plan["k"],
        chunk_type=chunk_type,
        country_names=country_names or None,
        per_assessment=plan["per_assessment"],
    )

    if not results["documents"][0]:
        if country_names:
            print(f"No results found for countries {sorted(country_names)}.")
        else:
            print("No results found.")
        return

    if chunk_type:
        results = _reorder_by_identifier(results)

    payload = await generate_answer_cached(
        question,
        results,
        chunk_type=chunk_type,
        country_names=country_names,
    )

    if payload.get("_cached"):
        print("(cache hit)")
    if payload.get("context_truncated"):
        print(f"(Only the first {payload['context_chunks']} of "
              f"{len(results['documents'][0])} retrieved chunks fit in the "
              f"prompt; raise RAG_MAX_CONTEXT_CHARS / OLLAMA_NUM_CTX to include more.)")

    print("=" * 80)
    print("ANSWER")
    print("=" * 80)
    print(payload["answer"])

    print()
    print("=" * 80)
    print("RETRIEVED TTL SOURCES")
    print("=" * 80)

    for i, m in enumerate(results["metadatas"][0]):
        d = results["distances"][0][i]
        print(
            f"{i + 1:>2}. "
            f"{m.get('identifier', ''):<5} "
            f"{m.get('chunk_type', '?'):<8} "
            f"assessment={m.get('assessment', '?'):<8} "
            f"country={m.get('country', ''):<25} "
            f"eId={m.get('eId', '?'):<25} "
            f"distance={d:.4f}"
        )


def main():
    import asyncio
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
