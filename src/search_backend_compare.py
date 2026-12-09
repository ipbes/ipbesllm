"""Compare retrieval from Chroma and from Azure AI Search, question by question.

    PYTHONPATH=src python src/search_backend_compare.py
    PYTHONPATH=src python src/search_backend_compare.py --questions mine.txt --csv out.csv

Runs each question through the real pipelines (TTL, XML, PDF) with both
backends and the same question vector, and reports whether the same passages
come back in the same order, and the time taken. No answers are generated;
only the question embeddings call Azure OpenAI. Without --questions, the
sample questions in README.md are used (a file has one question per line).
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

import assessment_catalogue
import combined_rag
import pdf_rag
import rag_utils
import ttl_rag
import xml_rag
from settings import PROJECT_ROOT


def sample_questions() -> list[str]:
    text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    part = text.split("### Sample questions", 1)[1].split("\n## ", 1)[0]
    return [re.sub(r"\s+\([^()]*\)$", "", m).strip() for m in re.findall(r"^- (.+)$", part, re.M)]


def use(backend: str) -> None:
    rag_utils.set_search_backend(backend)
    for module in (ttl_rag, pdf_rag):
        module._STATE.update(stamp=None, collection=None, assessments=None)
    assessment_catalogue.uploaded_session_numbers.cache_clear()


def run(question: str, backend: str) -> dict:
    """search name -> (ids, texts, seconds)."""
    use(backend)
    q = xml_rag.resolve_relative_sessions(question)
    plan = ttl_rag.plan_query(q, 3)
    searches = {
        "ttl": lambda: ttl_rag.retrieve(
            q, k=plan["k"], chunk_type=plan["chunk_type"],
            country_names=plan["country_names"] or None, per_assessment=True),
        "xml": lambda: xml_rag.retrieve(q, combined_rag.XML_K),
        "pdf": lambda: pdf_rag.retrieve(q, k=3),
    }
    out = {}
    for name, search in searches.items():
        started = time.perf_counter()
        r = search()
        out[name] = (r["ids"][0], r["documents"][0], time.perf_counter() - started)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--questions", type=Path)
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args(argv)
    questions = ([line.strip() for line in args.questions.read_text(encoding="utf-8").splitlines()
                  if line.strip()] if args.questions else sample_questions())
    for backend in ("chroma", "azure"):           # load both before timing
        run(questions[0], backend)

    rows = []
    for question in questions:
        run(question, "chroma")                   # embed the question before timing
        a, b = run(question, "chroma"), run(question, "azure")
        for name in a:
            (ids_a, docs_a, t_a), (ids_b, docs_b, t_b) = a[name], b[name]
            shared = (len(set(ids_a) & set(ids_b)) / len(set(ids_a) | set(ids_b))
                      if ids_a or ids_b else 1.0)
            texts = dict(zip(ids_a, docs_a))
            differs = sum(1 for i, d in zip(ids_b, docs_b) if i in texts and texts[i] != d)
            rows.append([question, name, len(ids_a), len(ids_b), round(shared, 4), ids_a == ids_b,
                         ids_a[:10] == ids_b[:10], differs, round(t_a, 2), round(t_b, 2)])

    for name in ("ttl", "xml", "pdf"):
        r = [x for x in rows if x[1] == name]
        middle = len(r) // 2
        print(f"{name}: {len(r)} questions | identical {sum(x[5] for x in r)} | "
              f"same first 10 {sum(x[6] for x in r)} | "
              f"passages shared {100 * sum(x[4] for x in r) / len(r):.1f}% | "
              f"texts that differ {sum(x[7] for x in r)} | median seconds: "
              f"Chroma {sorted(x[8] for x in r)[middle]}, Azure {sorted(x[9] for x in r)[middle]}")
    for x in rows:
        if x[4] < 1:
            print(f"  {x[1]} {100 * x[4]:.0f}% shared: {x[0][:90]}")
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["question", "search", "chroma", "azure", "shared", "identical",
                        "same_first_10", "texts_differ", "chroma_s", "azure_s"])
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
