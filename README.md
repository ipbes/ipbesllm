# IBOK Chat: IPBES document RAG

A Retrieval-Augmented Generation (RAG) application for exploring and comparing IPBES documents, and the code behind **IBOK Chat**, its Streamlit chat app.

It is a tool and is not meant to replace reading the PDF files, which remain the source of truth for quotes, page numbers and provenance. It builds on the work of converting the assessments and Plenary reports into machine-readable formats with mapped semantic relations.

The project is an evaluation platform for comparing and improving retrieval and answer generation across PDF, XML and RDF/TTL representations of IPBES knowledge. 

## Contents

- [Overview](#overview)
- [Project structure](#project-structure)
- [Quick start](#quick-start)
- [Running the app](#running-the-app)
- [How questions are answered](#how-questions-are-answered)
- [Pipelines](#pipelines)
- [Rebuilding the collections](#rebuilding-the-collections)
- [Answer caching](#answer-caching)
- [Deploying to Streamlit Community Cloud](#deploying-to-streamlit-community-cloud)
- [Evaluation](#evaluation)
- [Development workflow](#development-workflow)
- [Troubleshooting](#troubleshooting)
- [Contributing and colleague testing](#contributing-and-colleague-testing)
- [Current status](#current-status)
- [License and data](#license-and-data)

---

## Overview

### Source formats

| Format | Content | Processing | Chroma collection |
|---|---|---|---|
| **TTL** (RDF/Turtle) | Assessments: the global assessment (GA1); the thematic assessments IAS, LDR, NXS, PPA, SUA, TCA; the methodological assessments BBA, SCM, VA; and the regional assessments for Africa (AFA), the Americas (AMA), Asia and the Pacific (APA) and Europe and Central Asia (ECA). All are converted automatically from the published reports by `pdf_to_ttl.py` (`data/ttl/<A>.ttl`); the earlier manual conversions are kept in `data/ttl_original/` for comparison | Parsed with RDFLib into typed chunks (key messages, chapters, sub-chapters, experts, figures, knowledge gaps …), then embedded | `ttl_documents` |
| **XML** (Akoma Ntoso / LegalDocML) | Plenary session reports IPBES-1 to IPBES-12, with their decisions. All are converted from the Word reports by `docx_to_akn.py` (`data/xml/<year>-<session>.xml`); the files made by hand in Indigo are kept in `data/xml_original/` for comparison | Parsed into structured paragraphs and table rows, then embedded | `xml_documents` |
| **PDF** | Assessment reports (each includes its SPM) of the same assessments as the TTL folder, and Plenary session reports | Text extracted with PyMuPDF, chunked, then embedded | `pdf_documents` |
| **RDF** | IPBES thesaurus and geography | Used for query expansion, definitions and country matching; the thesaurus is also embedded | `ipbes_thesaurus` |

The collections are kept separate, which keeps them comparable for analysis. The app searches the TTL and XML collections together by default, so users do not have to know where an answer is stored (see [How questions are answered](#how-questions-are-answered)).

### Models

The application uses **Azure OpenAI** models, deployed in Microsoft Foundry:

| Role | Model (Azure deployment) | Setting |
|---|---|---|
| Answers | `gpt-5.4` | `AZURE_OPENAI_DEPLOYMENT` |
| Embeddings (documents and questions) | `text-embedding-3-small` | `AZURE_OPENAI_EMBED_DEPLOYMENT` |

Without the Azure settings, the code falls back to local **Ollama** models (`llama3.1:latest` and `nomic-embed-text`) for offline development; see [Optional: Ollama instead of Azure](#optional-ollama-instead-of-azure). The collections must be indexed with the same embedding model that questions are embedded with; see [Switching the embedding model](#switching-the-embedding-model).

### Pipeline

```text
Documents
   │
   ├── TTL ──► RDFLib parser [key messages, chapters, experts …] ──► Chunks ──► Embeddings ──► Chroma ─┐
   │                                                                                                  │
   ├── XML ──► Akoma Ntoso parser [paragraphs, tables, decisions] ──► Chunks ──► Embeddings ──► Chroma ─┼──► Retrieval ──► LLM (Azure OpenAI) ──► Answer + sources
   │                                                                                                  │
   └── PDF ──► Text extraction ──► Chunks ──► Embeddings ──► Chroma ─────────────────────────────────┘
```

The system preserves source provenance. Answers and the app's source list can include:

- source document and, for Plenary reports, the decision a passage is part of
- PDF page
- XML section, subsection, paragraph, eId and XPath
- table title, header and row
- assessment, chapter and identifier (TTL)
- retrieval distance, response time and cache status (developer mode)

The application answers only from retrieved source material. If the context does not establish an answer, the prompts instruct the model to say:

> I cannot determine that from the supplied documents.

---

## Project structure

```text
ipbesllm/
├── .streamlit/config.toml       # Static file serving, light theme
├── .env                         # Local settings and secrets (never committed)
├── chroma/                      # Chroma vector database and index manifests (not in git)
├── config/akn4un_ipbes.toml     # IPBES settings for docx_to_akn.py (metadata, decision symbols, Word styles)
├── config/pdf_to_ttl.toml       # Per-assessment settings for pdf_to_ttl.py (PDF, report code, Zotero group) and the shared experts and chapters lists
├── data/                        # Source documents (not in git; add locally)
│   ├── docx/*.docx              # Plenary reports in Word, e.g. 2024-11.docx, and their translations, e.g. 2024-11_fr.docx (converted by docx_to_akn.py)
│   ├── csv/ipbes_experts.csv    # Nominated experts of every assessment, with an Assessment column (IPBES export), for pdf_to_ttl.py
│   ├── csv/ipbes_chapters.csv   # Chapter codes of each assessment, to check the experts list
│   ├── pdf/*.pdf                # <assessment>_report.pdf (includes the SPM), <year>-<session>.pdf
│   ├── pdf_compare/<A>/         # One folder per assessment, written by pdf_to_ttl.py, ttl_compare.py and conversion_report.py:
│   │   ├── <A>_pdf.ttl          #   the TTL made from the PDF (copied to data/ttl/<A>.ttl)
│   │   ├── <A>.md               #   the report as read from the PDF, with page numbers
│   │   ├── <A>_conversion.md    #   what could not be read or matched, and where the sources disagree, by kind
│   │   ├── <A>_zotero.json      #   the assessment's Zotero library, cached
│   │   ├── <A>_compare.md, .csv #   the manual conversion against the automatic one, and fidelity to the PDF
│   │   ├── <A>_conversion_report.pdf    # the conversion report, for the technical support unit
│   │   └── <A>_conversion_report_pilot.pdf  # the first, hand-written reports (BBA, IAS, NXS, SUA, TCA)
│   ├── rdf/*.rdf                # ipbes-thesaurus.rdf, ipbes-geo.rdf
│   ├── ttl/*.ttl                # The assessments the app indexes: <A>.ttl, converted from the PDFs by pdf_to_ttl.py
│   ├── ttl_original/*.ttl       # The earlier manual conversions (e.g. GA1_v11.ttl), for comparison; not indexed
│   ├── xml/*.xml                # The Plenary reports the app indexes, e.g. 2013-1.xml, converted from Word by docx_to_akn.py
│   ├── xml/<lang>/*.xml         # Their translations (ar, es, fr, ru, zh), e.g. xml/fr/2013-1.xml; not indexed
│   └── xml_original/*.xml       # The reports made by hand in Indigo, for comparison; not indexed
├── dist/ipbes-data.zip          # Data bundle for the deployed app (built by data_bundle.py)
├── docs/ontology/*.ttl          # IPBES report ontology: the structure of the TTL files (used by ttl_audit.py)
├── docs/akn/*.xsd               # Akoma Ntoso 3.0 schema (OASIS), for validating XML
├── feedback/ratings.csv         # Answer ratings, when not stored in Azure
├── history/                     # Chat history, when not stored in Azure
├── tests/comparison_<run>.csv   # Written by pdf_ttl_compare.py, one row per question per assessment/meeting (not in git)
├── src/
│   ├── app.py                   # IBOK Chat (Streamlit)
│   ├── static/*                 # Static assets e.g. images
│   ├── <format>_index.py        # Index PDF/RDF/TTL/XML into Chroma
│   ├── <format>_loader.py       # PDF /TTL/XML text extraction/parsing and chunking
│   ├── <format>_query.py        # Retrieval only, without an answer (pdf, ttl, xml, rdf)
│   ├── <format>_rag.py          # PDF/TTL/XML retrieval and answers
│   ├── combined_rag.py          # One search over TTL and XML, for the app
│   ├── ttl_audit.py             # Check TTL files against the ontology
│   ├── pdf_to_ttl.py            # Converts an assessment report (PDF) to TTL following the ontology
│   ├── conversion_report.py     # PDF report on a conversion
│   ├── clean_person_data.py     # Cleans person and chapter links in the TTL files; run after converting
│   ├── refresh_all.sh           # Converts all 14, refreshes data/ttl, cleans person data, writes the reports
│   ├── glossary_gaps.py         # Lists glossary terms that are not in the IPBES thesaurus
│   ├── ttl_compare.py           # Compares two TTL files of an assessment, and their fidelity to the PDF
│   ├── quote_check.py           # Checks an answer's quotations and DOIs against its sources
│   ├── chunking.py              # Splits oversized TTL chunks
│   ├── rag_utils.py             # Models, embeddings, Chroma client, batching helpers
│   ├── thesaurus_helper.py      # Query expansion, re-ranking and definitions from the thesaurus
│   ├── enrichment.ttl           # Local SKOS additions to the IPBES thesaurus
│   ├── geo.py                   # Country and region lookup (ipbes-geo.rdf)
│   ├── cache.py                 # Answer and retrieval cache (Redis or in-memory)
│   ├── feedback_store.py        # Answer ratings (Azure Blob or a local CSV)
│   ├── history_store.py         # Chat history per user (Azure Blob or local files)
│   ├── data_bundle.py           # Packs chroma/ and the RDF for the deployed app
│   ├── settings.py              # Project paths; loads .env
│   ├── pdf_ttl_compare.py       # Runs a question set through PDF and TTL
│   ├── docx_to_akn.py           # Converts Word Plenary reports to Akoma Ntoso XML (AKN4UN)
│   ├── xml_compare.py           # Compares converted XML with data/xml_original and the schema
│   ├── xml_compare_lang.py      # Compares the translations' structure with the English reports
│   ├── rdf_graph.py             # Thesaurus RAG (hybrid vector + graph)    
│   └── *_test.py, xml_test_chunks.py, xml_test_loader.py, diagnose_chunks.py, ...   # Regression tests  and diagnostics
├── README.md
└── requirements.txt
```

Some files may be added or renamed as the project develops. The important separation is:

| Location | Holds |
|---|---|
| `data/` | Source documents |
| `docs/` | Guidance documents e.g. ontology |
| `src/` | Application and RAG code |
| `chroma/` | Vector database, plus the index manifests the RAG code reads |

---

## Quick start

### 1. Requirements

- macOS, Linux or Windows
- Python 3.11
- Git
- An Azure OpenAI (Microsoft Foundry) resource with deployments of `gpt-5.4` and `text-embedding-3-small`
- Optionally Ollama, to work offline

### 2. Clone the repository

```bash
git clone git@github.com:ipbes/ipbesllm.git
cd ipbesllm
```

### 3. Create a virtual environment

macOS/Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 4. Install the dependencies

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` lists only the packages the code imports, pinned; pip installs their dependencies. When the code starts using a new package, add it there by hand. Do not overwrite the file with `pip freeze`, which pins every sub-dependency and pulls in whatever else happens to be installed.

### 5. Configure Azure OpenAI

Create a `.env` file in the project root. It is listed in `.gitignore`: never commit it, because it holds the key.

```text
AZURE_OPENAI_ENDPOINT=https://<resource>.services.ai.azure.com/openai/v1/
AZURE_OPENAI_API_KEY=<key>
AZURE_OPENAI_DEPLOYMENT=gpt-5.4
AZURE_OPENAI_EMBED_DEPLOYMENT=text-embedding-3-small
```

The endpoint, deployment names and key are on the deployment's page in the Foundry portal. The endpoint also works as copied, with `/responses` on the end. Environment variables of the same name override `.env`.

### 6. Add the data and build the indexes

Put the source files in `data/` (see [Project structure](#project-structure)), then build the collections; see [Pipelines](#pipelines). With Azure, indexing everything takes about 30 minutes.

### Settings reference

| Setting | Default | Purpose |
|---|---|---|
| `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` | — | Azure OpenAI resource; without them, answers come from Ollama |
| `AZURE_OPENAI_DEPLOYMENT` | `gpt-5.4` | Answer model |
| `AZURE_OPENAI_EMBED_DEPLOYMENT` | — | Embedding model; without it, embeddings come from Ollama |
| `AZURE_OPENAI_REASONING_EFFORT` | `low` | How long GPT-5 models think before answering (`low`, `medium`, `high`) |
| `AZURE_OPENAI_EMBED_DIMENSIONS` | `768` | Embedding size; changing it means re-indexing everything |
| `XML_MAX_CONTEXT_CHARS`, `COMBINED_MAX_CONTEXT_CHARS` | `60000` with Azure | Prompt size limit for XML and combined answers |
| `RAG_MAX_CONTEXT_CHARS` | `20000` | Prompt size limit for PDF and TTL answers |
| `REDIS_URL` | — | Redis for the cache; in-memory without it |
| `RAG_CACHE_VERSION` | `v1` | Change to ignore all cached entries |
| `NUMBER_RERANK_WEIGHT`, `NUMBER_POOL_FACTOR` | `0.08`, `4` | Questions with a share ("30%", "one third"): weight of a passage's near share in the ranking, and how many more passages to rank |
| `SPM_STATEMENTS_K` | `2` | SPM key messages and sub-messages taken per assessment, first, for general TTL questions (0: off) |
| `SEARCH_BACKEND` | `chroma` | `azure`: search Azure AI Search instead (`azure_search_store.py`; copy the data with `azure_search_copy.py`, compare with `search_backend_compare.py`) |
| `AZURE_SEARCH_ENDPOINT`, `AZURE_SEARCH_API_KEY` | — | The search service: an admin key to copy, a query key to search |
| `AZURE_SEARCH_PREFIX`, `AZURE_SEARCH_EXACT` | `ibok`, `1` | Start of our index names; `0`: approximate search |
| `DATA_BUNDLE_URL` | — | Deployed app: where to download the data bundle |
| `FEEDBACK_CONTAINER_URL` | — | Where to store answer ratings (Azure Blob container) |
| `LOCAL_EMBEDDINGS` | — | `1`: embed questions in the app with nomic-embed-text, for data indexed with Ollama |
| `OLLAMA_MODEL`, `OLLAMA_EMBED_MODEL`, `OLLAMA_URL` | `llama3.1:latest`, `nomic-embed-text`, `http://localhost:11434` | Ollama models and server |

### Optional: Ollama instead of Azure

For offline development, the code uses local Ollama models when the Azure settings are absent: for answers without `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY`, and for embeddings without `AZURE_OPENAI_EMBED_DEPLOYMENT`. Install Ollama from <https://ollama.com/> and pull the models:

```bash
ollama pull llama3.1:latest
ollama pull nomic-embed-text
```

On a CPU-only laptop, answers take minutes instead of seconds. The collections must then be indexed with `nomic-embed-text` too: vectors from different embedding models do not mix (see [Switching the embedding model](#switching-the-embedding-model)).

---

## Running the app

```bash
streamlit run src/app.py
```

Paths to `chroma/` and `data/` are resolved from the project root (`src/settings.py`), so the app can be started from any directory. On start-up it loads the thesaurus, the geography data and the collections in the background, so the first question does not wait for them.

- **Chat.** Users ask in a chat box or pick a suggested question. Answers stream in as they are written and cite their sources by number, e.g. [3], matching the numbered list under "Sources". Each question is answered on its own; earlier questions are not taken into account.
- **Ratings.** 👍/👎 under each answer adds a row to `ratings.csv` (see [Answer ratings](#answer-ratings)).
- **Sidebar.** New conversation; **Search scope** (the combined search, or a single source: PDF, TTL or XML); **Chunks** (how many are retrieved); **Model** (the answer and embedding models, for information: they are set by the deployment); **Developer mode**, to see the route taken, distances, metadata, timings and cache status; and **Recent conversations**, to reopen or delete earlier ones (see [Chat history](#chat-history)).
- **Stop.** Stopping a question, asking a new one or reloading the page cancels the request to the model.
- **Quote and DOI check.** Every quotation (30 characters or more) and every DOI in an answer is checked against the text the model was given: the retrieved passages, the reference list and the thesaurus definitions (`quote_check.py`). Quotations are compared on letters and digits only, ignoring in-text citations. Those found are counted under the answer; any not found are listed in a warning, to check before using them. This applies to every source and route.

---

## How questions are answered

### Routing (`combined_rag.py`)

The app sends each question one of three ways:

| Question | Searched | Example |
|---|---|---|
| Names a Plenary session | That session's report only, with the XML prompt | "Who was elected chair at IPBES-1?" |
| Asks about the next or last session ("next session", "upcoming plenary", "latest session") | The latest uploaded report (IPBES-12), as if named; for the next session, with its decision on future sessions in full (see Sessions below) | "What was decided about the next sessions of the Plenary?" |
| Asks about the Chair of IPBES ("Chair of IPBES", "IPBES Chair", "Chair of the Platform", "IPBES chairperson") | The Plenary reports, with the XML prompt; without a named session, the answer lists every Chair elected (IPBES-1, IPBES-4, IPBES-7). This is not the co-chair of an assessment, which goes to the assessments | "Who was elected as Chair of IPBES?" |
| A list question the TTL data answers completely: key messages, background messages, sub-messages, chapter lists, sub-chapters, knowledge gaps, figures, references, experts | The assessments only, with the TTL list prompts | "What are the chapters of the BBA assessment?" |
| Numbers a chapter of a named assessment | That chapter's title, authors and executive summary | "What does chapter 3 of the IAS assessment say?" |
| Anything else, including topics that mention chapters ("Which chapters discuss pollinators?") | Assessments and Plenary reports together; one answer that says where each point comes from. A third of the context is kept for the Plenary reports when both do not fit | "What do IPBES documents say about invasive alien species?" |

**Follow-ups.** Search and the answer model see one question, so from the second message on the model first rewrites the message to stand on its own ("Can you add the sections where these findings are covered?"). This is one more model call per message. The app shows the result as "Understood as: …", and answer ratings store it. If the call fails, the message is used as written.

**Answers cut to fit.** Chunks that fit in the prompt are used in order and the rest are dropped. The Sources panel lists only the chunks the answer is based on, quotations are checked against those, and a notice under the question says how many of the passages found were used.

### Assessments (TTL and PDF)

- **One search per assessment.** Each assessment is searched separately (3 chunks each by default) and the results are interleaved by rank, so the largest assessment cannot crowd out the others. The TTL search also takes, for each assessment, its 2 closest SPM key messages and sub-messages (`SPM_STATEMENTS_K`, 0 to turn off) and puts them first: they are what IPBES says, and the closest one is often not among the closest passages overall (for a question on nature-based solutions, GA1 key message D8, "37 per cent of climate change mitigation until 2030", is GA1's 8th passage but its closest key message). If the question names assessments, by code or by name ("the LDR assessment", "the global and IAS assessments", "the assessment on pollinators"), only those are searched; a topic alone ("invasive alien species") still searches them all. For PDFs, the assessment comes from the file name (`ga1_report.pdf` is GA1).
- **Figures remembered approximately.** When a question gives a share ("up to 30%", "one third", "half"), each assessment's search takes 4 times as many passages (`NUMBER_POOL_FACTOR`) and ranks those with a near share higher (`NUMBER_RERANK_WEIGHT`, `src/quantities.py`): within 35% of the value or 5 points, so 30% finds 20–40% and "one third" finds 37 per cent. "Up to", "at least" and "more than" are not treated as bounds, since the figure is a recollection. Questions without a share are searched as before.
- **Words used interchangeably.** Terms match with or without hyphens ("nature based solutions" finds Nature-based solutions), and `src/enrichment.ttl` links terms people use for one another: biodiversity and nature; nature-based solutions with natural climate solutions, nature-based climate solutions, biodiversity-based solutions and the ecosystem-based approaches. Add other pairs there in SKOS (`skos:altLabel`, `skos:related`).
- **"Figure" as a number.** "Figure" or "illustration" asks for figures and tables, except where it means a number: "a figure like 30%", "the figure of 37 per cent", "the 75% figure".
- **List questions** fetch every chunk of that type (up to 100 per assessment), sorted by identifier, and the prompt asks for all of them.
- **Chapter lists** are built from the chapter titles, a heading per assessment, newest first, so they are complete: chapter chunks are too long for many to fit in a prompt (a median of 14,000 characters, and a long chapter has several chunks).
- **Guidance points** (SCM only): a question that says "guidance point", names "Guidance for science and policy" or "Guidance for the Platform", or asks about guidance in SCM gets every point, in the order printed, from the assessment only. Other questions using the word "guidance" are searched as usual.
- **Knowledge gaps** are listed as on [IBOK](https://ibok.ipbes.net/en/kg): a heading per assessment (year, title, number of gaps), newest first, then a table of #, identifier, category and description. The tables are built from the data, so counts and descriptions are exact; the model only chooses which gaps answer the question (all, those of named assessments, or those on a topic). Categories come from `ipbes:hasCategory` in the TTL, which only some files have.
- **Experts by country.** "Experts from Kenya" or "from East Africa" filters experts by country code. Regions come from the geography RDF. A region name matches its subregion ("East Africa" is "East Africa and adjacent islands", 13 countries), and the longest match wins ("East Africa", not all of Africa). ISO codes and two-letter names ("UK", "US") count only in capitals, so ordinary words such as "are" or "can" are not read as countries.
- **Experts and authors** are listed as a table per assessment: **Name | Country | Role | Chapter**, ordered by role (co-chairs, coordinating lead authors, lead authors, review editors, fellows, contributing authors), then chapter and name. The model only reads the question and returns filters (assessments, roles, chapters, names) or asks for a narrative; the table is built from the index itself, so lists are complete and names cannot be miscopied. Questions that need a narrative ("What was Sandra Díaz's role in the global assessment?") get a written answer. Role names are recognised too ("review editors", "co-chairs", "fellows"). Some experts have no role in the data (196 in TCA, 19 in SCM) and show "–".
- **Search text.** Words that describe the whole corpus ("IPBES", "assessments", "what do … say about") are removed before searching, because they match every chunk and drown out the topic. The model still gets the question as asked.
- **Thesaurus.** Concepts named in the question add synonyms and neighbouring terms to the search, re-rank the results, and put their definitions into the prompt ("Authoritative IPBES definitions").
- **Inferred links.** Where the thesaurus has no broader, narrower or related links (Pollution and Poverty have none), `thesaurus_helper.py` infers them from words: concepts sharing the name (*Soil pollution*), concepts named in the definition, and concepts whose definitions mention it (*Direct drivers*). They are labelled "not curated" in the prompt.
- **Enrichment.** `src/enrichment.ttl` holds local SKOS additions loaded on top of the official thesaurus, e.g. `skos:altLabel "cities"` on *Urban*, which has no "City" concept. Add curated `skos:altLabel` or `skos:related` triples there; they take effect at the next start.

### Plenary reports (XML)

- **Sessions.** "IPBES-1", "IPBES 1", "IPBES1", "#IPBES1", "first session", "1st session" and "session 1" all name the first session. A named session limits the search to its report, and the wording is rewritten as the reports phrase it ("the first session of the Plenary"). "The next session" and "the last session" name no number, so they are taken to mean the latest session with a report; the next session is what that one decided. A question about the next session, or about future sessions or their dates and venues in a named session, gets that session's decision on future sessions (from IPBES-9: "Organization of the Plenary and dates and venues of future sessions"), with its annexes (the provisional agendas), and the report's section on the item, whole and first: searched by similarity, the agenda headings worded the same in every report win over the operative paragraphs.
- **Neighbouring paragraphs.** 12 passages are retrieved, and each brings the paragraph before and after it in the same section. A paragraph that is mostly a list (e.g. the officers elected) matches questions poorly, but the one next to it often matches well.
- **Decisions.** Passages inside a decision or annex carry its name ("Part of: Decision IPBES-3/4: Communications, stakeholder engagement and strategic partnership"), so the search, the model and the source list can identify the decision.

---

## Pipelines

Each pipeline can also be used from the command line: index, inspect the retrieval, or ask a question.

### TTL / RDF (assessments)

Place Turtle files in `data/ttl/`. The assessment is the file name, without a version suffix `_vNN` if there is one (`GA1.ttl` and `GA1_v11.ttl` are GA1); keep one file for each assessment in the folder. The app uses the automatic conversions made from the PDFs by `pdf_to_ttl.py` (see [Converting assessment PDFs to TTL](#converting-assessment-pdfs-to-ttl)), named `<A>.ttl`; the manual conversions made earlier by a consultant (`GA1_v11.ttl`, `IAS_v04.ttl` ...) are kept in `data/ttl_original/`, not indexed, to compare the two (`ttl_compare.py`).

The files follow the IPBES report ontology in [`docs/ontology/IPBES_Ontology_v07.ttl`](docs/ontology/IPBES_Ontology_v07.ttl), which lists, for each class, the properties an item should have:

| Class | Chunk type | Main properties read |
|---|---|---|
| `ipbes:KeyMessage` | `key` | `skos:prefLabel`, `hasDescription`, `dcterms:identifier`, confidence level |
| `ipbes:BackgroundMessage` | `bgm` | `skos:prefLabel` (its headline), its description plus any sub-message text not already in it, confidence level |
| `ipbes:SubMessage` | `subm` | `hasDescription`, `dcterms:identifier`, confidence level |
| `ipbes:KnowledgeGap` | `kg` | `hasDescription`, `hasCategory`; the gap's own ID (`GA119-1`) is its URI's name and its `dcterms:identifier`, as in the newer manual files (BBA, GA1, NXS); the related sections are in `ipbes:traceability` (the older manual files put them in `dcterms:identifier`, which is still read) |
| `ipbes:Guidance` | `guidance` | `skos:prefLabel`, `hasDescription`, `hasCategory`, `skos:note`, `dcterms:identifier` (SCM only) |
| `ipbes:Introduction` | `intro` | `skos:prefLabel` (the printed title: Preamble, Introduction, Preface), `hasDescription`, `dcterms:identifier`; the preface, and the introduction of the summary for policymakers |
| `ipbes:Chapter` | `chapter` | `skos:prefLabel`, `dcterms:identifier`; its authors (`foaf:Person`) as text; its executive summary (`hasDescription`) |
| `ipbes:SubChapter` | `sch` | `skos:prefLabel`, `dcterms:identifier`, `hasDescription`; its footnotes (`ipbes:Footnote` linked to it) follow under "Notes" |
| `ipbes:Illustration` | `il` | `dcterms:identifier`, `skos:prefLabel` (caption) and `hasDescription`. Figures and tables are also `ipbes:Figure` or `ipbes:Table`, with `ipbes:SubChapter` and the Zenodo `hasDoi` |
| `ipbes:Footnote` | (in `sch`) | `dcterms:identifier` (`Footnote1.12`), `hasDescription`, `ipbes:SubChapter` |
| `foaf:Person` | `person` | `skos:prefLabel` (or `foaf:firstName` + `foaf:lastName`), `ipbes:country`, roles (`ca`, `cl`, `cs`, `fl`, `la`, `re`, `ts`, `ed`) |
| `ipbes:Reference` | `ref` | `hasDoi`, `owl:sameAs` (Zotero), and the chapter and sub-chapter citing it; there are no titles or authors |

The confidence level comes from `hasConfidenceLevel`, whose value is `well established`, `established but incomplete`, `unresolved` or `inconclusive`; the manual files have the older `hasWellestablished`, `hasEstablishedIncomplete`, `hasUnresolved` and `hasInconclusive`, which are still read. Items with no text are skipped, except experts, who are kept with "not recorded" when they have no country or role.

| Task | Command |
|---|---|
| Index (incremental: only new or changed chunks are embedded) | `PYTHONPATH=src python src/ttl_index.py` |
| Index, and run again after a timeout until complete (log in `logs/ttl_index.log`) | `setsid nohup src/ttl_index_until_done.sh >/dev/null 2>&1 &` |
| Check only: parse and validate, nothing written | `PYTHONPATH=src python src/ttl_index.py --dry-run` |
| Wipe and start over | `PYTHONPATH=src python src/ttl_index.py --rebuild` |
| Inspect retrieval | `PYTHONPATH=src python src/ttl_query.py` |
| Ask a question | `PYTHONPATH=src python src/ttl_rag.py` |
| Sanity checks | `PYTHONPATH=src python src/ttl_test.py` |

The embedding model takes at most 8,192 tokens per chunk. A chunk over 20,000 characters (`MAX_CHUNK_CHARS` in `chunking.py`) is split into parts, each repeating the header, with `-p1`, `-p2` ... on its id; indexing and `--dry-run` stop if any chunk is still over the limit.

The references (about 33,500 chunks) are indexed but left out of every search unless a question asks for references, citations or a bibliography ("in reference to" does not count; the same rule applies to the PDF reference lists). Such a question gets a table of the references cited in the sections closest to it, per assessment, with DOI and Zotero links, built from the data so that no DOI can be invented. `--skip-types ref` still leaves them out of the index altogether.

#### Checking TTL files

Run the audit on new or updated TTL files before indexing them. It compares each file with the ontology in `docs/ontology/IPBES_Ontology_v07.ttl`, and runs the loader to find what the indexer would leave out. It changes nothing.

```bash
PYTHONPATH=src python src/ttl_audit.py                        # every file in data/ttl/
PYTHONPATH=src python src/ttl_audit.py data/ttl/SUA_v02.ttl   # some files
PYTHONPATH=src python src/ttl_audit.py --all                  # also properties partial by nature
```

For each class and file it reports:

| Line | Meaning | Example |
|---|---|---|
| `below 100%` | Share of the items that have a property the ontology lists. Confidence levels, expert roles, DOIs and optional links are partial by nature and only shown with `--all`. | `foaf:Person: 90` / `skos:prefLabel 0%`: SUA's experts have no name label |
| `not in ontology` | Properties the file uses that the ontology does not list | `ipbes:hasCategory` on GA1 and BBA knowledge gaps |
| `not indexed` | Items the loader leaves out, usually because they have no text or name | `LDR18-boxSPM1`: an illustration with neither caption nor description |
| `DATA QUALITY` | Findings to fix in the TTL conversion, each with a count and examples: garbled encoding (`Earthâ€™s`, repaired when indexed), invisible characters, identifiers padded with spaces, empty values, labels ending in a stray letter; knowledge gaps numbered from 0 or without a category; placeholder experts, experts without a name label or a role, labels that disagree with `foaf:lastName`, role text not in the form "Lead Author in GA119-ch2"; several countries in one value, non-standard or unknown country names; references without a DOI, malformed Zotero links, placeholder ORCID links | `knowledge gaps without a category (ipbes:hasCategory): 40` |

Fix what matters in the source TTL (or its conversion), or in `ttl_loader.py` when the data is valid but read the wrong way. Then check the countries with `ttl_index.py --dry-run` and index.

#### Converting assessment PDFs to TTL

`src/pdf_to_ttl.py` makes the TTL of an assessment from its published report (`data/pdf/<a>_report.pdf`), following the ontology. These automatic conversions are the files the app indexes (`data/ttl/<A>.ttl`); they replace the manual conversions, kept in `data/ttl_original/` for comparison. The settings that belong to one assessment (PDF, report code such as `BBA26`, year, Zotero group) are in `config/pdf_to_ttl.toml`, with the shared experts list (`data/csv/ipbes_experts.csv`, filtered by the Assessment column) and chapter codes (`data/csv/ipbes_chapters.csv`); everything else is read from the PDF.

| Task | Command |
|---|---|
| Convert an assessment | `PYTHONPATH=src python src/pdf_to_ttl.py BBA` |
| Download its Zotero library again | `PYTHONPATH=src python src/pdf_to_ttl.py BBA --refresh-zotero` |
| Compare the manual conversion with the automatic one, and both with the PDF | `PYTHONPATH=src python src/ttl_compare.py data/ttl_original/BBA_v01.ttl data/ttl/BBA.ttl --pdf data/pdf/bba_report.pdf` |
| Check the result against the ontology | `PYTHONPATH=src python src/ttl_audit.py data/pdf_compare/BBA/BBA_pdf.ttl` |
| Write the conversion report (PDF) | `PYTHONPATH=src python src/conversion_report.py BBA` (or `--all`) |

It writes to one folder per assessment, `data/pdf_compare/<A>/` (`--out` for another):

| File | Content |
|---|---|
| `<A>.md` | The report as read: messages, chapters, sections, captions, footnotes and reference lists, with page numbers. Everything in the TTL comes from here. |
| `<A>_pdf.ttl` | The TTL |
| `<A>_conversion.md` | What could not be read or matched, and where the sources disagree: names, roles and countries across the chapter pages, the author annex and the experts list; references without a Zotero item or printed twice; traceability marks with typos; glossary terms missing from the thesaurus |
| `<A>_zotero.json` | The assessment's Zotero library, cached |
| `<A>_compare.md`, `.csv` | From `ttl_compare.py`: the **manual** conversion (`data/ttl_original/<A>_v*.ttl`, by the consultant) against the **automatic** one (`data/ttl/<A>.ttl`, the file that is indexed): items in one file only, and property differences, with a `manual` and an `automatic` column for the two values; the `.md` also gives the share of each file's sentences found word for word in the PDF |
| `<A>_conversion_report.pdf` | From `conversion_report.py`,  the counts, the comparison with the manual conversion in `data/ttl_original/` and fidelity (`ttl_compare.py` is run first when there is one and its output is older than the TTL), and the points to check from the conversion log. A report with no chapters, messages, people or references says so: its layout was not recognised and the file must not be indexed |

How the report is read: the IPBES template's styles tell body text, headings, captions, legends and boxes, footnotes and labels apart (KM1, A1), and pages are read column by column. Key and background messages come from the SPM; a background message is cut into sub-messages of full sentences, guided by the levels of confidence: each states a level, the minimum, and carries its `{traceability}` marks if it has any (a sentence with no level joins its neighbour), linked to the sub-chapters they name. Sub-chapters (1.1, 1.2 ...) take their titles from the PDF outline and their text from the sections, without boxes, figures and footnote marks. Each footnote is an `ipbes:Footnote` (`fn/TCA24-Footnote1.3`: note 3 of chapter 1, `FootnoteSPM.n` in the SPM) linked to the sub-chapters citing it; those in an executive summary also follow it under "Notes". Every figure, table and box is an illustration (caption title as `skos:prefLabel`, legend or box text as `ipbes:hasDescription`, and the sub-chapter it is printed in); figures and tables are also typed `ipbes:Figure` or `ipbes:Table`, and those with files on Zenodo get the record's concept DOI as `ipbes:hasDoi` (`config/figures_records.json`, see Figures and tables below). Knowledge gaps come from the SPM table, with category and traceability, numbered from 1. People and their roles come from each chapter's first page and the title page, checked against the author annex (Annex III or IV) and the experts list (which also gives ORCID iDs); countries are ISO alpha-3 codes from `ipbes-geo.rdf`. Each reference-list entry is matched to its Zotero item (DOI, else title, year and first author) for the item key in its URI, keeps its citation text, and links to the sub-chapters citing it.

Reports of 2016-2019 (LDR, PPA, SCM, AFA, AMA, APA, ECA, GA1) use an older template, which is read too: headings larger and in each chapter's colour, role headings in mixed case ("Coordinating Lead Authors", with or without a colon), chapter citations without a DOI, reference lists without a title (found from the PDF outline) and with the year bare ("Nielsen. 2007.", "Veenman, S., 2013:"), knowledge-gap tables without traceability marks (a row per gap), and each report's own way of numbering its messages (LDR A1 and 1, 2 ...; PPA 1, 2 ... with unnumbered background messages; SCM's high-level messages and key findings 1.1; ECA's groups A to E; GA1's chapter 2 in parts 2.1 to 2.3). Their Zotero groups are incomplete, as some references were kept in Mendeley; AFA, AMA and APA have no knowledge gaps. Notes like these, per assessment, are in `config/pdf_to_ttl.toml` and appear in the conversion report.

Knowledge gaps come from the report: an SPM table or box, or an appendix (GA1's Appendix 4). Where a report also discusses gaps in running text (VA, section 6.4.4; `gap_sections` in `config/pdf_to_ttl.toml`), one gap is extracted per paragraph of the sub-sections, after the listed ones: the sub-heading is the category, the traceability is the sub-section and the sections the paragraph cites, and a `skos:note` says it was extracted. IBOK is built from these TTL files, so it is used only to check the results, never as a source.

Two links are derived, as the reports do not print them. A sub-chapter links to its parent with `ipbes:SubChapter`: the nearest section above it that exists (3.1.1 to 3.1); a top section has only its `ipbes:Chapter`. A knowledge gap links with `ipbes:BackgroundMessage` to each background message that has a sub-message tracing to one of the gap's own sections, so the link means "shares a section", and a gap whose report prints no sections has none (GA1, LDR).

The converted files go to `data/ttl/` as `<A>.ttl`, with no version number; the manual conversions keep theirs (`<A>_vNN.ttl`) in `data/ttl_original/`, for comparison.

What it leaves out, because the ontology has no place for it: unnumbered sections (chapter 5's "Knowledge gaps"), the SPM preface, the technical support unit.

#### Figures and tables

The IPBES deposits the figures and tables of some assessments on Zenodo, a record per chapter. `data/csv/figures_tables.csv` lists their DOIs; `config/figures_records.json` lists the records actually used (one per assessment and chapter: the CSV gives one DOI for several chapters, so the other chapters' records were found by title), with each record's concept DOI.

```bash
python src/figures_fetch.py                   # zips and loose SVG/JPEG/PNG into .cache/zenodo/ (1.8 GB), checksums verified
PYTHONPATH=src python src/figures_clip.py --extract   # once: caption positions from the converter's parser (about 20 min)
PYTHONPATH=src python src/figures_clip.py             # clip the figures and tables with no Zenodo image from data/pdf/
python src/figures_build.py                   # all images into data/figures/, and data/figures/figures_enrichment.xlsx
```

Clipping only takes the figures and tables that have no image from Zenodo. From each caption (its position comes from the converter), it takes the side with the most graphics, up to the nearest running text, heading, footnote, legend or other caption, and renders that region as a PNG at 150 dpi. A figure with no graphics next to its caption is looked for on the facing page (NXS prints the caption at the top of the right-hand page and the figure on the left). Each clip is a PNG named like the Zenodo images; the spreadsheet marks them with source "report PDF" and notes any flag, and `.cache/clips/<A>_review.pdf` shows each one beside its page for review. The few it cannot clip are listed in the "No image" sheet.

Each image is named after its item's URI, so the image of `il/IAS23-Figure3.9` is `data/figures/IAS23-Figure3.9.svg` (several images of one item: `_1`, `_2`; a printed part: `VA22-Table2.6_A.jpg`). The spreadsheet has a row per image with the TTL URI, the Zenodo DOI, the sub-chapter, and the caption from the package (IAS and TCA only) as `hasDescription`, and lists the items with only a PDF, Word or source file, and the CSV rows that point to another chapter's record. Zenodo has an image for 320 of the 2,389 figures and tables of the 14 reports (IAS, TCA, VA, SUA, BBA).

#### Cleaning person data

`src/clean_person_data.py` cleans person and chapter links across every `.ttl` file in a folder (`data/ttl/` by default). It only edits the files. Run it after converting or re-exporting any file, and before indexing, because a new conversion overwrites its earlier cleaning. `src/refresh_all.sh` runs it for you, after converting all 14 assessments and before writing the reports:

```bash
python src/clean_person_data.py                        # dry run: reports, writes nothing
python src/clean_person_data.py --verbose              # also lists every merge
python src/clean_person_data.py --apply                # writes the changes
python src/clean_person_data.py --dir path/to/folder   # another folder, as a dry run
```

It does three things, and running it again on clean data changes nothing:

1. **Broken person URIs:** a chapter's `foaf:Person` link to a URI with no record (`Babai_Dniel` for `Babai_Dániel`) is repointed only if exactly one person in that file has a matching name and lists that chapter. Placeholders such as `Surname_Name` are removed.
2. **Dangling chapter links:** a person's `ipbes:Chapter` value with no chapter record is repointed or removed, using the script's reviewed lists.
3. **Duplicate people:** records with the same name, ignoring case, accents, punctuation and word order, are merged, including across assessments, along with the pairs in the reviewed lists `SAME_PERSON` and `SAME_PERSON_INITIALS`. Records with different ORCID iDs are never merged, and a shared ORCID iD alone is never a reason to merge. Each retired URI keeps `dcterms:isReplacedBy` pointing to the one that survives, so published URIs keep working.

The report at the end also lists what it left alone: broken URIs it could not match, same names with different ORCID iDs, an ORCID iD on more than one person, and chapter links with no record. To change a decision, edit the reviewed lists at the top of the script rather than the `.ttl` files.

#### Country values

Expert countries are matched to ISO codes with the geography RDF. Several countries in one value are split on `;`, `/` or `,` ("Argentina, Spain"); a person can also have several country values (nationality and residence), and all are kept. Colloquial names, nations of the United Kingdom and known misspellings in the source files ("UK", "Scotland", "Italia", "Australian", "Tunesia" …) are listed in `_COUNTRY_ALIASES` in `src/geo.py`.

Indexing stops when a country value cannot be resolved (`STRICT_COUNTRY_RESOLUTION` in `ttl_index.py`) and lists the values. Fix them in the source TTL, or add an alias to `geo.py`, and run the check again (`--dry-run`) until it passes.

#### Thesaurus

To list the assessments' glossary terms that the thesaurus does not have, as candidates to add (about 10 minutes for all 14; run it without codes for the full list):

```bash
PYTHONPATH=src python src/glossary_gaps.py
```

A term counts as found if it matches an English label, with or without the label's brackets ("Biomass (ecology)" is also "Biomass"), or if its definition is exactly one in the thesaurus. `data/csv/glossary_not_in_thesaurus.csv` lists the terms not found, and keeps what is entered in its `checked` and `note` columns when it is regenerated. `data/csv/glossary_same_definition_as_thesaurus.csv` lists the terms found only by their definition, under another label, to check.

Re-index the thesaurus whenever the IPBES thesaurus RDF changes:

```bash
PYTHONPATH=src python src/rdf_index.py
```

It reads `data/rdf/ipbes-thesaurus.rdf`; another file can be given as an argument. To try the thesaurus RAG on its own:

```bash
PYTHONPATH=src python -c "
from rdf_rag import ThesaurusRAG
rag = ThesaurusRAG()
print(rag.answer('How does ecological integrity relate to ecosystem health?'))
"
```

### XML / Akoma Ntoso (Plenary reports)

The app indexes the XML files in `data/xml/`, made from the Word reports by `docx_to_akn.py` (see [Converting Word reports to XML](#converting-word-reports-to-xml)); the files made by hand in Indigo are kept in `data/xml_original/`, not indexed, to compare the two (`xml_compare.py`). The session number is read from each file's metadata (`FRBRnumber`).

The parser preserves structural information: document title and date, the decision or annex a passage is part of, division, subdivision, paragraph number, eId, XPath, table title and table rows. This matters because XML tables often carry meaning in the relationship between a table title, headers, year, country and row value.

It produces three chunk types:

- **`paragraph`**: the text of a `<paragraph>`, including its `<intro>` and `<subparagraph>` text. Footnotes (`<authorialNote>`) are left out, but the text that follows them is kept.
- **`standalone_p`**: a `<p>` that is not part of a paragraph or a table, e.g. directly under `<mainBody>`.
- **`table_row`**: one chunk per table row, repeating the table title, description and header in every row. Leading rows of `<th>` cells are the header, and each value is labelled with its column, e.g. `Country: Germany | 2012: 400,000`. Merged cells (`colspan`/`rowspan`) are expanded so values line up with their columns. If a table has no `<th>` cells, the first row is shown as a probable header, but values are not labelled.

| Task | Command |
|---|---|
| Index (incremental) | `PYTHONPATH=src python src/xml_index.py` |
| Wipe and start over (after changing `xml_loader.py`) | `PYTHONPATH=src python src/xml_index.py --rebuild` |
| Parser regression tests (no files in `data/` needed) | `PYTHONPATH=src python -m pytest src/xml_test_loader.py` |
| Inspect the chunks of your files | `PYTHONPATH=src python src/xml_test.py` |
| Inspect retrieval | `PYTHONPATH=src python src/xml_query.py` |
| Ask a question | `PYTHONPATH=src python src/xml_rag.py` |

#### Converting Word reports to XML

`src/docx_to_akn.py` converts Plenary session reports from Word (`data/docx/<year>-<session>.docx`) to Akoma Ntoso XML in `data/xml/`, following the AKN4UN guidelines for meeting reports ([part 2](https://unsceb-hlcm.github.io/part2/), section 7) and naming convention ([part 1](https://unsceb-hlcm.github.io/part1/), section 6), in the same form as the Indigo files in `data/xml_original`:

- `debateReport` with FRBR metadata (`/akn/un-ipbes/debatereport/report/plenary/<first day>/<session>`), a preface (document symbol, title, session, place and dates) and the report in `mainBody`. The masthead's place and dates keep their printed wording, with the city and country as `<location>` and the first and last days as `<docDate refersTo="#startDate">` and `#endDate` inside `<event refersTo="#session">` (as in AKN4UN part 2, 6.2). `<references>` names the session (`TLCEvent`), the city and country (`TLCLocation`, `/akn/ontology/locations/<ISO 3166 alpha-3>/<city>`) and the two dates. Where each session met is in `[meetings]` in `config/akn4un_ipbes.toml` (current names: the masthead of IPBES-2 prints "Turkey", the references say Türkiye); a translation gets the same references, and its masthead line is kept as printed;
- headings (`CH1`-`CH4` styles, bold headings in older reports) become `division`/`subdivision`; numbered paragraphs become `paragraph`, lists in them `subparagraph` (agenda items, (a), (i));
- the annex of decisions becomes nested `attachment`s: Annex › Decision IPBES-5/1 › Annex I to decision IPBES-5/1 › Appendix, each with its heading, subheading and `doc`;
- footnotes become `authorialNote`, tables keep merged cells, bold/italic/superscript are kept; non-breaking hyphens become "-" so "IPBES-5/1" is found by searches.

The values that belong to IPBES are in `config/akn4un_ipbes.toml`, set to match the files in `data/xml_original`: `FRBRcountry` `un-ipbes` and the IRIs (`/akn/un-ipbes/debatereport/report/plenary/...`), `source="#UNEP"`, `<TLCOrganization eId="UNEP" href="https://indigo-unep.indigo.ipbes.net" showAs="UNEP"/>`, an empty `FRBRauthor`, component names (`!annexure_1/annexure_2/appendix_1`), the acronym in decision symbols (`IPBES`), the document symbol pattern, the title used when a report has none, double quotation marks (straight, as in most reference files, or as in the Word file) and the Word style names. Colleagues from other entities can copy the file, change the values and run `python src/docx_to_akn.py --config config/akn4un_<body>.toml <files>`.

Word's automatic numbers are not in the text: they are recomputed from the document's numbering definitions. A number is a new paragraph when it continues the paragraph sequence; a "1." inside a paragraph starts a list (the agenda).

Old Word files (`.doc`) are skipped; save them as `.docx` in Word first (a file saved as `2016-4.doc.docx` is read as 2016-4). The older UN template (IPBES-1: `_ H _Ch`, `_ H_1`, `_ H_2/3` styles, decisions as "Decision IPBES/1/2" under "Annex III") is recognised too.

| Task | Command |
|---|---|
| Convert every Word report | `PYTHONPATH=src python src/docx_to_akn.py` |
| Convert one | `PYTHONPATH=src python src/docx_to_akn.py data/docx/2024-11.docx` |
| Convert with another organization's settings | `PYTHONPATH=src python src/docx_to_akn.py --config config/akn4un_<body>.toml --out <folder> <files>` |
| Compare with `data/xml_original` and validate | `PYTHONPATH=src python src/xml_compare.py` |
| List the differences for one report | `PYTHONPATH=src python src/xml_compare.py 2017-5 --details` |

`xml_compare.py` reports, per session, the share of the reference's words found in the conversion (and the reverse), the numbered paragraphs of the main report (same number, section and text), the decisions found, the share of the reference's element identifiers (`eId`) found in the conversion, element counts, footnotes, the chunks `xml_loader.py` makes, and validity against the Akoma Ntoso 3.0 schema (`docs/akn/akomantoso30.xsd`). Sessions without a reference file are checked on their own (paragraph numbering without gaps, decisions, schema).

Results on the eight sessions with both Word and XML (October 2026): 97.5–100% of the reference text found in both directions; the main-report paragraphs of IPBES-1, 4, 5, 6, 7 and 8 match the reference exactly (number, section and text); all decisions found, including some the Indigo files miss (IPBES/1/1, IPBES-4/4, IPBES-7/1; the IPBES-2 decisions are not labelled there); every file valid. Element identifiers (`eId`) are compared too: the main report's identifiers are identical to the reference in IPBES-1 and 4 to 8, the decisions' 97–100% in IPBES-4 to 8, and 85–99% of all identifiers are identical for IPBES-1, 6, 7 and 8; elsewhere the reference files differ among themselves in where they put tables (in the paragraph, in `wrapUp`, in an `hcontainer`, or in a `Table N` subdivision, which the converter uses, as most files do) and how they nest annexes to decisions (attachments, or divisions in IPBES-2 and 3). Decision symbols typed differently in a heading ("IPBES 4-4") are read as IPBES-4/4, and a page break inside a Word paragraph starts a new one ("Annex III to decision IPBES-4/1" follows one). The remaining differences are choices or slips made by hand in Indigo: notes under financial tables marked as footnotes (kept as text below the table here), table titles as subdivisions, agenda items numbered as paragraphs (IPBES-2), paragraph 82 numbered 71 (IPBES-3).

After converting, run `xml_index.py` to index the new files.

##### Translations

The reports in Arabic, Chinese, French, Russian and Spanish are in `data/docx/` with the language appended (`2024-11_fr.docx`: `ar`, `es`, `fr`, `ru`, `zh`). `docx_to_akn.py` converts them with the English reports, to `data/xml/<lang>/<year>-<session>.xml`. They are not indexed: `xml_index.py` reads only `data/xml/*.xml`.

- **Metadata.** A translation is another expression of the English report's work: the same work IRI, date, session and symbol (taken from the English report), its own expression IRI and `<FRBRlanguage>` with the ISO 639-2 code of AKN4UN part 1, 6.1.2 (`ara`, `zho`, `fra`, `rus`, `spa`), and `<FRBRtranslation href="…/eng@…" fromLanguage="eng" by="#UNEP"/>` (part 1, 5.1.11). Its title, session line and place come from its own cover.
- **Same hierarchy as the English.** The structure is built on the English form of each number, so a translation has the English report's divisions, paragraphs, decisions and annexes, with the same element identifiers (`dvs_II__subdvs_A__para_9`); `<num>` shows the number as printed: "一、" (I.), "أولاً-" (I.), "ألف-" (A.), "(أ)" ((a)), "١-" (1.), Russian Cyrillic look-alikes ("В." for B.).
- **Words of each language.** The words for decisions, annexes, appendices, "to decision", tables, rules and the cover are in `[languages.<lang>]` in `config/akn4un_ipbes.toml`, with the acronyms used in decision symbols (МПБЭУ, م.ح.د) and Chinese word order ("IPBES-11/1号决定附件一").
- **Reports without heading styles** (Arabic, some Russian): headings are read from the typed section numbers and bold lines.

| Task | Command |
|---|---|
| Convert the translations of one session | `PYTHONPATH=src python src/docx_to_akn.py data/docx/2024-11_*.docx` |
| Compare every translation with the English | `PYTHONPATH=src python src/xml_compare_lang.py` (add `--csv <file>` for a table) |
| Where one translation differs | `PYTHONPATH=src python src/xml_compare_lang.py fr 2017-5` |

`xml_compare_lang.py` gives, per report and language, the share of the English structure found in the translation in order, the share of structural identifiers shared, and whether the decisions, annexes and appendices form the same tree. Results (November 2026), 60 translations: all valid against the schema; at least 99.7% of each Word file's text in the XML; the same decision and annex tree as the English in 56 (not in IPBES-2 in Spanish, Russian and Chinese, nor Arabic IPBES-4); 93–100% of the English structure found from IPBES-6 on in every language except Arabic IPBES-7 (72%), and 98–100% in French and Spanish from IPBES-5 on. The rest differ where the translations do: a section numbered differently from the English (Arabic IPBES-5: VIII for VII), a note in bold read as a heading, headings typed as text, the agenda numbered on from the paragraphs (French IPBES-3), and IPBES-2, whose English report is laid out differently from its translations. These need a reader of the language to review.

### PDF

Place PDF files in `data/pdf/`, named `<assessment>_report.pdf` (e.g. `bba_report.pdf`; the report includes the summary for policymakers, so no separate SPM file is needed): the assessment is the part of the name before the first `_`, and must match the TTL code (BBA, GA1, IAS …) so that questions naming an assessment find its PDFs. Plenary session reports are named `<year>-<session>.pdf` (`2013-1.pdf`), like the XML reports. They form one group, "Plenary", searched alongside the assessments: a question that names a session (IPBES-1, "first session", #IPBES1) searches only that session's report, and one that mentions "the Plenary" searches only the session reports. Sources from them are labelled by session, e.g. "Plenary IPBES-4". The indexer extracts the text with PyMuPDF, cleans it, creates chunks, embeds them with the configured embedding model and stores them in Chroma (`pdf_loader.py`):

- **Running headers and footers** are removed: lines that recur at the top or bottom of many pages ("THE GLOBAL ASSESSMENT REPORT ON BIODIVERSITY …", chapter titles), and bare page numbers.
- **Words split at a line end** are joined ("biodi-versity"), unless the document uses the hyphenated form elsewhere or never the joined one, so compounds such as "decision-making" keep their hyphen.
- **Chunks are whole sentences**, up to 2,000 characters with about 300 characters of overlap, and stay within one page, so a chunk's page is exact.
- **Reference lists** are tagged `section: references`: pages with at least 15 years and 3 DOIs or URLs, or, for older reports without DOIs (SCM, PPA), at least 8 lines starting with an author entry. They are about a third of a report's text, so PDF search leaves them out unless the question asks for references, citations or a bibliography.
- **Printed page numbers** are stored next to the PDF page: reports have front matter, so the printed page differs (GA1 report: printed page = PDF page − 63). Answers and the source list cite both, e.g. "printed p. 1026 (PDF p. 1089)": the PDF page opens the file at the right place, the printed page is the one to quote. The offset is detected from the page numbers printed on the pages; the indexer lists each file's offset and how it was found (`auto`, `given`, `unknown`, or `CHECK` when a given offset disagrees with the pages). Set offsets that are unknown or wrong in `PAGE_OFFSETS` in `pdf_loader.py`.
- **File fingerprint:** each chunk and the manifest (`chroma/pdf_index.json`) record the PDF's SHA-256, showing which version of a file an answer came from.

| Task | Command |
|---|---|
| Index (incremental) | `PYTHONPATH=src python src/pdf_index.py` |
| Wipe and start over | `PYTHONPATH=src python src/pdf_index.py --rebuild` |
| Inspect retrieval | `PYTHONPATH=src python src/pdf_query.py` |
| Ask a question | `PYTHONPATH=src python src/pdf_rag.py` |

---

## Rebuilding the collections

The PDF, TTL and XML indexers are incremental: they embed only chunks whose text changed, remove chunks that no longer exist, and rewrite the metadata of chunks whose metadata alone changed (e.g. after updating `ipbes-geo.rdf` or the country handling) without re-embedding them. After changing chunking or parsing logic, a normal run is usually enough. Use `--rebuild` to wipe a collection and start over. The thesaurus indexer (`rdf_index.py`) always rebuilds its collection.

Do not confuse the cache with `chroma/`: the cache holds retrieval results and generated answers; `chroma/` holds the vectorised document data.

After re-indexing, rebuild and re-upload the data bundle for the deployed app (see [Deploying to Streamlit Community Cloud](#deploying-to-streamlit-community-cloud)).

### Switching the embedding model

Questions are embedded with the current embedding model, so every collection must be indexed with that same model. After changing `AZURE_OPENAI_EMBED_DEPLOYMENT` or `AZURE_OPENAI_EMBED_DIMENSIONS`, or switching between Azure and Ollama, rebuild all four collections (back up `chroma/` first):

```bash
PYTHONPATH=src python src/xml_index.py --rebuild
PYTHONPATH=src python src/ttl_index.py --rebuild
PYTHONPATH=src python src/rdf_index.py
PYTHONPATH=src python src/pdf_index.py --rebuild
```

With Azure this takes about 30 minutes.

---

## Answer caching

The PDF and TTL pipelines cache both retrieval results and generated answers (`src/cache.py`, built on `aiocache`); the XML and combined pipelines cache answers only.

Where the cache lives depends on `REDIS_URL`:

- **Not set (default):** an in-memory cache. It lasts only as long as the Python process, so for the command-line scripts it is empty on every run; it is mainly useful in the long-running app. You will see the warning `REDIS_URL not set; using in-memory cache (dev only)`.
- **Set:** Redis, shared between runs and processes (see [Using Redis](#using-redis)).

Cache keys are hashes of:

| Cached item | Key includes | Expires after |
|---|---|---|
| Retrieval results | cache version, pipeline/collection, `RETRIEVAL_VERSION`, embedding model, time the index was last written, question, `k`, TTL filters (chunk type, countries, per-assessment), PDF re-ranking settings | 1 hour |
| Answers | cache version, `PROMPT_VERSION`, LLM model, `num_ctx`, question, TTL filters, a hash of the retrieved context (and thesaurus glossary) | 6 hours |

Re-indexing therefore invalidates cached retrievals automatically, and an answer is only reused when the same question was answered from exactly the same context. Empty retrieval results are never cached. Asking the exact same question again avoids another LLM request:

```text
First request:   CACHE MISS   retrieval 0.2 s, generation 8.0 s
Second request:  CACHE HIT    0.003 s
```

If a RAG prompt changes, increment `PROMPT_VERSION` in the corresponding `*_rag.py`; if retrieval logic changes, increment `RETRIEVAL_VERSION`. Old entries are then no longer used.

### Clearing the cache

- **In-memory cache:** restart the process (e.g. stop and restart Streamlit).
- **Everything, without touching Redis:** set a new cache version, e.g. `export RAG_CACHE_VERSION=v2`.
- **Redis:** delete the project's keys (all prefixed `ipbes`):

  ```bash
  redis-cli --scan --pattern 'ipbes*' | xargs -r redis-cli del
  ```

  Add `-n <db>` to both `redis-cli` calls if `REDIS_URL` uses a database other than 0. Or, without `redis-cli`, using the same `REDIS_URL` as the app:

  ```bash
  PYTHONPATH=src python -c "import asyncio, cache; asyncio.run(cache.invalidate_all())"
  ```

None of these touch the Chroma vector database in `chroma/`.

### Using Redis

macOS:

```bash
brew install redis
brew services start redis
export REDIS_URL=redis://localhost:6379/0
```

Linux:

```bash
sudo apt install redis-server
sudo systemctl start redis-server
export REDIS_URL=redis://127.0.0.1:6379/0
```

On WSL without systemd, use `sudo service redis-server start` instead of `systemctl`.

`export` only lasts for the current terminal. To set `REDIS_URL` in every new terminal, add it to `~/.bashrc`:

```bash
echo 'export REDIS_URL=redis://localhost:6379/0' >> ~/.bashrc
```

---

## Deploying to Streamlit Community Cloud

The deployed app uses the same Azure OpenAI models as local development, so it needs no Ollama. The search data is not in git (`chroma.sqlite3` is over GitHub's 100 MB file limit); the app downloads it once at start-up from `DATA_BUNDLE_URL`.

1. **Build the data bundle** (Chroma database plus the thesaurus and geography RDF) after indexing:

   ```bash
   python src/data_bundle.py
   ```

2. **Upload** `dist/ipbes-data.zip` to a private Azure Blob container and create a read-only SAS URL for it.
3. **Create the app** on share.streamlit.io from this repository: branch `main`, main file `src/app.py`, Python 3.11.
4. **Set the Secrets:**

   ```toml
   AZURE_OPENAI_ENDPOINT = "https://<resource>.services.ai.azure.com/openai/v1/"
   AZURE_OPENAI_API_KEY = "<key>"
   AZURE_OPENAI_DEPLOYMENT = "gpt-5.4"
   AZURE_OPENAI_EMBED_DEPLOYMENT = "text-embedding-3-small"
   DATA_BUNDLE_URL = "<SAS URL of ipbes-data.zip>"
   FEEDBACK_CONTAINER_URL = "<SAS URL of the feedback container>"
   ```

   The data bundle must have been indexed with the same embedding model. (`LOCAL_EMBEDDINGS = "1"` instead of `AZURE_OPENAI_EMBED_DEPLOYMENT` embeds questions in the app with nomic-embed-text, for a bundle indexed with Ollama.)

5. **Limit sharing** to invited viewers: the app spends the Azure key's budget.

Pushing to `main` redeploys the code automatically. After re-indexing, rebuild and re-upload the bundle under the same name, then **reboot** the app: the download only happens when `chroma/` is missing.

### Answer ratings

Community Cloud keeps no files across restarts, so ratings are stored in Azure Blob Storage. Create a private container (e.g. `feedback`), generate a SAS URL for the container with **Read, Add, Create and Write** permissions, and set it as `FEEDBACK_CONTAINER_URL` (in the Secrets, and in `.env` for local runs). Every rating is appended to `ratings.csv` in that container; download it from the portal. Without the setting, ratings go to `feedback/ratings.csv`.

Columns: timestamp (UTC), rating, question, answer, source, route, model and number of sources. The file starts with a UTF-8 byte order mark so that Excel shows accented characters and quotes correctly.

### Chat history

Each viewer's conversations are listed under **Recent conversations** in the sidebar (the 50 most recent). Viewers are told apart by the e-mail address Community Cloud gives for a private app (`st.user.email`). The conversations are stored in the same container as the ratings, under `history/<hash of the address>/`: `index.json` lists them and `<id>.json` holds each one's questions, answers, sources and ratings. The same SAS URL works: no List permission is needed. Without `FEEDBACK_CONTAINER_URL`, they go to `history/` in the project. A hosted app that does not give the address keeps conversations for the browser session only, so viewers never see each other's.

---

## Evaluation

### Principle

PDF, XML and TTL are not necessarily identical representations of the same documents. Comparisons between them should be treated as **separate corpus/retrieval experiments**, unless the same underlying information is available in equivalent form.

When evaluating, record at least the question, corpus/format, retrieved sources, retrieval time, generation time, cache hit or miss, and the answer. For more rigorous evaluation, also record whether the answer is correct, partially correct, unsupported, or not answerable from the supplied context.

The goal is not only to produce an answer, but to understand how representation and retrieval strategy affect the answer and its provenance.

### Comparing PDF and TTL

`src/pdf_ttl_compare.py` runs its question list through both pipelines and writes one row per question **per assessment or meeting** to `tests/comparison_<run_id>.csv` (UTF-8, opens in Excel), as each row finishes:

- Assessment questions get one row per assessment (or only the assessments the question names), comparing the PDF answer with the TTL answer for that assessment.
- Meeting questions (naming a session, "Plenary", "meeting", or the Chair of IPBES) get one row per uploaded session, comparing the PDF meeting report with the XML report.

Columns: `timestamp, run_id, question_no, question, scope_type` (assessment/meeting)`, scope` (GA1, IPBES-4 …)`, asked` (the question as sent, e.g. "… (Answer for the GA1 assessment only.)")`, pdf_response, pdf_sources, other_source` (TTL or XML)`, other_response, other_sources`.

A full run is long (about 220 rows), so it can be run in parts; each part gets its own file:

```bash
PYTHONPATH=src python src/pdf_ttl_compare.py                          # everything
PYTHONPATH=src python src/pdf_ttl_compare.py --questions 1-5,8        # some questions
PYTHONPATH=src python src/pdf_ttl_compare.py --scopes GA1,IAS,IPBES-4 # some assessments/meetings
```

With Redis (`REDIS_URL`), answers are cached across runs, so a rerun skips questions already answered with the same model and context.

### Sample questions

These are useful for testing retrieval and source attribution.

**Plenary reports (XML)**

- What are the main topics discussed in the report?
- What decisions were taken during the session?
- What was discussed regarding the work programme?
- What financial arrangements are described in the report?
- How many member states did the platform have as of 21 January 2013?
- What was the in-kind contribution for Germany in 2012?
- What is the status of in-kind contributions to IPBES?
- Who was elected chair at IPBES-1?
- Who was elected as Chair of IPBES? (all Chairs, by session)
- What cash contribution did Germany make in 2012?
- What sections are included in the report?
- What was discussed under the institutional arrangements section?
- What are some of the main ways that stakeholders can engage with the work of IPBES? (Decision IPBES-3/4)

For table questions, check that the retrieved context includes the table title, table description, column headers, year, country/entity and value: a correct answer depends on preserving these relationships.

**Assessments (TTL and PDF)**

- What are the key messages identified in the IPBES LDR assessment?
- What are the background messages identified in the IPBES LDR assessment?
- What are the chapters of the IPBES LDR assessment?
- Which experts come from Kenya?
- Which experts come from East Africa?
- What findings across the different IPBES assessments refer to cities?
- Provide a summary of the topics covered across these different assessments.
- Provide a summary of the topics covered across these different assessments, and add the sections where these topics are covered.
- I am preparing a report on the major findings IPBES has had that are relevant to marine systems. Prepare a summary of 10 key points traceable across IPBES assessments that are relevant to marine systems.
- Who were the Review Editors of Ch. 4 of the values assessment?
- How have previous IPBES assessments approached the IPBES Conceptual Framework? Do you have figures referring to it?
- Provide a summary of the key findings in IPBES assessments that directly refer to the KMGBF.
- Provide the same output in a table by KMGBF goal and target vs. assessment, including the sections the information is taken from.

**Ambiguous questions**

- How much has Germany contributed to IPBES?
- What are the main findings and contributions of IPBES assessments?

The source material can contain more than one type of contribution. A useful response should explain the ambiguity and give the values or categories supported by the retrieved sources, rather than silently selecting one.

---

## Development workflow

```text
1. Make a change locally
2. Test with Python
3. Test sample questions
4. Check retrieved sources
5. Commit and push to GitHub (main redeploys the Streamlit app)
6. Re-index if needed; rebuild and upload the data bundle; reboot the app
7. Ask colleagues to test
8. Collect feedback (ratings.csv)
9. Iterate
```

The application is being prepared for a Docker-based deployment, so that colleagues can test it without installing Python, Chroma or the document-processing dependencies, and so that the environment can be reproduced consistently. The longer-term deployment target is Azure.

```text
                 Browser
                    │
                    ▼
              ┌───────────┐
              │ Streamlit │
              └─────┬─────┘
                    │
              ┌─────▼─────┐
              │    RAG    │
              │  modules  │
              └─────┬─────┘
                    │
                    ▼
              ┌──────────────┐
              │ Azure OpenAI │
              └──────┬───────┘
             ┌───────┴─────────────────┐
             ▼                         ▼
          gpt-5.4          text-embedding-3-small
```

Deployment path: local development → Docker → GitHub → Streamlit Community Cloud → colleague testing → feedback and iteration → Azure deployment.

---

## Troubleshooting

### Azure OpenAI errors

- **401 / authentication:** check `AZURE_OPENAI_API_KEY` in `.env` (or the app's Secrets).
- **404 / deployment not found:** `AZURE_OPENAI_DEPLOYMENT` or `AZURE_OPENAI_EMBED_DEPLOYMENT` must match the deployment names in the Foundry portal exactly.
- **429 / rate limit:** the indexers retry automatically; if it persists, raise the deployment's tokens-per-minute quota in Foundry.
- **Answers cite unrelated passages after a model change:** the collections were indexed with a different embedding model (see [Switching the embedding model](#switching-the-embedding-model)).

### Chroma collection not found

The index has not been built yet. Run the indexer for that pipeline (see [Pipelines](#pipelines)).

### The deployed app gives old answers

The app still has the previous data bundle. Check that the new `ipbes-data.zip` was uploaded under the same name, then reboot the app.

### Answers say the information cannot be determined

First inspect the retrieved sources: turn on developer mode in the app and open **Sources** under the answer, or run `xml_query.py`, `ttl_query.py` or `pdf_query.py`. A good answer needs all three:

```text
Correct document retrieved
        +
Correct passage or table retrieved
        +
Sufficient surrounding context
        =
Good answer
```

If the correct table is retrieved but the answer is still wrong, check whether the table title, headers, year and row value were retrieved together.

### Ollama (only when using Ollama)

- **Not responding:** check that it runs with `ollama list`, then try `ollama run llama3.1:latest`. If that works, exit the model and retry.
- **Model not found:** `ollama pull llama3.1:latest` and `ollama pull nomic-embed-text`, then check with `ollama list`.

---

## Contributing and colleague testing

The best way to report issues is by using 👍/👎 in the app. You could also report issues by sending specific feedback. When doing this, please send a screenshot or report the following:

1. The exact question.
3. Which corpus was searched: the app's default (assessments and Plenary reports together), or PDF, XML or TTL (**Search scope** in the sidebar).
4. The answer returned.
5. Whether the answer appears correct.
6. Whether the cited source supports the answer.
7. Any unexpected retrieval results.
8. Approximate response time.
9. Any error message available

Example:

```text
Corpus:    XML
Question:  What was the in-kind contribution for Germany in 2012?
Answer:    [copy answer]
Expected:  USD 400,000
Source:    Table 2
Issue:     The system retrieved the correct table but did not identify the Germany row/value.
```

This information is particularly useful for improving chunking, retrieval, prompts and provenance.

---

## Current status

| Component | Status |
|---|---|
| Azure OpenAI answers (gpt-5.4) | Working |
| Azure OpenAI embeddings (text-embedding-3-small) | Working |
| Ollama (offline fallback) | Working |
| PDF extraction, embeddings and RAG | Working |
| XML parsing, embeddings and RAG | Working |
| XML table-aware retrieval | Working |
| XML sessions, neighbouring paragraphs and decision names | Working |
| TTL parsing, embeddings and RAG | Working |
| Combined TTL + XML search for the app | Working |
| Answer cache | Working (in-memory, or Redis via `REDIS_URL`) |
| Streamlit app (IBOK Chat) - Chat over TTL + XML; single sources under Search scope | Working |
| Store ratings in Azure Blob Storage)  | Working |
| Helper for experts | Working |
| PDF to TTL conversion workflow | In progress |
| Test/compare results | In progress |
| Helper for countries (`ipbes-geo.rdf`, `geo.py`) | Working |
| Helper for the thesaurus (`ipbes-thesaurus.rdf`, `thesaurus_helper.py`) | Working |
| Colleague testing | In progress |
| Helper for deliverables | Next |
| Helper for meetings | Next |

| Docker deployment | Planned |
| Architecture diagrams | Later stage |
| Security testing | Later stage |
| OICT approval | Later stage |
| Azure deployment | Later stage |
| Entra ID| Later stage |
| CloudFlare | Later stage |

---

## License and data

The application is intended to work with publicly available IPBES material. The documents used by a particular deployment should be checked against their applicable source and licensing terms.

No confidential, personal or draft documents should be added to this project.

## Questions and feedback

For bugs, retrieval problems, incorrect answers or suggestions, provide the exact question and the corpus used, so that the issue can be reproduced.
