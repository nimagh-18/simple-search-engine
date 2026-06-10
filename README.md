# 🔍 Simple Search Engine

A classical **Information Retrieval (IR)** engine built from scratch in Python. Supports Boolean queries, phrase search, wildcard matching, and TF-IDF based ranking — all without any external NLP or ML libraries.

---

## ✨ Features

- **Boolean Query Language** — supports `AND` (`&`), `OR` (`|`), and `NOT` (`!`) operators with full parenthesis grouping
- **Phrase Search** — exact multi-word phrase matching using positional inverted index (e.g. `"machine learning"`)
- **Wildcard Search** — pattern matching via a k-gram index (e.g. `pyth*`, `*learning*`)
- **TF-IDF Ranking** — results ranked by relevance using term frequency–inverse document frequency scoring
- **Incremental Indexing** — only new/unindexed documents are processed on each run
- **Document Registry** — tracks document metadata, hash, status, and indexing history in a JSON registry
- **Verbose Mode** — add `-v` to any query to display document content with highlighted matching terms
- **Add Documents at Runtime** — use `:add <path>` command to register new documents without restarting

---

## 🏗️ Architecture

```
simple-search-engine/
├── main.py                     # CLI entry point & query loop
├── src/
│   ├── config.py               # AppConfig, PathConfig, NLPConfig (dataclasses)
│   ├── utils.py                # JsonWrapper, batched term helpers
│   ├── indexing/
│   │   ├── inverted_index.py   # Positional inverted index builder
│   │   └── kgram_index.py      # K-gram index for wildcard support
│   ├── query/
│   │   ├── tokenizer.py        # Lexer — tokenizes raw query strings
│   │   ├── parser.py           # Recursive-descent parser → AST
│   │   ├── node_types.py       # AST nodes (WordNode, PhraseNode, AndNode, OrNode, NotNode)
│   │   ├── evaluater.py        # Visitor pattern — walks AST against indexes
│   │   └── search_engine.py    # Core merge algorithms (intersect, positional intersect)
│   ├── ranking/
│   │   ├── tfidf_calculator.py # Builds TF-IDF matrix across all documents
│   │   └── ranking.py          # Sorts matched doc IDs by relevance score
│   └── io/
│       ├── crawler.py          # File hashing (SHA-256) utility
│       └── create_json.py      # Registry initialization and update
└── tests/
    └── test_search_engine.py   # Pytest test suite
```

### Key Design Decisions

| Concept | Implementation |
|---|---|
| Query Parsing | Recursive-descent parser producing an AST |
| AST Traversal | Visitor Pattern (`accept` / `visit_*` methods) |
| Phrase Matching | Positional inverted index + sliding window merge |
| Wildcard Matching | K-gram (bigram) index with `fnmatch` filter |
| Ranking | TF-IDF vectors stored as JSON, scored at query time |
| Persistence | All indexes saved as JSON files (`.invert_index.json`, `.tfidf_vectors.json`, `.kgram_index.json`) |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/) (recommended) or any Python package manager

### Installation

```bash
git clone https://github.com/<your-username>/simple-search-engine.git
cd simple-search-engine
uv sync
```

### Add Documents

Place your `.txt` documents inside the `ir_documents/` directory:

```bash
mkdir -p ir_documents
cp my_document.txt ir_documents/
```

### Run

```bash
uv run python main.py
```

---

## 💡 Query Syntax

| Syntax | Description | Example |
|---|---|---|
| `word` | Single term search | `python` |
| `"phrase"` | Exact phrase search | `"search engine"` |
| `a & b` | Both terms must appear | `python & web` |
| `a \| b` | Either term must appear | `python \| java` |
| `!a` | Exclude term | `!database` |
| `(a \| b) & c` | Grouped expressions | `(python \| java) & web` |
| `pyth*` | Wildcard matching | `pyth*`, `*engine*` |
| `query -v` | Verbose: show document content with highlights | `python -v` |
| `:add <path>` | Add a new document at runtime | `:add ./docs/new.txt` |
| `exit` | Quit the engine | `exit` |

### Examples

```
Enter a search query: "information retrieval" & python
Enter a search query: (java | python) & !web -v
Enter a search query: mach* & learn*
Enter a search query: :add ./ir_documents/new_paper.txt
```

---

## 🧪 Running Tests

```bash
uv run pytest
```

---

## 📁 Index Files

The engine generates and manages these files automatically:

| File | Description |
|---|---|
| `.documents_registry.json` | Document metadata, hash, status, and command history |
| `.invert_index.json` | Positional inverted index (`term → {doc_id → [positions]}`) |
| `.tfidf_vectors.json` | TF-IDF weight matrix (`doc_id → {term → score}`) |
| `.kgram_index.json` | K-gram (bigram) index for wildcard resolution |

> These files are generated at runtime and are excluded from version control via `.gitignore`.

---

## 🗺️ Future Roadmap

See [`FUTURE_ROADMAP.md`](./FUTURE_ROADMAP.md) for the planned evolution of this project, including:

- **Phase 1:** LLM integration — Natural language to DSL translation, Semantic Search with vector embeddings, and a full RAG pipeline with hybrid search
- **Phase 2:** ML from scratch — Query expansion with Word2Vec, document clustering with K-Means, and Learning to Rank with XGBoost

---

## 🛠️ Tech Stack

- **Language:** Python 3.12
- **Package Manager:** [uv](https://docs.astral.sh/uv/)
- **Testing:** [pytest](https://pytest.org/)
- **No external NLP/ML dependencies** — all IR algorithms implemented from scratch

---

## 📄 License

This project is open source. See [LICENSE](./LICENSE) for details.
