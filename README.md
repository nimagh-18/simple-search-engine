# Simple Search Engine

Simple Search Engine is a small information retrieval system built in Python. It supports Boolean queries, phrase search, wildcard matching, and TF-IDF ranking, with the full indexing pipeline implemented locally in this repository.

## Features

- Boolean query language with `AND` (`&`), `OR` (`|`), and `NOT` (`!`) operators.
- Phrase search for exact multi-word matches such as `"machine learning"`.
- Wildcard search backed by a k-gram index for patterns such as `pyth*` or `*learning*`.
- TF-IDF ranking for ordering matched documents by relevance.
- Positional inverted indexing for phrase and proximity-aware matching.
- JSON-based persistence for the registry and generated indexes.
- Verbose output with `-v` to print matching document content with highlighted query terms.
- Runtime document registration through `:add <path>`, which updates the registry for the next indexing run.

## Project Layout

```text
simple-search-engine/
├── ir_documents/                 Sample corpus used by the engine
├── src/simple_search_engine/
│   ├── __main__.py               CLI entry point
│   ├── config.py                 Project configuration helpers
│   ├── utils.py                  JSON and utility helpers
│   ├── indexing/
│   │   ├── inverted_index.py     Positional inverted index builder
│   │   └── kgram_index.py        K-gram index builder
│   ├── io/
│   │   ├── crawler.py            File hashing helpers
│   │   └── create_json.py        Registry initialization and update
│   ├── query/
│   │   ├── tokenizer.py          Query tokenizer
│   │   ├── parser.py             Recursive-descent parser
│   │   ├── node_types.py         Query AST node types
│   │   ├── evaluater.py          AST evaluator
│   │   └── search_engine.py      Boolean and positional merge logic
│   └── ranking/
│       ├── tfidf_calculator.py    TF-IDF matrix builder
│       └── ranking.py            Relevance ranking
└── tests/                        Pytest suite
```

## Requirements

- Python 3.12 or newer.
- `uv` is recommended for managing the environment, but any Python toolchain that can install the project works.

The project has no runtime dependencies outside the Python standard library. Development only requires `pytest`.

## Installation

```bash
git clone https://github.com/<your-username>/simple-search-engine.git
cd simple-search-engine
uv sync
```

If you prefer `pip`, install the project in editable mode instead:

```bash
pip install -e .
```

## Running the Engine

The CLI is exposed as the `search-engine` command.

```bash
uv run search-engine
```

If the project is installed into your environment, you can also run:

```bash
search-engine
```

On startup, the engine indexes the `.txt` files in `ir_documents/` and writes its generated JSON artifacts in the project root.

## Query Syntax

| Syntax | Meaning | Example |
|---|---|---|
| `word` | Single-term search | `python` |
| `"phrase"` | Exact phrase search | `"search engine"` |
| `a & b` | Both terms must match | `python & web` |
| `a \| b` | Either term may match | `python \| java` |
| `!a` | Exclude matching documents | `!database` |
| `(a \| b) & c` | Group expressions with parentheses | `(python \| java) & web` |
| `pyth*` | Wildcard matching | `pyth*`, `*engine*` |
| `-v` | Print matching document content with highlights | `python -v` |
| `:add <path>` | Register one or more documents for the next indexing run | `:add ./docs/new.txt` |
| `exit` | Quit the CLI | `exit` |

### Examples

```text
Enter a search query: "information retrieval" & python
Enter a search query: (java | python) & !web -v
Enter a search query: mach* & learn*
Enter a search query: :add ./ir_documents/new_paper.txt
```

Note: `:add` updates the document registry, but the new document becomes searchable after the indexes are rebuilt on the next run.

## Generated Files

The engine creates these JSON files in the repository root:

| File | Purpose |
|---|---|
| `.documents_registry.json` | Document metadata, hashes, status, and command history |
| `.invert_index.json` | Positional inverted index (`term -> {doc_id -> [positions]}`) |
| `.tfidf_vectors.json` | TF-IDF vectors (`doc_id -> {term -> score}`) |
| `.kgram_index.json` | K-gram index used for wildcard resolution |

These files are generated at runtime and should remain untracked.

## Testing

```bash
uv run pytest
```

## Roadmap

See [FUTURE_ROADMAP.md](./FUTURE_ROADMAP.md) for the planned follow-up work, including LLM integration and machine-learning features built from scratch.

## Notes

- The bundled corpus lives in `ir_documents/`.
- The repository does not currently include a `LICENSE` file.
