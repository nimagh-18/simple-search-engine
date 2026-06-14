from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from simple_search_engine.config import get_config
from simple_search_engine.indexing.inverted_index import index
from simple_search_engine.indexing.kgram_index import save_kgram_index
from simple_search_engine.io.crawler import get_hash_file
from simple_search_engine.io.create_json import initialize_or_update_registry
from simple_search_engine.query.evaluater import QueryEvaluator
from simple_search_engine.query.parser import AndNode, Node, NotNode, OrNode, PhraseNode, QueryParser, WordNode
from simple_search_engine.ranking.ranking import rank_documents
from simple_search_engine.ranking.tfidf_calculator import build_tfidf_matrix
from simple_search_engine.utils import JsonWrapper


def load_resources(json_wrapper: JsonWrapper, registry_path: Path, inverted_index_path: Path, tfidf_vectors_path: Path):
    if not Path(tfidf_vectors_path).exists() or not registry_path.exists():
        raise FileNotFoundError("please run the indexing process first to generate the necessary files.")

    tfidf_matrix = json_wrapper.load(Path(tfidf_vectors_path))

    registry = json_wrapper.load(registry_path)

    invert_index = json_wrapper.load(inverted_index_path)

    return tfidf_matrix, invert_index, registry["documents"]


def print_doc_content(doc_path: Path, query_terms: list[str], encoding: str) -> None:
    try:
        with doc_path.open(encoding=encoding) as file:
            token_chars: list[str] = []

            print()
            print("\033[1mDocument Content with Highlighted Terms:\033[0m")
            print("-" * 40)

            search_set = set(query_terms)

            while char := file.read(1):
                if char.isalnum():
                    token_chars.append(char)
                    continue

                if token_chars:
                    token = "".join(token_chars)
                    if token.lower() in search_set:
                        print(f"\033[93m{token}\033[0m", end="")
                    else:
                        print(token, end="")
                    token_chars = []

                print(char, end="")

            if token_chars:
                token = "".join(token_chars)
                if token.lower() in search_set:
                    print(f"\033[93m{token}\033[0m", end="")
                else:
                    print(token, end="")

            print()
            print("-" * 100)
            print()

    except Exception as e:
        print(f"    Error reading document content: {e}")


def add_docs(json_wrapper: JsonWrapper, file_paths: list[Path], registry_path: Path, encoding: str) -> None:
    content = json_wrapper.load(registry_path)

    def add_single_document_to_engine(file_path: Path) -> None:
        if not file_path.is_file():
            print(f"    Error: {file_path} is not a valid file.")
            return

        docs = content.get("documents", {})
        command_history = content.get("command_history", [])

        doc_id = max(docs.keys()) + 1 if docs else 1

        docs[doc_id] = {
            "original_path": file_path.absolute(),
            "added_at": datetime.now().isoformat(),
            "file_hash": get_hash_file(file_path),
            "file_size": file_path.stat().st_size,
            "last_modified": datetime.fromtimestamp(file_path.stat().st_mtime).isoformat(),
            "last_indexed_at": None,
            "status": "pending indexing",
            "metadata": {
                "title": file_path.name,
                "type": file_path.suffix,
            },
        }

        command_history.append({
            "timestamp": datetime.now().isoformat(),
            "command": "add",
            "doc_id": doc_id,
            "path": file_path.absolute(),
        })

        content["documents"] = docs
        content["command_history"] = command_history

    for file_path in file_paths:
        print(f"Adding document: {file_path}")

        try:
            add_single_document_to_engine(file_path)
        except Exception as e:
            print(f"    Error adding document: {e}")

    with registry_path.open("w", encoding=encoding) as f:
        json.dump(content, f, indent=4)


def extract_query_terms(node: Node) -> list[str]:
    if isinstance(node, WordNode):
        return [node.word]

    if isinstance(node, PhraseNode):
        return node.phrase.split()

    if isinstance(node, (AndNode, OrNode)):
        return extract_query_terms(node.left) + extract_query_terms(node.right)

    if isinstance(node, NotNode):
        return []

    return []


def main():
    app_config = get_config(Path.cwd())

    documents_dir = app_config.paths.documents_dir
    registry_path = app_config.paths.registry
    inverted_index_path = app_config.paths.invert_index
    tfidf_vectors_path = app_config.paths.tfidf_vectors
    kgram_index_path = app_config.paths.kgram_index
    stop_words = app_config.nlp.stopwords
    encoding = app_config.io.encoding

    json_wrapper = JsonWrapper(encoding)

    initialize_or_update_registry(registry_path, documents_dir, encoding)
    index(json_wrapper, registry_path, inverted_index_path, encoding, stop_words)

    build_tfidf_matrix(json_wrapper, registry_path, inverted_index_path, tfidf_vectors_path, encoding)

    tfidf_matrix, invert_index, documents = load_resources(
        json_wrapper,
        registry_path,
        inverted_index_path,
        tfidf_vectors_path,
    )

    save_kgram_index(json_wrapper, kgram_index_path, invert_index)
    kgram_index = json_wrapper.load(kgram_index_path)

    try:
        while True:
            raw_query = input("\033[92mEnter a search query: \033[0m").strip()

            if raw_query == "exit":
                print("\033[91mExiting...\033[0m")
                break

            if not raw_query:
                continue

            if raw_query.startswith(":add "):
                files_path_str = raw_query[5:].strip()
                add_docs(
                    json_wrapper,
                    [Path(file_path) for file_path in files_path_str.split(",")],
                    registry_path,
                    encoding,
                )
                continue

            verbose = False
            if "-v" in raw_query:
                verbose = True
                raw_query = raw_query.replace("-v", "").strip()

            try:
                parser = QueryParser(raw_query)
                ast = parser.parse()
                evaluator = QueryEvaluator(invert_index, tfidf_matrix, kgram_index)

                matched_docs = ast.accept(evaluator)
                query_terms = extract_query_terms(ast)

                final_ranked_doc_ids = rank_documents(list(matched_docs.keys()), query_terms, tfidf_matrix)

                if not final_ranked_doc_ids:
                    print(f"\n🔍 Found {len(final_ranked_doc_ids)} documents matching the query:")

                    continue

                for rank, doc_id in enumerate(final_ranked_doc_ids, 1):
                    doc_info = documents.get(doc_id, {})
                    doc_metadata = doc_info.get("metadata", {})
                    doc_path = doc_info.get("original_path")

                    title = doc_metadata.get("title", f"Document {doc_id}")
                    doc_vector = tfidf_matrix.get(doc_id, {})

                    score = sum(doc_vector.get(term, 0.0) for term in query_terms)

                    print(
                        f" \033[1;95m{rank}.\033[0m [\033[1;96mID: {doc_id}\033[0m] {title} -> Relevance Score: {score:.4f}",
                    )
                    print(f"    Path: {doc_path}")

                    if verbose:
                        print_doc_content(Path(doc_path), query_terms, encoding)
                print()

            except ValueError as e:
                print(f"\033[91m{e}\033[0m\n")

    except KeyboardInterrupt:
        print("\n\033[91mExiting...\033[0m")


if __name__ == "__main__":
    main()
