from __future__ import annotations

from pathlib import Path
from typing import Any

from simple_search_engine.config import AppConfig, get_config
from simple_search_engine.display import display_search_results
from simple_search_engine.indexing.inverted_index import index
from simple_search_engine.indexing.kgram_index import save_kgram_index
from simple_search_engine.io.create_json import add_docs, initialize_or_update_registry
from simple_search_engine.io.loader import load_resources
from simple_search_engine.query.evaluater import QueryEvaluator
from simple_search_engine.query.node_types import extract_query_terms
from simple_search_engine.query.parser import QueryParser
from simple_search_engine.ranking.ranking import rank_documents
from simple_search_engine.ranking.tfidf_calculator import build_tfidf_matrix
from simple_search_engine.utils import JsonWrapper


class SearchEngineCLI:
    def __init__(self) -> None:
        self._config: AppConfig = get_config(Path.cwd())
        self._json_wrapper = JsonWrapper(self._config.io.encoding)

        self._tfidf_matrix: dict[Any, Any] = {}
        self._invert_index: dict[Any, Any] = {}
        self._documents: dict[Any, Any] = {}
        self._kgram_index: dict[Any, Any] = {}

    def _build_indexes(self) -> None:
        paths = self._config.paths
        encoding = self._config.io.encoding
        stop_words = self._config.nlp.stopwords

        initialize_or_update_registry(paths.registry, paths.documents_dir, encoding)
        index(self._json_wrapper, paths.registry, paths.invert_index, encoding, stop_words)
        build_tfidf_matrix(self._json_wrapper, paths.registry, paths.invert_index, paths.tfidf_vectors, encoding)

        self._tfidf_matrix, self._invert_index, self._documents = load_resources(
            self._json_wrapper, paths.registry, paths.invert_index, paths.tfidf_vectors,
        )

        save_kgram_index(self._json_wrapper, paths.kgram_index, self._invert_index)
        self._kgram_index = self._json_wrapper.load(paths.kgram_index)

    def _handle_add_command(self, raw_query: str) -> None:
        files_path_str = raw_query[5:].strip()
        add_docs(
            self._json_wrapper,
            [Path(file_path) for file_path in files_path_str.split(",")],
            self._config.paths.registry,
            self._config.io.encoding,
        )

    def _handle_search(self, raw_query: str, *, verbose: bool) -> None:
        parser = QueryParser(raw_query)
        ast = parser.parse()
        evaluator = QueryEvaluator(self._invert_index, self._tfidf_matrix, self._kgram_index)

        matched_docs = ast.accept(evaluator)
        query_terms = extract_query_terms(ast)

        final_ranked_doc_ids = rank_documents(list(matched_docs.keys()), query_terms, self._tfidf_matrix)

        display_search_results(
            final_ranked_doc_ids, query_terms, self._documents,
            self._tfidf_matrix, verbose, self._config.io.encoding,
        )

    def _repl(self) -> None:
        try:
            while True:
                raw_query = input("\033[92mEnter a search query: \033[0m").strip()

                if raw_query == "exit":
                    print("\033[91mExiting...\033[0m")
                    break

                if not raw_query:
                    continue

                if raw_query.startswith(":add "):
                    self._handle_add_command(raw_query)
                    continue

                verbose = False
                if "-v" in raw_query:
                    verbose = True
                    raw_query = raw_query.replace("-v", "").strip()

                try:
                    self._handle_search(raw_query, verbose=verbose)
                except ValueError as e:
                    print(f"\033[91m{e}\033[0m\n")

        except KeyboardInterrupt:
            print("\n\033[91mExiting...\033[0m")

    def run(self) -> None:
        self._build_indexes()
        self._repl()


def run() -> None:
    SearchEngineCLI().run()
