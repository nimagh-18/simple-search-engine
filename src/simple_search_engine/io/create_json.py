from __future__ import annotations

import json
from datetime import datetime
from typing import TYPE_CHECKING

from simple_search_engine.io.crawler import get_hash_file

if TYPE_CHECKING:
    from pathlib import Path

    from simple_search_engine.utils import JsonWrapper


def initialize_or_update_registry(registry_path: Path, document_dir: Path, encoding: str):
    def get_json_content(version: float, last_updated: str, total_documents: int):
        return {
            "index_metadata": {"version": version, "last_updated": last_updated, "total_documents": total_documents},
            "documents": {},
            "command_history": [],
        }

    if registry_path.exists():
        with registry_path.open(encoding=encoding) as jf:
            try:
                json_content = json.load(jf)
            except json.JSONDecodeError:
                json_content = get_json_content(1.0, "", 0)
    else:
        json_content = get_json_content(1.0, datetime.now().isoformat(), 0)

    existing_docs = json_content["documents"]
    current_id_counter = max(int(k) for k in existing_docs) if existing_docs else 0

    registered_paths = {doc_info["original_path"] for doc_info in existing_docs.values()}

    for file in document_dir.iterdir():
        if file.is_file() and file.suffix == ".txt":
            file_path = file.absolute()

            if str(file_path) in registered_paths:
                continue

            file_stat = file.stat()
            last_modified = datetime.fromtimestamp(file_stat.st_mtime).isoformat()

            current_id_counter += 1
            str_doc_id = str(current_id_counter)

            json_content["documents"][str_doc_id] = {
                "original_path": str(file_path),
                "added_at": datetime.now().isoformat(),
                "file_hash": get_hash_file(file_path),
                "file_size": file_stat.st_size,
                "last_modified": last_modified,
                "last_indexed_at": None,
                "status": "pending indexing",
                "metadata": {"title": file.name, "type": file.suffix},
            }

            json_content["command_history"].append({
                "timestamp": datetime.now().isoformat(),
                "command": "add",
                "doc_id": str_doc_id,
                "path": str(file_path),
            })

    json_content["index_metadata"]["total_documents"] = len(json_content["documents"])
    json_content["index_metadata"]["last_updated"] = datetime.now().isoformat()

    with registry_path.open(mode="w", encoding=encoding) as jf:
        json.dump(json_content, jf, indent=4)
        print(f"Registry updated! Total documents in catalog: {json_content['index_metadata']['total_documents']}\n")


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
