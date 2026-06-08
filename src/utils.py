import itertools
import json
from collections.abc import Generator, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def get_batched_terms(terms: Iterable[str]) -> Generator[tuple[str, str], None, None]:
    yield from itertools.pairwise(terms)


@dataclass
class JsonWrapper:
    encoding: str

    def load(self, json_path: Path) -> dict[Any, Any]:
        def convert_keys(data: dict[str, Any]) -> dict[Any, Any]:
            return {int(k) if k.isdigit() else k: v for k, v in data.items()}

        with json_path.open(encoding=self.encoding) as jf:
            return json.load(jf, object_hook=convert_keys)

    def save(self, json_path: Path, data: dict[Any, Any]):
        with json_path.open("w", encoding=self.encoding) as jf:
            json.dump(data, jf, indent=2)
