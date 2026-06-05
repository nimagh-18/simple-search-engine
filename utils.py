import json
from pathlib import Path
from typing import Any

from config import ENCODING_UTF8


class JsonLoader:
    @staticmethod
    def load(json_path: Path) -> dict[Any, Any]:
        def convert_keys(data: dict[str, Any]) -> dict[Any, Any]:
            return {int(k) if k.isdigit() else k: v for k, v in data.items()}

        with json_path.open(encoding=ENCODING_UTF8) as jf:
            return json.load(jf, object_hook=convert_keys)
