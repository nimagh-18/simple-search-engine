import hashlib
from pathlib import Path


def get_hash_file(file_path: Path, algoritm: str = "sha256", chunk_size: int = 8192):
    hash_obj = hashlib.new(algoritm)

    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hash_obj.update(chunk)

    return hash_obj.hexdigest()
