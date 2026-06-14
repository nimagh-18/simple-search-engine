from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PathConfig:
    base_dir: Path

    @property
    def registry(self) -> Path:
        return self.base_dir / ".documents_registry.json"

    @property
    def tfidf_vectors(self) -> Path:
        return self.base_dir / ".tfidf_vectors.json"

    @property
    def invert_index(self) -> Path:
        return self.base_dir / ".invert_index.json"

    @property
    def kgram_index(self) -> Path:
        return self.base_dir / ".kgram_index.json"

    @property
    def documents_dir(self) -> Path:
        return self.base_dir / "ir_documents"


@dataclass(frozen=True)
class NLPConfig:
    stopwords: frozenset[str] = field(
        default_factory=lambda: frozenset({"the", "is", "at", "which", "on", "and", "a", "an", "to", "in", "of"}),
    )


@dataclass(frozen=True)
class IOConfig:
    encoding: str = "utf-8"


@dataclass(frozen=True)
class AppConfig:
    paths: PathConfig
    nlp: NLPConfig = field(default_factory=NLPConfig)
    io: IOConfig = field(default_factory=IOConfig)


def get_config(base_dir: Path) -> AppConfig:
    return AppConfig(PathConfig(base_dir))
