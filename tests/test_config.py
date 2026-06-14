"""
Tests for config.py
==================
Tests for PathConfig, NLPConfig, IOConfig, AppConfig and get_config.
"""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from simple_search_engine.config import AppConfig, IOConfig, NLPConfig, PathConfig, get_config


# ══════════════════════════════════════════════════════════════════════════════
# PathConfig
# ══════════════════════════════════════════════════════════════════════════════


class TestPathConfig:
    """Test all PathConfig properties."""

    def test_registry_path(self):
        pc = PathConfig(Path("/project"))
        assert pc.registry == Path("/project/.documents_registry.json")

    def test_tfidf_vectors_path(self):
        pc = PathConfig(Path("/project"))
        assert pc.tfidf_vectors == Path("/project/.tfidf_vectors.json")

    def test_invert_index_path(self):
        pc = PathConfig(Path("/project"))
        assert pc.invert_index == Path("/project/.invert_index.json")

    def test_kgram_index_path(self):
        pc = PathConfig(Path("/project"))
        assert pc.kgram_index == Path("/project/.kgram_index.json")

    def test_documents_dir_path(self):
        pc = PathConfig(Path("/project"))
        assert pc.documents_dir == Path("/project/ir_documents")

    def test_relative_base_dir(self):
        """Test with a relative path."""
        pc = PathConfig(Path("my_project"))
        assert pc.registry == Path("my_project/.documents_registry.json")

    def test_frozen_instance(self):
        """PathConfig should be frozen and immutable."""
        pc = PathConfig(Path("/project"))
        with pytest.raises(FrozenInstanceError):
            pc.base_dir = Path("/other")


# ══════════════════════════════════════════════════════════════════════════════
# NLPConfig
# ══════════════════════════════════════════════════════════════════════════════


class TestNLPConfig:
    """Test NLPConfig and default values."""

    def test_default_stopwords_exist(self):
        nlp = NLPConfig()
        assert "the" in nlp.stopwords
        assert "is" in nlp.stopwords
        assert "and" in nlp.stopwords

    def test_default_stopwords_type(self):
        nlp = NLPConfig()
        assert isinstance(nlp.stopwords, frozenset)

    def test_default_stopwords_count(self):
        """Default stopwords count should be 11."""
        nlp = NLPConfig()
        assert len(nlp.stopwords) == 11

    def test_custom_stopwords(self):
        nlp = NLPConfig(stopwords=frozenset({"foo", "bar"}))
        assert nlp.stopwords == frozenset({"foo", "bar"})

    def test_frozen_instance(self):
        nlp = NLPConfig()
        with pytest.raises(FrozenInstanceError):
            nlp.stopwords = frozenset()


# ══════════════════════════════════════════════════════════════════════════════
# IOConfig
# ══════════════════════════════════════════════════════════════════════════════


class TestIOConfig:
    """Test IOConfig."""

    def test_default_encoding(self):
        io_cfg = IOConfig()
        assert io_cfg.encoding == "utf-8"

    def test_custom_encoding(self):
        io_cfg = IOConfig(encoding="ascii")
        assert io_cfg.encoding == "ascii"

    def test_frozen_instance(self):
        io_cfg = IOConfig()
        with pytest.raises(FrozenInstanceError):
            io_cfg.encoding = "latin-1"


# ══════════════════════════════════════════════════════════════════════════════
# AppConfig
# ══════════════════════════════════════════════════════════════════════════════


class TestAppConfig:
    """Test AppConfig — composition of all configs."""

    def test_defaults(self):
        app = AppConfig(PathConfig(Path("/p")))
        assert app.nlp.stopwords  # should have default value
        assert app.io.encoding == "utf-8"

    def test_custom_nlp_and_io(self):
        app = AppConfig(
            paths=PathConfig(Path("/p")),
            nlp=NLPConfig(stopwords=frozenset({"x"})),
            io=IOConfig(encoding="ascii"),
        )
        assert app.nlp.stopwords == frozenset({"x"})
        assert app.io.encoding == "ascii"

    def test_paths_accessible(self):
        app = AppConfig(PathConfig(Path("/p")))
        assert app.paths.registry == Path("/p/.documents_registry.json")

    def test_frozen_instance(self):
        app = AppConfig(PathConfig(Path("/p")))
        with pytest.raises(FrozenInstanceError):
            app.paths = PathConfig(Path("/other"))


# ══════════════════════════════════════════════════════════════════════════════
# get_config
# ══════════════════════════════════════════════════════════════════════════════


class TestGetConfig:
    """Test the get_config factory function."""

    def test_returns_app_config(self):
        cfg = get_config(Path("/my_project"))
        assert isinstance(cfg, AppConfig)

    def test_base_dir_propagated(self):
        cfg = get_config(Path("/my_project"))
        assert cfg.paths.base_dir == Path("/my_project")

    def test_defaults_applied(self):
        cfg = get_config(Path("/x"))
        assert "the" in cfg.nlp.stopwords
        assert cfg.io.encoding == "utf-8"
