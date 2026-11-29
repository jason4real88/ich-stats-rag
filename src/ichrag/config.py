"""Paths and settings. Every value can be overridden with an environment variable."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("ICHRAG_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = Path(os.environ.get("ICHRAG_DATA", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
CHUNK_DIR = DATA_DIR / "chunks"
INDEX_DIR = DATA_DIR / "index"
SOURCES_FILE = ROOT / "sources.yaml"

# Retrieval
EMBED_MODEL = os.environ.get("ICHRAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
DEFAULT_CHUNK_WORDS = int(os.environ.get("ICHRAG_CHUNK_WORDS", "250"))
DEFAULT_OVERLAP_WORDS = int(os.environ.get("ICHRAG_OVERLAP_WORDS", "50"))
DEFAULT_TOP_K = int(os.environ.get("ICHRAG_TOP_K", "5"))

# Generation (Claude API). Credentials come from the environment (ANTHROPIC_API_KEY or an `ant auth login` profile).
ANSWER_MODEL = os.environ.get("ICHRAG_ANSWER_MODEL", "claude-opus-5-5")
ANSWER_EFFORT = os.environ.get("ICHRAG_ANSWER_EFFORT", "medium")
JUDGE_MODEL = os.environ.get("ICHRAG_JUDGE_MODEL", "claude-opus-5-5")
JUDGE_EFFORT = os.environ.get("ICHRAG_JUDGE_EFFORT", "low")


def load_sources() -> list[dict]:
    with open(SOURCES_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)["documents"]


def source_lookup() -> dict[str, dict]:
    return {d["id"]: d for d in load_sources()}
