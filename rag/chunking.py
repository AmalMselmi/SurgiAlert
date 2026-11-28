"""Cuts documents into overlapping passages that keep their citation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from rag import config

CITATION = ("pmcid", "topic", "title", "authors", "journal", "published", "license", "url")
MIN_WORDS = 30


def split_words(text: str, size: int, overlap: int) -> list[str]:
    if not 0 <= overlap < size:
        raise ValueError("overlap must be smaller than the chunk size")
    words = text.split()
    pieces = []
    for start in range(0, len(words), size - overlap):
        pieces.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return pieces


def build_chunks(sources: pd.DataFrame, folder: Path = config.DOCUMENTS_DIR) -> list[dict]:
    chunks = []
    for row in sources.sort_values("pmcid").to_dict("records"):
        path = folder / f"{row['pmcid']}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: python -m rag.cli download")
        content = path.read_text(encoding="utf-8")
        if hashlib.sha256(content.encode("utf-8")).hexdigest() != row["sha256"]:
            raise ValueError(f"{path} changed after download. Run the download again.")
        document = json.loads(content)
        number = 0
        for section in document["sections"]:
            for text in split_words(section["text"], config.CHUNK_WORDS, config.CHUNK_OVERLAP):
                if len(text.split()) < MIN_WORDS:
                    continue
                chunk = {key: row[key] for key in CITATION}
                chunk.update(id=f"{row['pmcid']}-{number}", section=section["section"],
                             text=text)
                chunks.append(chunk)
                number += 1
    return chunks