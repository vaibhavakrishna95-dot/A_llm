"""Tests for Markdown chunking and hybrid BM25 + TF-IDF retrieval."""

from pathlib import Path

from amity_llm.chunker import load_knowledge_base
from amity_llm.retriever import HybridRetriever

KB_DIR = Path(__file__).resolve().parents[1] / "data" / "knowledge_base"


def test_knowledge_base_loads_chunks() -> None:
    chunks = load_knowledge_base(KB_DIR)
    assert len(chunks) >= 10
    assert any("Devanahalli" in c.text for c in chunks)


def test_retriever_finds_location() -> None:
    chunks = load_knowledge_base(KB_DIR)
    retriever = HybridRetriever(chunks)
    results = retriever.search("Where is Amity University Bengaluru located?", top_k=3)
    assert results
    assert any("562110" in r.chunk.text or "Devanahalli" in r.chunk.text for r in results)


def test_retriever_finds_btech_specializations() -> None:
    chunks = load_knowledge_base(KB_DIR)
    retriever = HybridRetriever(chunks)
    results = retriever.search("B.Tech AI and Machine Learning specializations", top_k=3)
    assert results
    assert any("Artificial Intelligence" in r.chunk.text for r in results)


def test_retriever_rejects_unrelated_noise() -> None:
    chunks = load_knowledge_base(KB_DIR)
    retriever = HybridRetriever(chunks)
    results = retriever.search("quantum flux banana spacecraft xyzzy", top_k=3)
    assert results == []
