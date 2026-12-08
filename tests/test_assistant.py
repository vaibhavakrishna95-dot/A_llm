"""Tests for the CollegeLLM orchestrator."""

from pathlib import Path

from amity_llm.assistant import CollegeLLM
from amity_llm.config import Settings

KB_DIR = Path(__file__).resolve().parents[1] / "data" / "knowledge_base"


def _make_settings() -> Settings:
    return Settings(
        college_name="Amity University Bengaluru",
        llm_provider="extractive",
        knowledge_base_dir=KB_DIR,
        top_k=4,
        min_score=0.08,
        ollama_base_url="http://localhost:11434",
        ollama_model="llama3.2",
        gemini_api_key="",
        gemini_model="gemini-2.5-flash",
        openai_api_key="",
        openai_base_url="https://api.openai.com/v1",
        openai_model="gpt-4o-mini",
    )


def test_assistant_answers_with_citations() -> None:
    assistant = CollegeLLM(settings=_make_settings())
    response = assistant.ask("Are hostels and sports facilities available?")
    assert response.provider == "extractive"
    assert len(response.citations) > 0
    assert "hostel" in response.answer.lower() or "twin-sharing" in response.answer.lower()


def test_assistant_handles_empty_query() -> None:
    assistant = CollegeLLM(settings=_make_settings())
    response = assistant.ask("   ")
    assert response.citations == []
    assert "please enter a question" in response.answer.lower()


def test_assistant_handles_out_of_scope_query() -> None:
    assistant = CollegeLLM(settings=_make_settings())
    response = assistant.ask("zxqvbnm plokijuhy")
    assert response.citations == []
    assert "could not find" in response.answer.lower()
