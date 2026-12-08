"""Pluggable LLM generation backends (Extractive, Ollama, Gemini, OpenAI)."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

import requests

from .config import Settings
from .retriever import RetrievalResult


class LLMBackend(ABC):
    """Abstract interface for generating grounded college assistant responses."""

    provider_name: str

    @abstractmethod
    def generate(
        self,
        question: str,
        system_prompt: str,
        results: list[RetrievalResult],
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """Generate an answer grounded in `results`."""


def format_context(results: list[RetrievalResult]) -> str:
    """Format retrieved chunks into a numbered context block for LLM prompts."""
    blocks: list[str] = []
    for i, item in enumerate(results, start=1):
        blocks.append(
            f"[Source {i}: {item.chunk.source_file} | {item.chunk.section}]\n{item.chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


class ExtractiveBackend(LLMBackend):
    """Zero-dependency offline backend that synthesizes cited answers from retrieved chunks."""

    provider_name = "extractive"

    def generate(
        self,
        question: str,
        system_prompt: str,
        results: list[RetrievalResult],
        history: list[dict[str, str]] | None = None,
    ) -> str:
        if not results:
            return (
                "I could not find relevant information in the campus knowledge base for that question. "
                "Please ask about Amity University Bengaluru programs, admissions, campus facilities, "
                "hostels, scholarships, or placements."
            )

        lines: list[str] = []
        seen_sections: set[str] = set()
        for item in results[:3]:
            key = f"{item.chunk.source_file}:{item.chunk.section}"
            if key in seen_sections:
                continue
            seen_sections.add(key)

            # Strip the prepended heading line from chunk text for cleaner presentation.
            body_lines = item.chunk.text.splitlines()[1:]
            body = "\n".join(body_lines).strip()
            if not body:
                continue
            # Clean markdown bold markers lightly only when formatting summary headers.
            lines.append(f"**{item.chunk.section}** *({item.chunk.source_file})*\n{body}")

        answer = "\n\n".join(lines)
        answer += (
            "\n\n*Note: Generated in offline `extractive` mode directly from retrieved campus documents. "
            "Set `LLM_PROVIDER` to `ollama`, `gemini`, or `openai` for conversational LLM synthesis.*"
        )
        return re.sub(r"\n{3,}", "\n\n", answer).strip()


class OllamaBackend(LLMBackend):
    """Calls a local Ollama server via `/api/chat`."""

    provider_name = "ollama"

    def __init__(self, base_url: str, model: str, timeout: int = 60) -> None:
        self.base_url = base_url
        self.model = model
        self.timeout = timeout

    def generate(
        self,
        question: str,
        system_prompt: str,
        results: list[RetrievalResult],
        history: list[dict[str, str]] | None = None,
    ) -> str:
        context = format_context(results)
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if history:
            messages.extend(history[-6:])
        messages.append(
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            }
        )

        resp = requests.post(
            f"{self.base_url}/api/chat",
            json={"model": self.model, "messages": messages, "stream": False},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["message"]["content"].strip()


class GeminiBackend(LLMBackend):
    """Calls the Google Gemini `generateContent` REST endpoint."""

    provider_name = "gemini"

    def __init__(self, api_key: str, model: str, timeout: int = 60) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY must be set when LLM_PROVIDER=gemini.")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def generate(
        self,
        question: str,
        system_prompt: str,
        results: list[RetrievalResult],
        history: list[dict[str, str]] | None = None,
    ) -> str:
        context = format_context(results)
        history_block = ""
        if history:
            turns = [f"{m['role'].capitalize()}: {m['content']}" for m in history[-4:]]
            history_block = "Recent conversation:\n" + "\n".join(turns) + "\n\n"

        prompt = (
            f"{history_block}Context from campus knowledge base:\n{context}\n\n"
            f"Student Question: {question}"
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        resp = requests.post(
            url,
            params={"key": self.api_key},
            json={
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2},
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()


class OpenAIBackend(LLMBackend):
    """Calls OpenAI or any OpenAI-compatible `/chat/completions` API."""

    provider_name = "openai"

    def __init__(self, api_key: str, base_url: str, model: str, timeout: int = 60) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY must be set when LLM_PROVIDER=openai.")
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.timeout = timeout

    def generate(
        self,
        question: str,
        system_prompt: str,
        results: list[RetrievalResult],
        history: list[dict[str, str]] | None = None,
    ) -> str:
        context = format_context(results)
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if history:
            messages.extend(history[-6:])
        messages.append(
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            }
        )

        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "messages": messages, "temperature": 0.2},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()


def create_backend(settings: Settings) -> LLMBackend:
    """Instantiate the configured LLM backend from `Settings`."""
    provider = settings.llm_provider
    if provider == "extractive":
        return ExtractiveBackend()
    if provider == "ollama":
        return OllamaBackend(base_url=settings.ollama_base_url, model=settings.ollama_model)
    if provider == "gemini":
        return GeminiBackend(api_key=settings.gemini_api_key, model=settings.gemini_model)
    if provider == "openai":
        return OpenAIBackend(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.openai_model,
        )
    raise ValueError(
        f"Unsupported LLM_PROVIDER '{provider}'. Choose from: extractive, ollama, gemini, openai."
    )
