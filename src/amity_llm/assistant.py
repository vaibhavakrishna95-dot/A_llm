"""High-level CollegeLLM orchestrator combining retrieval, grounding, and generation."""

from __future__ import annotations

from dataclasses import dataclass

from .chunker import DocumentChunk, load_knowledge_base
from .config import Settings
from .llm_backend import LLMBackend, create_backend
from .retriever import HybridRetriever, RetrievalResult


@dataclass(frozen=True)
class Citation:
    """Source citation metadata returned alongside every assistant answer."""

    chunk_id: str
    source_file: str
    section: str
    score: float


@dataclass(frozen=True)
class AssistantResponse:
    """Structured answer payload from `CollegeLLM.ask`."""

    answer: str
    provider: str
    citations: list[Citation]


def build_system_prompt(college_name: str) -> str:
    """Build strict grounding system instructions for the campus assistant."""
    return (
        f"You are the official AI Campus Assistant for {college_name}. "
        "Answer student, parent, and applicant questions clearly and concisely using ONLY "
        "the provided campus knowledge base context. "
        "If the context does not contain exact figures (such as current-year tuition fees or "
        "specific deadline dates), state that clearly and advise checking the official "
        f"{college_name} admissions portal. Always cite the source document or section."
    )


class CollegeLLM:
    """Domain-specific RAG assistant for a college campus."""

    def __init__(self, settings: Settings | None = None, backend: LLMBackend | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.backend = backend or create_backend(self.settings)
        self.system_prompt = build_system_prompt(self.settings.college_name)
        self.chunks: list[DocumentChunk] = []
        self.retriever: HybridRetriever | None = None
        self.reindex()

    def reindex(self) -> int:
        """Reload markdown documents from disk and rebuild the hybrid search index."""
        self.chunks = load_knowledge_base(self.settings.knowledge_base_dir)
        self.retriever = HybridRetriever(self.chunks)
        return len(self.chunks)

    def retrieve(self, question: str) -> list[RetrievalResult]:
        """Run hybrid retrieval against the indexed campus chunks."""
        if self.retriever is None:
            self.reindex()
        assert self.retriever is not None
        return self.retriever.search(
            query=question,
            top_k=self.settings.top_k,
            min_score=self.settings.min_score,
        )

    def ask(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> AssistantResponse:
        """Answer a user question with retrieved campus context and citations."""
        cleaned = question.strip()
        if not cleaned:
            return AssistantResponse(
                answer="Please enter a question about programs, admissions, facilities, or campus life.",
                provider=self.backend.provider_name,
                citations=[],
            )

        results = self.retrieve(cleaned)
        if not results:
            return AssistantResponse(
                answer=(
                    f"I could not find matching details in the {self.settings.college_name} "
                    "knowledge base for that query. Try asking about B.Tech, MBA, BBA, Law programs, "
                    "admissions, scholarships, hostels, or campus facilities."
                ),
                provider=self.backend.provider_name,
                citations=[],
            )

        answer = self.backend.generate(
            question=cleaned,
            system_prompt=self.system_prompt,
            results=results,
            history=history,
        )
        citations = [
            Citation(
                chunk_id=r.chunk.chunk_id,
                source_file=r.chunk.source_file,
                section=r.chunk.section,
                score=r.score,
            )
            for r in results
        ]
        return AssistantResponse(
            answer=answer,
            provider=self.backend.provider_name,
            citations=citations,
        )
