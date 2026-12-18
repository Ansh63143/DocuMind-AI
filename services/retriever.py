"""Hybrid semantic + keyword retrieval and query understanding for DocuMind AI."""

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from database.models import ChatMessageRecord, DocumentChunkRecord

if TYPE_CHECKING:
    from services.gemini_service import GeminiService


@dataclass
class RetrievedChunk:
    """A document chunk ranked by retrieval similarity to a user query."""

    chunk_id: str
    document_id: str
    chunk_index: int
    page_number: int
    content: str
    score: float
    document_name: str = ""
    semantic_score: float = 0.0
    keyword_score: float = 0.0


@dataclass
class QueryAnalysis:
    """Structured query understanding and rewritten search terms."""

    original_query: str
    rewritten_query: str
    intent: str  # "focused_query", "holistic_advisory", or "follow_up"
    is_holistic: bool
    used_llm_rewrite: bool = False


_HOLISTIC_PATTERNS: tuple[str, ...] = (
    r"\b(job|jobs|role|roles|career|careers|position|positions|apply|applying|suitable|fit)\b",
    r"\b(resume|cv|portfolio|profile|candidate|strengths|weaknesses|improve|improvement)\b",
    r"\b(skill|skills|learn next|missing|gap|gaps|upskill|roadmap|recommend|suggestion|suggest)\b",
    r"\b(interview|prepare|preparation|questions should i)\b",
    r"\b(about this document|overview|summarize|main topic|key takeaway|what is this)\b",
)

_FOLLOWUP_PATTERNS: tuple[str, ...] = (
    r"\b(it|its|they|them|their|those|these|that|this|above|previous|more about|elaborate|explain further)\b",
    r"^(and|also|what about|how about|why|which ones)\b",
)

_ADVISORY_EXPANSION_MAP: list[tuple[str, str]] = [
    (
        r"\b(job|jobs|role|roles|career|careers|position|apply|suitable|fit|interview)\b",
        "skills technologies programming languages frameworks tools education degree projects experience certifications",
    ),
    (
        r"\b(resume|cv|improve|missing|learn next|gap|gaps|upskill)\b",
        "skills summary experience projects achievements education certifications coursework",
    ),
    (
        r"\b(about|overview|summarize|main|key)\b",
        "introduction overview summary objectives conclusion main topics",
    ),
]


def analyze_and_rewrite_query(
    question: str,
    chat_history: list[ChatMessageRecord] | None = None,
    gemini_service: "GeminiService | None" = None,
    allow_llm_rewrite: bool = True,
) -> QueryAnalysis:
    """
    Analyze user intent, resolve conversational follow-ups, and expand query terms
    for improved semantic + keyword retrieval.
    """
    cleaned = (question or "").strip()
    if not cleaned:
        return QueryAnalysis(
            original_query="",
            rewritten_query="",
            intent="focused_query",
            is_holistic=False,
        )

    lowered = cleaned.lower()
    is_holistic = any(re.search(pat, lowered) for pat in _HOLISTIC_PATTERNS)
    is_followup = bool(chat_history) and (
        len(cleaned.split()) <= 7 or any(re.search(pat, lowered) for pat in _FOLLOWUP_PATTERNS)
    )

    intent = "holistic_advisory" if is_holistic else ("follow_up" if is_followup else "focused_query")
    expansion_terms: list[str] = [cleaned]

    for pattern, extra_terms in _ADVISORY_EXPANSION_MAP:
        if re.search(pattern, lowered):
            expansion_terms.append(extra_terms)

    used_llm = False
    # Only spend an extra LLM call for genuine ambiguous follow-ups when configured
    if (
        allow_llm_rewrite
        and is_followup
        and chat_history
        and gemini_service is not None
        and gemini_service.is_configured()
    ):
        recent_turns = "\n".join(
            f"{'User' if m.role == 'user' else 'Assistant'}: {m.message[:220]}"
            for m in chat_history[-4:]
        )
        rewrite_prompt = (
            "Rewrite the follow-up question into a single standalone search query (max 25 words) "
            "preserving key entities and concepts from the conversation. Return ONLY the rewritten query.\n\n"
            f"Conversation:\n{recent_turns}\n\n"
            f"Follow-up question: {cleaned}"
        )
        try:
            rewritten = gemini_service.generate_text(
                prompt=rewrite_prompt,
                system_instruction="You rewrite follow-up search queries concisely without answering them.",
                temperature=0.0,
            ).strip()
            if rewritten and len(rewritten) <= 240:
                expansion_terms.insert(0, rewritten)
                used_llm = True
                if any(re.search(pat, rewritten.lower()) for pat in _HOLISTIC_PATTERNS):
                    is_holistic = True
        except Exception:
            pass

    # Deterministic context carry-over for follow-ups when LLM rewrite wasn't used
    if is_followup and not used_llm and chat_history:
        prior_user_msgs = [m.message for m in chat_history if m.role == "user"]
        if prior_user_msgs:
            expansion_terms.append(prior_user_msgs[-1][:160])

    rewritten_query = " ".join(dict.fromkeys(expansion_terms))
    return QueryAnalysis(
        original_query=cleaned,
        rewritten_query=rewritten_query,
        intent=intent,
        is_holistic=is_holistic,
        used_llm_rewrite=used_llm,
    )


class TFIDFRetriever:
    """Retrieves the most relevant document chunks using TF-IDF + cosine similarity."""

    def retrieve(
        self,
        query: str,
        chunks: list[DocumentChunkRecord],
        top_k: int = 4,
        min_score: float = 0.01,
    ) -> list[RetrievedChunk]:
        """
        Rank chunks against a query using TF-IDF vectors and cosine similarity.

        Args:
            query: User's natural language question.
            chunks: Stored chunks for the selected document.
            top_k: Maximum number of chunks to return.
            min_score: Minimum cosine similarity threshold to consider a chunk relevant.

        Returns:
            List of RetrievedChunk ordered from highest to lowest similarity score.
        """
        cleaned_query = (query or "").strip()
        if not cleaned_query or not chunks or top_k <= 0:
            return []

        corpus = [chunk.content for chunk in chunks]

        # Build TF-IDF matrix; fall back without stop_words if vocabulary is purely stop words
        try:
            vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            tfidf_matrix = vectorizer.fit_transform(corpus)
        except ValueError:
            try:
                vectorizer = TfidfVectorizer(ngram_range=(1, 2))
                tfidf_matrix = vectorizer.fit_transform(corpus)
            except ValueError:
                return []

        query_vector = vectorizer.transform([cleaned_query])
        similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()

        ranked_indices = similarities.argsort()[::-1]
        results: list[RetrievedChunk] = []

        for idx in ranked_indices[:top_k]:
            score = float(similarities[idx])
            if score < min_score:
                continue
            chunk = chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    content=chunk.content,
                    score=round(score, 4),
                )
            )

        return results


class HybridRetriever:
    """
    Hybrid retriever combining dense semantic similarity (Gemini embeddings or local LSA)
    with keyword + character n-gram TF-IDF similarity.
    """

    def _compute_keyword_scores(self, query: str, corpus: list[str]) -> np.ndarray:
        """Compute blended word + subword TF-IDF cosine similarity scores in [0, 1]."""
        word_scores = np.zeros(len(corpus), dtype=np.float32)
        try:
            word_vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            word_mat = word_vec.fit_transform(corpus)
            word_scores = cosine_similarity(word_vec.transform([query]), word_mat).flatten()
        except ValueError:
            try:
                word_vec = TfidfVectorizer(ngram_range=(1, 2))
                word_mat = word_vec.fit_transform(corpus)
                word_scores = cosine_similarity(word_vec.transform([query]), word_mat).flatten()
            except ValueError:
                pass

        char_scores = np.zeros(len(corpus), dtype=np.float32)
        try:
            char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
            char_mat = char_vec.fit_transform(corpus)
            char_scores = cosine_similarity(char_vec.transform([query]), char_mat).flatten()
        except ValueError:
            pass

        blended = (0.70 * np.clip(word_scores, 0.0, 1.0)) + (0.30 * np.clip(char_scores, 0.0, 1.0))
        return blended.astype(np.float32)

    def _compute_local_lsa_scores(self, query: str, corpus: list[str]) -> np.ndarray:
        """Compute local Latent Semantic Analysis (SVD) cosine similarity as an offline semantic layer."""
        if len(corpus) < 3:
            return np.zeros(len(corpus), dtype=np.float32)
        try:
            vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            mat = vec.fit_transform(corpus)
            n_components = min(16, mat.shape[0] - 1, mat.shape[1] - 1)
            if n_components < 2:
                return np.zeros(len(corpus), dtype=np.float32)
            svd = TruncatedSVD(n_components=n_components, random_state=42)
            doc_latent = svd.fit_transform(mat)
            q_latent = svd.transform(vec.transform([query]))
            sims = cosine_similarity(q_latent, doc_latent).flatten()
            return np.clip(sims, 0.0, 1.0).astype(np.float32)
        except Exception:
            return np.zeros(len(corpus), dtype=np.float32)

    def retrieve(
        self,
        query: str,
        chunks: list[DocumentChunkRecord],
        top_k: int = 6,
        min_score: float = 0.015,
        document_names: dict[str, str] | None = None,
        query_embedding: np.ndarray | None = None,
        chunk_embeddings: np.ndarray | None = None,
        expanded_query: str | None = None,
        is_holistic: bool = False,
    ) -> list[RetrievedChunk]:
        """
        Retrieve and rank chunks using hybrid semantic + keyword scoring.

        For holistic/advisory questions (e.g., resume job matching, skill gaps, document
        overviews), ensures representative chunks are included even when exact question
        keywords do not appear verbatim in the text.
        """
        effective_query = (expanded_query or query or "").strip()
        if not effective_query or not chunks or top_k <= 0:
            return []

        corpus = [chunk.content for chunk in chunks]
        keyword_scores = self._compute_keyword_scores(effective_query, corpus)

        has_dense = (
            query_embedding is not None
            and chunk_embeddings is not None
            and chunk_embeddings.shape[0] == len(chunks)
            and query_embedding.size > 0
        )

        if has_dense:
            q_vec = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
            raw_sem = cosine_similarity(q_vec, chunk_embeddings).flatten()
            semantic_scores = np.clip(raw_sem, 0.0, 1.0).astype(np.float32)
            combined_scores = (0.65 * semantic_scores) + (0.35 * keyword_scores)
        else:
            semantic_scores = self._compute_local_lsa_scores(effective_query, corpus)
            if float(np.max(semantic_scores)) > 0:
                combined_scores = (0.45 * semantic_scores) + (0.55 * keyword_scores)
            else:
                combined_scores = keyword_scores

        effective_top_k = max(top_k, min(6, len(chunks))) if is_holistic else min(top_k, len(chunks))
        ranked_indices = np.argsort(combined_scores)[::-1]
        doc_name_map = document_names or {}

        results: list[RetrievedChunk] = []
        selected_indices: set[int] = set()

        for idx in ranked_indices[:effective_top_k]:
            i = int(idx)
            score = float(combined_scores[i])
            if not is_holistic and score < min_score:
                continue
            chunk = chunks[i]
            selected_indices.add(i)
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    content=chunk.content,
                    score=round(score, 4),
                    document_name=doc_name_map.get(chunk.document_id, ""),
                    semantic_score=round(float(semantic_scores[i]), 4),
                    keyword_score=round(float(keyword_scores[i]), 4),
                )
            )

        # For holistic/advisory queries, guarantee at least the opening context chunks
        # across selected documents so skills/headers/summaries are never missed.
        if is_holistic and len(results) < effective_top_k:
            for i, chunk in enumerate(chunks):
                if i in selected_indices:
                    continue
                results.append(
                    RetrievedChunk(
                        chunk_id=chunk.id,
                        document_id=chunk.document_id,
                        chunk_index=chunk.chunk_index,
                        page_number=chunk.page_number,
                        content=chunk.content,
                        score=round(float(combined_scores[i]), 4),
                        document_name=doc_name_map.get(chunk.document_id, ""),
                        semantic_score=round(float(semantic_scores[i]), 4),
                        keyword_score=round(float(keyword_scores[i]), 4),
                    )
                )
                if len(results) >= effective_top_k:
                    break

        return results
