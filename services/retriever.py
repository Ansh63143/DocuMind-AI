"""TF-IDF and cosine similarity retriever for document chunks."""

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from database.models import DocumentChunkRecord


@dataclass
class RetrievedChunk:
    """A document chunk ranked by cosine similarity to a user query."""

    chunk_id: str
    document_id: str
    chunk_index: int
    page_number: int
    content: str
    score: float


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
