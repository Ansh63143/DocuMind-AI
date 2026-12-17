"""Unit tests for TF-IDF and cosine similarity retrieval."""

from database.models import DocumentChunkRecord
from services.retriever import TFIDFRetriever


def _make_sample_chunks() -> list[DocumentChunkRecord]:
    return [
        DocumentChunkRecord(
            id="c1",
            document_id="doc1",
            chunk_index=0,
            page_number=1,
            content="SQLite is a lightweight relational database stored as a single local file.",
            char_count=74,
        ),
        DocumentChunkRecord(
            id="c2",
            document_id="doc1",
            chunk_index=1,
            page_number=2,
            content="TF-IDF converts text chunks into sparse numerical vectors for cosine similarity search.",
            char_count=87,
        ),
        DocumentChunkRecord(
            id="c3",
            document_id="doc1",
            chunk_index=2,
            page_number=3,
            content="Cloud deployment enables high availability and automatic scaling for enterprise teams.",
            char_count=86,
        ),
    ]


def test_retriever_returns_most_relevant_chunk() -> None:
    """Querying about cosine similarity must rank the TF-IDF chunk first with page 2."""
    retriever = TFIDFRetriever()
    chunks = _make_sample_chunks()

    results = retriever.retrieve("How does TF-IDF cosine similarity work?", chunks, top_k=2)

    assert len(results) >= 1
    assert results[0].chunk_id == "c2"
    assert results[0].page_number == 2
    assert results[0].score > 0


def test_retriever_handles_missing_context_and_empty_inputs() -> None:
    """Unrelated queries or empty chunk lists return no relevant matches."""
    retriever = TFIDFRetriever()
    chunks = _make_sample_chunks()

    unrelated = retriever.retrieve("quantum photosynthesis astrophysics", chunks, top_k=4)
    assert unrelated == []
    assert retriever.retrieve("anything", [], top_k=4) == []
    assert retriever.retrieve("   ", chunks, top_k=4) == []
