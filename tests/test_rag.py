import pytest

from src.knowledge_assistant.document_processing import (
    clean_text,
    chunk_text,
    build_chunks,
)

from src.knowledge_assistant.search import (
    bm25_search,
    reciprocal_rank_fusion,
    tokenize,
)

from src.knowledge_assistant.rag import (
    FALLBACK_ANSWER,
    generate_answer,
)


def test_clean_text():
    result = clean_text("  Enterprise   AI \n customer data  ")

    assert result == "Enterprise AI customer data"


def test_chunk_text():
    text = "one two three four five six seven eight nine ten"

    chunks = chunk_text(
        text,
        chunk_size=5,
        overlap=2,
    )

    assert len(chunks) == 3
    assert chunks[0] == "one two three four five"
    assert chunks[1] == "four five six seven eight"
    assert chunks[2] == "seven eight nine ten"


def test_chunk_validation():
    with pytest.raises(ValueError):
        chunk_text("sample text", chunk_size=5, overlap=5)


def test_build_chunks_metadata():
    documents = [
        {
            "text": "Customer service supports customer retention.",
            "source": "customer_policy.txt",
            "file_type": ".txt",
        }
    ]

    chunks = build_chunks(
        documents,
        chunk_size=5,
        overlap=1,
    )

    assert chunks
    assert chunks[0]["source"] == "customer_policy.txt"
    assert chunks[0]["file_type"] == ".txt"
    assert "chunk_id" in chunks[0]


def test_tokenize():
    tokens = tokenize("Customer DATA, revenue 2025!")

    assert tokens == ["customer", "data", "revenue", "2025"]


def test_bm25_search():
    documents = [
        {
            "text": "Customer churn prediction using customer data",
            "source": "customer.txt",
            "chunk_id": 0,
        },
        {
            "text": "Revenue forecast and sales reporting",
            "source": "sales.txt",
            "chunk_id": 0,
        },
    ]

    results = bm25_search(
        "customer churn",
        documents,
        limit=2,
    )

    assert results
    assert results[0]["source"] == "customer.txt"


def test_reciprocal_rank_fusion():
    first = {
        "text": "Customer churn prediction",
        "source": "customer.txt",
        "chunk_id": 0,
    }

    second = {
        "text": "Sales revenue forecast",
        "source": "sales.txt",
        "chunk_id": 0,
    }

    results = reciprocal_rank_fusion(
        [
            [first, second],
            [second, first],
        ]
    )

    assert len(results) == 2
    assert results[0]["rrf_score"] > 0


def test_rag_fallback_without_documents():
    result = generate_answer(
        "What is the customer churn policy?",
        [],
    )

    assert result["answer"] == FALLBACK_ANSWER
    assert result["sources"] == []
    assert result["estimated_cost"] == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
