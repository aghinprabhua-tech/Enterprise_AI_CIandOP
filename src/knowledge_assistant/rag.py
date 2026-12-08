import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from src.knowledge_assistant.document_processing import (
    DOCUMENT_DIR,
    load_documents,
    build_chunks,
    embed_texts,
)
from src.knowledge_assistant.search import (
    index_chunks,
    hybrid_search,
    load_all_chunks,
    reciprocal_rank_fusion,
)

FALLBACK_ANSWER = "I don't have information on that."

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

OPENROUTER_MODEL = os.getenv(
    "OPENROUTER_MODEL",
    "openai/gpt-4o-mini",
)


def get_openai_client():
    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key or api_key == "your_existing_api_key":
        raise ValueError("Set a valid OPENROUTER_API_KEY in the project .env file.")

    return OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
    )


def llm_call(prompt: str) -> str:
    client = get_openai_client()

    response = client.chat.completions.create(
        model=OPENROUTER_MODEL,
        messages=[
            {
                "role": "system",
                "content": "Answer accurately using the supplied context.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content or FALLBACK_ANSWER


def ingest_corpus(directory=DOCUMENT_DIR) -> int:
    documents = load_documents(directory)

    if not documents:
        print("No supported documents found.")
        return 0

    chunks = build_chunks(documents)

    if not chunks:
        print("No document chunks created.")
        return 0

    vectors = embed_texts([chunk["text"] for chunk in chunks])

    count = index_chunks(chunks, vectors)

    print(f"Indexed {count} document chunks.")
    return count


def rewrite_query(query: str) -> str:
    prompt = (
        "Rewrite this enterprise knowledge question as a clear "
        "search query. Return only the rewritten query:\n"
        f"{query}"
    )

    try:
        return llm_call(prompt).strip()
    except Exception:
        return query


def generate_hypothetical_document(query: str) -> str:
    prompt = (
        "Write a short hypothetical passage that could answer "
        "this enterprise knowledge question:\n"
        f"{query}"
    )

    try:
        return llm_call(prompt).strip()
    except Exception:
        return query


def retrieve(
    query: str,
    top_k: int = 5,
    use_rewriting: bool = True,
    use_hyde: bool = False,
) -> list[dict]:

    if not query.strip() or top_k <= 0:
        return []

    search_query = rewrite_query(query) if use_rewriting else query

    try:
        query_vector = embed_texts([search_query])[0]

        documents = hybrid_search(
            search_query,
            query_vector,
            limit=max(top_k * 2, 10),
        )

        if use_hyde:
            hypothetical = generate_hypothetical_document(query)
            hyde_vector = embed_texts([hypothetical])[0]

            hyde_results = hybrid_search(
                query,
                hyde_vector,
                limit=max(top_k * 2, 10),
            )

            documents = reciprocal_rank_fusion([documents, hyde_results])

        return rerank_documents(query, documents)[:top_k]

    except Exception as exc:
        print(f"Retrieval error: {exc}")
        return []


def rerank_documents(
    query: str,
    documents: list[dict],
) -> list[dict]:

    if not documents:
        return []

    try:
        from sentence_transformers import CrossEncoder

        model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

        pairs = []

        for document in documents:
            text = (
                document.get("text", "")
                if isinstance(document, dict)
                else str(document)
            )
            pairs.append([query, text])

        scores = model.predict(pairs)

        ranked = sorted(
            zip(documents, scores),
            key=lambda item: item[1],
            reverse=True,
        )

        return [document for document, _ in ranked]

    except Exception as exc:
        print(f"Reranking skipped: {exc}")
        return documents


def generate_answer(
    query: str,
    documents: list[dict],
) -> dict:

    if not documents:
        return {
            "answer": FALLBACK_ANSWER,
            "sources": [],
            "estimated_cost": 0.0,
        }

    context_parts = []
    sources = []

    for document in documents:
        if isinstance(document, dict):
            text = document.get(
                "text",
                document.get("content", ""),
            )

            source = document.get("source", "Unknown")

        else:
            text = str(document)
            source = "Unknown"

        if text:
            context_parts.append(f"Source: {source}\n{text}")

        if source != "Unknown" and source not in sources:
            sources.append(source)

    if not context_parts:
        return {
            "answer": FALLBACK_ANSWER,
            "sources": [],
            "estimated_cost": 0.0,
        }

    context = "\n\n".join(context_parts)

    prompt = f"""
Answer the question using only the supplied context.

If the context does not contain the answer, respond exactly:
{FALLBACK_ANSWER}

Do not invent facts.
Mention relevant sources when possible.

Context:
{context}

Question:
{query}

Answer:
"""

    try:
        answer = llm_call(prompt)

    except Exception as exc:
        print(f"Answer generation error: {exc}")
        answer = FALLBACK_ANSWER

    return {
        "answer": answer,
        "sources": sources,
        "estimated_cost": 0.0,
    }


def ask(
    query: str,
    top_k: int = 5,
    use_rewriting: bool = True,
    use_hyde: bool = False,
) -> str:

    documents = retrieve(
        query,
        top_k=top_k,
        use_rewriting=use_rewriting,
        use_hyde=use_hyde,
    )

    result = generate_answer(query, documents)

    return result["answer"]


def evaluate_with_ragas(
    questions: list[str],
    answers: list[str],
    contexts: list[list[str]],
    ground_truths: list[str],
):

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )

        dataset = Dataset.from_dict(
            {
                "question": questions,
                "answer": answers,
                "contexts": contexts,
                "ground_truth": ground_truths,
            }
        )

        return evaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            ],
        )

    except Exception as exc:
        print(f"RAGAS evaluation error: {exc}")
        return None


if __name__ == "__main__":

    print("=" * 50)
    print("DAY 4 - RAG STANDALONE SMOKE TEST")
    print("=" * 50)

    fallback = generate_answer(
        "What is the customer churn policy?",
        [],
    )

    assert fallback["answer"] == FALLBACK_ANSWER
    assert fallback["sources"] == []
    assert fallback["estimated_cost"] == 0.0

    print("Fallback test passed.")
    print("Answer:", fallback["answer"])
    print("Sources:", fallback["sources"])
    print("Estimated cost:", fallback["estimated_cost"])

    print("\nRAG module smoke test completed.")
