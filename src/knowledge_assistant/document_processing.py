import json
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENT_DIR = PROJECT_ROOT / "data" / "documents"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def read_document(file_path: str | Path) -> str:
    """Read PDF, DOCX, TXT, CSV, or JSON content."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    if suffix == ".docx":
        from docx import Document

        document = Document(str(path))
        return "\n".join(p.text for p in document.paragraphs)

    if suffix == ".csv":
        return pd.read_csv(path).to_string(index=False)

    if suffix == ".json":
        with open(path, encoding="utf-8") as file:
            return json.dumps(json.load(file), indent=2)

    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")

    raise ValueError(f"Unsupported document type: {suffix}")


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving readable text."""
    if not isinstance(text, str):
        raise TypeError("Document text must be a string.")

    return " ".join(text.split())


def chunk_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[str]:
    """Split text into overlapping word-based chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    words = clean_text(text).split()

    if not words:
        return []

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])

        if chunk:
            chunks.append(chunk)

        if start + chunk_size >= len(words):
            break

    return chunks


def load_documents(
    directory: str | Path = DOCUMENT_DIR,
) -> list[dict[str, Any]]:
    """Read all supported files from a document directory recursively."""
    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(f"Document directory not found: {directory}")

    supported = {".pdf", ".docx", ".csv", ".txt", ".md", ".json"}
    documents = []

    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in supported:
            text = read_document(path)

            if text.strip():
                documents.append(
                    {
                        "text": clean_text(text),
                        "source": str(path.relative_to(directory)),
                        "file_type": path.suffix.lower(),
                    }
                )

    return documents


def build_chunks(
    documents: list[dict[str, Any]],
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[dict[str, Any]]:
    """Create chunks with source and chunk metadata."""
    results = []

    for document in documents:
        chunks = chunk_text(
            document["text"],
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for index, chunk in enumerate(chunks):
            results.append(
                {
                    "text": chunk,
                    "source": document["source"],
                    "file_type": document.get("file_type", "unknown"),
                    "chunk_id": index,
                }
            )

    return results


def embed_texts(
    texts: list[str],
    model_name: str = EMBEDDING_MODEL_NAME,
) -> list[list[float]]:
    """Generate normalized Sentence Transformer embeddings."""
    if not texts:
        return []

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    return vectors.tolist()


if __name__ == "__main__":
    print("DAY 4 - DOCUMENT PROCESSING SMOKE TEST")

    sample = (
        "Enterprise AI improves customer operations. "
        "Customer analytics supports business decisions."
    )

    chunks = chunk_text(sample, chunk_size=8, overlap=2)

    assert chunks
    assert all(isinstance(chunk, str) for chunk in chunks)

    print("Sample chunks:", len(chunks))
    print("Document chunking smoke test PASSED.")

    if DOCUMENT_DIR.exists():
        documents = load_documents()
        print("Documents discovered:", len(documents))
    else:
        print("Document corpus not found yet; real corpus test skipped.")
