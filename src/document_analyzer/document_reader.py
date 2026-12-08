from pathlib import Path


def read_document(file_path: str | Path) -> str:
    """Extract text from a supported document."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    extension = path.suffix.lower()

    if extension in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace")

    if extension == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as error:
            raise ImportError(
                "PDF reading requires pypdf. Install it with: " "pip install pypdf"
            ) from error

        reader = PdfReader(str(path))

        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")

        return "\n".join(pages).strip()

    if extension == ".docx":
        try:
            from docx import Document
        except ImportError as error:
            raise ImportError(
                "DOCX reading requires python-docx. Install it with: "
                "pip install python-docx"
            ) from error

        document = Document(str(path))

        paragraphs = [
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        return "\n".join(paragraphs).strip()

    raise ValueError(
        f"Unsupported file extension: {extension}. "
        "Supported formats: PDF, DOCX, TXT, MD."
    )


if __name__ == "__main__":
    print("=" * 60)
    print("DAY 3 - DOCUMENT READER STANDALONE TEST")
    print("=" * 60)

    try:
        sample_text = (
            "Candidate: Alex Johnson\n"
            "Experience: 5 years in Python and machine learning.\n"
            "Education: Bachelor of Computer Science.\n"
            "Skills: Python, SQL, NLP, data analysis."
        )

        temp_file = Path("document_reader_sample.txt")
        temp_file.write_text(sample_text, encoding="utf-8")

        try:
            extracted_text = read_document(temp_file)

            print("\nExtracted text:")
            print(extracted_text)

            if extracted_text.strip() != sample_text.strip():
                raise AssertionError("Extracted text does not match sample.")

            print("\nStandalone test PASSED.")

        finally:
            if temp_file.exists():
                temp_file.unlink()

    except Exception as error:
        print("\nStandalone test FAILED:", error)
        raise
