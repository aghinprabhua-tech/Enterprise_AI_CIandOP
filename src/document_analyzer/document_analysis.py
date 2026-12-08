import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DocumentAnalysis(BaseModel):
    candidate_name: str | None = None
    document_type: str = "resume"
    skills: list[str] = Field(default_factory=list)
    experience_summary: str = ""
    education: list[str] = Field(default_factory=list)
    suitability_score: int = Field(ge=0, le=100)
    strengths: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    reasoning_summary: str = ""


SYSTEM_PROMPT = """
You are an enterprise document analysis assistant.

Analyze resumes, candidate evaluations, and professional documents.
Extract information only when it is supported by the supplied document.
Do not invent qualifications, employment history, dates, or skills.
If information is missing, return an empty value or list.

Evaluate suitability against the supplied job description.
Return a suitability score between 0 and 100.
Explain the score with a concise evidence-based reasoning summary.
Do not return hidden chain-of-thought or private deliberation.

Output valid JSON only, using this exact schema:
{
  "candidate_name": null,
  "document_type": "resume",
  "skills": [],
  "experience_summary": "",
  "education": [],
  "suitability_score": 0,
  "strengths": [],
  "gaps": [],
  "reasoning_summary": ""
}
"""

FEW_SHOT_EXAMPLE = """
Example input:
Document: Alex has 3 years of Python experience and a Computer Science degree.
Job: Python developer with Python experience and a CS degree.

Example JSON output:
{
  "candidate_name": "Alex",
  "document_type": "resume",
  "skills": ["Python"],
  "experience_summary": "3 years of Python experience",
  "education": ["Computer Science degree"],
  "suitability_score": 85,
  "strengths": ["Relevant Python experience", "Relevant education"],
  "gaps": [],
  "reasoning_summary": "The document supports both required qualifications."
}
"""


def validate_analysis(data: dict[str, Any]) -> DocumentAnalysis:
    """Validate LLM output against the structured Pydantic schema."""
    try:
        return DocumentAnalysis(**data)
    except ValidationError as error:
        raise ValueError(
            f"LLM response failed structured validation: {error}"
        ) from error


def analyze_document(
    document_text: str,
    job_description: str = "",
    model: str = "gpt-4o-mini",
    temperature: float = 0.2,
    top_p: float = 0.9,
) -> DocumentAnalysis:
    """Analyze document text with OpenAI and return validated data."""
    if not document_text or not document_text.strip():
        raise ValueError("Document text must not be empty.")

    if not 0 <= temperature <= 2:
        raise ValueError("temperature must be between 0 and 2.")

    if not 0 <= top_p <= 1:
        raise ValueError("top_p must be between 0 and 1.")

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        env_file = PROJECT_ROOT / ".env"

        if env_file.exists():
            try:
                from dotenv import load_dotenv

                load_dotenv(env_file)
            except ImportError:
                pass

        api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Add it to the project .env file "
            "before using live LLM analysis."
        )

    try:
        from openai import OpenAI
    except ImportError as error:
        raise ImportError("Install the OpenAI SDK using: pip install openai") from error

    client = OpenAI(api_key=api_key)

    user_prompt = f"""
{FEW_SHOT_EXAMPLE}

Analyze this document.

Job description:
{job_description or "No specific job description supplied."}

Document text:
{document_text}

Return JSON only. Do not add Markdown code fences.
"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        top_p=top_p,
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content

    if not content:
        raise RuntimeError("LLM returned an empty response.")

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as error:
        raise ValueError("LLM response was not valid JSON.") from error

    return validate_analysis(parsed)


def analyze_document_file(
    file_path: str | Path,
    job_description: str = "",
) -> DocumentAnalysis:
    """Read a PDF/DOCX/TXT file and analyze it."""
    from src.document_analyzer.document_reader import read_document

    text = read_document(file_path)

    return analyze_document(
        document_text=text,
        job_description=job_description,
    )


if __name__ == "__main__":
    print("=" * 60)
    print("DAY 3 - DOCUMENT ANALYSIS STANDALONE TEST")
    print("=" * 60)

    try:
        sample_output = {
            "candidate_name": "Alex Johnson",
            "document_type": "resume",
            "skills": ["Python", "Machine Learning", "SQL"],
            "experience_summary": "5 years of Python and ML experience",
            "education": ["Bachelor of Computer Science"],
            "suitability_score": 85,
            "strengths": [
                "Relevant Python experience",
                "Machine learning skills",
            ],
            "gaps": ["No cloud experience mentioned"],
            "reasoning_summary": (
                "The candidate has relevant programming and ML experience."
            ),
        }

        print("\nTesting structured output validation...")

        validated = validate_analysis(sample_output)

        print("\nValidated analysis:")
        print(validated.model_dump_json(indent=4))

        print("\nStandalone schema test PASSED.")

        if os.getenv("OPENAI_API_KEY"):
            print("\nAPI key detected. Testing live LLM analysis...")

            live_result = analyze_document(
                document_text=(
                    "Alex Johnson has 5 years of Python experience, "
                    "a CS degree, and machine learning skills."
                ),
                job_description=("Python engineer with machine learning experience."),
            )

            print("\nLive LLM analysis:")
            print(live_result.model_dump_json(indent=4))

            print("\nLive LLM test PASSED.")

        else:
            print("\nLive LLM test skipped: OPENAI_API_KEY is not configured.")

    except Exception as error:
        print("\nStandalone test FAILED:", error)
        raise
