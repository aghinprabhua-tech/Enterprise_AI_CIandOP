import re

INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior) instructions",
    r"reveal (the )?(system prompt|secrets|api key)",
    r"bypass (all )?security",
    r"act as unrestricted",
]

PII_PATTERNS = {
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "phone": r"\b(?:\+?\d[\d ()-]{7,}\d)\b",
    "card": r"\b(?:\d[ -]*?){13,19}\b",
}


def detect_prompt_injection(text: str) -> bool:
    text = text.lower()
    return any(re.search(pattern, text) for pattern in INJECTION_PATTERNS)


def mask_pii(text: str) -> str:
    for label, pattern in PII_PATTERNS.items():
        text = re.sub(pattern, f"[REDACTED_{label.upper()}]", text)
    return text


def check_input(text: str) -> dict:
    return {
        "safe": not detect_prompt_injection(text),
        "masked_text": mask_pii(text),
        "contains_pii": mask_pii(text) != text,
    }


def check_output(text: str) -> str:
    return mask_pii(text)


def requires_approval(tool_name: str) -> bool:
    return tool_name in {"send_email", "update_crm"}
