import re

ABSTENTION_ANSWER = "I don't know based on the provided context."
CITATION_PATTERN = r"\[([A-Za-z0-9][A-Za-z0-9_-]*)\]"


def validate_citations(answer, retrieved_ids):
    trimmed_answer = (answer or "").strip()
    if not trimmed_answer:
        return {"answer": ABSTENTION_ANSWER, "citations": []}

    matches = re.findall(CITATION_PATTERN, trimmed_answer)
    citations = list(dict.fromkeys(matches))

    valid_ids = set(retrieved_ids)
    if not citations or any(cid not in valid_ids for cid in citations):
        return {"answer": ABSTENTION_ANSWER, "citations": []}

    return {
        "answer": trimmed_answer,
        "citations": citations,
    }
