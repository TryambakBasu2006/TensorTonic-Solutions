def build_context(retrieved_chunks, max_words):
    """
    Returns: labeled context containing the longest ranked prefix that fits
    """
    if max_words <= 0:
        return ""

    context_parts = []
    used_words = 0

    for chunk in retrieved_chunks:
        source_id = chunk["id"]
        text = chunk["text"]
        word_count = len(text.split())

        if used_words + word_count > max_words:
            break

        context_parts.append(f"[{source_id}]\n{text}")
        used_words += word_count

    return "\n\n".join(context_parts)
