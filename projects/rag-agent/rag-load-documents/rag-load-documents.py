def chunk_document(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Splits text into normalized, overlapping word-window chunks.

    Args:
        text: Input document string.
        chunk_size: Maximum number of words per chunk.
        overlap: Number of overlapping words between consecutive chunks.

    Returns:
        List of whitespace-normalized text chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and less than chunk_size")

    # Normalize whitespace and split into words
    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks = []

    for start in range(0, len(words), step):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        # Stop once the window reaches the end of the document
        if end >= len(words):
            break

    return chunks
