def trim_output(
    text: str,
    *,
    head_chars: int = 2000,
    tail_chars: int = 2000,
) -> str:
    """Keep the head and tail of long output with a truncation notice."""
    if head_chars < 0 or tail_chars < 0:
        raise ValueError("head_chars and tail_chars must be non-negative")
    if len(text) <= head_chars + tail_chars:
        return text
    removed = len(text) - (head_chars + tail_chars)
    head = text[:head_chars] if head_chars > 0 else ""
    tail = text[-tail_chars:] if tail_chars > 0 else ""
    return f"{head}\n... [truncated {removed} chars] ...\n{tail}"
