from typing import Any


def extract_citations(
    document_text: str, citations_data: list[Any]
) -> dict[int, list[str]]:
    """
    Extract citations from document text based on citation data.

    Args:
        document_text: The document text containing XML-like line wrappers.
        citations_data: A list of objects with `citation_number` and `line_numbers`.

    Returns:
        A dictionary mapping citation numbers to lists of cited line texts.
    """
    citations: dict[int, list[str]] = {}

    if not document_text or not citations_data:
        return citations

    line_lookup: dict[int, str] = {}

    # Parse `<line idx='{idx}'>{text}</line>`
    for line in document_text.split("\n"):
        if line.startswith("<line idx='") and line.endswith("</line>"):
            idx_start = 11
            idx_end = line.find("'>", idx_start)
            if idx_end != -1:
                idx_str = line[idx_start:idx_end]
                text = line[idx_end + 2 : -7]
                try:
                    line_lookup[int(idx_str)] = text
                except ValueError:
                    pass

    for citation in citations_data:
        citation_number = getattr(citation, "citation_number", None)
        line_numbers = getattr(citation, "line_numbers", [])

        if citation_number is None:
            continue

        for line_number in line_numbers:
            # Handle hallucinated/negative/invalid line numbers safely
            if line_number in line_lookup:
                citation_text = line_lookup[line_number].strip()

                if citation_number not in citations:
                    citations[citation_number] = []
                citations[citation_number].append(citation_text)

    return citations
