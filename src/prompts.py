
"""
Prompt templates for the Generative AI RAG Application.
"""


def create_rag_prompt(
    question: str,
    retrieved_documents: list,
    max_context_chars: int = 1800
) -> str:
    """Create a concise prompt using retrieved textbook passages."""

    if not question or not question.strip():
        raise ValueError("The question cannot be empty.")

    if not retrieved_documents:
        raise ValueError("No documents were retrieved.")

    context_parts = []
    characters_used = 0

    for document in retrieved_documents:
        page = document["page"]
        content = document["content"].strip()

        remaining = max_context_chars - characters_used

        if remaining <= 0:
            break

        content = content[:remaining]

        passage = f"Page {page}: {content}"
        context_parts.append(passage)
        characters_used += len(content)

    context = "\n\n".join(context_parts)

    return f"""Use the textbook passages to answer the question.
Give a clear, direct answer in 2 complete sentences.
Explain the main difference. Include textbook page numbers.
Do not invent information.

TEXT:
{context}

QUESTION: {question}

ANSWER:"""


def create_non_rag_prompt(question: str) -> str:
    """Create a prompt using general knowledge without retrieval."""

    if not question or not question.strip():
        raise ValueError("The question cannot be empty.")

    return f"""Answer using your general knowledge.
Give a clear, direct answer in 2 complete sentences.
Explain the main difference.

QUESTION: {question}

ANSWER:"""
