
from pathlib import Path
from typing import Dict, List

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter


def extract_text_from_pdf(pdf_path: str) -> List[Dict]:
    """
    Extract text from every page of a PDF document.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        A list of dictionaries containing the page number and extracted text.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    documents = []

    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if text:
                documents.append({
                    "page": page_number,
                    "text": text
                })

    if not documents:
        raise ValueError("No readable text was extracted from the PDF.")

    return documents


def split_documents_into_chunks(
    documents: List[Dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[Dict]:
    """
    Split extracted document text into smaller overlapping chunks.

    Args:
        documents: List of extracted PDF pages.
        chunk_size: Maximum chunk size in characters.
        chunk_overlap: Number of overlapping characters between chunks.

    Returns:
        A list of dictionaries containing chunk text and PDF page numbers.
    """

    if not documents:
        raise ValueError("The documents list is empty.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size."
        )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = []

    for document in documents:
        page_number = document["page"]
        page_text = document["text"]

        split_texts = text_splitter.split_text(page_text)

        for chunk_text in split_texts:
            chunks.append({
                "page": page_number,
                "content": chunk_text
            })

    return chunks


def process_pdf(
    pdf_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[Dict]:
    """
    Extract and split a PDF document in one operation.

    Args:
        pdf_path: Path to the PDF file.
        chunk_size: Maximum chunk size in characters.
        chunk_overlap: Number of overlapping characters.

    Returns:
        A list of processed text chunks with page metadata.
    """

    documents = extract_text_from_pdf(pdf_path)

    chunks = split_documents_into_chunks(
        documents=documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    return chunks
