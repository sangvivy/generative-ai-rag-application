
import json
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np


def build_vector_store(
    embeddings: np.ndarray
) -> faiss.Index:
    """
    Build a FAISS index using normalized document embeddings.

    Args:
        embeddings: NumPy array containing document embeddings.

    Returns:
        A FAISS index ready for similarity search.
    """

    if embeddings.size == 0:
        raise ValueError("Embeddings cannot be empty.")

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid values.")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    return index


def save_vector_store(
    index: faiss.Index,
    chunks: List[Dict],
    index_path: str,
    metadata_path: str
) -> None:
    """
    Save the FAISS index and its corresponding text metadata.

    Args:
        index: FAISS index.
        chunks: Document chunks containing page numbers and text.
        index_path: Destination for the FAISS index.
        metadata_path: Destination for chunk metadata.
    """

    if index.ntotal != len(chunks):
        raise ValueError(
            "The number of indexed vectors must match the number of chunks."
        )

    index_path = Path(index_path)
    metadata_path = Path(metadata_path)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(index_path))

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=4)


def load_vector_store(
    index_path: str,
    metadata_path: str
):
    """
    Load a saved FAISS index and its text metadata.

    Args:
        index_path: Location of the saved FAISS index.
        metadata_path: Location of the saved metadata.

    Returns:
        A tuple containing the FAISS index and document chunks.
    """

    index_path = Path(index_path)
    metadata_path = Path(metadata_path)

    if not index_path.exists():
        raise FileNotFoundError(
            f"FAISS index not found: {index_path}"
        )

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path}"
        )

    index = faiss.read_index(str(index_path))

    with metadata_path.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    if index.ntotal != len(chunks):
        raise ValueError(
            "FAISS index size does not match the metadata count."
        )

    return index, chunks


def search_vector_store(
    query_embedding: np.ndarray,
    index: faiss.Index,
    chunks: List[Dict],
    top_k: int = 5
) -> List[Dict]:
    """
    Retrieve the most relevant document chunks for a query.

    Args:
        query_embedding: Embedding vector for the user's question.
        index: Loaded FAISS index.
        chunks: Corresponding document metadata.
        top_k: Maximum number of results to retrieve.

    Returns:
        A list of relevant chunks with similarity scores.
    """

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if index.ntotal != len(chunks):
        raise ValueError("Index and metadata are inconsistent.")

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    if query_embedding.ndim == 1:
        query_embedding = query_embedding.reshape(1, -1)

    if query_embedding.ndim != 2 or query_embedding.shape[0] != 1:
        raise ValueError("Provide exactly one query embedding.")

    if query_embedding.shape[1] != index.d:
        raise ValueError(
            "Query embedding dimension does not match the FAISS index."
        )

    if not np.isfinite(query_embedding).all():
        raise ValueError("Query embedding contains invalid values.")

    query_norm = np.linalg.norm(query_embedding)

    if query_norm == 0:
        raise ValueError("Query embedding cannot be a zero vector.")

    query_embedding = query_embedding / query_norm

    result_count = min(top_k, index.ntotal)

    scores, indices = index.search(
        query_embedding,
        result_count
    )

    results = []

    for score, chunk_index in zip(scores[0], indices[0]):
        if chunk_index == -1:
            continue

        result = chunks[int(chunk_index)].copy()
        result["score"] = float(score)

        results.append(result)

    return results
