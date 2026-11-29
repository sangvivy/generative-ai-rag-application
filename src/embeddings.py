
from typing import List

from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model(
    model_name: str = EMBEDDING_MODEL_NAME
) -> SentenceTransformer:
    """
    Load the Sentence Transformer embedding model.

    Args:
        model_name: Name or path of the embedding model.

    Returns:
        A loaded SentenceTransformer model.
    """

    model = SentenceTransformer(model_name)

    return model


def generate_embeddings(
    texts: List[str],
    model: SentenceTransformer
):
    """
    Convert a list of text passages into numerical embeddings.

    Args:
        texts: List of text passages.
        model: Loaded SentenceTransformer model.

    Returns:
        A NumPy array containing the generated embeddings.
    """

    if not texts:
        raise ValueError("The texts list cannot be empty.")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    return embeddings


def embed_query(
    query: str,
    model: SentenceTransformer
):
    """
    Convert a user's question into an embedding vector.

    Args:
        query: User's question.
        model: Loaded SentenceTransformer model.

    Returns:
        A normalized NumPy embedding vector.
    """

    if not query or not query.strip():
        raise ValueError("The query cannot be empty.")

    embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embedding
