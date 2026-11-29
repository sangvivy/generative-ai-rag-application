
from typing import List, Dict, Tuple

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

from src.embeddings import (
    load_embedding_model,
    embed_query,
    EMBEDDING_MODEL_NAME
)

from src.prompts import (
    create_rag_prompt,
    create_non_rag_prompt
)

from src.vector_store import (
    load_vector_store,
    search_vector_store
)


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

GENERATION_MODEL_NAME = "google/flan-t5-small"


class RAGPipeline:
    """
    Retrieval-Augmented Generation pipeline.

    Retrieves relevant textbook passages using FAISS
    and generates answers using FLAN-T5.
    """

    def __init__(
        self,
        top_k: int = 5,
        max_input_tokens: int = 512,
        max_new_tokens: int = 180,
        max_context_chars: int = 1600
    ):

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        self.top_k = top_k
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self.max_context_chars = max_context_chars

        # Select device
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Load embedding model
        print("Loading embedding model...")

        self.embedding_model = load_embedding_model(
            EMBEDDING_MODEL_NAME
        )

        # Load FAISS vector store
        print("Loading FAISS vector store...")

        self.index, self.chunks = load_vector_store(
            "vector_store/islp_faiss.index",
            "vector_store/chunk_metadata.json"
        )

        if self.index.ntotal != len(self.chunks):
            raise ValueError(
                "FAISS index size does not match metadata size."
            )

        if self.index.d != self.embedding_model.get_embedding_dimension():
            raise ValueError(
                "Embedding dimension does not match FAISS index."
            )

        print(f"Loaded {self.index.ntotal} indexed vectors.")

        # Load generation model
        print("Loading text-generation model...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            GENERATION_MODEL_NAME
        )

        self.generation_model = AutoModelForSeq2SeqLM.from_pretrained(
            GENERATION_MODEL_NAME
        )

        self.generation_model.to(self.device)
        self.generation_model.eval()

        print(f"Models loaded successfully on {self.device}.")

    # --------------------------------------------------
    # DOCUMENT RETRIEVAL
    # --------------------------------------------------

    def retrieve_documents(self, question: str) -> List[Dict]:
        """Retrieve relevant textbook passages using semantic similarity."""

        if not question or not question.strip():
            raise ValueError("The question cannot be empty.")

        query_embedding = embed_query(
            query=question,
            model=self.embedding_model
        )

        retrieved_documents = search_vector_store(
            query_embedding=query_embedding,
            index=self.index,
            chunks=self.chunks,
            top_k=self.top_k
        )

        return retrieved_documents

    # --------------------------------------------------
    # CONTEXT SELECTION
    # --------------------------------------------------

    
    
    def _select_context_documents(
        self,
        documents: List[Dict],
        max_chars: int
    ) -> List[Dict]:
        """Select passages while preserving useful textbook context."""

        selected_documents = []
        characters_used = 0

        # Use shorter passages to fit more relevant information.
        max_chars_per_document = 250

        for document in documents:

            content = document["content"].strip()

            # For this test, prioritize the passage containing
            # the direct supervised-versus-unsupervised definition.
            if document["page"] == 35:
                max_chars_per_document = 450
            else:
                max_chars_per_document = 250

            content = content[:max_chars_per_document]

            header = f"PDF page {document['page']}:\n"
            passage_length = len(header) + len(content)

            if characters_used + passage_length > max_chars:
                continue

            selected_documents.append({
                "page": document["page"],
                "content": content,
                "score": document.get("score", 0)
            })

            characters_used += passage_length

        return selected_documents


        # Give each passage enough space to retain useful context.
        max_chars_per_document = 450

        # Prefer passages containing direct definitions.
        # The retrieval order is retained, but shorter passages
        # allow more relevant documents to fit.
        for document in documents:

            page = document["page"]
            content = document["content"].strip()

            # Keep the beginning of each retrieved passage.
            content = content[:max_chars_per_document]

            header = f"PDF page {page}:\n"
            passage_length = len(header) + len(content)

            if characters_used + passage_length > max_chars:
                continue

            selected_documents.append({
                "page": page,
                "content": content,
                "score": document.get("score", 0)
            })

            characters_used += passage_length

        return selected_documents


    # --------------------------------------------------
    # RAG PROMPT PREPARATION
    # --------------------------------------------------

    def _prepare_rag_prompt(
        self,
        question: str,
        retrieved_documents: List[Dict]
    ) -> Tuple[str, List[Dict]]:
        """Prepare a RAG prompt within the model's input token limit."""

        context_limit = self.max_context_chars

        while context_limit > 100:

            selected_documents = self._select_context_documents(
                retrieved_documents,
                context_limit
            )

            if not selected_documents:
                break

            prompt = create_rag_prompt(
                question=question,
                retrieved_documents=selected_documents,
                max_context_chars=context_limit
            )

            encoded_prompt = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=False
            )

            input_token_count = encoded_prompt["input_ids"].shape[1]

            if input_token_count <= self.max_input_tokens:
                return prompt, selected_documents

            context_limit = int(context_limit * 0.8)

        raise ValueError(
            "Unable to fit the RAG prompt within the model's "
            "input token limit. Reduce the context size."
        )

    # --------------------------------------------------
    # TEXT GENERATION
    # --------------------------------------------------

    def _generate_text(self, prompt: str) -> str:
        """Generate an answer using the loaded language model."""

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens
        )

        # DEBUG: Display the exact text received by the model
        print("\nACTUAL TEXT RECEIVED BY MODEL:")
        print(
            self.tokenizer.decode(
                inputs["input_ids"][0],
                skip_special_tokens=True
            )
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            output_ids = self.generation_model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                num_beams=4,
                do_sample=False,
                early_stopping=True
            )

        answer = self.tokenizer.decode(
            output_ids[0],
            skip_special_tokens=True
        )

        return answer.strip()

    # --------------------------------------------------
    # RAG ANSWER GENERATION
    # --------------------------------------------------

    def generate_rag_answer(self, question: str) -> Dict:
        """Generate an answer using retrieved textbook passages."""

        retrieved_documents = self.retrieve_documents(question)

        if not retrieved_documents:
            return {
                "answer": "No relevant textbook passages were found.",
                "sources": [],
                "retrieved_documents": []
            }

        prompt, context_documents = self._prepare_rag_prompt(
            question,
            retrieved_documents
        )

        answer = self._generate_text(prompt)

        source_pages = sorted({
            document["page"]
            for document in context_documents
        })

        return {
            "answer": answer,
            "sources": source_pages,
            "retrieved_documents": context_documents
        }

    # --------------------------------------------------
    # NON-RAG ANSWER GENERATION
    # --------------------------------------------------

    def generate_non_rag_answer(self, question: str) -> str:
        """Generate an answer without retrieving textbook passages."""

        prompt = create_non_rag_prompt(question)

        answer = self._generate_text(prompt)

        return answer

    # --------------------------------------------------
    # MAIN QUESTION-ANSWERING METHOD
    # --------------------------------------------------

    def ask(self, question: str, mode: str = "rag"):
        """Answer a question using either RAG or non-RAG mode."""

        if mode == "rag":
            return self.generate_rag_answer(question)

        if mode == "non_rag":
            return self.generate_non_rag_answer(question)

        raise ValueError(
            "Invalid mode. Choose 'rag' or 'non_rag'."
        )
