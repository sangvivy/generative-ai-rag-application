
from src.rag_pipeline import RAGPipeline

# Initialize the pipeline
pipeline = RAGPipeline()

# Use the same question for both approaches
question = "What is the difference between supervised and unsupervised learning?"

print("\nQUESTION:")
print(question)

# ------------------------------------------
# RAG ANSWER
# ------------------------------------------

print("\n" + "=" * 50)
print("RAG ANSWER GENERATION")
print("=" * 50)

result = pipeline.generate_rag_answer(question)

print("\nRETRIEVED TEXTBOOK PASSAGES:")

for document in result["retrieved_documents"]:
    print(f"\nPDF PAGE: {document['page']}")
    print(document["content"])

print("\nRAG-GENERATED ANSWER:")
print(result["answer"])

print("\nSOURCE PAGES:")
print(result["sources"])

# ------------------------------------------
# NON-RAG ANSWER
# ------------------------------------------

print("\n" + "=" * 50)
print("NON-RAG ANSWER GENERATION")
print("=" * 50)

non_rag_answer = pipeline.generate_non_rag_answer(question)

print("\nNON-RAG GENERATED ANSWER:")
print(non_rag_answer)

# ------------------------------------------
# COMPARISON
# ------------------------------------------

print("\n" + "=" * 50)
print("RAG VS NON-RAG COMPARISON")
print("=" * 50)

print("\nRAG ANSWER:")
print(result["answer"])

print("\nNON-RAG ANSWER:")
print(non_rag_answer)
