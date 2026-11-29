# Generative AI RAG Application

A Generative AI application that uses **Retrieval-Augmented Generation (RAG)** to retrieve relevant information from a PDF document and generate context-aware answers. The project also implements a non-RAG approach to compare answers generated with and without document retrieval.

## 1. Project Overview

Generative AI models can produce human-like responses, but they may sometimes generate inaccurate information or provide answers that are not grounded in a particular source document.

Retrieval-Augmented Generation (RAG) addresses this limitation by combining information retrieval with text generation. Instead of relying entirely on a language model's general knowledge, the system first retrieves relevant passages from a selected document and then uses those passages as context when generating an answer.

This project implements a complete RAG workflow using Python, Sentence Transformers, FAISS, LangChain, and Hugging Face Transformers.

The application uses *An Introduction to Statistical Learning with Applications in Python (ISLP)* as its source document.

### Project Objectives

- Understand and implement the Retrieval-Augmented Generation architecture.
- Extract and preprocess text from a PDF document.
- Divide document text into manageable chunks.
- Generate numerical embeddings using a Sentence Transformer model.
- Store and retrieve embeddings using FAISS.
- Generate context-aware answers using a Hugging Face language model.
- Compare RAG-based generation with generation without retrieval.
- Develop an interactive application using Streamlit.

## 2. Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyMuPDF | PDF text extraction |
| LangChain | Document text splitting |
| Sentence Transformers | Text embedding generation |
| FAISS | Vector storage and similarity search |
| Hugging Face Transformers | Text-generation model |
| PyTorch | Model execution |
| Streamlit | Interactive application |
| Jupyter Notebook | Experimentation and workflow documentation |
| Git and GitHub | Version control and project hosting |

## 3. Source Document

**Document:** An Introduction to Statistical Learning with Applications in Python (ISLP)

The textbook was selected because it provides structured explanations of statistical learning and machine learning concepts, making it suitable for testing document retrieval and context-aware answer generation.

The PDF was processed locally. It is not included in this public repository because it is a copyrighted textbook.

Users should obtain their own copy from an authorized source and place it in the appropriate project directory.

## 4. System Architecture

The application follows a Retrieval-Augmented Generation workflow.

```text
             SOURCE PDF
                 |
                 v
          PDF Text Extraction
                 |
                 v
           Text Chunking
                 |
                 v
         Embedding Generation
                 |
                 v
          FAISS Vector Store
                 |
                 |
       USER SUBMITS A QUESTION
                 |
                 v
          Question Embedding
                 |
                 v
       Similarity-Based Retrieval
                 |
                 v
       Relevant Document Chunks
                 |
                 v
          Prompt Construction
                 |
                 v
       Hugging Face Language Model
                 |
                 v
          GENERATED ANSWER
                 |
                 v
       Answer and Source Pages
```

The project also includes a non-RAG generation path, where the question is sent directly to the language model without retrieving textbook passages.

## 5. Project Workflow

### Step 1: PDF Text Extraction

The PDF document is loaded using PyMuPDF. Text is extracted page by page while retaining page information for source identification.

**Results:**
- Total pages processed: 613
- Pages containing extractable text: 613
- Extracted characters: 1,469,904

### Step 2: Text Chunking

The extracted text is divided into smaller overlapping chunks using LangChain's `RecursiveCharacterTextSplitter`.

The purpose of chunking is to make document passages easier to embed, search, and provide as context to the language model.

**Chunking configuration:**

| Parameter | Value |
|---|---:|
| Chunk size | 1,000 characters |
| Chunk overlap | 200 characters |
| Total chunks | 1,982 |
| Average chunk length | 854.81 characters |

### Step 3: Embedding Generation

The project uses the Sentence Transformer model:

`sentence-transformers/all-MiniLM-L6-v2`

Each text chunk is converted into a numerical vector representation. These embeddings allow the system to identify passages that are semantically similar to a user's question.

**Embedding results:**
- Total embeddings: 1,982
- Dimensions per embedding: 384
- Data type: float32

### Step 4: Vector Storage Using FAISS

FAISS (Facebook AI Similarity Search) is used to store and search the generated embeddings.

The project uses an inner-product similarity index with normalized embeddings to support cosine-similarity-based retrieval.

The vector index and associated chunk metadata are saved locally so they can be loaded again without repeating the entire embedding process.

### Step 5: Document Retrieval

When a user submits a question:

1. The question is converted into an embedding.
2. FAISS compares the question embedding with the stored document embeddings.
3. The most relevant document chunks are retrieved.
4. The retrieved passages are prepared for the language model.

The retrieved passages retain their PDF page references so that the application can identify the source pages.

### Step 6: Prompt Engineering and Answer Generation

The retrieved passages and the user's question are combined into a prompt.

The prompt instructs the language model to:
- Answer using the supplied textbook context.
- Provide a clear and direct response.
- Avoid unsupported information.
- Include relevant textbook page numbers.

The generation model used is:

`google/flan-t5-small`

The model is loaded using Hugging Face Transformers and runs on the CPU when CUDA is unavailable.

### Step 7: Non-RAG Answer Generation

A second generation method was implemented to answer questions without retrieving information from the textbook.

This provides a comparison between:
- RAG: answers generated using retrieved textbook context.
- Non-RAG: answers generated using the model's general knowledge.

### Step 8: Streamlit Interface

A Streamlit application provides an interactive interface where users can enter questions and select the answer-generation approach.

The application displays generated answers and, for RAG responses, the retrieved source information.

## 6. Project Structure

```text
generative-ai-rag-application/
│
├── data/
│   └── documents/
│       └── ISLP_website.pdf
│
├── vector_store/
│   ├── islp_faiss.index
│   └── chunk_metadata.json
│
├── src/
│   ├── __init__.py
│   ├── document_processor.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── prompts.py
│   └── rag_pipeline.py
│
├── notebooks/
│   └── rag_application.ipynb
│
├── app.py
├── test_rag_answer.py
├── requirements.txt
├── .gitignore
└── README.md
```

**Note:** The PDF, generated FAISS index, metadata, and virtual environment are kept locally and excluded from the public repository where appropriate.

## 7. Installation and Setup

### Prerequisites

- Python installed on your computer.
- Git installed.
- Visual Studio Code or another Python development environment.
- An authorized copy of the ISLP PDF.

### Step 1: Clone the Repository

```bash
git clone https://github.com/sangvivy/generative-ai-rag-application.git
```

Navigate into the project directory:

```bash
cd generative-ai-rag-application
```

### Step 2: Create a Virtual Environment

On Windows:

```powershell
python -m venv venv
```

Activate the environment:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 4: Add the Source PDF

Create the following directory if it does not already exist:

```text
data/documents/
```

Place your authorized copy of the ISLP PDF inside it, using this filename:

```text
ISLP_website.pdf
```

### Step 5: Prepare the Vector Store

Run the PDF-processing, chunking, embedding, and FAISS indexing workflow in the Jupyter notebook:

```text
notebooks/rag_application.ipynb
```

Complete the notebook's preprocessing and vector-store creation steps before running the application.

The generated files should be saved as:

```text
vector_store/islp_faiss.index
vector_store/chunk_metadata.json
```

### Step 6: Run the Application

Start the Streamlit application:

```powershell
streamlit run app.py
```

Streamlit will provide a local URL that you can open in your browser.

### Step 7: Run the RAG and Non-RAG Test

To test answer generation from the terminal:

```powershell
python test_rag_answer.py
```

The first execution may take longer because the embedding and text-generation models need to be downloaded and loaded.

## 8. Results and Evaluation

The preprocessing and retrieval stages were successfully implemented and tested.

### Technical Results

| Component | Result |
|---|---:|
| PDF pages processed | 613 |
| Extracted text characters | 1,469,904 |
| Text chunks generated | 1,982 |
| Embedding dimensions | 384 |
| Indexed vectors | 1,982 |
| FAISS index loading | Successful |
| Document retrieval | Successful |

### RAG vs. Non-RAG Experiment

The same question was submitted to both generation methods:

**Question:**

"What is the difference between supervised and unsupervised learning?"

**RAG-generated response:**

"Unsupervised learning is often much more challenging."

**Non-RAG-generated response:**

"Supervised and unsupervised learning is a supervised learning process."

### Interpretation

The RAG pipeline successfully retrieved relevant passages from the textbook, including passages from PDF pages 35, 36, 509, and 510.

However, the generated responses were incomplete and did not accurately explain the distinction between the two learning approaches.

This demonstrates that retrieving relevant information is only one part of a successful RAG system. The quality of generated answers also depends on context selection, prompt construction, and the language model's generation capabilities.

The experiment highlights the importance of evaluating both retrieval performance and answer-generation quality.

## 9. Challenges and Limitations

Several challenges were encountered during development:

**1. Context Selection**

Although FAISS retrieved relevant passages, the context passed to the language model did not always contain the complete information needed to answer the question.

**2. Model Performance**

The selected FLAN-T5-small model produced incomplete and sometimes inaccurate answers. Its generation quality was a limitation of the current implementation.

**3. Hardware Limitations**

The application was developed on a CPU-based environment. A larger text-generation model initially encountered memory-related issues, leading to the selection of a smaller model.

**4. Answer Evaluation**

Successful retrieval did not always result in accurate answers. This emphasized the need to evaluate retrieval relevance and answer quality separately.

## 10. Future Improvements

Potential improvements include:

- Experimenting with more capable instruction-tuned language models.
- Improving context selection and passage ranking.
- Testing different chunk sizes and overlap configurations.
- Implementing reranking to improve retrieval relevance.
- Evaluating the system with a larger set of questions.
- Measuring retrieval performance and answer quality using appropriate evaluation metrics.
- Improving source citations and answer traceability.
- Exploring GPU-based model execution where suitable hardware is available.

## 11. Key Learning Outcomes

Through this project, I gained practical experience in:

- Understanding Generative AI and Retrieval-Augmented Generation.
- Extracting and preprocessing PDF documents.
- Applying text chunking techniques.
- Generating embeddings using Sentence Transformers.
- Building and querying vector databases with FAISS.
- Integrating Hugging Face language models into a Python application.
- Designing prompts for context-aware generation.
- Comparing RAG and non-RAG approaches.
- Developing interactive AI applications using Streamlit.
- Identifying and documenting limitations in AI-generated outputs.

## 12. Reproducibility and Data Usage

The source PDF and generated vector-store files are not distributed in this repository.

To reproduce the project, obtain the textbook through an authorized source, place it in the specified local directory, and run the preprocessing and indexing workflow.

Model weights are downloaded through Hugging Face when required.

## 13. Author

**Vivian Sang**

Data Science and Analytics Student | Data & AI

GitHub: [sangvivy](https://github.com/sangvivy)

---

