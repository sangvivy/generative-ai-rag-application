
import streamlit as st
from src.rag_pipeline import RAGPipeline

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Generative AI RAG Application",
    page_icon="📚",
    layout="wide"
)

# --------------------------------------------------
# LOAD RAG PIPELINE
# --------------------------------------------------

@st.cache_resource
def load_pipeline():
    return RAGPipeline()


# --------------------------------------------------
# APPLICATION INTERFACE
# --------------------------------------------------

st.title("Generative AI RAG Application")

st.write(
    "An educational question-answering system using "
    "An Introduction to Statistical Learning with Applications in Python."
)

st.divider()

st.subheader("Ask a Question")

question = st.text_area(
    "Enter your question:",
    placeholder="Example: What is the difference between supervised and unsupervised learning?",
    height=100
)

answer_mode = st.radio(
    "Choose an answer mode:",
    ["With RAG", "Without RAG"],
    horizontal=True
)

# --------------------------------------------------
# GENERATE ANSWER
# --------------------------------------------------

if st.button("Generate Answer", type="primary"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:
        try:
            with st.spinner("Loading models and generating your answer..."):

                pipeline = load_pipeline()

                if answer_mode == "With RAG":
                    result = pipeline.generate_rag_answer(question)

                    answer = result["answer"]
                    sources = result["sources"]
                    retrieved_documents = result["retrieved_documents"]

                else:
                    result = pipeline.generate_non_rag_answer(question)

                    answer = result
                    sources = []
                    retrieved_documents = []

            # Display answer
            st.subheader("Generated Answer")
            st.write(answer)

            # Display sources for RAG
            if answer_mode == "With RAG":

                st.subheader("Source Pages")

                if sources:
                    st.write(", ".join(map(str, sources)))
                else:
                    st.info("No source pages were returned.")

                with st.expander("View Retrieved Textbook Passages"):
                    for document in retrieved_documents:
                        st.markdown(
                            f"**PDF Page {document['page']}**"
                        )
                        st.write(document["content"])
                        st.divider()

            else:
                st.caption(
                    "This answer was generated without retrieving "
                    "information from the textbook."
                )

        except Exception as error:
            st.error(f"An error occurred: {error}")
