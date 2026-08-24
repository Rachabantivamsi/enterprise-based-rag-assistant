import os
import streamlit as st
#from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_ollama import ChatOllama

from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain

# ----------------------------------------------------
# Load Environment Variables
# ----------------------------------------------------

#load_dotenv()

#GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

#os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

# ----------------------------------------------------
# Streamlit Page
# ----------------------------------------------------

st.set_page_config(
    page_title="Enterprise AI Knowledge Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Enterprise AI Knowledge Assistant")

st.write(
    "Upload a PDF and ask questions using Retrieval-Augmented Generation (RAG) powered by a local Llama model."
)

# ----------------------------------------------------
# Sidebar
# ----------------------------------------------------

st.sidebar.title("📂 Upload Document")

uploaded_file = st.sidebar.file_uploader(
    "Choose a PDF",
    type="pdf"
)

# ----------------------------------------------------
# Load Embedding Model
# ----------------------------------------------------

@st.cache_resource
def load_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
# ----------------------------------------------------
# Main Application
# ----------------------------------------------------

if uploaded_file:

    if not os.path.exists("data/uploads"):
        os.makedirs("data/uploads")

    pdf_path = os.path.join(
        "data/uploads",
        uploaded_file.name
    )

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("✅ PDF Uploaded Successfully")

    # ------------------------------------------------
    # Load PDF
    # ------------------------------------------------

    loader = PyPDFLoader(pdf_path)

    documents = loader.load()
    #st.write("Extracted text:")
    #st.write(documents[0].page_content)

    st.success(f"✅ PDF Loaded ({len(documents)} Pages)")

    # ------------------------------------------------
    # Split into Chunks
    # ------------------------------------------------

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    st.success(f"✅ {len(chunks)} Chunks Created")
    # Check whether text was extracted
    if not chunks:
        st.error(
            "❌ No text could be extracted from this PDF. "
            "The PDF may contain scanned images instead of selectable text."
        )
        st.stop()
    
    # ------------------------------------------------
    # Embeddings
    # ------------------------------------------------

    embeddings = load_embeddings()

    # ------------------------------------------------
    # Vector Database
    # ------------------------------------------------

    with st.spinner("Creating FAISS Vector Database..."):

        vectorstore = FAISS.from_documents(
            chunks,
            embeddings
        )

    st.success("✅ Vector Database Created")

    # ------------------------------------------------
    # Retriever
    # ------------------------------------------------

    retriever = vectorstore.as_retriever(
        search_kwargs={"k":3}
    )

    # ------------------------------------------------
    # Gemini Model
    # ------------------------------------------------
    llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
    )

    # ------------------------------------------------
    # Prompt
    # ------------------------------------------------

    prompt = ChatPromptTemplate.from_template(
        """
You are an intelligent AI Assistant.

Answer the question ONLY using the context below.

If the answer is not available in the context,
reply with:

"I couldn't find that information in the uploaded document."

Context:
{context}

Question:
{input}
"""
    )

    # ------------------------------------------------
    # Create Document Chain
    # ------------------------------------------------

    document_chain = create_stuff_documents_chain(
        llm,
        prompt
    )

    # ------------------------------------------------
    # Create Retrieval Chain
    # ------------------------------------------------

    retrieval_chain = create_retrieval_chain(
        retriever,
        document_chain
    )

    st.divider()

    st.header("💬 Ask Questions")

    question = st.text_input(
        "Enter your question..."
    )

    if question:

        with st.spinner("Thinking..."):

            response = retrieval_chain.invoke(
                {
                    "input": question
                }
            )

        st.success("✅ Answer Generated")

        st.subheader("Answer")

        st.write(response["answer"])

    with st.expander("📄 Document Statistics"):

        col1, col2 = st.columns(2)

        col1.metric("Pages", len(documents))
        col2.metric("Chunks", len(chunks))

else:

    st.info("👈 Upload a PDF from the sidebar to begin.")