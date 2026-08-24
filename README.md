# Enterprise-Based RAG Assistant

An Enterprise AI Knowledge Assistant that uses Retrieval-Augmented Generation (RAG) to answer questions from uploaded PDF documents.

## Features

- Upload PDF documents through a Streamlit interface
- Extract and split PDF text into smaller chunks
- Generate semantic embeddings using Hugging Face
- Store document embeddings in a FAISS vector database
- Retrieve the most relevant document chunks for a user query
- Generate answers using a local Llama 3.2 model through Ollama
- No Gemini API key or cloud API quota required

## Tech Stack

- Python
- Streamlit
- LangChain
- FAISS
- Hugging Face Embeddings
- Ollama
- Llama 3.2
- PyPDF

## RAG Workflow

PDF Upload → Text Extraction → Chunking → Embeddings → FAISS Vector Store → Similarity Search → Relevant Context → Llama 3.2 → Answer

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/Rachabantivamsi/enterprise-based-rag-assistant.git
cd enterprise-based-rag-assistant