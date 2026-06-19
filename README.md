# Multi-Document RAG Chatbot

A local question-answering chatbot powered by Retrieval-Augmented Generation (RAG). 
Built with a modern, decoupled architecture featuring a FastAPI backend and a clean, custom web interface. Upload any combination of PDF, Word, or text files and ask questions across all of them, the app retrieves the most relevant passages and generates grounded answers with source citations. Runs entirely on your machine, no API key or cost.

---

## Features

- Upload and query multiple documents simultaneously
- Supports PDF, DOCX, and TXT file formats
- Answers grounded strictly in uploaded content with source file citations
- Runs 100% locally with no API key, no data sent anywhere
- Powered by Llama 3.2 via Ollama and semantic search via sentence-transformers
- **Custom Full-Stack Architecture:** Clean, responsive vanilla web frontend communicating with a RESTful Python backend.

---

## Setup

**1. Install Ollama and pull the model**

Download Ollama from [ollama.com](https://ollama.com) and install it. Then run:

```bash
ollama pull llama3.2
```

**2. Clone the repo**

```bash
git clone https://github.com/aminzafar/multi-doc-rag-chatbot.git
cd multi-doc-rag-chatbot
```

**3. Create and activate a virtual environment**

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

**4. Install dependencies**

Ensure your `requirements.txt` includes the new web framework dependencies alongside your AI tools:
```bash
pip install -r requirements.txt
```
*(Note: If installing manually, you will need: `langchain langchain-community langchain-huggingface sentence-transformers faiss-cpu docx2txt pypdf fastapi uvicorn python-multipart`)*

**5. Run the server**

Start the FastAPI application using Uvicorn:

```bash
uvicorn main:app --reload
```
Open your browser and navigate to **http://127.0.0.1:8000** to use the application.

---

## How it works

1. **Frontend to API:** The custom HTML/JS interface sends files to the `/api/upload` endpoint.
2. **Processing:** Documents are loaded and split into overlapping text chunks.
3. **Embedding:** Each chunk is converted into a vector embedding using `all-MiniLM-L6-v2`.
4. **Storage:** Embeddings are stored in a FAISS vector database in memory.
5. **Retrieval:** On each question sent to the `/api/chat` endpoint, the most semantically relevant chunks are retrieved from FAISS.
6. **Generation:** Retrieved chunks are passed as context to the local Llama 3.2 model, which generates the answer and returns it as JSON to the UI.

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| [FastAPI](https://fastapi.tiangolo.com/) | REST API backend and routing |
| HTML / CSS / JS | Custom, lightweight frontend interface |
| [LangChain](https://langchain.com/) | RAG pipeline orchestration |
| [Ollama + Llama 3.2](https://ollama.com/) | Local LLM for answer generation |
| [sentence-transformers](https://www.sbert.net/) | Semantic text embeddings |
| [FAISS](https://faiss.ai/) | Vector similarity search |
| Python 3.11 | Core language |

---

Built by [Amin Zafar](https://github.com/aminzafar)