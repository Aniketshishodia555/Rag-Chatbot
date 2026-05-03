# RAG Document Chatbot

A **Retrieval-Augmented Generation (RAG)** API that lets you upload documents (PDF/TXT) and ask questions against them using semantic search and LLM-powered answers.

**Stack:** Python · FastAPI · LangChain · HuggingFace Embeddings · FAISS · Docker

---

## Features

- Upload PDF or TXT documents via REST API
- Chunks and indexes documents using `sentence-transformers/all-MiniLM-L6-v2`
- Semantic similarity search with FAISS vector store
- Query endpoint returns relevant context + source attribution
- Fully containerised with Docker

---

## Quickstart

### Option 1 — Docker (recommended)

```bash
git clone https://github.com/aniketshishodia/rag-chatbot
cd rag-chatbot
docker-compose up --build
```

API available at `http://localhost:8000`

### Option 2 — Local

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| GET | `/health` | Index status |
| POST | `/upload` | Upload & index a document |
| POST | `/query` | Ask a question |
| DELETE | `/index` | Clear the index |

### Upload a document

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@your_document.pdf"
```

### Ask a question

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic of this document?", "top_k": 3}'
```

### Response

```json
{
  "answer": "Based on your documents:\n\n...",
  "sources": ["your_document.pdf"]
}
```

---

## Project Structure

```
rag-chatbot/
├── app.py               # FastAPI application
├── requirements.txt     # Python dependencies
├── Dockerfile           # Container definition
├── docker-compose.yml   # Multi-container setup
└── README.md
```

---

## How It Works

```
Document Upload
      │
      ▼
 PDF/TXT Loader (LangChain)
      │
      ▼
 Text Splitter (512-token chunks, 64 overlap)
      │
      ▼
 HuggingFace Embeddings (all-MiniLM-L6-v2)
      │
      ▼
 FAISS Vector Index
      │
      ▼
 Query → Top-K Retrieval → Context + Answer
```

---

## Tech Highlights

- **LangChain** for document loading, splitting, and retrieval chains
- **HuggingFace sentence-transformers** for free, local embeddings (no API key needed)
- **FAISS** for fast in-memory vector similarity search
- **FastAPI** for async REST API with automatic OpenAPI docs at `/docs`
- **Docker** for zero-dependency deployment

---

## Author

**Aniket Shishodia** — M.Sc. AI, BTU Cottbus-Senftenberg  
[linkedin.com/in/aniketshishodia](https://linkedin.com/in/aniketshishodia)
