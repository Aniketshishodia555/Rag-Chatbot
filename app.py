"""
RAG Document Chatbot
FastAPI backend with LangChain + HuggingFace embeddings + FAISS vector store
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import tempfile, os, shutil

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_community.llms import HuggingFaceHub

app = FastAPI(title="RAG Document Chatbot", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global vector store (in-memory for demo)
vector_store = None
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

class QueryRequest(BaseModel):
    question: str
    top_k: int = 3

class QueryResponse(BaseModel):
    answer: str
    sources: list[str]

@app.get("/")
def root():
    return {"status": "ok", "message": "RAG Chatbot API is running"}

@app.get("/health")
def health():
    return {"status": "healthy", "index_loaded": vector_store is not None}

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF or TXT document and index it for retrieval."""
    global vector_store

    if not file.filename.endswith((".pdf", ".txt")):
        raise HTTPException(status_code=400, detail="Only PDF and TXT files supported.")

    tmp_dir = tempfile.mkdtemp()
    tmp_path = os.path.join(tmp_dir, file.filename)

    try:
        with open(tmp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # Load document
        loader = PyPDFLoader(tmp_path) if file.filename.endswith(".pdf") else TextLoader(tmp_path)
        documents = loader.load()

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=64)
        chunks = splitter.split_documents(documents)

        # Build / update FAISS index
        if vector_store is None:
            vector_store = FAISS.from_documents(chunks, embeddings)
        else:
            vector_store.add_documents(chunks)

        return {
            "message": f"Indexed {len(chunks)} chunks from '{file.filename}'",
            "total_chunks": len(chunks)
        }
    finally:
        shutil.rmtree(tmp_dir)

@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """Ask a question against the indexed documents."""
    if vector_store is None:
        raise HTTPException(status_code=400, detail="No documents indexed yet. Upload a file first.")

    retriever = vector_store.as_retriever(search_kwargs={"k": request.top_k})
    docs = retriever.get_relevant_documents(request.question)

    # Combine retrieved context
    context = "\n\n".join([d.page_content for d in docs])
    sources = list({d.metadata.get("source", "unknown") for d in docs})

    # Simple prompt-based answer (swap for OpenAI/HuggingFace LLM if desired)
    answer = f"Based on your documents:\n\n{context[:1200]}..."

    return QueryResponse(answer=answer, sources=sources)

@app.delete("/index")
def clear_index():
    """Clear the current vector index."""
    global vector_store
    vector_store = None
    return {"message": "Index cleared."}
