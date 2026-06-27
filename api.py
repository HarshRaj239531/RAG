import time
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional
# pyrefly: ignore [missing-import]
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Header
# pyrefly: ignore [missing-import]
from fastapi.middleware.cors import CORSMiddleware
# pyrefly: ignore [missing-import]
from pydantic import BaseModel, Field

from src.config import settings
from src.loader import load_document
from src.chunker import chunk_documents
from src.vectordb import HybridIndexManager
from src.retriever import UnifiedRetriever
from src.rag_chain import generate_answer
from src.utils import log_feedback, get_feedback_metrics

app = FastAPI(
    title="Enterprise RAG API",
    description="REST backend service for the Retrieval-Augmented Generation Knowledge Assistant",
    version="1.0.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for lazy initialization
index_manager = None
retriever = None

def get_rag_components(google_api_key: Optional[str] = None, openai_api_key: Optional[str] = None):
    """Retrieve or dynamically initialize the vector index and retriever with given API keys."""
    global index_manager, retriever
    g_key = google_api_key or settings.google_api_key
    o_key = openai_api_key or settings.openai_api_key
    
    if index_manager is None:
        index_manager = HybridIndexManager(google_api_key=g_key, openai_api_key=o_key)
        retriever = UnifiedRetriever(index_manager=index_manager, use_reranker=True)
    else:
        # Dynamically inject API keys if updated
        if g_key:
            index_manager.google_api_key = g_key
            if hasattr(index_manager.embeddings, "google_api_key"):
                index_manager.embeddings.google_api_key = g_key
        if o_key:
            index_manager.openai_api_key = o_key
            if hasattr(index_manager.embeddings, "openai_api_key"):
                index_manager.embeddings.openai_api_key = o_key
                
    return index_manager, retriever

# Pydantic schemas for request validation
class Message(BaseModel):
    role: str
    content: str

class AskRequest(BaseModel):
    question: str
    history: List[Message] = []
    provider: Optional[str] = None  # 'gemini' or 'openai'
    google_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    retrieval_mode: str = "hybrid"  # 'hybrid', 'vector', 'bm25'
    vector_weight: float = 0.7
    bm25_weight: float = 0.3

class FeedbackRequest(BaseModel):
    question: str
    answer: str
    rating: int  # 1 for thumbs-up, 0 for thumbs-down
    comment: str = ""

@app.get("/")
def read_root():
    """Health check endpoint."""
    return {"status": "online", "service": "Enterprise RAG API", "version": "1.0.0"}

@app.post("/upload")
async def upload_documents(
    files: List[UploadFile] = File(...),
    chunk_size: Optional[int] = Form(None),
    chunk_overlap: Optional[int] = Form(None),
    google_api_key: Optional[str] = Header(None, alias="X-Google-API-Key"),
    openai_api_key: Optional[str] = Header(None, alias="X-OpenAI-API-Key")
):
    """
    Ingest multiple documents (PDF, DOCX, TXT, CSV, Excel), chunk them, 
    generate embeddings, and save to Chroma and BM25 store.
    """
    mgr, _ = get_rag_components(google_api_key, openai_api_key)
    saved_files = []
    total_chunks = 0
    
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    
    for file in files:
        file_path = settings.uploads_dir / file.filename
        
        # Save raw upload to disk
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        try:
            # Re-read raw bytes to process in-memory
            file.file.seek(0)
            file_bytes = await file.read()
            
            # Load and parse document content
            docs = load_document(file_bytes, file.filename)
            
            # Divide into chunks
            chunks = chunk_documents(docs, chunk_size, chunk_overlap)
            
            # Index chunks
            mgr.add_documents(chunks)
            saved_files.append(file.filename)
            total_chunks += len(chunks)
            
        except Exception as e:
            # Delete file on indexing failure
            if file_path.exists():
                file_path.unlink()
            raise HTTPException(status_code=500, detail=f"Failed to process '{file.filename}': {str(e)}")
            
    return {
        "status": "success", 
        "files_ingested": saved_files, 
        "total_chunks_added": total_chunks
    }

@app.post("/ask")
def ask_question(request: AskRequest):
    """
    RAG QA Endpoint. Formulates context-aware questions using history,
    performs hybrid retrieval + re-ranking, and answers using the selected LLM.
    """
    mgr, rtr = get_rag_components(request.google_api_key, request.openai_api_key)
    
    # Map messages back to dictionary list
    hist_dict = [{"role": msg.role, "content": msg.content} for msg in request.history]
    
    response = generate_answer(
        query=request.question,
        history=hist_dict,
        retriever=rtr,
        llm_provider=request.provider,
        google_api_key=request.google_api_key,
        openai_api_key=request.openai_api_key,
        retrieval_mode=request.retrieval_mode,
        vector_weight=request.vector_weight,
        bm25_weight=request.bm25_weight
    )
    
    # Strip raw chunks out of basic API response to keep payload light,
    # but keep citations details.
    if "raw_chunks" in response:
        del response["raw_chunks"]
        
    return response

@app.get("/documents")
def list_documents(
    google_api_key: Optional[str] = Header(None, alias="X-Google-API-Key"),
    openai_api_key: Optional[str] = Header(None, alias="X-OpenAI-API-Key")
):
    """Retrieve metadata of all ingested documents."""
    mgr, _ = get_rag_components(google_api_key, openai_api_key)
    return mgr.list_documents()

@app.delete("/documents/{filename}")
def delete_document(
    filename: str,
    google_api_key: Optional[str] = Header(None, alias="X-Google-API-Key"),
    openai_api_key: Optional[str] = Header(None, alias="X-OpenAI-API-Key")
):
    """Deletes a document and its chunks from the database index and disk files."""
    mgr, _ = get_rag_components(google_api_key, openai_api_key)
    
    # Ensure document exists
    docs = mgr.list_documents()
    exists = any(d["filename"] == filename for d in docs)
    if not exists:
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found in index.")
        
    try:
        mgr.delete_document(filename)
        
        # Clean up raw storage file
        file_path = settings.uploads_dir / filename
        if file_path.exists():
            file_path.unlink()
            
        return {"status": "success", "message": f"Successfully deleted '{filename}' from index and disk."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting '{filename}': {str(e)}")

@app.post("/feedback")
def submit_feedback(request: FeedbackRequest):
    """Logs user thumbs-up/down ratings for responses."""
    try:
        log_feedback(
            query=request.question,
            answer=request.answer,
            rating=request.rating,
            comment=request.comment
        )
        return {"status": "success", "message": "Feedback logged successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to log feedback: {str(e)}")

@app.get("/metrics")
def get_system_metrics(
    google_api_key: Optional[str] = Header(None, alias="X-Google-API-Key"),
    openai_api_key: Optional[str] = Header(None, alias="X-OpenAI-API-Key")
):
    """Exposes system analytics regarding documents and user feedback ratios."""
    mgr, _ = get_rag_components(google_api_key, openai_api_key)
    
    docs = mgr.list_documents()
    total_docs = len(docs)
    total_chunks = sum(d["chunks"] for d in docs)
    total_words = sum(d["word_count"] for d in docs)
    
    feedback = get_feedback_metrics()
    
    return {
        "document_stats": {
            "total_documents": total_docs,
            "total_chunks": total_chunks,
            "total_words": total_words
        },
        "feedback_stats": feedback
    }
