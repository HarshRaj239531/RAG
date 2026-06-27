import os
import pickle
from pathlib import Path
from typing import List, Dict, Any, Tuple
from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from src.config import settings
from src.embeddings import get_embeddings

class HybridIndexManager:
    def __init__(self, google_api_key: str = None, openai_api_key: str = None):
        self.google_api_key = google_api_key
        self.openai_api_key = openai_api_key
        self.db_dir = settings.db_dir
        self.chunks_file = self.db_dir / "chunks.pkl"
        
        # Initialize Embeddings
        self.embeddings = get_embeddings(
            google_api_key=self.google_api_key,
            openai_api_key=self.openai_api_key
        )
        
        # Initialize Chroma DB
        self.vector_store = Chroma(
            persist_directory=str(self.db_dir),
            embedding_function=self.embeddings,
            collection_name="enterprise_rag"
        )
        
        # Chunks cache & BM25
        self.chunks: List[Document] = []
        self.bm25: BM25Okapi = None
        self._load_chunks_cache()
        
    def _load_chunks_cache(self):
        """Loads chunks from cache and builds the BM25 index."""
        if self.chunks_file.exists():
            try:
                with open(self.chunks_file, "rb") as f:
                    self.chunks = pickle.load(f)
                self._build_bm25()
            except Exception as e:
                print(f"Error loading chunks cache: {e}")
                self.chunks = []
                
    def _save_chunks_cache(self):
        """Saves chunks cache to disk."""
        self.db_dir.mkdir(parents=True, exist_ok=True)
        try:
            with open(self.chunks_file, "wb") as f:
                pickle.dump(self.chunks, f)
        except Exception as e:
            print(f"Error saving chunks cache: {e}")
            
    def _build_bm25(self):
        """Builds BM25 index from current chunks."""
        if not self.chunks:
            self.bm25 = None
            return
        
        # Tokenize content for BM25
        tokenized_corpus = [doc.page_content.lower().split() for doc in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        
    def add_documents(self, documents: List[Document]):
        """Adds text chunks to Chroma DB, updates chunks list, and rebuilds BM25."""
        if not documents:
            return
            
        # Add to Chroma
        self.vector_store.add_documents(documents)
        
        # Add to local cache and save, avoiding duplicates
        existing_ids = {doc.metadata.get("chunk_id") for doc in self.chunks if "chunk_id" in doc.metadata}
        new_docs = [doc for doc in documents if doc.metadata.get("chunk_id") not in existing_ids]
        
        self.chunks.extend(new_docs)
        self._save_chunks_cache()
        self._build_bm25()
        
    def delete_document(self, filename: str):
        """Deletes a document by name from both Chroma and BM25 index."""
        # Delete from Chroma using metadata filter
        collection = self.vector_store._collection
        results = collection.get(where={"source": filename})
        ids_to_delete = results.get("ids", [])
        
        if ids_to_delete:
            collection.delete(ids=ids_to_delete)
            
        # Delete from cache, resave and rebuild BM25
        self.chunks = [doc for doc in self.chunks if doc.metadata.get("source") != filename]
        self._save_chunks_cache()
        self._build_bm25()
        
    def list_documents(self) -> List[Dict[str, Any]]:
        """Returns metadata summary of all ingested documents."""
        docs_summary = {}
        for doc in self.chunks:
            source = doc.metadata.get("source", "unknown")
            char_count = doc.metadata.get("char_count", len(doc.page_content))
            word_count = doc.metadata.get("word_count", len(doc.page_content.split()))
            page = doc.metadata.get("page", 1)
            
            if source not in docs_summary:
                docs_summary[source] = {
                    "filename": source,
                    "pages": set(),
                    "chunks": 0,
                    "char_count": 0,
                    "word_count": 0
                }
            
            docs_summary[source]["pages"].add(page)
            docs_summary[source]["chunks"] += 1
            docs_summary[source]["char_count"] += char_count
            docs_summary[source]["word_count"] += word_count
            
        # Format pages as length
        for source in docs_summary:
            docs_summary[source]["pages"] = len(docs_summary[source]["pages"])
            
        return list(docs_summary.values())
        
    def similarity_search(self, query: str, k: int = 5) -> List[Tuple[Document, float]]:
        """Vector similarity search returning documents and relevance scores."""
        results = self.vector_store.similarity_search_with_relevance_scores(query, k=k)
        # Filter negative scores if any (relevance score format in langchain varies by metric)
        valid_results = []
        for doc, score in results:
            # normalize negative scores to 0.0
            norm_score = max(0.0, score)
            valid_results.append((doc, norm_score))
        return valid_results

    def bm25_search(self, query: str, k: int = 5) -> List[Tuple[Document, float]]:
        """BM25 lexical search returning top documents and normalized scores."""
        if not self.bm25 or not self.chunks:
            return []
            
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        
        # Pair documents with scores, sort descending
        doc_scores = list(zip(self.chunks, scores))
        doc_scores = sorted(doc_scores, key=lambda x: x[1], reverse=True)
        
        top_results = doc_scores[:k]
        if not top_results:
            return []
        
        max_score = top_results[0][1]
        results = []
        for doc, score in top_results:
            # Simple normalization of BM25 score relative to top score
            norm_score = (score / max_score) if max_score > 0 else 0.0
            results.append((doc, norm_score))
            
        return results

def reciprocal_rank_fusion(
    vector_results: List[Tuple[Document, float]], 
    bm25_results: List[Tuple[Document, float]], 
    k: int = 60,
    top_n: int = 5,
    vector_weight: float = 0.7,
    bm25_weight: float = 0.3
) -> List[Tuple[Document, float]]:
    """Combines vector and BM25 results using Reciprocal Rank Fusion (RRF)."""
    rrf_scores = {}
    doc_map = {}
    
    def get_id(doc: Document) -> str:
        return doc.metadata.get("chunk_id") or doc.page_content
        
    # Process vector results
    for rank, (doc, _) in enumerate(vector_results):
        doc_id = get_id(doc)
        doc_map[doc_id] = doc
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + vector_weight * (1.0 / (k + (rank + 1)))
        
    # Process BM25 results
    for rank, (doc, _) in enumerate(bm25_results):
        doc_id = get_id(doc)
        doc_map[doc_id] = doc
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + bm25_weight * (1.0 / (k + (rank + 1)))
        
    # Sort docs by RRF score descending
    sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    
    fused_results = []
    if sorted_docs:
        max_rrf = sorted_docs[0][1]
        for doc_id, score in sorted_docs[:top_n]:
            norm_score = score / max_rrf if max_rrf > 0 else 0.0
            fused_results.append((doc_map[doc_id], norm_score))
            
    return fused_results
