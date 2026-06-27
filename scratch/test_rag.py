import os
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.loader import load_document
from src.chunker import chunk_documents
from src.vectordb import HybridIndexManager
from src.retriever import UnifiedRetriever

def run_test():
    print("=== Starting RAG Component Integration Test ===")
    
    # 1. Create a mock TXT document
    test_doc_name = "test_employee_handbook.txt"
    test_content = """
    Enterprise Employee Leave Policy:
    Employees are entitled to 24 paid vacation days per calendar year.
    Vacation requests must be submitted at least 2 weeks in advance to the HR manager.
    Sick leave is provided up to 10 days per year with a valid medical certificate.
    Remote work is permitted up to 2 days per week with departmental head approval.
    """
    
    print(f"Creating mock document: {test_doc_name}")
    data_dir = Path("d:/RAG/data")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. Ingest using loader
    print("Testing loader...")
    docs = load_document(test_content.encode("utf-8"), test_doc_name)
    assert len(docs) == 1
    assert docs[0].metadata["source"] == test_doc_name
    print(f"Loader parsed {len(docs)} documents successfully.")
    
    # 3. Test chunking
    print("Testing chunker...")
    chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=50)
    print(f"Split into {len(chunks)} chunks.")
    for idx, c in enumerate(chunks):
        print(f"  Chunk {idx}: len={c.metadata['char_count']}, words={c.metadata['word_count']}")
        assert "chunk_id" in c.metadata
        
    # 4. Test Indexing (Chroma & BM25)
    print("Testing HybridIndexManager initialization (Local embeddings)...")
    # Initialize with blank keys for local embedding test
    manager = HybridIndexManager(google_api_key="", openai_api_key="")
    
    # Clean previous records for this doc
    manager.delete_document(test_doc_name)
    
    print("Adding chunks to DB...")
    manager.add_documents(chunks)
    
    # List documents to verify
    docs_summary = manager.list_documents()
    print("List of documents in vector store:")
    print(docs_summary)
    
    assert any(d["filename"] == test_doc_name for d in docs_summary)
    print("Verification: Document successfully listed in database.")
    
    # 5. Test Retrievals
    print("Testing search retrieval...")
    retriever = UnifiedRetriever(index_manager=manager, use_reranker=True)
    
    query = "How many vacation days can I take?"
    print(f"Query: '{query}'")
    
    print("Running Vector-only search...")
    vec_results = manager.similarity_search(query, k=3)
    for doc, score in vec_results:
        print(f"  Score: {score:.4f} | Chunk ID: {doc.metadata['chunk_id']} | Content: {doc.page_content.strip()}")
        
    print("Running BM25-only search...")
    bm_results = manager.bm25_search(query, k=3)
    for doc, score in bm_results:
        print(f"  Score: {score:.4f} | Chunk ID: {doc.metadata['chunk_id']} | Content: {doc.page_content.strip()}")
        
    print("Running Hybrid Search + CrossEncoder Re-ranking...")
    hybrid_results = retriever.retrieve(query, mode="hybrid", top_k=3, re_rank_top_k=2)
    for doc, score in hybrid_results:
        print(f"  Calibrated Score: {score:.4f} | Chunk ID: {doc.metadata['chunk_id']} | Content: {doc.page_content.strip()}")
        
    assert len(hybrid_results) > 0
    print("=== Integration Test Complete: SUCCESS ===")

if __name__ == "__main__":
    run_test()
