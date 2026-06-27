from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.config import settings

def chunk_documents(documents: List[Document], chunk_size: int = None, chunk_overlap: int = None) -> List[Document]:
    """Split a list of documents into smaller text chunks with overlaps."""
    size = chunk_size or settings.chunk_size
    overlap = chunk_overlap or settings.chunk_overlap
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = splitter.split_documents(documents)
    
    # Enrich metadata with unique IDs and statistics
    for idx, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page", 1)
        # Create a unique, reproducible chunk identifier
        chunk.metadata["chunk_id"] = f"{source}_p{page}_c{idx}"
        chunk.metadata["char_count"] = len(chunk.page_content)
        chunk.metadata["word_count"] = len(chunk.page_content.split())
        
    return chunks
