import os
import math
from typing import List, Tuple, Dict, Any
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from src.config import settings
from src.vectordb import HybridIndexManager, reciprocal_rank_fusion

class UnifiedRetriever:
    def __init__(self, index_manager: HybridIndexManager, use_reranker: bool = True):
        self.index_manager = index_manager
        self.use_reranker = use_reranker
        self.reranker_model = None
        
        # Lazy load the re-ranker model to speed up application boot
        if self.use_reranker:
            # We will initialize it, which can be done on the fly
            pass
            
    def _load_reranker(self):
        """Lazy load the CrossEncoder re-ranker model."""
        if self.reranker_model is None:
            try:
                # Use a small, high-performance cross-encoder model
                self.reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512)
            except Exception as e:
                print(f"Error loading CrossEncoder model: {e}. Re-ranking will be disabled.")
                self.use_reranker = False
                
    def retrieve(
        self, 
        query: str, 
        mode: str = "hybrid", 
        top_k: int = None, 
        re_rank_top_k: int = None,
        vector_weight: float = None,
        bm25_weight: float = None
    ) -> List[Tuple[Document, float]]:
        """
        Retrieves matching chunks using the specified mode and applies re-ranking if enabled.
        Modes: 'vector', 'bm25', 'hybrid'
        """
        k = top_k or settings.top_k
        rr_k = re_rank_top_k or settings.re_rank_top_k
        v_weight = vector_weight if vector_weight is not None else settings.vector_search_weight
        b_weight = bm25_weight if bm25_weight is not None else settings.bm25_search_weight
        
        # If there are no documents, return empty list immediately
        if not self.index_manager.chunks:
            return []
            
        candidates: List[Tuple[Document, float]] = []
        if mode == "vector":
            candidates = self.index_manager.similarity_search(query, k=k)
        elif mode == "bm25":
            candidates = self.index_manager.bm25_search(query, k=k)
        elif mode == "hybrid":
            # Pull slightly more from each retrieval system for a rich fusion pool
            pool_size = max(k * 2, 10)
            vector_res = self.index_manager.similarity_search(query, k=pool_size)
            bm25_res = self.index_manager.bm25_search(query, k=pool_size)
            candidates = reciprocal_rank_fusion(
                vector_res, 
                bm25_res, 
                top_n=k, 
                vector_weight=v_weight, 
                bm25_weight=b_weight
            )
        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")
            
        # Apply CrossEncoder Re-ranking if enabled
        if self.use_reranker and candidates:
            self._load_reranker()
            if self.reranker_model:
                # Prepare inputs for CrossEncoder
                pairs = [(query, doc.page_content) for doc, _ in candidates]
                # Predict relevance logits
                scores = self.reranker_model.predict(pairs)
                
                # Pair and sort
                ranked_candidates = []
                for i, (doc, _) in enumerate(candidates):
                    ranked_candidates.append((doc, float(scores[i])))
                    
                ranked_candidates = sorted(ranked_candidates, key=lambda x: x[1], reverse=True)
                final_candidates = ranked_candidates[:rr_k]
                
                # Apply sigmoid normalization to project logits to [0.0, 1.0] confidence interval
                normalized_candidates = []
                for doc, score in final_candidates:
                    sigmoid_score = 1.0 / (1.0 + math.exp(-score))
                    normalized_candidates.append((doc, sigmoid_score))
                candidates = normalized_candidates
                    
        return candidates
