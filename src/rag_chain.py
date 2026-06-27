import re
import time
from typing import List, Dict, Any, Tuple
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from src.config import settings
from src.retriever import UnifiedRetriever

def get_llm(provider: str = None, google_api_key: str = None, openai_api_key: str = None, temperature: float = 0.0):
    """Factory function to build LLM clients dynamically."""
    prov = provider or settings.default_llm_provider
    g_key = google_api_key or settings.google_api_key
    o_key = openai_api_key or settings.openai_api_key
    
    if prov == "gemini":
        if not g_key:
            raise ValueError("Google API key is missing. Please provide a GOOGLE_API_KEY in configuration or UI.")
        return ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key=g_key,
            temperature=temperature
        )
    elif prov == "openai":
        if not o_key:
            raise ValueError("OpenAI API key is missing. Please provide an OPENAI_API_KEY in configuration or UI.")
        return ChatOpenAI(
            model="gpt-4o-mini",
            api_key=o_key,
            temperature=temperature
        )
    else:
        raise ValueError(f"Unknown LLM provider: {prov}")

def contextualize_query(query: str, history: List[Dict[str, str]], llm) -> str:
    """
    Reformulate the query if conversation history is present, making it standalone.
    Prevents reference issues like 'What is it?' or 'Where is that policy?'.
    """
    if not history:
        return query
        
    # Format history for LLM prompt
    history_str = ""
    for msg in history:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"
        
    prompt = f"""Given the following conversation history and a follow-up question, rephrase the follow-up question to be a self-contained, standalone question that includes all necessary context from the conversation. Do NOT answer the question, just rephrase it.

Conversation History:
{history_str}

Follow-up Question: {query}
Standalone Question:"""

    try:
        response = llm.invoke(prompt)
        standalone_query = response.content.strip()
        # Return cleaned standalone query if it seems valid, else fallback
        if standalone_query:
            return standalone_query
    except Exception as e:
        print(f"Error during query contextualization: {e}")
        
    return query

def extract_cited_sources(answer: str, retrieved_chunks: List[Tuple[Document, float]]) -> List[Dict[str, Any]]:
    """
    Analyzes the answer text to find matches against retrieved documents' metadata.
    Provides structured verification that the LLM only cites documents that were actually retrieved.
    """
    cited_sources = []
    seen_sources = set()
    
    # Lowercase answer for easy lookup
    lower_answer = answer.lower()
    
    for doc, score in retrieved_chunks:
        filename = doc.metadata.get("source", "")
        if not filename:
            continue
            
        # Check if LLM cited or referenced the document name
        # We also look for specific page/row references if they appear in the text
        clean_filename = filename.lower()
        if clean_filename in lower_answer or re.sub(r'[\s_]+', '', clean_filename) in re.sub(r'[\s_]+', '', lower_answer):
            # Check page/row details in metadata
            page = doc.metadata.get("page")
            row = doc.metadata.get("row")
            sheet = doc.metadata.get("sheet")
            
            source_key = f"{filename}_p{page}_r{row}_s{sheet}"
            if source_key not in seen_sources:
                seen_sources.add(source_key)
                source_info = {
                    "document": filename,
                    "text": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
                }
                if page is not None:
                    source_info["page"] = page
                if row is not None:
                    source_info["row"] = row
                if sheet is not None:
                    source_info["sheet"] = sheet
                    
                cited_sources.append(source_info)
                
    return cited_sources

def calculate_confidence(retrieved_chunks: List[Tuple[Document, float]], answer: str) -> float:
    """
    Computes a query-answer confidence score.
    Combines:
    - Retrieval similarity/relevance scores
    - Hallucination check (if 'could not find' is in answer, confidence is 0.0)
    """
    if "could not find this information in the knowledge base" in answer.lower():
        return 0.0
        
    if not retrieved_chunks:
        return 0.0
        
    # Average score of retrieved chunks
    avg_retrieval_score = sum(score for _, score in retrieved_chunks) / len(retrieved_chunks)
    
    # We calibrate to range [0, 1]
    return round(min(max(avg_retrieval_score, 0.1), 1.0), 2)

def generate_answer(
    query: str, 
    history: List[Dict[str, str]], 
    retriever: UnifiedRetriever, 
    llm_provider: str = None, 
    google_api_key: str = None, 
    openai_api_key: str = None,
    retrieval_mode: str = "hybrid",
    vector_weight: float = 0.7,
    bm25_weight: float = 0.3
) -> Dict[str, Any]:
    """Runs the full RAG execution pipeline: retrieve, contextualize, answer, verify."""
    metrics = {}
    
    # 1. Initialize LLM
    try:
        llm = get_llm(
            provider=llm_provider,
            google_api_key=google_api_key,
            openai_api_key=openai_api_key
        )
    except Exception as e:
        return {
            "answer": f"Configuration Error: {str(e)}",
            "sources": [],
            "confidence": 0.0,
            "metrics": {"total_time": 0.0}
        }
        
    # 2. Contextualize query with history
    start_time = time.time()
    standalone_query = contextualize_query(query, history, llm)
    metrics["contextualization_time"] = round(time.time() - start_time, 3)
    
    # 3. Retrieve chunks
    start_time = time.time()
    retrieved_chunks = retriever.retrieve(
        standalone_query, 
        mode=retrieval_mode,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight
    )
    metrics["retrieval_time"] = round(time.time() - start_time, 3)
    
    if not retrieved_chunks:
        return {
            "answer": "I could not find this information in the knowledge base.",
            "sources": [],
            "confidence": 0.0,
            "metrics": metrics
        }
        
    # 4. Format prompt and generate response
    context_str = ""
    for idx, (doc, score) in enumerate(retrieved_chunks):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        row = doc.metadata.get("row")
        sheet = doc.metadata.get("sheet")
        
        loc_str = ""
        if page is not None:
            loc_str = f"Page {page}"
        elif row is not None:
            loc_str = f"Row {row}"
            if sheet is not None:
                loc_str += f" (Sheet: {sheet})"
                
        context_str += f"--- BLOCK {idx + 1} (Source: {source}, Location: {loc_str}, Relevance: {score:.2f}) ---\n"
        context_str += f"{doc.page_content}\n\n"
        
    system_prompt = f"""You are an advanced Enterprise Knowledge Assistant. Your goal is to answer the user's query truthfully and accurately, using ONLY the provided context blocks.

Strict Rules for Hallucination Prevention:
1. Answer the question using ONLY the facts present in the Context section below. Do NOT assume, extrapolate, or bring in outside knowledge.
2. If the context does not contain the answer to the question, you must respond EXACTLY with:
   "I could not find this information in the knowledge base."
   Do NOT provide any partial answers, guesses, or external context if the answer is missing.
3. Every fact or claim you make in the answer MUST be followed by an inline citation to its source document and location.
   Example format: [DocumentName, Page X] or [DocumentName, Row Y] (e.g., [HR_Policy.pdf, Page 12]).
4. Do not make up citations. Only cite the documents listed in the context.

Context:
{context_str}

Standalone Question:
{standalone_query}
"""

    start_time = time.time()
    try:
        response = llm.invoke(system_prompt)
        answer = response.content.strip()
    except Exception as e:
        answer = f"Error during generation: {str(e)}"
    metrics["generation_time"] = round(time.time() - start_time, 3)
    
    # 5. Post-process to extract and verify cited sources
    sources = extract_cited_sources(answer, retrieved_chunks)
    
    # 6. Calculate confidence score
    confidence = calculate_confidence(retrieved_chunks, answer)
    
    # Clean up sources list if the answer fell back to "could not find"
    if confidence == 0.0:
        sources = []
        
    metrics["total_time"] = round(sum(metrics.values()), 3)
    
    return {
        "answer": answer,
        "sources": sources,
        "confidence": confidence,
        "metrics": metrics,
        # Return full chunks for advanced UI inspection
        "raw_chunks": [
            {
                "text": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score)
            }
            for doc, score in retrieved_chunks
        ]
    }
