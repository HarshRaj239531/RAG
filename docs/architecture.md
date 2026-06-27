# System Architecture: Advanced RAG Knowledge Assistant

This document provides a technical design overview of the Advanced Retrieval-Augmented Generation (RAG) Enterprise Knowledge Assistant.

---

## System Overview

This system combines lexical (BM25) and semantic vector search in a hybrid pipeline, followed by neural re-ranking, conversation memory contextualization, and structured citation extraction. 

```
                                  +-----------------------+
                                  | Documents (PDF, etc.) |
                                  +-----------+-----------+
                                              |
                                              v
                                     +-----------------+
                                     | Loader & Parser |
                                     +--------+--------+
                                              |
                                              v
                                     +-----------------+
                                     |  Text Chunker   |
                                     +--------+--------+
                                              |
                       +----------------------+----------------------+
                       |                                             |
                       v                                             v
          +-----------+-----------+                      +-----------+-----------+
          | Chroma Vector Store   |                      |    BM25 Search Index  |
          | (all-MiniLM-L6-v2)    |                      |      (In-Memory)      |
          +-----------+-----------+                      +-----------+-----------+
                      |                                              |
                      +----------------------+-----------------------+
                                             |
                                             v
                                  +----------+----------+
                                  |  Reciprocal Rank    |
                                  |    Fusion (RRF)     |
                                  +----------+----------+
                                             |
                                             v
                                  +----------+----------+
                                  | CrossEncoder        |
                                  | Re-ranking          |
                                  +----------+----------+
                                             |
                                             v
                                  +----------+----------+
                                  | Hallucination Filter |
                                  | & Prompt Assembly   |
                                  +----------+----------+
                                             |
                                             v
                                  +----------+----------+
                                  | LLM (Gemini/OpenAI) |
                                  +----------+----------+
                                             |
                                             v
                                  +----------+----------+
                                  | Answer + Citations  |
                                  +---------------------+
```

---

## Key Core Components

### 1. Ingestion Pipeline (`src/loader.py`, `src/chunker.py`)
- **Parsers:** PyMuPDF (`fitz`) parses PDFs page-by-page. DOCX, CSV, Excel, and Text files are parsed using their respective Python libraries and converted into text blocks.
- **Splitter:** A `RecursiveCharacterTextSplitter` divides text using logical separator priorities (`\n\n`, `\n`, `" "`, `""`), keeping structure intact. 
- **Enrichment:** Metadata including file name, page, sheet name, row numbers, character counts, and unique chunk IDs (`{filename}_p{page}_c{index}`) are attached.

### 2. Dual Indexes (`src/embeddings.py`, `src/vectordb.py`)
- **Semantic Vector DB:** Text chunks are transformed into 384-dimensional dense vectors using a local HuggingFace model (`sentence-transformers/all-MiniLM-L6-v2`) and saved to a local **Chroma DB** store.
- **Lexical BM25:** The same text chunks are tokenized and loaded into an in-memory **BM25Okapi** index, providing keyword-matching accuracy.

### 3. Reciprocal Rank Fusion (RRF)
To combine dense vector similarity search and sparse keyword search, the system implements a rank-based fusion algorithm.
For any retrieved chunk $d$:

$$RRF(d) = w_{vector} \cdot \frac{1}{k + r_{vector}(d)} + w_{bm25} \cdot \frac{1}{k + r_{bm25}(d)}$$

Where:
- $r_{vector}(d)$ is the rank of $d$ in vector search.
- $r_{bm25}(d)$ is the rank of $d$ in BM25.
- $k$ is a smoothing constant (default: 60).
- $w_{vector}$ and $w_{bm25}$ are weights (default: 0.7 and 0.3).

This prevents high-score dominance of either search algorithm and retrieves text segments possessing both conceptual meaning and matching keyword phrases.

### 4. CrossEncoder Neural Re-ranking (`src/retriever.py`)
Top chunks are re-evaluated using a transformer re-ranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
- The query and chunk contents are processed together: `(query, document_text)`.
- It predicts a logit similarity score.
- Results are sorted by re-rank scores, and the final top $N$ are selected.
- Relevance scores are mapped to a `[0.0, 1.0]` range using a **sigmoid** function:

$$Confidence(d) = \frac{1}{1 + e^{-Score(d)}}$$

### 5. Prompt Grounding & Hallucination Prevention (`src/rag_chain.py`)
- **Query Contextualization:** If chat history is present, the query is rewritten by the LLM into a standalone query based on dialogue history.
- **Strict Prompt Guidelines:** The prompt forces the LLM to answer **strictly** based on context and output `"I could not find this information in the knowledge base."` on match failures.
- **Citation Checking:** The system scans the generated answer for document titles. It matches citations to the retrieved chunks. If the LLM generates a document or page citation that wasn't retrieved, the system flags or filters it.
- **Grounding Confidence Score:** Calculated by averaging the relevance/re-rank scores. If the fallback text is generated, confidence defaults to `0.0`.
