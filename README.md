# Enterprise RAG Knowledge Assistant

An advanced, production-oriented Retrieval-Augmented Generation (RAG) system. This platform integrates semantic vector search (ChromaDB) and keyword lexical search (BM25), neural re-ranking, conversation memory, dynamic citation grounding, and an interactive dark-themed, glassmorphic analytics UI.

---

## 🌟 Key Features

1. **Multi-format Ingestion:** Load, chunk, and index PDFs (via fast `PyMuPDF`), Word documents (`DOCX`), plain text (`TXT`, `MD`), and tabular data (`CSV`, `XLSX`).
2. **Hybrid Search Pipeline:** Combines Vector cosine similarity and BM25 term weighting using Reciprocal Rank Fusion (RRF).
3. **Neural Re-ranking:** Re-evaluates search results using a cross-encoder transformer model (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to maximize text segment relevance.
4. **Contextual Memory:** Rewrites user follow-up questions to resolve pronoun references based on dialogue history.
5. **Hallucination Prevention:** Hardened system instructions combined with post-generation regex matching to filter ungrounded facts or citations.
6. **Sleek UI Dashboard:** Custom dark-themed glassmorphism containing chat dialogs, inline sources, dynamic progress indicators, and thumbs up/down logging.
7. **2D Semantic Cluster Map:** Applies Principal Component Analysis (PCA) to text embeddings in ChromaDB to project and render interactive chunk cluster graphs.
8. **Document CRUD Operations:** Instantly view stats or purge documents from the vector store and lexical indices directly from the dashboard or API.
9. **FastAPI Services:** Fully documented OpenAPI spec (`/docs`) exposing RAG query, file uploads, document deletion, and feedback collection endpoints.

---

## 🛠️ Technology Stack

- **Core Logic:** Python 3.12, LangChain, Pydantic v2
- **Vector DB:** ChromaDB (Persisted local SQLite storage)
- **Sparse Index:** BM25 (Serialized list + `rank-bm25`)
- **Neural Embeddings & Re-ranking:** HuggingFace `sentence-transformers`
- **Generative LLM:** Gemini (via Google GenAI) or OpenAI (GPT-4o-mini)
- **Frontend UI:** Streamlit, Plotly, Pandas
- **Backend Server:** FastAPI, Uvicorn, SQLite

---

## 🚀 Getting Started

- Python 3.12+ installed.

### Installation & Local Setup

1. **Clone & Open the Directory:**
   ```bash
   cd d:/RAG
   ```

2. **Create and Activate a Virtual Environment:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Setup Environment Variables:**
   Configure API keys and default directories in `.env` (copied from `.env.example`):
   ```bash
   cp .env.example .env
   ```
   Open `.env` and fill in:
   - `GOOGLE_API_KEY`: Google Gemini API Key (Highly Recommended)
   - `OPENAI_API_KEY`: OpenAI API Key (Optional)

---

## 💻 Running the Services

### Option 1: Native Run

You can run both the backend API and frontend Streamlit application side-by-side:

**Start FastAPI Backend:**
```bash
uvicorn api:app --reload --host 127.0.0.1 --port 8000
```
- Open Swagger API documentation: http://127.0.0.1:8000/docs

**Start Streamlit Dashboard:**
```bash
streamlit run app.py
```
- Access Frontend Dashboard: http://localhost:8501

---

## 📡 Backend API Endpoints

### 1. Ingest Documents
`POST /upload`  
Upload documents dynamically to be processed and added to both indexes.
- **Payload:** Multipart Form-Data with key `files`.
- **Optional Form Parameters:** `chunk_size` (int), `chunk_overlap` (int).

### 2. RAG Query
`POST /ask`  
Ask a question with conversational history and options.
- **Request Body:**
  ```json
  {
    "question": "What is the employee leave policy?",
    "history": [
      {"role": "user", "content": "Hello!"},
      {"role": "assistant", "content": "Hi! How can I help you today?"}
    ],
    "provider": "gemini",
    "google_api_key": "optional_api_key_override",
    "retrieval_mode": "hybrid",
    "vector_weight": 0.7,
    "bm25_weight": 0.3
  }
  ```
- **Response Body:**
  ```json
  {
    "answer": "Employees receive 24 paid leaves annually. [HR_Policy.pdf, Page 12]",
    "sources": [
      {
        "document": "HR_Policy.pdf",
        "page": 12,
        "text": "Employee vacation entitlement is..."
      }
    ],
    "confidence": 0.94,
    "metrics": {
      "contextualization_time": 0.21,
      "retrieval_time": 0.08,
      "generation_time": 1.15,
      "total_time": 1.44
    }
  }
  ```

### 3. List Ingested Documents
`GET /documents`  
Returns metadata detailing chunks, page counts, character counts, and word counts of all indexed files.

### 4. Remove Document
`DELETE /documents/{filename}`  
Removes a specific document from vector stores, lexical indices, and disk raw uploads.

### 5. Submit Feedback
`POST /feedback`  
Log user helpfulness rating (1 = Helpful, 0 = Unhelpful) to the local SQLite database.

### 6. Analytics Metrics
`GET /metrics`  
Returns system statistics showing total document count, chunk count, total word counts, and logged feedback ratings.
