import os
import time
import shutil
import pandas as pd
# pyrefly: ignore [missing-import]
import streamlit as st
# pyrefly: ignore [missing-import]
import plotly.express as px
from pathlib import Path

# Set page config FIRST
st.set_page_config(
    page_title="Enterprise RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

from src.config import settings
from src.loader import load_document
from src.chunker import chunk_documents
from src.vectordb import HybridIndexManager
from src.retriever import UnifiedRetriever
from src.rag_chain import generate_answer
from src.utils import log_feedback, get_feedback_metrics, generate_vector_space_plot

# Custom CSS for modern glassmorphism and layout
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600;700&display=swap');

/* Main font declarations */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
h1, h2, h3, h4, h5, h6 {
    font-family: 'Outfit', sans-serif;
    font-weight: 600;
}

/* Title text color gradient */
.title-gradient {
    background: linear-gradient(135deg, #a5b4fc, #6366f1, #4f46e5);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.8rem;
    font-weight: 800;
    margin-bottom: 0.5rem;
}

/* Glassmorphism containers */
.glass-container {
    background: rgba(30, 41, 59, 0.45);
    border-radius: 16px;
    border: 1px solid rgba(255, 255, 255, 0.08);
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    padding: 20px;
    margin-bottom: 20px;
    transition: transform 0.2s ease-in-out, border-color 0.2s ease-in-out;
}
.glass-container:hover {
    border-color: rgba(99, 102, 241, 0.3);
}

/* Metric styling */
.metric-val {
    font-size: 2.2rem;
    font-weight: 700;
    color: #6366f1;
}
.metric-lbl {
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #94a3b8;
}

/* Citations container */
.citation-tag {
    display: inline-block;
    padding: 3px 8px;
    background: rgba(99, 102, 241, 0.15);
    color: #a5b4fc;
    border: 1px solid rgba(99, 102, 241, 0.3);
    border-radius: 6px;
    font-size: 0.8rem;
    margin-right: 5px;
    margin-bottom: 5px;
    font-weight: 500;
}

/* Success banner overrides */
.stAlert {
    background-color: rgba(15, 23, 42, 0.6) !important;
    border: 1px solid rgba(99, 102, 241, 0.2) !important;
    color: #f1f5f9 !important;
}
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "google_api_key" not in st.session_state:
    st.session_state.google_api_key = os.getenv("GOOGLE_API_KEY", "")
if "openai_api_key" not in st.session_state:
    st.session_state.openai_api_key = os.getenv("OPENAI_API_KEY", "")
if "feedback_tracker" not in st.session_state:
    st.session_state.feedback_tracker = {}

# Sidebar Configuration
with st.sidebar:
    st.markdown("### ⚙️ System Configuration")
    
    # LLM Settings
    with st.expander("🤖 LLM Provider Settings", expanded=True):
        llm_provider = st.selectbox(
            "Select LLM Provider", 
            ["gemini", "openai"], 
            index=0 if settings.default_llm_provider == "gemini" else 1
        )
        
        # API Keys
        google_key_input = st.text_input(
            "Google API Key", 
            value=st.session_state.google_api_key, 
            type="password",
            help="Required for Gemini. Get one from Google AI Studio."
        )
        if google_key_input:
            st.session_state.google_api_key = google_key_input
            
        openai_key_input = st.text_input(
            "OpenAI API Key", 
            value=st.session_state.openai_api_key, 
            type="password",
            help="Required for GPT models."
        )
        if openai_key_input:
            st.session_state.openai_api_key = openai_key_input
            
        temperature = st.slider("LLM Temperature", 0.0, 1.0, 0.0, 0.1)
        
    # Search Pipeline Settings
    with st.expander("🔍 Search & Retrieval Parameters", expanded=False):
        retrieval_mode = st.selectbox(
            "Retrieval Mode",
            ["hybrid", "vector", "bm25"],
            index=0
        )
        
        col_w1, col_w2 = st.columns(2)
        with col_w1:
            vector_weight = st.slider("Vector Weight", 0.0, 1.0, settings.vector_search_weight, 0.05)
        with col_w2:
            bm25_weight = st.slider("BM25 Weight", 0.0, 1.0, settings.bm25_search_weight, 0.05)
            
        use_reranker = st.toggle("Enable Re-ranking (CrossEncoder)", value=True)
        top_k = st.number_input("Top K Retrieved Chunks", min_value=1, max_value=20, value=settings.top_k)
        re_rank_top_k = st.number_input("Re-rank Target Count", min_value=1, max_value=10, value=settings.re_rank_top_k)

    # Chunking Overrides
    with st.expander("✂️ Chunking Strategies", expanded=False):
        chunk_size = st.number_input("Chunk Size (characters)", min_value=100, max_value=3000, value=settings.chunk_size, step=100)
        chunk_overlap = st.number_input("Chunk Overlap (characters)", min_value=0, max_value=1000, value=settings.chunk_overlap, step=50)

    # Database Maintenance
    st.markdown("---")
    if st.button("🚨 Clear SQLite & DB Cache", use_container_width=True):
        if settings.db_dir.exists():
            shutil.rmtree(settings.db_dir)
        if settings.uploads_dir.exists():
            shutil.rmtree(settings.uploads_dir)
        settings.create_dirs()
        # Reset cached index manager
        st.cache_resource.clear()
        st.session_state.messages = []
        st.success("System databases reset successfully.")
        st.rerun()

# Dynamic Resource Loader for RAG Components
@st.cache_resource
def get_rag_system(google_key: str, openai_key: str, _reranker: bool):
    """Instantiate indices and retriever pipelines, caching them to prevent reload overhead."""
    mgr = HybridIndexManager(google_api_key=google_key, openai_api_key=openai_key)
    ret = UnifiedRetriever(index_manager=mgr, use_reranker=_reranker)
    return mgr, ret

# Instantiate components
try:
    index_manager, retriever = get_rag_system(
        st.session_state.google_api_key,
        st.session_state.openai_api_key,
        use_reranker
    )
except Exception as e:
    st.error(f"Error loading systems: {e}")
    st.stop()

# Header layout
st.markdown('<div class="title-gradient">Enterprise Knowledge Assistant</div>', unsafe_allow_html=True)
st.markdown("##### Dynamic RAG engine with Reciprocal Rank Fusion, Re-ranking, and Visual Vector Clustering")

# Create Main Tab Layout
tab_chat, tab_visuals, tab_kb, tab_perf = st.tabs([
    "💬 Assistant Chat", 
    "📊 Vector Visualizer", 
    "📂 Knowledge Documents", 
    "📈 Performance Analytics"
])

# ----------------- CHAT TAB -----------------
with tab_chat:
    # Clear conversation button
    col_cc, _ = st.columns([1, 4])
    with col_cc:
        if st.button("🧹 Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
            
    # Display Chat History
    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
            st.markdown(msg["content"])
            
            # Show sources and feedback for assistant response
            if msg["role"] == "assistant":
                # Render Citations
                if msg.get("sources"):
                    st.markdown("###### Sources cited:")
                    for src in msg["sources"]:
                        loc_str = ""
                        if "page" in src:
                            loc_str = f"(Page {src['page']})"
                        elif "row" in src:
                            loc_str = f"(Row {src['row']})"
                        st.markdown(f'<span class="citation-tag">📄 {src["document"]} {loc_str}</span>', unsafe_allow_html=True)
                
                # Render Confidence and Performance Metrics
                if "confidence" in msg:
                    conf = msg["confidence"]
                    st.markdown(f"**Confidence Score:** `{conf * 100:.0f}%`")
                    if conf > 0.7:
                        st.progress(conf, text="High Grounding Confidence")
                    elif conf > 0.4:
                        st.progress(conf, text="Moderate Grounding Confidence")
                    else:
                        st.progress(conf, text="Low Grounding Confidence (Check sources)")
                        
                # Render Feedback Buttons
                tracker_key = f"feed_{idx}"
                if tracker_key not in st.session_state.feedback_tracker:
                    st.session_state.feedback_tracker[tracker_key] = None
                    
                val = st.session_state.feedback_tracker[tracker_key]
                
                # Check status
                if val is None:
                    col_f1, col_f2, _ = st.columns([0.1, 0.1, 0.8])
                    with col_f1:
                        if st.button("👍", key=f"up_{idx}"):
                            log_feedback(st.session_state.messages[idx - 1]["content"], msg["content"], 1)
                            st.session_state.feedback_tracker[tracker_key] = "up"
                            st.rerun()
                    with col_f2:
                        if st.button("👎", key=f"down_{idx}"):
                            log_feedback(st.session_state.messages[idx - 1]["content"], msg["content"], 0)
                            st.session_state.feedback_tracker[tracker_key] = "down"
                            st.rerun()
                elif val == "up":
                    st.markdown("💚 *You marked this response as helpful.*")
                elif val == "down":
                    st.markdown("💔 *You marked this response as unhelpful.*")

    # Chat Input
    if user_query := st.chat_input("Ask a question about your knowledge base..."):
        # Validate API Keys depending on LLM Selection
        if llm_provider == "gemini" and not st.session_state.google_api_key:
            st.error("Please enter a Google API Key in the sidebar to query Gemini.")
            st.stop()
        elif llm_provider == "openai" and not st.session_state.openai_api_key:
            st.error("Please enter an OpenAI API Key in the sidebar to query GPT.")
            st.stop()
            
        # Display user query
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(user_query)
            
        st.session_state.messages.append({"role": "user", "content": user_query})
        
        # Generate Answer
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Retrieving facts and formulating response..."):
                try:
                    response = generate_answer(
                        query=user_query,
                        history=st.session_state.messages[:-1], # pass history excluding latest query
                        retriever=retriever,
                        llm_provider=llm_provider,
                        google_api_key=st.session_state.google_api_key,
                        openai_api_key=st.session_state.openai_api_key,
                        retrieval_mode=retrieval_mode,
                        vector_weight=vector_weight,
                        bm25_weight=bm25_weight
                    )
                    
                    answer = response["answer"]
                    sources = response["sources"]
                    confidence = response["confidence"]
                    raw_chunks = response.get("raw_chunks", [])
                    metrics = response["metrics"]
                    
                    st.markdown(answer)
                    
                    # Display Citation Tags
                    if sources:
                        st.markdown("###### Sources cited:")
                        for src in sources:
                            loc_str = ""
                            if "page" in src:
                                loc_str = f"(Page {src['page']})"
                            elif "row" in src:
                                loc_str = f"(Row {src['row']})"
                            st.markdown(f'<span class="citation-tag">📄 {src["document"]} {loc_str}</span>', unsafe_allow_html=True)
                            
                    # Display Confidence Indicator
                    st.markdown(f"**Confidence Score:** `{confidence * 100:.0f}%`")
                    if confidence > 0.7:
                        st.progress(confidence, text="High Grounding Confidence")
                    elif confidence > 0.4:
                        st.progress(confidence, text="Moderate Grounding Confidence")
                    else:
                        st.progress(confidence, text="Low Grounding Confidence (Check sources)")
                    
                    # Store response in history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "confidence": confidence,
                        "metrics": metrics,
                        "raw_chunks": raw_chunks
                    })
                    
                    st.rerun()
                except Exception as e:
                    st.error(f"Generation failed: {str(e)}")

# ----------------- VECTOR VISUALIZER TAB -----------------
with tab_visuals:
    st.markdown("### 🗺️ Vector Space Clustering Map")
    st.markdown("This graph maps individual document text chunks in a 2D semantic plane using Principal Component Analysis (PCA). Clustered points represent chunks that share semantic similarity.")
    
    # Generate PCA Plot
    with st.spinner("Fetching embeddings and projecting map..."):
        try:
            fig = generate_vector_space_plot(index_manager.vector_store)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Ingest at least two document chunks to populate the Vector Space map.")
        except Exception as e:
            st.error(f"Failed to render embedding projection: {e}")

    # Inspect last queries retrieved chunks
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        last_resp = st.session_state.messages[-1]
        if "raw_chunks" in last_resp and last_resp["raw_chunks"]:
            st.markdown("---")
            st.markdown("### 🔍 Retrieved Chunks Inspector")
            st.markdown("Inspect the precise text segments retrieved for the last question and their scores.")
            
            for i, chunk in enumerate(last_resp["raw_chunks"]):
                meta = chunk["metadata"]
                filename = meta.get("source", "unknown")
                score = chunk["score"]
                page = meta.get("page")
                row = meta.get("row")
                
                loc_txt = f"Page {page}" if page else (f"Row {row}" if row else "")
                
                with st.expander(f"📦 Chunk #{i+1} | Source: {filename} {loc_txt} (Relevance Score: {score:.3f})"):
                    st.code(chunk["text"], language="text")

# ----------------- KNOWLEDGE DOCUMENTS TAB -----------------
with tab_kb:
    st.markdown("### 📂 Document Lifecycle Management")
    
    col_up, col_list = st.columns([1, 1.5])
    
    # 1. Document Upload Area
    with col_up:
        st.markdown("#### 📥 Ingest Documents")
        uploaded_files = st.file_uploader(
            "Upload files", 
            accept_multiple_files=True,
            type=["pdf", "docx", "txt", "md", "csv", "xlsx"]
        )
        
        if uploaded_files:
            if st.button("Process & Index Files", use_container_width=True):
                files_to_send = []
                settings.uploads_dir.mkdir(parents=True, exist_ok=True)
                
                with st.spinner("Chunking and generating embeddings..."):
                    processed_count = 0
                    for uploaded_file in uploaded_files:
                        file_path = settings.uploads_dir / uploaded_file.name
                        
                        # Save
                        with open(file_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                            
                        try:
                            # Ingest
                            uploaded_file.seek(0)
                            file_bytes = uploaded_file.read()
                            docs = load_document(file_bytes, uploaded_file.name)
                            chunks = chunk_documents(docs, chunk_size, chunk_overlap)
                            index_manager.add_documents(chunks)
                            processed_count += 1
                        except Exception as e:
                            st.error(f"Error parsing {uploaded_file.name}: {e}")
                            if file_path.exists():
                                file_path.unlink()
                                
                    if processed_count > 0:
                        st.success(f"Indexed {processed_count} documents successfully.")
                        # Clear cache to trigger map rebuild
                        st.cache_resource.clear()
                        time.sleep(1)
                        st.rerun()
                        
    # 2. Ingested Files List & Deletion
    with col_list:
        st.markdown("#### 📄 Ingested Documents List")
        docs_list = index_manager.list_documents()
        
        if docs_list:
            df_docs = pd.DataFrame(docs_list)
            # Re-order columns for clarity
            cols = ["filename", "pages", "chunks", "char_count", "word_count"]
            df_docs = df_docs[[c for c in cols if c in df_docs.columns]]
            df_docs.columns = ["Filename", "Pages", "Chunks Count", "Chars Size", "Words Count"]
            
            st.dataframe(df_docs, use_container_width=True, hide_index=True)
            
            # Action: Delete selection
            st.markdown("##### Remove Document from Index")
            doc_to_delete = st.selectbox(
                "Select a file to delete", 
                [d["filename"] for d in docs_list]
            )
            
            if st.button("🗑️ Delete Selected Document", use_container_width=True):
                with st.spinner(f"Removing {doc_to_delete} from database and indexing..."):
                    try:
                        index_manager.delete_document(doc_to_delete)
                        # Remove upload file
                        raw_file = settings.uploads_dir / doc_to_delete
                        if raw_file.exists():
                            raw_file.unlink()
                            
                        st.success(f"Successfully deleted '{doc_to_delete}'")
                        st.cache_resource.clear()
                        time.sleep(1)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to delete: {e}")
        else:
            st.info("No documents have been ingested yet. Use the upload card on the left to start.")

# ----------------- PERFORMANCE METRICS TAB -----------------
with tab_perf:
    st.markdown("### 📈 System Operations Analytics")
    
    # 1. Row Metrics
    metrics_data = get_feedback_metrics()
    docs_summary = index_manager.list_documents()
    
    total_docs = len(docs_summary)
    total_chunks = sum(d["chunks"] for d in docs_summary)
    total_words = sum(d["word_count"] for d in docs_summary)
    
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    
    with col_m1:
        st.markdown(f"""
        <div class="glass-container" style="text-align: center;">
            <div class="metric-val">{total_docs}</div>
            <div class="metric-lbl">Total Documents</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col_m2:
        st.markdown(f"""
        <div class="glass-container" style="text-align: center;">
            <div class="metric-val">{total_chunks}</div>
            <div class="metric-lbl">Vector Chunks</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col_m3:
        st.markdown(f"""
        <div class="glass-container" style="text-align: center;">
            <div class="metric-val">{metrics_data['total']}</div>
            <div class="metric-lbl">Logged Feedbacks</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col_m4:
        pct = f"{metrics_data['positive_percentage']}%" if metrics_data['total'] > 0 else "N/A"
        st.markdown(f"""
        <div class="glass-container" style="text-align: center;">
            <div class="metric-val">{pct}</div>
            <div class="metric-lbl">Helpful Rating</div>
        </div>
        """, unsafe_allow_html=True)

    # 2. Performance latencies of last queries
    st.markdown("---")
    st.markdown("#### ⏳ Execution Time Profile")
    st.markdown("Performance profiling details of the latest query executed during this session.")
    
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        last_metrics = st.session_state.messages[-1].get("metrics", {})
        if last_metrics:
            df_perf = pd.DataFrame([
                {"Pipeline Stage": "Query Contextualization", "Duration (sec)": last_metrics.get("contextualization_time", 0.0)},
                {"Pipeline Stage": "Knowledge Retrieval", "Duration (sec)": last_metrics.get("retrieval_time", 0.0)},
                {"Pipeline Stage": "LLM Generative Response", "Duration (sec)": last_metrics.get("generation_time", 0.0)}
            ])
            
            fig_perf = px.bar(
                df_perf,
                y="Pipeline Stage",
                x="Duration (sec)",
                text="Duration (sec)",
                orientation="h",
                title="RAG Query Latency Distribution",
                color="Pipeline Stage",
                template="plotly_dark"
            )
            fig_perf.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15, 23, 42, 0.4)",
                showlegend=False,
                margin=dict(l=20, r=20, t=40, b=20)
            )
            fig_perf.update_traces(textposition="outside")
            st.plotly_chart(fig_perf, use_container_width=True)
        else:
            st.info("Query performance metadata unavailable.")
    else:
        st.info("Execute a question on the Assistant Chat tab to generate operation latency charts.")
