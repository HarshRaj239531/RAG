import sqlite3
import pandas as pd
from sklearn.decomposition import PCA
import plotly.express as px
from pathlib import Path
from typing import Dict, Any, List
from src.config import settings

def init_feedback_db():
    """Create feedback database and tables if they do not exist."""
    db_path = settings.data_dir / "feedback.db"
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            query TEXT,
            answer TEXT,
            rating INTEGER,
            comment TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_feedback(query: str, answer: str, rating: int, comment: str = ""):
    """Log thumbs-up (1) or thumbs-down (0) feedback to SQLite."""
    db_path = settings.data_dir / "feedback.db"
    init_feedback_db()
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO feedback (query, answer, rating, comment) VALUES (?, ?, ?, ?)",
        (query, answer, rating, comment)
    )
    conn.commit()
    conn.close()

def get_feedback_metrics() -> Dict[str, Any]:
    """Calculate ratio of helpful/not-helpful ratings for dashboard analytics."""
    db_path = settings.data_dir / "feedback.db"
    if not db_path.exists():
        return {"total": 0, "positive": 0, "negative": 0, "positive_percentage": 0.0}
        
    conn = sqlite3.connect(str(db_path))
    try:
        df = pd.read_sql_query("SELECT rating FROM feedback", conn)
    except Exception:
        df = pd.DataFrame(columns=["rating"])
    finally:
        conn.close()
    
    total = len(df)
    if total == 0:
        return {"total": 0, "positive": 0, "negative": 0, "positive_percentage": 0.0}
        
    positive = len(df[df["rating"] == 1])
    negative = len(df[df["rating"] == 0])
    
    return {
        "total": total,
        "positive": positive,
        "negative": negative,
        "positive_percentage": round((positive / total) * 100, 1)
    }

def generate_vector_space_plot(vector_store) -> Any:
    """
    Retrieves all chunk embeddings from the Chroma DB collections,
    reduces them to 2D using PCA, and builds an interactive Plotly scatter plot.
    """
    collection = vector_store._collection
    data = collection.get(include=["embeddings", "documents", "metadatas"])
    
    embeddings = data.get("embeddings", [])
    documents = data.get("documents", [])
    metadatas = data.get("metadatas", [])
    
    if not embeddings or len(embeddings) < 2:
        return None
        
    # Fit PCA to reduce dimensions to 2D
    pca = PCA(n_components=2)
    coords = pca.fit_transform(embeddings)
    
    # Construct dataframe
    df_data = []
    for idx, (x, y) in enumerate(coords):
        meta = metadatas[idx] if idx < len(metadatas) else {}
        doc_text = documents[idx] if idx < len(documents) else ""
        
        # Format text snippet for interactive hover tooltip
        snippet = doc_text[:120] + "..." if len(doc_text) > 120 else doc_text
        snippet = snippet.replace("\n", "<br>")
        
        df_data.append({
            "x": x,
            "y": y,
            "Document": meta.get("source", "unknown"),
            "Page": meta.get("page", 1),
            "Word Count": meta.get("word_count", 0),
            "Snippet": snippet
        })
        
    df = pd.DataFrame(df_data)
    
    # Build beautiful Plotly scatter plot with dark mode style
    fig = px.scatter(
        df,
        x="x",
        y="y",
        color="Document",
        hover_data={"x": False, "y": False, "Page": True, "Word Count": True, "Snippet": True},
        title="2D Semantic Mapping of Knowledge Base (PCA)",
        template="plotly_dark"
    )
    
    # Custom aesthetic adjustments
    fig.update_layout(
        xaxis_title="PC 1",
        yaxis_title="PC 2",
        legend_title="Files",
        font=dict(family="Inter, system-ui, sans-serif", size=11),
        plot_bgcolor="rgba(15, 23, 42, 0.4)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)"),
    )
    fig.update_traces(
        marker=dict(size=12, opacity=0.8, line=dict(width=1, color="rgba(255,255,255,0.15)")),
    )
    
    return fig
