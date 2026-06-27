import fitz  # PyMuPDF
import docx
import pandas as pd
import io
from typing import List, Union
from langchain_core.documents import Document

def load_pdf(file_data: Union[str, bytes], file_name: str) -> List[Document]:
    """Parse PDF file page by page using PyMuPDF."""
    documents = []
    if isinstance(file_data, bytes):
        doc = fitz.open(stream=file_data, filetype="pdf")
    else:
        doc = fitz.open(file_data)
        
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = page.get_text()
        if text.strip():
            metadata = {
                "source": file_name,
                "page": page_num + 1,
                "total_pages": len(doc)
            }
            documents.append(Document(page_content=text, metadata=metadata))
    doc.close()
    return documents

def load_docx(file_data: Union[str, bytes], file_name: str) -> List[Document]:
    """Parse Microsoft Word DOCX files."""
    if isinstance(file_data, bytes):
        doc_file = io.BytesIO(file_data)
    else:
        doc_file = file_data
        
    doc = docx.Document(doc_file)
    full_text = []
    for para in doc.paragraphs:
        full_text.append(para.text)
    
    text = "\n".join(full_text)
    metadata = {
        "source": file_name,
        "page": 1,
        "total_pages": 1
    }
    return [Document(page_content=text, metadata=metadata)]

def load_txt(file_data: Union[str, bytes], file_name: str) -> List[Document]:
    """Parse TXT or MD files."""
    if isinstance(file_data, bytes):
        text = file_data.decode("utf-8", errors="ignore")
    else:
        with open(file_data, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
            
    metadata = {
        "source": file_name,
        "page": 1,
        "total_pages": 1
    }
    return [Document(page_content=text, metadata=metadata)]

def load_csv(file_data: Union[str, bytes], file_name: str) -> List[Document]:
    """Parse CSV rows as structured text."""
    if isinstance(file_data, bytes):
        df = pd.read_csv(io.BytesIO(file_data))
    else:
        df = pd.read_csv(file_data)
        
    documents = []
    for idx, row in df.iterrows():
        row_str = ", ".join([f"{col}: {val}" for col, val in row.items()])
        metadata = {
            "source": file_name,
            "row": idx + 1,
            "page": 1,
            "total_pages": 1
        }
        documents.append(Document(page_content=row_str, metadata=metadata))
    return documents

def load_xlsx(file_data: Union[str, bytes], file_name: str) -> List[Document]:
    """Parse Excel XLSX sheets and rows."""
    if isinstance(file_data, bytes):
        df_dict = pd.read_excel(io.BytesIO(file_data), sheet_name=None)
    else:
        df_dict = pd.read_excel(file_data, sheet_name=None)
        
    documents = []
    for sheet_name, df in df_dict.items():
        for idx, row in df.iterrows():
            row_str = ", ".join([f"{col}: {val}" for col, val in row.items()])
            metadata = {
                "source": file_name,
                "sheet": sheet_name,
                "row": idx + 1,
                "page": 1,
                "total_pages": 1
            }
            documents.append(Document(page_content=row_str, metadata=metadata))
    return documents

def load_document(file_data: Union[str, bytes], file_name: str) -> List[Document]:
    """Router for loading any supported document type."""
    ext = file_name.split(".")[-1].lower()
    if ext == "pdf":
        return load_pdf(file_data, file_name)
    elif ext == "docx":
        return load_docx(file_data, file_name)
    elif ext in ["txt", "md"]:
        return load_txt(file_data, file_name)
    elif ext == "csv":
        return load_csv(file_data, file_name)
    elif ext in ["xlsx", "xls"]:
        return load_xlsx(file_data, file_name)
    else:
        raise ValueError(f"Unsupported file type: .{ext}")
