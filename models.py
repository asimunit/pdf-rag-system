from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from datetime import datetime

class UploadResponse(BaseModel):
    message: str
    document_id: str
    filename: str
    total_chunks: int
    tables_extracted: int
    images_extracted: int
    processing_time: float

class QueryRequest(BaseModel):
    question: str
    document_id: Optional[str] = None
    top_k: int = 10
    rerank: bool = True

class SearchResult(BaseModel):
    content: str
    score: float
    document_id: str
    chunk_id: str
    content_type: str  # text, table, image
    metadata: Dict[str, Any]

class QueryResponse(BaseModel):
    answer: str
    sources: List[SearchResult]
    total_results: int
    processing_time: float

class DocumentChunk(BaseModel):
    chunk_id: str
    document_id: str
    content: str
    content_type: str
    embedding: List[float]
    metadata: Dict[str, Any]
    page_number: int
    created_at: datetime

class TableData(BaseModel):
    headers: List[str]
    rows: List[List[str]]
    page_number: int
    table_index: int
    bbox: Optional[List[float]] = None

class ImageData(BaseModel):
    image_path: str
    ocr_text: str
    page_number: int
    image_index: int
    bbox: Optional[List[float]] = None

class ProcessedContent(BaseModel):
    text_chunks: List[str]
    tables: List[TableData]
    images: List[ImageData]
    total_pages: int