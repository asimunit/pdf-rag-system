import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # API Keys
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

    # Elasticsearch Configuration
    ELASTICSEARCH_URL = os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
    ELASTICSEARCH_INDEX = os.getenv("ELASTICSEARCH_INDEX", "pdf_documents")

    # Embedding Model
    EMBEDDING_MODEL = "mixedbread-ai/mxbai-embed-large-v1"

    # MS MARCO Reranker Model
    RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Chunking Configuration
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200

    # Upload Configuration
    UPLOAD_DIR = "uploads"
    MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB

    # OCR Configuration
    TESSERACT_CONFIG = "--oem 3 --psm 6"

    # Application Settings
    DEBUG = os.getenv("DEBUG", "False").lower() == "true"
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", 8000))


config = Config()