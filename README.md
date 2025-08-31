# 📄 PDF RAG System

A comprehensive Retrieval-Augmented Generation (RAG) system that intelligently extracts and queries information from PDF documents, including tables and images, using advanced AI techniques.

## 🌟 Features

### Core Capabilities
- **📊 Smart Table Extraction**: Handles multi-page tables and complex layouts
- **🖼️ Image Processing**: OCR and AI-powered image understanding
- **🤖 AI-Enhanced Context**: Uses Gemini LLM to generate rich context for tables and images
- **🔍 Advanced Search**: Hybrid semantic + keyword search with MS MARCO reranking
- **⚡ Fast Embeddings**: Uses MixedBread AI's high-quality embeddings
- **📈 Scalable Storage**: Elasticsearch for efficient vector search

### Technical Features
- **Intelligent Chunking**: Semantic-aware text splitting
- **Multi-modal RAG**: Combines text, tables, and images
- **Background Processing**: Asynchronous PDF processing
- **Real-time Search**: Sub-second query responses
- **RESTful API**: Complete FastAPI backend
- **Modern UI**: Streamlit-based web interface

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Streamlit UI  │───▶│   FastAPI App   │───▶│  Elasticsearch  │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                              │                          │
                              ▼                          ▼
                       ┌─────────────────┐    ┌─────────────────┐
                       │   PDF Processor │    │    Embeddings   │
                       │   - Tables      │    │   (MxBai)       │
                       │   - Images      │    └─────────────────┘
                       │   - Text        │              │
                       └─────────────────┘              ▼
                              │              ┌─────────────────┐
                              ▼              │   MS MARCO      │
                       ┌─────────────────┐   │   Reranker      │
                       │   Gemini LLM    │   └─────────────────┘
                       │   (Context Gen) │
                       └─────────────────┘
```

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Docker & Docker Compose (optional)
- Elasticsearch 8.11+
- Tesseract OCR
- Gemini API key


![Screenshot from 2025-08-28 11-53-31.png](../../../../Pictures/Screenshots/Screenshot%20from%202025-08-28%2011-53-31.png)
### Option 1: Development Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd pdf-rag-system
   ```

2. **Set up environment**
   ```bash
   cp .env .env.local
   # Edit .env.local with your configuration
   ```

3. **Install dependencies**
   ```bash
   chmod +x run.sh
   ./run.sh install
   ```

4. **Start Elasticsearch** (if not running)
   ```bash
   docker run -d --name elasticsearch \
     -p 9200:9200 \
     -e "discovery.type=single-node" \
     -e "xpack.security.enabled=false" \
     docker.elastic.co/elasticsearch/elasticsearch:8.11.0
   ```

5. **Start the application**
   ```bash
   ./run.sh dev
   ```

### Option 2: Docker Setup

1. **Clone and configure**
   ```bash
   git clone <repository-url>
   cd pdf-rag-system
   cp .env .env.local
   # Edit .env.local with your Gemini API key
   ```

2. **Start with Docker Compose**
   ```bash
   docker-compose up -d
   ```

3. **Access the applications**
   - Streamlit UI: http://localhost:8501
   - FastAPI: http://localhost:8000
   - API Docs: http://localhost:8000/docs

## 📖 Usage

### Web Interface (Streamlit)

1. **Upload PDF**: Use the upload section to add your PDF documents
2. **Wait for Processing**: The system extracts text, tables, and images
3. **Ask Questions**: Query your documents using natural language
4. **Review Results**: See both AI answers and source materials

### API Endpoints

#### Upload PDF
```bash
curl -X POST "http://localhost:8000/upload" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@your_document.pdf"
```

#### Query Documents
```bash
curl -X POST "http://localhost:8000/query" \
  -H "accept: application/json" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the main findings in the revenue table?",
    "document_id": "your-document-id",
    "top_k": 10,
    "rerank": true
  }'
```

#### Get Document Statistics
```bash
curl -X GET "http://localhost:8000/documents/{document_id}/stats"
```

#### Delete Document
```bash
curl -X DELETE "http://localhost:8000/documents/{document_id}"
```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `GEMINI_API_KEY` | Google Gemini API key | Required |
| `ELASTICSEARCH_URL` | Elasticsearch connection URL | `http://localhost:9200` |
| `EMBEDDING_MODEL` | Sentence transformer model | `mixedbread-ai/mxbai-embed-large-v1` |
| `RERANKER_MODEL` | Cross-encoder reranker model | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `CHUNK_SIZE` | Text chunk size for processing | `1000` |
| `CHUNK_OVERLAP` | Overlap between chunks | `200` |
| `MAX_FILE_SIZE` | Maximum PDF file size (bytes) | `52428800` |

### Advanced Settings

Edit `config.py` to customize:
- Chunking strategies
- Embedding dimensions
- OCR configuration
- Search parameters

## 🧪 Testing

### Run All Tests
```bash
./run.sh test
# or
python test_api.py
```

### Test with Custom PDF
```bash
python test_api.py path/to/your/document.pdf
```

### Test Individual Components
```python
# Test embeddings
from embeddings import EmbeddingGenerator
embedder = EmbeddingGenerator()
embedding = embedder.encode_text("test text")

# Test PDF processing
from pdf_processor import PDFProcessor
processor = PDFProcessor()
content = processor.process_pdf("test.pdf")

# Test search
from elasticsearch_client import ElasticsearchClient
es = ElasticsearchClient()
results = es.semantic_search(embedding, top_k=5)
```

## 📁 Project Structure

```
pdf-rag-system/
├── main.py                 # FastAPI application
├── streamlit_app.py        # Streamlit web interface
├── config.py               # Configuration management
├── models.py               # Pydantic data models
├── pdf_processor.py        # PDF extraction logic
├── embeddings.py           # Embedding generation
├── elasticsearch_client.py # Search functionality
├── llm_client.py           # Gemini LLM integration
├── reranker.py             # MS MARCO reranking
├── chunking.py             # Advanced text chunking
├── utils.py                # Utility functions
├── requirements.txt        # Python dependencies
├── docker-compose.yml      # Docker services
├── Dockerfile              # FastAPI container
├── Dockerfile.streamlit    # Streamlit container
├── run.sh                  # Startup script
├── test_api.py             # API testing
└── README.md               # This file
```

## 🔬 How It Works

### 1. PDF Processing Pipeline

```mermaid
graph TD
    A[Upload PDF] --> B[Extract Text]
    A --> C[Extract Tables]
    A --> D[Extract Images]
    
    C --> E[Multi-page Table Handling]
    D --> F[OCR Processing]
    
    B --> G[Text Chunking]
    E --> H[LLM Context Generation]
    F --> I[Image Context Generation]
    
    G --> J[Embedding Generation]
    H --> J
    I --> J
    
    J --> K[Store in Elasticsearch]
```

### 2. Query Processing

```mermaid
graph TD
    A[User Query] --> B[Generate Query Embedding]
    B --> C[Hybrid Search]
    C --> D[Elasticsearch Results]
    D --> E[MS MARCO Reranking]
    E --> F[Top Results]
    F --> G[LLM Answer Generation]
    G --> H[Final Response]
```

### 3. Key Technologies

- **PDF Processing**: `pdfplumber`, `PyMuPDF`, `pytesseract`
- **AI/ML**: `sentence-transformers`, `google-generativeai`
- **Search**: `elasticsearch`, custom reranking
- **Web Framework**: `fastapi`, `streamlit`
- **Deployment**: `docker`, `docker-compose`

## 🛠️ Advanced Features

### Custom Chunking Strategies
```python
from chunking import ChunkingFactory

# Use semantic chunking
chunker = ChunkingFactory.create_chunker('semantic', chunk_size=1000)
chunks = chunker.chunk_text(text)
```

### Embedding Customization
```python
from embeddings import EmbeddingGenerator

# Custom embedding model
embedder = EmbeddingGenerator()
embedder.model = SentenceTransformer('your-custom-model')
```

### Search Tuning
```python
from elasticsearch_client import ElasticsearchClient

es = ElasticsearchClient()
# Adjust search weights
results = es.hybrid_search(
    query_text="your query",
    query_embedding=embedding,
    boost_tables=1.5,  # Boost table results
    boost_images=0.8   # Reduce image results
)
```

## 🐛 Troubleshooting

### Common Issues

**1. Elasticsearch Connection Failed**
```bash
# Check if Elasticsearch is running
curl http://localhost:9200

# Start Elasticsearch with Docker
docker run -d --name elasticsearch -p 9200:9200 \
  -e "discovery.type=single-node" \
  -e "xpack.security.enabled=false" \
  docker.elastic.co/elasticsearch/elasticsearch:8.11.0
```

**2. OCR Not Working**
```bash
# Install Tesseract
# Ubuntu/Debian
sudo apt-get install tesseract-ocr tesseract-ocr-eng

# macOS
brew install tesseract
```

**3. Out of Memory Errors**
- Reduce `CHUNK_SIZE` in configuration
- Use smaller embedding model
- Increase Docker memory limits

**4. Slow Processing**
- Enable GPU acceleration for embeddings
- Use smaller models for development
- Implement batch processing

### Performance Optimization

**1. Embedding Speed**
```python
# Use GPU if available
import torch
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = SentenceTransformer(model_name, device=device)
```

**2. Search Speed**
```python
# Optimize Elasticsearch settings
{
    "index": {
        "number_of_shards": 1,
        "number_of_replicas": 0,
        "refresh_interval": "30s"
    }
}
```

## 📊 Monitoring & Logs

### View Logs
```bash
# Docker logs
./run.sh logs

# Development logs
tail -f logs/app.log
```

### Health Monitoring
```bash
# API health check
curl http://localhost:8000/health

# Elasticsearch health
curl http://localhost:9200/_cluster/health
```

## 🚀 Deployment

### Production Deployment

1. **Configure environment for production**
   ```bash
   export DEBUG=False
   export ELASTICSEARCH_URL=https://your-es-cluster.com
   ```

2. **Use production WSGI server**
   ```bash
   pip install gunicorn
   gunicorn -w 4 -k uvicorn.workers.UvicornWorker main:app
   ```

3. **Set up reverse proxy** (nginx example)
   ```nginx
   server {
       listen 80;
       server_name your-domain.com;
       
       location / {
           proxy_pass http://localhost:8000;
           proxy_set_header Host $host;
           proxy_set_header X-Real-IP $remote_addr;
       }
   }
   ```

### Kubernetes Deployment
See `k8s/` directory for Kubernetes manifests.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **MixedBread AI** for high-quality embeddings
- **Google** for Gemini LLM
- **Elasticsearch** for search capabilities
- **HuggingFace** for transformer models
- **FastAPI** and **Streamlit** communities

## 📞 Support

For questions and support:
- Create an issue in the repository
- Check the troubleshooting section
- Review the API documentation

---

**Made with ❤️ for intelligent document processing**