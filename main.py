from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import os
import time
import uuid
import logging
from datetime import datetime
from typing import List

# Local imports
from config import config
from models import (
    UploadResponse, QueryRequest, QueryResponse, SearchResult,
    DocumentChunk, ProcessedContent
)
from pdf_processor import PDFProcessor
from embeddings import EmbeddingGenerator
from elasticsearch_client import ElasticsearchClient
from llm_client import GeminiClient
from reranker import HybridReranker

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="PDF RAG System",
    description="A system for extracting and querying information from PDFs using tables and images",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
pdf_processor = PDFProcessor()
embedding_generator = EmbeddingGenerator()
es_client = ElasticsearchClient()
llm_client = GeminiClient()
reranker = HybridReranker()


@app.on_event("startup")
async def startup_event():
    """Initialize system components on startup"""
    logger.info("Starting PDF RAG System...")

    # Create upload directory
    os.makedirs(config.UPLOAD_DIR, exist_ok=True)

    # Test connections
    try:
        # Test Elasticsearch connection
        es_client.client.ping()
        logger.info("Elasticsearch connection successful")
    except Exception as e:
        logger.error(f"Elasticsearch connection failed: {e}")

    logger.info("System initialized successfully")


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(background_tasks: BackgroundTasks,
                     file: UploadFile = File(...)):
    """Upload and process a PDF file"""
    start_time = time.time()

    # Validate file
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400,
                            detail="Only PDF files are allowed")

    if file.size > config.MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File too large")

    try:
        # Generate unique document ID
        document_id = str(uuid.uuid4())

        # Save uploaded file
        file_path = os.path.join(config.UPLOAD_DIR,
                                 f"{document_id}_{file.filename}")
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)

        # Process PDF in background
        background_tasks.add_task(process_pdf_background, file_path,
                                  document_id, file.filename)

        processing_time = time.time() - start_time

        return UploadResponse(
            message="File uploaded successfully. Processing started in background.",
            document_id=document_id,
            filename=file.filename,
            total_chunks=0,  # Will be updated after processing
            tables_extracted=0,  # Will be updated after processing
            images_extracted=0,  # Will be updated after processing
            processing_time=processing_time
        )

    except Exception as e:
        logger.error(f"Error uploading file: {e}")
        raise HTTPException(status_code=500,
                            detail=f"Error uploading file: {str(e)}")


async def process_pdf_background(file_path: str, document_id: str,
                                 filename: str):
    """Background task to process PDF and create embeddings"""
    try:
        logger.info(
            f"Starting background processing for document {document_id}")

        # Process PDF
        processed_content = pdf_processor.process_pdf(file_path)

        # Create document chunks with enhanced context
        chunks = await create_enhanced_chunks(
            processed_content,
            document_id,
            filename,
            file_path
        )

        # Generate embeddings
        texts_for_embedding = [chunk.content for chunk in chunks]
        embeddings = embedding_generator.encode_batch(texts_for_embedding)

        # Add embeddings to chunks
        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding

        # Index in Elasticsearch
        success = es_client.index_document_chunks(chunks)

        if success:
            logger.info(
                f"Successfully processed and indexed document {document_id}")
        else:
            logger.error(f"Failed to index document {document_id}")

        # Clean up uploaded file
        try:
            os.remove(file_path)
        except Exception as e:
            logger.warning(f"Could not delete uploaded file: {e}")

    except Exception as e:
        logger.error(f"Error in background processing: {e}")


async def create_enhanced_chunks(processed_content: ProcessedContent,
                                 document_id: str,
                                 filename: str,
                                 file_path: str) -> List[DocumentChunk]:
    """Create enhanced chunks with LLM-generated context for tables and images"""
    chunks = []
    chunk_counter = 0

    # Process text chunks
    for i, text_chunk in enumerate(processed_content.text_chunks):
        chunk_id = f"{document_id}_text_{chunk_counter}"
        chunk_counter += 1

        chunk = DocumentChunk(
            chunk_id=chunk_id,
            document_id=document_id,
            content=text_chunk,
            content_type="text",
            embedding=[],  # Will be filled later
            metadata={
                "filename": filename,
                "chunk_index": i,
                "original_length": len(text_chunk)
            },
            page_number=1,  # Approximate, could be improved
            created_at=datetime.now()
        )
        chunks.append(chunk)

    # Process tables with LLM-generated context
    for table in processed_content.tables:
        try:
            # Get surrounding text context
            surrounding_text = pdf_processor.get_page_text_around_element(
                file_path, table.page_number
            )

            # Generate rich context using LLM
            table_context = llm_client.generate_table_context(table,
                                                              surrounding_text)

            # Create chunk with enhanced content
            chunk_id = f"{document_id}_table_{chunk_counter}"
            chunk_counter += 1

            # Combine original table data with LLM context
            enhanced_content = f"""
Table Context: {table_context}

Table Data:
Headers: {', '.join(table.headers)}
Data: {len(table.rows)} rows of data
Sample rows: {str(table.rows[:3]) if table.rows else 'No data rows'}
            """.strip()

            chunk = DocumentChunk(
                chunk_id=chunk_id,
                document_id=document_id,
                content=enhanced_content,
                content_type="table",
                embedding=[],
                metadata={
                    "filename": filename,
                    "table_index": table.table_index,
                    "headers": table.headers,
                    "row_count": len(table.rows),
                    "llm_context": table_context
                },
                page_number=table.page_number,
                created_at=datetime.now()
            )
            chunks.append(chunk)

        except Exception as e:
            logger.error(f"Error processing table: {e}")

    # Process images with LLM-generated context
    for image in processed_content.images:
        try:
            # Get surrounding text context
            surrounding_text = pdf_processor.get_page_text_around_element(
                file_path, image.page_number
            )

            # Generate rich context using LLM
            image_context = llm_client.generate_image_context(image,
                                                              surrounding_text)

            # Create chunk with enhanced content
            chunk_id = f"{document_id}_image_{chunk_counter}"
            chunk_counter += 1

            enhanced_content = f"""
Image Context: {image_context}

OCR Text: {image.ocr_text}
            """.strip()

            chunk = DocumentChunk(
                chunk_id=chunk_id,
                document_id=document_id,
                content=enhanced_content,
                content_type="image",
                embedding=[],
                metadata={
                    "filename": filename,
                    "image_index": image.image_index,
                    "image_path": image.image_path,
                    "ocr_text": image.ocr_text,
                    "llm_context": image_context
                },
                page_number=image.page_number,
                created_at=datetime.now()
            )
            chunks.append(chunk)

        except Exception as e:
            logger.error(f"Error processing image: {e}")

    return chunks


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Query documents and get AI-generated answers"""
    start_time = time.time()

    try:
        # Generate query embedding
        query_embedding = embedding_generator.encode_query(request.question)

        # Perform hybrid search
        search_results = es_client.hybrid_search(
            query_text=request.question,
            query_embedding=query_embedding,
            document_id=request.document_id,
            top_k=request.top_k
        )

        if not search_results:
            return QueryResponse(
                answer="I couldn't find any relevant information for your query.",
                sources=[],
                total_results=0,
                processing_time=time.time() - start_time
            )

        # Apply reranking if requested
        if request.rerank and len(search_results) > 1:
            search_results = reranker.rerank_with_signals(
                query=request.question,
                search_results=search_results,
                top_k=min(10, len(search_results))
            )

        # Generate answer using top results
        top_contexts = [result.content for result in
                        search_results[:5]]  # Use top 5 for context
        answer = llm_client.answer_question(request.question, top_contexts)

        processing_time = time.time() - start_time

        return QueryResponse(
            answer=answer,
            sources=search_results,
            total_results=len(search_results),
            processing_time=processing_time
        )

    except Exception as e:
        logger.error(f"Error querying documents: {e}")
        raise HTTPException(status_code=500,
                            detail=f"Error querying documents: {str(e)}")


@app.get("/documents/{document_id}/stats")
async def get_document_stats(document_id: str):
    """Get statistics for a specific document"""
    try:
        stats = es_client.get_document_stats(document_id)
        return stats
    except Exception as e:
        logger.error(f"Error getting document stats: {e}")
        raise HTTPException(status_code=500,
                            detail=f"Error getting document stats: {str(e)}")


@app.delete("/documents/{document_id}")
async def delete_document(document_id: str):
    """Delete a document and all its chunks"""
    try:
        success = es_client.delete_document(document_id)
        if success:
            return {"message": f"Document {document_id} deleted successfully"}
        else:
            raise HTTPException(status_code=404, detail="Document not found")
    except Exception as e:
        logger.error(f"Error deleting document: {e}")
        raise HTTPException(status_code=500,
                            detail=f"Error deleting document: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Test Elasticsearch
        es_healthy = es_client.client.ping()

        return {
            "status": "healthy",
            "elasticsearch": "connected" if es_healthy else "disconnected",
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=config.HOST,
        port=config.PORT,
        reload=config.DEBUG
    )