from elasticsearch import Elasticsearch, helpers
from typing import List, Dict, Any, Optional
import json
import logging
from config import config
from models import DocumentChunk, SearchResult

logger = logging.getLogger(__name__)


class ElasticsearchClient:
    def __init__(self):
        self.client = Elasticsearch([config.ELASTICSEARCH_URL])
        self.index_name = config.ELASTICSEARCH_INDEX
        self._create_index()

    def _create_index(self):
        """Create the index with proper mappings if it doesn't exist"""
        if not self.client.indices.exists(index=self.index_name):
            mapping = {
                "mappings": {
                    "properties": {
                        "chunk_id": {"type": "keyword"},
                        "document_id": {"type": "keyword"},
                        "content": {
                            "type": "text",
                            "analyzer": "standard"
                        },
                        "content_type": {"type": "keyword"},
                        "embedding": {
                            "type": "dense_vector",
                            "dims": 1024,  # mxbai-embed-large dimension
                            "index": True,
                            "similarity": "cosine"
                        },
                        "metadata": {"type": "object"},
                        "page_number": {"type": "integer"},
                        "created_at": {"type": "date"}
                    }
                },
                "settings": {
                    "number_of_shards": 1,
                    "number_of_replicas": 0
                }
            }
            self.client.indices.create(index=self.index_name, body=mapping)
            logger.info(f"Created index: {self.index_name}")

    def index_document_chunks(self, chunks: List[DocumentChunk]) -> bool:
        """Index multiple document chunks"""
        try:
            actions = []
            for chunk in chunks:
                action = {
                    "_index": self.index_name,
                    "_id": chunk.chunk_id,
                    "_source": chunk.dict()
                }
                actions.append(action)

            # Bulk index
            helpers.bulk(self.client, actions)
            logger.info(f"Indexed {len(chunks)} chunks")
            return True
        except Exception as e:
            logger.error(f"Error indexing chunks: {e}")
            return False

    def semantic_search(self,
                        query_embedding: List[float],
                        document_id: Optional[str] = None,
                        content_types: Optional[List[str]] = None,
                        top_k: int = 10) -> List[SearchResult]:
        """Perform semantic search using vector similarity"""
        try:
            # Build the query
            query = {
                "knn": {
                    "field": "embedding",
                    "query_vector": query_embedding,
                    "k": top_k,
                    "num_candidates": top_k * 2
                }
            }

            # Add filters
            filters = []
            if document_id:
                filters.append({"term": {"document_id": document_id}})
            if content_types:
                filters.append({"terms": {"content_type": content_types}})

            if filters:
                query["knn"]["filter"] = {"bool": {"must": filters}}

            response = self.client.search(
                index=self.index_name,
                body={"query": query},
                size=top_k
            )

            results = []
            for hit in response['hits']['hits']:
                source = hit['_source']
                result = SearchResult(
                    content=source['content'],
                    score=hit['_score'],
                    document_id=source['document_id'],
                    chunk_id=source['chunk_id'],
                    content_type=source['content_type'],
                    metadata=source['metadata']
                )
                results.append(result)

            return results
        except Exception as e:
            logger.error(f"Error in semantic search: {e}")
            return []

    def hybrid_search(self,
                      query_text: str,
                      query_embedding: List[float],
                      document_id: Optional[str] = None,
                      top_k: int = 10) -> List[SearchResult]:
        """Perform hybrid search combining semantic and keyword search"""
        try:
            # Build hybrid query
            query = {
                "bool": {
                    "should": [
                        # Semantic search
                        {
                            "knn": {
                                "field": "embedding",
                                "query_vector": query_embedding,
                                "k": top_k,
                                "num_candidates": top_k * 2,
                                "boost": 0.7
                            }
                        },
                        # Keyword search
                        {
                            "multi_match": {
                                "query": query_text,
                                "fields": ["content^2", "metadata.title",
                                           "metadata.description"],
                                "type": "best_fields",
                                "boost": 0.3
                            }
                        }
                    ]
                }
            }

            # Add document filter if specified
            if document_id:
                query["bool"]["filter"] = [
                    {"term": {"document_id": document_id}}]

            response = self.client.search(
                index=self.index_name,
                body={"query": query},
                size=top_k
            )

            results = []
            for hit in response['hits']['hits']:
                source = hit['_source']
                result = SearchResult(
                    content=source['content'],
                    score=hit['_score'],
                    document_id=source['document_id'],
                    chunk_id=source['chunk_id'],
                    content_type=source['content_type'],
                    metadata=source['metadata']
                )
                results.append(result)

            return results
        except Exception as e:
            logger.error(f"Error in hybrid search: {e}")
            return []

    def delete_document(self, document_id: str) -> bool:
        """Delete all chunks for a document"""
        try:
            query = {"term": {"document_id": document_id}}
            self.client.delete_by_query(
                index=self.index_name,
                body={"query": query}
            )
            logger.info(f"Deleted document: {document_id}")
            return True
        except Exception as e:
            logger.error(f"Error deleting document: {e}")
            return False

    def get_document_stats(self, document_id: str) -> Dict[str, Any]:
        """Get statistics for a document"""
        try:
            response = self.client.search(
                index=self.index_name,
                body={
                    "query": {"term": {"document_id": document_id}},
                    "aggs": {
                        "content_types": {
                            "terms": {"field": "content_type"}
                        },
                        "pages": {
                            "terms": {"field": "page_number"}
                        }
                    },
                    "size": 0
                }
            )

            return {
                "total_chunks": response['hits']['total']['value'],
                "content_types": {
                    bucket['key']: bucket['doc_count']
                    for bucket in
                    response['aggregations']['content_types']['buckets']
                },
                "total_pages": len(
                    response['aggregations']['pages']['buckets'])
            }
        except Exception as e:
            logger.error(f"Error getting document stats: {e}")
            return {}