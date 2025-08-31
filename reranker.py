from sentence_transformers import CrossEncoder
from typing import List, Tuple
import logging
from config import config
from models import SearchResult

logger = logging.getLogger(__name__)


class MSMARCOReranker:
    def __init__(self):
        """Initialize the MS MARCO reranker model"""
        try:
            self.model = CrossEncoder(config.RERANKER_MODEL)
            logger.info(f"Loaded reranker model: {config.RERANKER_MODEL}")
        except Exception as e:
            logger.error(f"Error loading reranker model: {e}")
            self.model = None

    def rerank(self, query: str, search_results: List[SearchResult],
               top_k: int = None) -> List[SearchResult]:
        """Rerank search results using the cross-encoder model"""
        if not self.model or not search_results:
            return search_results

        try:
            # Prepare query-document pairs for reranking
            query_doc_pairs = []
            for result in search_results:
                # Combine content with metadata for better context
                doc_text = self._prepare_document_text(result)
                query_doc_pairs.append([query, doc_text])

            # Get reranking scores
            rerank_scores = self.model.predict(query_doc_pairs)

            # Update scores and sort
            for i, result in enumerate(search_results):
                # Combine original score with rerank score (weighted)
                original_weight = 0.3
                rerank_weight = 0.7
                combined_score = (original_weight * result.score +
                                  rerank_weight * rerank_scores[i])
                result.score = float(combined_score)

            # Sort by new scores
            reranked_results = sorted(search_results, key=lambda x: x.score,
                                      reverse=True)

            # Return top_k if specified
            if top_k:
                reranked_results = reranked_results[:top_k]

            logger.info(f"Reranked {len(search_results)} results")
            return reranked_results

        except Exception as e:
            logger.error(f"Error during reranking: {e}")
            return search_results  # Return original results on error

    def _prepare_document_text(self, result: SearchResult) -> str:
        """Prepare document text for reranking"""
        text_parts = [result.content]

        # Add metadata context if available
        metadata = result.metadata
        if metadata:
            if 'title' in metadata:
                text_parts.insert(0, f"Title: {metadata['title']}")
            if 'description' in metadata:
                text_parts.append(f"Description: {metadata['description']}")
            if 'page_number' in metadata:
                text_parts.append(f"Page: {metadata['page_number']}")

        # Add content type context
        type_context = {
            'table': 'This is table data: ',
            'image': 'This is image content: ',
            'text': 'This is text content: '
        }

        if result.content_type in type_context:
            text_parts[0] = type_context[result.content_type] + text_parts[0]

        # Combine and truncate if necessary
        full_text = " ".join(text_parts)

        # Limit text length for the reranker (most models have token limits)
        max_chars = 2000
        if len(full_text) > max_chars:
            full_text = full_text[:max_chars] + "..."

        return full_text


class HybridReranker:
    """Hybrid reranker that combines multiple ranking signals"""

    def __init__(self):
        self.cross_encoder = MSMARCOReranker()

    def rerank_with_signals(self,
                            query: str,
                            search_results: List[SearchResult],
                            content_type_weights: dict = None,
                            freshness_weight: float = 0.1,
                            top_k: int = None) -> List[SearchResult]:
        """Advanced reranking with multiple signals"""

        if not search_results:
            return search_results

        # Default content type weights
        if content_type_weights is None:
            content_type_weights = {
                'table': 1.2,  # Boost tables for data queries
                'image': 1.0,
                'text': 1.0
            }

        try:
            # Apply cross-encoder reranking first
            results = self.cross_encoder.rerank(query, search_results,
                                                top_k=None)

            # Apply additional ranking signals
            for result in results:
                boost_factor = 1.0

                # Content type boost
                if result.content_type in content_type_weights:
                    boost_factor *= content_type_weights[result.content_type]

                # Query-content type matching
                boost_factor *= self._get_query_content_boost(query,
                                                              result.content_type)

                # Length penalty/boost (prefer not too short, not too long)
                boost_factor *= self._get_length_boost(result.content)

                # Apply boost
                result.score *= boost_factor

            # Final sort
            results.sort(key=lambda x: x.score, reverse=True)

            # Return top_k if specified
            if top_k:
                results = results[:top_k]

            return results

        except Exception as e:
            logger.error(f"Error in hybrid reranking: {e}")
            return search_results

    def _get_query_content_boost(self, query: str, content_type: str) -> float:
        """Get boost based on query-content type matching"""
        query_lower = query.lower()

        # Keywords that suggest preference for certain content types
        table_keywords = ['table', 'data', 'number', 'figure', 'statistics',
                          'compare', 'values']
        image_keywords = ['chart', 'graph', 'image', 'picture', 'diagram',
                          'visualization']

        if content_type == 'table' and any(
                keyword in query_lower for keyword in table_keywords):
            return 1.3
        elif content_type == 'image' and any(
                keyword in query_lower for keyword in image_keywords):
            return 1.3
        elif content_type == 'text':
            # Prefer text for general queries
            if not any(keyword in query_lower for keyword in
                       table_keywords + image_keywords):
                return 1.1

        return 1.0

    def _get_length_boost(self, content: str) -> float:
        """Get boost based on content length (prefer medium-length content)"""
        length = len(content)

        if 200 <= length <= 1500:  # Sweet spot
            return 1.1
        elif 100 <= length < 200:  # A bit short
            return 1.05
        elif 1500 < length <= 3000:  # A bit long
            return 1.05
        elif length < 100:  # Too short
            return 0.9
        else:  # Too long
            return 0.95