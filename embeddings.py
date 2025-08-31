from sentence_transformers import SentenceTransformer
from typing import List, Union
import logging
import numpy as np
from config import config
import torch

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    def __init__(self):
        """Initialize the embedding model"""
        try:
            # Load the mxbai embedding model
            self.model = SentenceTransformer(config.EMBEDDING_MODEL)
            self.model.max_seq_length = 512  # Set appropriate sequence length
            logger.info(f"Loaded embedding model: {config.EMBEDDING_MODEL}")
        except Exception as e:
            logger.error(f"Error loading embedding model: {e}")
            # Fallback to a smaller model
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("Loaded fallback embedding model: all-MiniLM-L6-v2")

    def encode_text(self, text: str) -> List[float]:
        """Generate embedding for a single text"""
        try:
            # Clean and truncate text if necessary
            text = self._preprocess_text(text)

            # Generate embedding
            embedding = self.model.encode(text, convert_to_tensor=False,
                                          normalize_embeddings=True)

            return embedding.tolist()
        except Exception as e:
            logger.error(f"Error generating embedding for text: {e}")
            return [0.0] * self.get_embedding_dimension()

    def encode_batch(self, texts: List[str], batch_size: int = 32) -> List[
        List[float]]:
        """Generate embeddings for multiple texts efficiently"""
        try:
            # Preprocess all texts
            processed_texts = [self._preprocess_text(text) for text in texts]

            # Generate embeddings in batches
            embeddings = self.model.encode(
                processed_texts,
                batch_size=batch_size,
                convert_to_tensor=False,
                normalize_embeddings=True,
                show_progress_bar=len(texts) > 100
            )

            return embeddings.tolist()
        except Exception as e:
            logger.error(f"Error generating batch embeddings: {e}")
            # Return zero embeddings as fallback
            return [[0.0] * self.get_embedding_dimension() for _ in texts]

    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by the model"""
        return self.model.get_sentence_embedding_dimension()

    def compute_similarity(self, embedding1: List[float],
                           embedding2: List[float]) -> float:
        """Compute cosine similarity between two embeddings"""
        try:
            # Convert to numpy arrays
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)

            # Compute cosine similarity
            similarity = np.dot(vec1, vec2) / (
                        np.linalg.norm(vec1) * np.linalg.norm(vec2))
            return float(similarity)
        except Exception as e:
            logger.error(f"Error computing similarity: {e}")
            return 0.0

    def _preprocess_text(self, text: str) -> str:
        """Preprocess text before embedding generation"""
        if not text or not isinstance(text, str):
            return ""

        # Remove excessive whitespace
        text = " ".join(text.split())

        # Truncate if too long (approximate token limit)
        max_chars = 2000  # Rough estimate for 512 tokens
        if len(text) > max_chars:
            text = text[:max_chars] + "..."

        return text

    def encode_query(self, query: str) -> List[float]:
        """Generate embedding for search queries with query-specific preprocessing"""
        # For queries, we might want different preprocessing
        query = query.strip()
        if not query:
            return [0.0] * self.get_embedding_dimension()

        # Add query prefix for better retrieval (model-dependent)
        if "mxbai" in config.EMBEDDING_MODEL.lower():
            query = f"Represent this sentence for searching relevant passages: {query}"

        return self.encode_text(query)


class SemanticChunker:
    """Advanced chunking based on semantic similarity"""

    def __init__(self, embedding_generator: EmbeddingGenerator):
        self.embedding_generator = embedding_generator

    def semantic_chunk(self, text: str, max_chunk_size: int = 1000,
                       similarity_threshold: float = 0.5) -> List[str]:
        """Chunk text based on semantic similarity between sentences"""
        try:
            # Split into sentences
            sentences = self._split_into_sentences(text)
            if len(sentences) <= 1:
                return [text]

            # Generate embeddings for sentences
            sentence_embeddings = self.embedding_generator.encode_batch(
                sentences)

            # Find semantic boundaries
            chunks = []
            current_chunk = [sentences[0]]
            current_length = len(sentences[0])

            for i in range(1, len(sentences)):
                sentence = sentences[i]
                sentence_length = len(sentence)

                # Check if adding this sentence would exceed max size
                if current_length + sentence_length > max_chunk_size and len(
                        current_chunk) > 0:
                    chunks.append(" ".join(current_chunk))
                    current_chunk = [sentence]
                    current_length = sentence_length
                    continue

                # Check semantic similarity with previous sentence
                similarity = self.embedding_generator.compute_similarity(
                    sentence_embeddings[i - 1],
                    sentence_embeddings[i]
                )

                if similarity < similarity_threshold and current_length > 200:
                    # Start new chunk if similarity is low and current chunk is reasonable size
                    chunks.append(" ".join(current_chunk))
                    current_chunk = [sentence]
                    current_length = sentence_length
                else:
                    # Add to current chunk
                    current_chunk.append(sentence)
                    current_length += sentence_length

            # Add final chunk
            if current_chunk:
                chunks.append(" ".join(current_chunk))

            return chunks
        except Exception as e:
            logger.error(f"Error in semantic chunking: {e}")
            # Fallback to simple chunking
            return self._simple_chunk(text, max_chunk_size)

    def _split_into_sentences(self, text: str) -> List[str]:
        """Simple sentence splitting"""
        import re
        # Simple sentence splitting (can be improved with spaCy or NLTK)
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _simple_chunk(self, text: str, max_chunk_size: int) -> List[str]:
        """Fallback simple chunking"""
        words = text.split()
        chunks = []
        current_chunk = []
        current_length = 0

        for word in words:
            word_length = len(word) + 1  # +1 for space
            if current_length + word_length > max_chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = [word]
                current_length = word_length
            else:
                current_chunk.append(word)
                current_length += word_length

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks