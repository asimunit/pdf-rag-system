import re
import logging
from typing import List, Dict, Any, Tuple, Optional
from abc import ABC, abstractmethod
from config import config

logger = logging.getLogger(__name__)


class BaseChunker(ABC):
    """Abstract base class for text chunkers"""

    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        self.chunk_size = chunk_size or config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP

    @abstractmethod
    def chunk_text(self, text: str) -> List[str]:
        """Chunk text into smaller pieces"""
        pass

    def _clean_chunk(self, chunk: str) -> str:
        """Clean and normalize a chunk"""
        if not chunk:
            return ""

        # Remove excessive whitespace
        chunk = re.sub(r'\s+', ' ', chunk)

        # Strip leading/trailing whitespace
        chunk = chunk.strip()

        return chunk


class SimpleChunker(BaseChunker):
    """Simple chunking based on character count with word boundary respect"""

    def chunk_text(self, text: str) -> List[str]:
        """Chunk text by character count, respecting word boundaries"""
        if not text:
            return []

        if len(text) <= self.chunk_size:
            return [self._clean_chunk(text)]

        chunks = []
        start = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))

            # If we're not at the end, try to find a word boundary
            if end < len(text):
                # Look for word boundary within the last 100 characters
                boundary_search_start = max(end - 100, start)
                word_boundaries = [
                    text.rfind(' ', boundary_search_start, end),
                    text.rfind('\n', boundary_search_start, end),
                    text.rfind('.', boundary_search_start, end),
                    text.rfind('!', boundary_search_start, end),
                    text.rfind('?', boundary_search_start, end),
                ]

                best_boundary = max([b for b in word_boundaries if b > start])
                if best_boundary > start:
                    end = best_boundary + 1

            chunk = text[start:end]
            cleaned_chunk = self._clean_chunk(chunk)

            if cleaned_chunk:
                chunks.append(cleaned_chunk)

            # Calculate next start position with overlap
            if end >= len(text):
                break

            start = end - self.chunk_overlap
            start = max(start, 0)

        return chunks


class ParagraphChunker(BaseChunker):
    """Chunking based on paragraph boundaries"""

    def chunk_text(self, text: str) -> List[str]:
        """Chunk text by paragraphs, combining small ones"""
        if not text:
            return []

        # Split by paragraph breaks
        paragraphs = re.split(r'\n\s*\n', text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]

        if not paragraphs:
            return []

        chunks = []
        current_chunk = []
        current_length = 0

        for paragraph in paragraphs:
            paragraph_length = len(paragraph)

            # If adding this paragraph would exceed chunk size
            if current_length + paragraph_length > self.chunk_size and current_chunk:
                # Save current chunk
                chunk_text = '\n\n'.join(current_chunk)
                chunks.append(self._clean_chunk(chunk_text))

                # Start new chunk
                current_chunk = [paragraph]
                current_length = paragraph_length

            # If single paragraph is too large, split it
            elif paragraph_length > self.chunk_size:
                # Save current chunk if any
                if current_chunk:
                    chunk_text = '\n\n'.join(current_chunk)
                    chunks.append(self._clean_chunk(chunk_text))
                    current_chunk = []
                    current_length = 0

                # Split the large paragraph
                sub_chunks = self._split_large_paragraph(paragraph)
                chunks.extend(sub_chunks)

            else:
                # Add to current chunk
                current_chunk.append(paragraph)
                current_length += paragraph_length

        # Don't forget the last chunk
        if current_chunk:
            chunk_text = '\n\n'.join(current_chunk)
            chunks.append(self._clean_chunk(chunk_text))

        return chunks

    def _split_large_paragraph(self, paragraph: str) -> List[str]:
        """Split a large paragraph into smaller chunks"""
        sentences = self._split_into_sentences(paragraph)

        chunks = []
        current_chunk = []
        current_length = 0

        for sentence in sentences:
            sentence_length = len(sentence)

            if current_length + sentence_length > self.chunk_size and current_chunk:
                chunks.append(self._clean_chunk(' '.join(current_chunk)))
                current_chunk = [sentence]
                current_length = sentence_length
            else:
                current_chunk.append(sentence)
                current_length += sentence_length

        if current_chunk:
            chunks.append(self._clean_chunk(' '.join(current_chunk)))

        return chunks

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        # Simple sentence splitting (could be improved with spaCy or NLTK)
        sentences = re.split(r'[.!?]+(?:\s+|$)', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences


class SentenceChunker(BaseChunker):
    """Chunking based on sentence boundaries"""

    def chunk_text(self, text: str) -> List[str]:
        """Chunk text by sentences"""
        if not text:
            return []

        sentences = self._split_into_sentences(text)

        if not sentences:
            return [self._clean_chunk(text)]

        chunks = []
        current_chunk = []
        current_length = 0

        for sentence in sentences:
            sentence_length = len(sentence)

            # If adding this sentence would exceed chunk size
            if current_length + sentence_length > self.chunk_size and current_chunk:
                chunk_text = ' '.join(current_chunk)
                chunks.append(self._clean_chunk(chunk_text))

                # Handle overlap
                overlap_sentences = self._get_overlap_sentences(current_chunk)
                current_chunk = overlap_sentences + [sentence]
                current_length = sum(len(s) for s in current_chunk)
            else:
                current_chunk.append(sentence)
                current_length += sentence_length

        # Add the last chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append(self._clean_chunk(chunk_text))

        return chunks

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences with improved logic"""
        # Handle common abbreviations that shouldn't split sentences
        abbreviations = ['Dr.', 'Mr.', 'Mrs.', 'Ms.', 'Prof.', 'Inc.', 'Ltd.',
                         'Co.', 'etc.', 'vs.']

        # Temporarily replace abbreviations
        temp_replacements = {}
        for i, abbrev in enumerate(abbreviations):
            placeholder = f"__ABBREV_{i}__"
            temp_replacements[placeholder] = abbrev
            text = text.replace(abbrev, placeholder)

        # Split on sentence boundaries
        sentences = re.split(r'[.!?]+(?:\s+|$)', text)

        # Restore abbreviations
        for placeholder, abbrev in temp_replacements.items():
            sentences = [s.replace(placeholder, abbrev) for s in sentences]

        # Clean and filter
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences

    def _get_overlap_sentences(self, current_chunk: List[str]) -> List[str]:
        """Get sentences for overlap"""
        if not current_chunk or self.chunk_overlap <= 0:
            return []

        # Calculate how many sentences to include in overlap
        overlap_text_length = 0
        overlap_sentences = []

        for sentence in reversed(current_chunk):
            if overlap_text_length + len(sentence) <= self.chunk_overlap:
                overlap_sentences.insert(0, sentence)
                overlap_text_length += len(sentence)
            else:
                break

        return overlap_sentences


class SemanticChunker(BaseChunker):
    """Advanced chunking that tries to keep semantically related content together"""

    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        super().__init__(chunk_size, chunk_overlap)
        self.paragraph_chunker = ParagraphChunker(chunk_size, chunk_overlap)

    def chunk_text(self, text: str) -> List[str]:
        """Chunk text using semantic heuristics"""
        if not text:
            return []

        # First, try paragraph-based chunking
        chunks = self.paragraph_chunker.chunk_text(text)

        # Apply semantic refinements
        refined_chunks = []

        for chunk in chunks:
            # Check if chunk has natural semantic boundaries
            semantic_chunks = self._apply_semantic_splitting(chunk)
            refined_chunks.extend(semantic_chunks)

        return refined_chunks

    def _apply_semantic_splitting(self, chunk: str) -> List[str]:
        """Apply semantic splitting heuristics to a chunk"""
        # If chunk is already small enough, return as-is
        if len(chunk) <= self.chunk_size:
            return [chunk]

        # Look for semantic boundaries
        semantic_boundaries = self._find_semantic_boundaries(chunk)

        if not semantic_boundaries:
            # Fall back to sentence-based splitting
            sentence_chunker = SentenceChunker(self.chunk_size,
                                               self.chunk_overlap)
            return sentence_chunker.chunk_text(chunk)

        # Split at semantic boundaries
        chunks = []
        start = 0

        for boundary in semantic_boundaries:
            if boundary > start and boundary - start <= self.chunk_size:
                chunk_text = chunk[start:boundary].strip()
                if chunk_text:
                    chunks.append(chunk_text)
                start = boundary

        # Add remaining text
        if start < len(chunk):
            remaining_text = chunk[start:].strip()
            if remaining_text:
                # If remaining text is too long, split it further
                if len(remaining_text) > self.chunk_size:
                    sentence_chunker = SentenceChunker(self.chunk_size,
                                                       self.chunk_overlap)
                    remaining_chunks = sentence_chunker.chunk_text(
                        remaining_text)
                    chunks.extend(remaining_chunks)
                else:
                    chunks.append(remaining_text)

        return chunks

    def _find_semantic_boundaries(self, text: str) -> List[int]:
        """Find potential semantic boundaries in text"""
        boundaries = []

        # Look for section headers (lines that are short and followed by content)
        lines = text.split('\n')
        current_pos = 0

        for i, line in enumerate(lines):
            line = line.strip()

            # Skip the line itself
            current_pos += len(lines[i]) + 1  # +1 for newline

            # Check if this looks like a header
            if (len(line) < 100 and  # Short line
                    i < len(lines) - 1 and  # Not the last line
                    line and  # Not empty
                    not line.endswith('.') and  # Doesn't end with period
                    (line.isupper() or  # All uppercase
                     line.istitle() or  # Title case
                     re.match(r'^\d+\.?\s+', line) or  # Numbered
                     re.match(r'^[A-Z]\.\s+', line))):  # Lettered

                boundaries.append(current_pos)

        # Look for topic transitions (identified by keyword patterns)
        transition_patterns = [
            r'\b(however|nevertheless|furthermore|moreover|in addition|on the other hand)\b',
            r'\b(first|second|third|finally|in conclusion|to summarize)\b',
            r'\b(another|different|alternative|separate)\b.*\b(approach|method|way|strategy)\b'
        ]

        for pattern in transition_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                # Find sentence start
                sentence_start = text.rfind('.', 0, match.start()) + 1
                if sentence_start > 0:
                    boundaries.append(sentence_start)

        # Remove duplicates and sort
        boundaries = sorted(list(set(boundaries)))

        return boundaries


class ChunkingFactory:
    """Factory for creating different types of chunkers"""

    CHUNKERS = {
        'simple': SimpleChunker,
        'paragraph': ParagraphChunker,
        'sentence': SentenceChunker,
        'semantic': SemanticChunker
    }

    @classmethod
    def create_chunker(cls, chunker_type: str = 'paragraph',
                       **kwargs) -> BaseChunker:
        """Create a chunker of the specified type"""
        if chunker_type not in cls.CHUNKERS:
            raise ValueError(
                f"Unknown chunker type: {chunker_type}. Available: {list(cls.CHUNKERS.keys())}")

        chunker_class = cls.CHUNKERS[chunker_type]
        return chunker_class(**kwargs)


def chunk_text_adaptive(text: str,
                        preferred_size: int = None,
                        content_type: str = "text") -> List[str]:
    """Adaptively chunk text based on content type and characteristics"""
    preferred_size = preferred_size or config.CHUNK_SIZE

    # Choose chunking strategy based on content type and text characteristics
    if content_type == "table":
        # For tables, prefer to keep rows together
        chunker = ParagraphChunker(
            chunk_size=preferred_size * 2)  # Larger chunks for tables
    elif content_type == "image":
        # For image descriptions, usually shorter, use simple chunking
        chunker = SimpleChunker(chunk_size=preferred_size)
    else:
        # For regular text, detect the best strategy
        if len(text) > 5000 and '\n\n' in text:
            # Long text with clear paragraphs
            chunker = SemanticChunker(chunk_size=preferred_size)
        elif '\n\n' in text:
            # Text with paragraphs
            chunker = ParagraphChunker(chunk_size=preferred_size)
        else:
            # Plain text without clear structure
            chunker = SentenceChunker(chunk_size=preferred_size)

    return chunker.chunk_text(text)