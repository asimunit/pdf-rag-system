import hashlib
import uuid
import logging
import re
from typing import List, Dict, Any, Optional, Union
from datetime import datetime
import json

logger = logging.getLogger(__name__)


def generate_document_id() -> str:
    """Generate a unique document ID"""
    return str(uuid.uuid4())


def generate_chunk_id(document_id: str, content_type: str, index: int) -> str:
    """Generate a unique chunk ID"""
    return f"{document_id}_{content_type}_{index}"


def hash_content(content: str) -> str:
    """Generate a hash for content to detect duplicates"""
    return hashlib.md5(content.encode()).hexdigest()


def clean_text(text: str) -> str:
    """Clean and normalize text"""
    if not text:
        return ""

    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)

    # Remove special characters that might cause issues
    text = re.sub(r'[^\w\s\-.,!?;:()\[\]{}"]', '', text)

    return text.strip()


def extract_keywords(text: str, max_keywords: int = 10) -> List[str]:
    """Extract keywords from text using simple heuristics"""
    if not text:
        return []

    # Simple keyword extraction (could be improved with NLP libraries)
    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())

    # Common stop words to remove
    stop_words = {
        'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
        'by', 'this', 'that', 'these', 'those', 'is', 'are', 'was', 'were',
        'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
        'would',
        'could', 'should', 'may', 'might', 'must', 'can', 'from', 'into',
        'onto'
    }

    # Filter out stop words and count occurrences
    word_freq = {}
    for word in words:
        if word not in stop_words and len(word) > 2:
            word_freq[word] = word_freq.get(word, 0) + 1

    # Sort by frequency and return top keywords
    keywords = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
    return [word for word, freq in keywords[:max_keywords]]


def format_file_size(size_bytes: int) -> str:
    """Format file size in human readable format"""
    if size_bytes == 0:
        return "0B"

    size_names = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    while size_bytes >= 1024.0 and i < len(size_names) - 1:
        size_bytes /= 1024.0
        i += 1

    return f"{size_bytes:.1f} {size_names[i]}"


def truncate_text(text: str, max_length: int = 100,
                  suffix: str = "...") -> str:
    """Truncate text to specified length"""
    if not text or len(text) <= max_length:
        return text

    return text[:max_length - len(suffix)] + suffix


def validate_pdf_file(filename: str, file_size: int, max_size: int) -> \
Optional[str]:
    """Validate PDF file upload"""
    # Check file extension
    if not filename.lower().endswith('.pdf'):
        return "Only PDF files are allowed"

    # Check file size
    if file_size > max_size:
        return f"File too large. Maximum size is {format_file_size(max_size)}"

    # Check for empty file
    if file_size == 0:
        return "File is empty"

    return None


def create_metadata(
        filename: str,
        page_number: int = None,
        content_type: str = None,
        additional_metadata: Dict[str, Any] = None
) -> Dict[str, Any]:
    """Create standardized metadata dictionary"""
    metadata = {
        "filename": filename,
        "created_at": datetime.now().isoformat(),
        "content_type": content_type
    }

    if page_number is not None:
        metadata["page_number"] = page_number

    if additional_metadata:
        metadata.update(additional_metadata)

    return metadata


def safe_json_serialize(data: Any) -> str:
    """Safely serialize data to JSON"""
    try:
        return json.dumps(data, default=str, ensure_ascii=False)
    except Exception as e:
        logger.error(f"Error serializing data to JSON: {e}")
        return "{}"


def parse_table_cell(cell: Any) -> str:
    """Parse and clean table cell content"""
    if cell is None:
        return ""

    cell_str = str(cell).strip()

    # Clean up common table artifacts
    cell_str = re.sub(r'\n+', ' ', cell_str)  # Replace newlines with spaces
    cell_str = re.sub(r'\s+', ' ', cell_str)  # Normalize whitespace

    return cell_str


def detect_table_type(headers: List[str], sample_rows: List[List[str]]) -> str:
    """Detect the type of table based on headers and content"""
    if not headers:
        return "unknown"

    headers_lower = [h.lower() for h in headers]

    # Financial table indicators
    financial_keywords = ['revenue', 'profit', 'cost', 'expense', 'income',
                          'budget',
                          'sales', 'price', 'amount', 'total', 'balance']
    if any(keyword in ' '.join(headers_lower) for keyword in
           financial_keywords):
        return "financial"

    # Date/time table indicators
    date_keywords = ['date', 'time', 'year', 'month', 'day', 'period']
    if any(keyword in ' '.join(headers_lower) for keyword in date_keywords):
        return "temporal"

    # Statistical table indicators
    stat_keywords = ['count', 'average', 'mean', 'median', 'std', 'variance',
                     'percentage', 'ratio', 'rate']
    if any(keyword in ' '.join(headers_lower) for keyword in stat_keywords):
        return "statistical"

    # Check if mostly numeric data
    if sample_rows:
        numeric_cells = 0
        total_cells = 0

        for row in sample_rows[:3]:  # Check first 3 rows
            for cell in row:
                total_cells += 1
                if is_numeric(cell):
                    numeric_cells += 1

        if total_cells > 0 and numeric_cells / total_cells > 0.6:
            return "numerical"

    return "general"


def is_numeric(value: str) -> bool:
    """Check if a string represents a numeric value"""
    if not value:
        return False

    # Remove common formatting characters
    cleaned = re.sub(r'[$,\s%]', '', str(value))

    try:
        float(cleaned)
        return True
    except ValueError:
        return False


def extract_numeric_values(text: str) -> List[float]:
    """Extract numeric values from text"""
    # Pattern to match numbers (including decimals, negatives, percentages)
    pattern = r'-?\d+(?:\.\d+)?(?:%)?'
    matches = re.findall(pattern, text)

    values = []
    for match in matches:
        try:
            # Remove percentage sign if present
            clean_match = match.replace('%', '')
            values.append(float(clean_match))
        except ValueError:
            continue

    return values


def calculate_text_similarity(text1: str, text2: str) -> float:
    """Calculate simple text similarity based on word overlap"""
    if not text1 or not text2:
        return 0.0

    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())

    if not words1 or not words2:
        return 0.0

    intersection = words1.intersection(words2)
    union = words1.union(words2)

    return len(intersection) / len(union) if union else 0.0


class Timer:
    """Simple context manager for timing operations"""

    def __init__(self, description: str = None):
        self.description = description
        self.start_time = None
        self.end_time = None

    def __enter__(self):
        self.start_time = datetime.now()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = datetime.now()
        duration = (self.end_time - self.start_time).total_seconds()

        if self.description:
            logger.info(f"{self.description}: {duration:.2f} seconds")

    @property
    def elapsed(self) -> float:
        """Get elapsed time in seconds"""
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        elif self.start_time:
            return (datetime.now() - self.start_time).total_seconds()
        return 0.0