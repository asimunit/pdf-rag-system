import pdfplumber
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io
import os
import logging
from typing import List, Dict, Any, Tuple, Optional
import uuid
from config import config
from models import ProcessedContent, TableData, ImageData

logger = logging.getLogger(__name__)


class PDFProcessor:
    def __init__(self, upload_dir: str = None):
        self.upload_dir = upload_dir or config.UPLOAD_DIR
        os.makedirs(self.upload_dir, exist_ok=True)

    def process_pdf(self, pdf_path: str) -> ProcessedContent:
        """Process PDF and extract text, tables, and images"""
        try:
            logger.info(f"Processing PDF: {pdf_path}")

            # Extract text chunks
            text_chunks = self._extract_text_chunks(pdf_path)

            # Extract tables
            tables = self._extract_tables(pdf_path)

            # Extract images
            images = self._extract_images(pdf_path)

            # Get total pages
            with pdfplumber.open(pdf_path) as pdf:
                total_pages = len(pdf.pages)

            result = ProcessedContent(
                text_chunks=text_chunks,
                tables=tables,
                images=images,
                total_pages=total_pages
            )

            logger.info(
                f"PDF processing complete: {len(text_chunks)} text chunks, "
                f"{len(tables)} tables, {len(images)} images")

            return result
        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {e}")
            raise

    def _extract_text_chunks(self, pdf_path: str) -> List[str]:
        """Extract and chunk text from PDF"""
        text_chunks = []

        try:
            with pdfplumber.open(pdf_path) as pdf:
                full_text = ""
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        full_text += page_text + "\n\n"

                # Simple chunking by paragraphs and size
                chunks = self._chunk_text(full_text)
                text_chunks.extend(chunks)

        except Exception as e:
            logger.error(f"Error extracting text: {e}")

        return text_chunks

    def _extract_tables(self, pdf_path: str) -> List[TableData]:
        """Extract tables from PDF with multi-page handling"""
        tables = []
        current_table = None

        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_tables = page.extract_tables()

                    for table_idx, table in enumerate(page_tables):
                        if not table or len(table) < 2:
                            continue

                        # Check if this might be a continuation of the previous table
                        if (current_table is not None and
                                self._is_table_continuation(table,
                                                            current_table,
                                                            page_num)):
                            # Extend the current table
                            current_table.rows.extend(table[1:])  # Skip header
                        else:
                            # Save the previous table if exists
                            if current_table is not None:
                                tables.append(current_table)

                            # Start a new table
                            headers = table[0] if table else []
                            rows = table[1:] if len(table) > 1 else []

                            current_table = TableData(
                                headers=[str(cell) if cell else "" for cell in
                                         headers],
                                rows=[
                                    [str(cell) if cell else "" for cell in row]
                                    for row in rows],
                                page_number=page_num + 1,
                                table_index=table_idx,
                                bbox=None  # Could add bbox extraction here
                            )

                # Don't forget the last table
                if current_table is not None:
                    tables.append(current_table)

        except Exception as e:
            logger.error(f"Error extracting tables: {e}")

        return tables

    def _extract_images(self, pdf_path: str) -> List[ImageData]:
        """Extract images from PDF and perform OCR"""
        images = []

        try:
            doc = fitz.open(pdf_path)

            for page_num in range(doc.page_count):
                page = doc[page_num]
                image_list = page.get_images(full=True)

                for img_idx, img in enumerate(image_list):
                    try:
                        # Extract image
                        xref = img[0]
                        pix = fitz.Pixmap(doc, xref)

                        if pix.n < 5:  # GRAY or RGB
                            # Convert to PIL Image
                            img_data = pix.tobytes("png")
                            pil_image = Image.open(io.BytesIO(img_data))

                            # Save image
                            image_filename = f"page_{page_num + 1}_img_{img_idx + 1}_{uuid.uuid4().hex[:8]}.png"
                            image_path = os.path.join(self.upload_dir,
                                                      image_filename)
                            pil_image.save(image_path)

                            # Perform OCR
                            ocr_text = self._perform_ocr(pil_image)

                            if ocr_text.strip():  # Only include images with text
                                image_data = ImageData(
                                    image_path=image_path,
                                    ocr_text=ocr_text,
                                    page_number=page_num + 1,
                                    image_index=img_idx,
                                    bbox=None
                                )
                                images.append(image_data)

                        pix = None
                    except Exception as e:
                        logger.error(
                            f"Error processing image {img_idx} on page {page_num}: {e}")
                        continue

            doc.close()

        except Exception as e:
            logger.error(f"Error extracting images: {e}")

        return images

    def _perform_ocr(self, image: Image.Image) -> str:
        """Perform OCR on an image"""
        try:
            # Enhance image for better OCR
            image = self._enhance_image_for_ocr(image)

            # Perform OCR
            text = pytesseract.image_to_string(image,
                                               config=config.TESSERACT_CONFIG)
            return text.strip()
        except Exception as e:
            logger.error(f"OCR error: {e}")
            return ""

    def _enhance_image_for_ocr(self, image: Image.Image) -> Image.Image:
        """Enhance image quality for better OCR results"""
        try:
            # Convert to grayscale if needed
            if image.mode != 'L':
                image = image.convert('L')

            # Resize if too small
            width, height = image.size
            if width < 300 or height < 300:
                scale_factor = max(300 / width, 300 / height)
                new_size = (int(width * scale_factor),
                            int(height * scale_factor))
                image = image.resize(new_size, Image.Resampling.LANCZOS)

            return image
        except Exception as e:
            logger.error(f"Error enhancing image: {e}")
            return image

    def _chunk_text(self, text: str) -> List[str]:
        """Simple text chunking"""
        if not text:
            return []

        # Split by double newlines (paragraphs)
        paragraphs = text.split('\n\n')
        chunks = []
        current_chunk = ""

        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue

            # Check if adding this paragraph would exceed chunk size
            if len(current_chunk) + len(paragraph) + 2 > config.CHUNK_SIZE:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = paragraph
                else:
                    # Paragraph is too long, split by sentences
                    sentences = paragraph.split('. ')
                    for sentence in sentences:
                        if len(current_chunk) + len(
                                sentence) + 2 > config.CHUNK_SIZE:
                            if current_chunk:
                                chunks.append(current_chunk.strip())
                            current_chunk = sentence
                        else:
                            current_chunk += ". " + sentence if current_chunk else sentence
            else:
                current_chunk += "\n\n" + paragraph if current_chunk else paragraph

        # Add the last chunk
        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    def _is_table_continuation(self, current_table: List[List],
                               previous_table: TableData,
                               page_num: int) -> bool:
        """Check if the current table is a continuation of the previous table"""
        try:
            # Simple heuristics for table continuation
            if not current_table or not previous_table.headers:
                return False

            # Check if column count matches
            if len(current_table[0]) != len(previous_table.headers):
                return False

            # Check if first row looks like headers (similar to previous headers)
            first_row = [str(cell).lower() if cell else "" for cell in
                         current_table[0]]
            prev_headers = [str(h).lower() for h in previous_table.headers]

            # If first row is very similar to previous headers, it's likely a continuation
            similarity_count = sum(1 for i, cell in enumerate(first_row)
                                   if i < len(prev_headers) and cell ==
                                   prev_headers[i])

            if similarity_count >= len(prev_headers) * 0.7:  # 70% similarity
                return True

            # Check if current table starts with data-like content (not headers)
            first_row_has_numbers = any(
                str(cell).replace('.', '').replace('-', '').isdigit()
                for cell in current_table[0] if cell
            )

            if first_row_has_numbers:
                return True

            return False
        except Exception as e:
            logger.error(f"Error checking table continuation: {e}")
            return False

    def get_page_text_around_element(self, pdf_path: str, page_num: int,
                                     bbox: Optional[
                                         List[float]] = None) -> str:
        """Get text around a specific element (table/image) for context"""
        try:
            with pdfplumber.open(pdf_path) as pdf:
                if page_num > len(pdf.pages):
                    return ""

                page = pdf.pages[page_num - 1]  # Convert to 0-based index
                page_text = page.extract_text()

                if not page_text:
                    return ""

                # If bbox is provided, we could extract text around that area
                # For now, return the full page text (could be improved)
                return page_text
        except Exception as e:
            logger.error(f"Error getting page text: {e}")
            return ""