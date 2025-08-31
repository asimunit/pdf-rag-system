import google.generativeai as genai
from typing import List, Dict, Any, Optional
import logging
from config import config
from models import TableData, ImageData
import json

logger = logging.getLogger(__name__)


class GeminiClient:
    def __init__(self):
        genai.configure(api_key=config.GEMINI_API_KEY)
        self.model = genai.GenerativeModel('gemini-1.5-flash')

    def generate_table_context(self, table_data: TableData,
                               surrounding_text: str = "") -> str:
        """Generate rich context for a table using Gemini"""
        try:
            # Convert table to readable format
            table_text = self._format_table_for_llm(table_data)

            prompt = f"""
            Analyze the following table and create a comprehensive, searchable description that captures:
            1. What the table represents (purpose, subject matter)
            2. Key data patterns, trends, or insights
            3. Column meanings and data types
            4. Notable values, ranges, or relationships
            5. Context from surrounding text if relevant

            Surrounding context: {surrounding_text}

            Table data:
            {table_text}

            Provide a detailed description that would help someone search for and understand this table's content:
            """

            response = self.model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            logger.error(f"Error generating table context: {e}")
            # Fallback to basic description
            return self._create_basic_table_description(table_data)

    def generate_image_context(self, image_data: ImageData,
                               surrounding_text: str = "") -> str:
        """Generate rich context for an image using Gemini"""
        try:
            prompt = f"""
            Analyze the following image content (extracted via OCR) and create a comprehensive, searchable description:

            OCR Text from image: {image_data.ocr_text}
            Surrounding context: {surrounding_text}
            Page number: {image_data.page_number}

            Create a description that captures:
            1. Type of visual content (chart, diagram, photo, etc.)
            2. Key information or data presented
            3. Main insights or patterns
            4. Relationships to surrounding context
            5. Any numerical data, labels, or text elements

            Provide a detailed description for search and understanding:
            """

            response = self.model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            logger.error(f"Error generating image context: {e}")
            # Fallback to OCR text
            return f"Image content: {image_data.ocr_text}"

    def answer_question(self, question: str, context_chunks: List[str]) -> str:
        """Generate answer based on retrieved context"""
        try:
            # Combine context chunks
            context = "\n\n".join([f"Context {i + 1}: {chunk}" for i, chunk in
                                   enumerate(context_chunks)])

            prompt = f"""
            Based on the following context from PDF documents, answer the user's question accurately and comprehensively.

            Context:
            {context}

            Question: {question}

            Instructions:
            1. Use only information from the provided context
            2. If the context doesn't contain enough information, state that clearly
            3. Cite specific parts of the context when relevant
            4. Be concise but thorough
            5. If tables or numerical data are mentioned, present them clearly

            Answer:
            """

            response = self.model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return "I apologize, but I encountered an error while generating the answer. Please try again."

    def summarize_document_section(self, text: str,
                                   max_length: int = 500) -> str:
        """Create a concise summary of a text section"""
        try:
            prompt = f"""
            Summarize the following text in approximately {max_length} characters, preserving key information:

            {text}

            Summary:
            """

            response = self.model.generate_content(prompt)
            summary = response.text.strip()

            # Ensure summary isn't too long
            if len(summary) > max_length + 100:
                summary = summary[:max_length] + "..."

            return summary
        except Exception as e:
            logger.error(f"Error creating summary: {e}")
            return text[:max_length] + "..." if len(
                text) > max_length else text

    def _format_table_for_llm(self, table_data: TableData) -> str:
        """Format table data for LLM processing"""
        lines = []

        # Add headers
        if table_data.headers:
            lines.append(" | ".join(table_data.headers))
            lines.append("-" * len(" | ".join(table_data.headers)))

        # Add rows (limit to prevent token overflow)
        max_rows = min(20, len(table_data.rows))
        for row in table_data.rows[:max_rows]:
            lines.append(" | ".join(str(cell) for cell in row))

        if len(table_data.rows) > max_rows:
            lines.append(
                f"... and {len(table_data.rows) - max_rows} more rows")

        return "\n".join(lines)

    def _create_basic_table_description(self, table_data: TableData) -> str:
        """Create a basic table description as fallback"""
        description_parts = []

        if table_data.headers:
            description_parts.append(
                f"Table with columns: {', '.join(table_data.headers)}")

        description_parts.append(
            f"Contains {len(table_data.rows)} rows of data")
        description_parts.append(f"Located on page {table_data.page_number}")

        # Try to identify data patterns
        if table_data.rows and len(table_data.rows[0]) > 0:
            first_row = table_data.rows[0]
            numeric_cols = sum(1 for cell in first_row if
                               str(cell).replace('.', '').replace('-',
                                                                  '').isdigit())
            if numeric_cols > 0:
                description_parts.append(
                    f"Contains numerical data in {numeric_cols} columns")

        return ". ".join(description_parts)