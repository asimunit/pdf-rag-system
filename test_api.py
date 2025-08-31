#!/usr/bin/env python3
"""
Test script for PDF RAG API endpoints
"""

import requests
import json
import time
import os
import sys
from typing import Dict, Any

# Configuration
API_BASE_URL = "http://localhost:8000"
TEST_PDF_PATH = "test_document.pdf"  # You'll need to provide a test PDF


class APITester:
    def __init__(self, base_url: str = API_BASE_URL):
        self.base_url = base_url
        self.session = requests.Session()
        self.document_id = None

    def log_info(self, message: str):
        """Log info message"""
        print(f"[INFO] {message}")

    def log_success(self, message: str):
        """Log success message"""
        print(f"[SUCCESS] ✅ {message}")

    def log_error(self, message: str):
        """Log error message"""
        print(f"[ERROR] ❌ {message}")

    def log_warning(self, message: str):
        """Log warning message"""
        print(f"[WARNING] ⚠️ {message}")

    def test_health_check(self) -> bool:
        """Test the health check endpoint"""
        self.log_info("Testing health check endpoint...")

        try:
            response = self.session.get(f"{self.base_url}/health")

            if response.status_code == 200:
                health_data = response.json()
                self.log_success("Health check passed")
                self.log_info(
                    f"Status: {health_data.get('status', 'unknown')}")
                self.log_info(
                    f"Elasticsearch: {health_data.get('elasticsearch', 'unknown')}")
                return True
            else:
                self.log_error(
                    f"Health check failed with status {response.status_code}")
                return False

        except requests.exceptions.RequestException as e:
            self.log_error(f"Health check failed: {e}")
            return False

    def test_upload_pdf(self, pdf_path: str = None) -> bool:
        """Test PDF upload endpoint"""
        pdf_path = pdf_path or TEST_PDF_PATH

        self.log_info(f"Testing PDF upload with file: {pdf_path}")

        if not os.path.exists(pdf_path):
            self.log_warning(f"Test PDF not found: {pdf_path}")
            self.log_info("Creating a dummy PDF for testing...")
            if not self.create_dummy_pdf(pdf_path):
                return False

        try:
            with open(pdf_path, 'rb') as f:
                files = {
                    'file': (os.path.basename(pdf_path), f, 'application/pdf')}
                response = self.session.post(f"{self.base_url}/upload",
                                             files=files)

            if response.status_code == 200:
                upload_data = response.json()
                self.document_id = upload_data['document_id']
                self.log_success("PDF uploaded successfully")
                self.log_info(f"Document ID: {self.document_id}")
                self.log_info(f"Filename: {upload_data['filename']}")
                self.log_info(
                    f"Processing time: {upload_data['processing_time']:.2f}s")
                return True
            else:
                self.log_error(
                    f"Upload failed with status {response.status_code}: {response.text}")
                return False

        except requests.exceptions.RequestException as e:
            self.log_error(f"Upload failed: {e}")
            return False

    def test_query_documents(self) -> bool:
        """Test document querying"""
        if not self.document_id:
            self.log_error("No document uploaded yet")
            return False

        self.log_info("Testing document query...")

        # Test query
        test_query = {
            "question": "What is the main content of this document?",
            "document_id": self.document_id,
            "top_k": 5,
            "rerank": True
        }

        try:
            response = self.session.post(f"{self.base_url}/query",
                                         json=test_query)

            if response.status_code == 200:
                query_data = response.json()
                self.log_success("Query processed successfully")
                self.log_info(f"Answer: {query_data['answer'][:100]}...")
                self.log_info(f"Sources found: {query_data['total_results']}")
                self.log_info(
                    f"Processing time: {query_data['processing_time']:.2f}s")

                # Show some sources
                if query_data['sources']:
                    self.log_info("Top sources:")
                    for i, source in enumerate(query_data['sources'][:3]):
                        self.log_info(
                            f"  {i + 1}. Type: {source['content_type']}, Score: {source['score']:.3f}")
                        self.log_info(
                            f"     Content: {source['content'][:80]}...")

                return True
            else:
                self.log_error(
                    f"Query failed with status {response.status_code}: {response.text}")
                return False

        except requests.exceptions.RequestException as e:
            self.log_error(f"Query failed: {e}")
            return False

    def test_document_stats(self) -> bool:
        """Test document statistics endpoint"""
        if not self.document_id:
            self.log_error("No document uploaded yet")
            return False

        self.log_info("Testing document statistics...")

        try:
            response = self.session.get(
                f"{self.base_url}/documents/{self.document_id}/stats")

            if response.status_code == 200:
                stats_data = response.json()
                self.log_success("Document statistics retrieved")
                self.log_info(
                    f"Total chunks: {stats_data.get('total_chunks', 'N/A')}")

                content_types = stats_data.get('content_types', {})
                if content_types:
                    self.log_info("Content types:")
                    for content_type, count in content_types.items():
                        self.log_info(f"  - {content_type}: {count}")

                self.log_info(
                    f"Total pages: {stats_data.get('total_pages', 'N/A')}")
                return True
            else:
                self.log_error(
                    f"Stats retrieval failed with status {response.status_code}")
                return False

        except requests.exceptions.RequestException as e:
            self.log_error(f"Stats retrieval failed: {e}")
            return False

    def test_multiple_queries(self) -> bool:
        """Test multiple different queries"""
        if not self.document_id:
            self.log_error("No document uploaded yet")
            return False

        test_queries = [
            "What tables are in this document?",
            "Are there any charts or images?",
            "What are the key findings?",
            "Summarize the main points",
            "What numerical data is presented?"
        ]

        self.log_info("Testing multiple queries...")

        success_count = 0

        for i, question in enumerate(test_queries, 1):
            self.log_info(f"Query {i}: {question}")

            query_data = {
                "question": question,
                "document_id": self.document_id,
                "top_k": 3,
                "rerank": True
            }

            try:
                response = self.session.post(f"{self.base_url}/query",
                                             json=query_data)

                if response.status_code == 200:
                    result = response.json()
                    self.log_info(f"  Answer: {result['answer'][:80]}...")
                    self.log_info(f"  Sources: {result['total_results']}")
                    success_count += 1
                else:
                    self.log_error(f"  Query failed: {response.status_code}")

            except requests.exceptions.RequestException as e:
                self.log_error(f"  Query failed: {e}")

        self.log_info(
            f"Multiple queries test: {success_count}/{len(test_queries)} successful")
        return success_count == len(test_queries)

    def test_delete_document(self) -> bool:
        """Test document deletion"""
        if not self.document_id:
            self.log_error("No document to delete")
            return False

        self.log_info("Testing document deletion...")

        try:
            response = self.session.delete(
                f"{self.base_url}/documents/{self.document_id}")

            if response.status_code == 200:
                self.log_success("Document deleted successfully")
                self.document_id = None
                return True
            else:
                self.log_error(
                    f"Delete failed with status {response.status_code}: {response.text}")
                return False

        except requests.exceptions.RequestException as e:
            self.log_error(f"Delete failed: {e}")
            return False

    def create_dummy_pdf(self, pdf_path: str) -> bool:
        """Create a dummy PDF for testing"""
        try:
            from reportlab.pdfgen import canvas
            from reportlab.lib.pagesizes import letter

            self.log_info(f"Creating dummy PDF: {pdf_path}")

            c = canvas.Canvas(pdf_path, pagesize=letter)
            width, height = letter

            # Add some text content
            c.drawString(100, height - 100, "Test Document")
            c.drawString(100, height - 130,
                         "This is a test document for the PDF RAG system.")
            c.drawString(100, height - 160,
                         "It contains sample text, tables, and other content.")

            # Add a simple table-like structure
            c.drawString(100, height - 200, "Sample Data:")
            c.drawString(100, height - 220, "Item 1: Value A")
            c.drawString(100, height - 240, "Item 2: Value B")
            c.drawString(100, height - 260, "Item 3: Value C")

            # Add more content
            c.drawString(100, height - 300, "Additional Information:")
            c.drawString(100, height - 320,
                         "This document is used to test the PDF processing capabilities")
            c.drawString(100, height - 340,
                         "including text extraction, chunking, and embedding generation.")

            c.save()

            self.log_success(f"Dummy PDF created: {pdf_path}")
            return True

        except ImportError:
            self.log_warning(
                "reportlab not installed. Cannot create dummy PDF.")
            self.log_info("Install it with: pip install reportlab")
            return False
        except Exception as e:
            self.log_error(f"Failed to create dummy PDF: {e}")
            return False

    def run_all_tests(self) -> Dict[str, bool]:
        """Run all tests"""
        results = {}

        print("=" * 60)
        print("🧪 PDF RAG API Test Suite")
        print("=" * 60)

        # Test health check
        results['health_check'] = self.test_health_check()
        print()

        # Test PDF upload
        results['pdf_upload'] = self.test_upload_pdf()
        if not results['pdf_upload']:
            print("Skipping remaining tests due to upload failure")
            return results
        print()

        # Wait for processing
        self.log_info("Waiting for background processing...")
        time.sleep(5)

        # Test document stats
        results['document_stats'] = self.test_document_stats()
        print()

        # Test single query
        results['single_query'] = self.test_query_documents()
        print()

        # Test multiple queries
        results['multiple_queries'] = self.test_multiple_queries()
        print()

        # Test document deletion
        results['document_deletion'] = self.test_delete_document()
        print()

        # Print summary
        print("=" * 60)
        print("📊 Test Results Summary")
        print("=" * 60)

        total_tests = len(results)
        passed_tests = sum(results.values())

        for test_name, passed in results.items():
            status = "✅ PASSED" if passed else "❌ FAILED"
            print(f"{test_name.replace('_', ' ').title()}: {status}")

        print(f"\nOverall: {passed_tests}/{total_tests} tests passed")

        if passed_tests == total_tests:
            print("🎉 All tests passed!")
        else:
            print("❌ Some tests failed. Check the logs above for details.")

        return results


def main():
    """Main function"""
    if len(sys.argv) > 1 and sys.argv[1] == "--help":
        print("Usage: python test_api.py [pdf_file]")
        print(
            "  pdf_file: Optional path to PDF file for testing (default: test_document.pdf)")
        return

    pdf_file = sys.argv[1] if len(sys.argv) > 1 else None

    tester = APITester()

    # Run all tests
    if pdf_file:
        tester.test_upload_pdf(pdf_file)
        tester.test_query_documents()
        tester.test_document_stats()
    else:
        tester.run_all_tests()


if __name__ == "__main__":
    main()