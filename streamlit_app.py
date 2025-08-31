import streamlit as st
import requests
import json
import time
from typing import List, Dict, Any
import pandas as pd
from datetime import datetime

# Configure the page
st.set_page_config(
    page_title="PDF RAG System",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Configuration
API_BASE_URL = "http://localhost:8000"


class StreamlitApp:
    def __init__(self):
        self.init_session_state()

    def init_session_state(self):
        """Initialize session state variables"""
        if 'uploaded_documents' not in st.session_state:
            st.session_state.uploaded_documents = {}
        if 'chat_history' not in st.session_state:
            st.session_state.chat_history = []
        if 'current_document' not in st.session_state:
            st.session_state.current_document = None

    def run(self):
        """Main application runner"""
        st.title("📄 PDF RAG System")
        st.markdown(
            "Upload PDFs and query their content including tables and images!")

        # Sidebar
        self.render_sidebar()

        # Main content area
        col1, col2 = st.columns([1, 2])

        with col1:
            self.render_upload_section()
            self.render_document_management()

        with col2:
            self.render_query_section()

    def render_sidebar(self):
        """Render the sidebar with settings and information"""
        with st.sidebar:
            st.header("⚙️ Settings")

            # Search settings
            st.subheader("Search Configuration")
            use_reranking = st.checkbox("Use MS MARCO Reranking", value=True)
            top_k_results = st.slider("Number of Results", min_value=5,
                                      max_value=20, value=10)

            # Content type filters
            st.subheader("Content Type Preferences")
            prefer_tables = st.checkbox("Prefer Tables for Data Queries",
                                        value=True)
            prefer_images = st.checkbox("Include Image Content", value=True)

            # Store settings in session state
            st.session_state.search_settings = {
                'use_reranking': use_reranking,
                'top_k': top_k_results,
                'prefer_tables': prefer_tables,
                'prefer_images': prefer_images
            }

            st.divider()

            # System information
            st.subheader("📊 System Status")
            if st.button("Check Health"):
                health_status = self.check_system_health()
                if health_status:
                    st.success("✅ System Healthy")
                    st.json(health_status)
                else:
                    st.error("❌ System Unhealthy")

            st.divider()

            # Help section
            with st.expander("❓ How to Use"):
                st.markdown("""
                1. **Upload PDF**: Use the upload section to add your PDF documents
                2. **Wait for Processing**: The system will extract text, tables, and images
                3. **Ask Questions**: Query your documents using natural language
                4. **Review Results**: See both the AI answer and source materials

                **Features:**
                - 📊 Table extraction and analysis
                - 🖼️ Image OCR and understanding
                - 🔍 Semantic search with reranking
                - 🤖 AI-powered answer generation
                """)

    def render_upload_section(self):
        """Render the PDF upload section"""
        st.header("📤 Upload Documents")

        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=['pdf'],
            help="Upload a PDF document to process and query"
        )

        if uploaded_file is not None:
            col1, col2 = st.columns([1, 1])

            with col1:
                if st.button("🚀 Process PDF", type="primary"):
                    self.upload_and_process_pdf(uploaded_file)

            with col2:
                st.info(
                    f"File: {uploaded_file.name} ({uploaded_file.size} bytes)")

    def render_document_management(self):
        """Render the document management section"""
        st.header("📚 Document Library")

        if st.session_state.uploaded_documents:
            for doc_id, doc_info in st.session_state.uploaded_documents.items():
                with st.expander(f"📄 {doc_info['filename']}"):
                    st.write(f"**Document ID:** {doc_id}")
                    st.write(f"**Upload Time:** {doc_info['upload_time']}")

                    if 'stats' in doc_info:
                        stats = doc_info['stats']
                        st.write(
                            f"**Total Chunks:** {stats.get('total_chunks', 'N/A')}")
                        if 'content_types' in stats:
                            st.write("**Content Types:**")
                            for content_type, count in stats[
                                'content_types'].items():
                                st.write(f"  - {content_type}: {count}")

                    col1, col2, col3 = st.columns([1, 1, 1])
                    with col1:
                        if st.button(f"Select", key=f"select_{doc_id}"):
                            st.session_state.current_document = doc_id
                            st.success(f"Selected: {doc_info['filename']}")

                    with col2:
                        if st.button(f"Stats", key=f"stats_{doc_id}"):
                            self.get_document_stats(doc_id)

                    with col3:
                        if st.button(f"Delete", key=f"delete_{doc_id}"):
                            self.delete_document(doc_id)
        else:
            st.info("No documents uploaded yet. Upload a PDF to get started!")

        # Show currently selected document
        if st.session_state.current_document:
            current_doc = st.session_state.uploaded_documents.get(
                st.session_state.current_document)
            if current_doc:
                st.success(f"🎯 Currently selected: {current_doc['filename']}")

    def render_query_section(self):
        """Render the query and chat section"""
        st.header("💬 Query Documents")

        # Query input
        user_question = st.text_input(
            "Ask a question about your documents:",
            placeholder="e.g., What are the main findings in the revenue table?",
            help="Ask questions about text, tables, or images in your uploaded PDFs"
        )

        # Query options
        col1, col2 = st.columns([3, 1])
        with col1:
            search_scope = st.selectbox(
                "Search Scope:",
                ["All Documents", "Selected Document Only"],
                index=1 if st.session_state.current_document else 0
            )

        with col2:
            if st.button("🔍 Search", type="primary") and user_question:
                self.process_query(user_question, search_scope)

        st.divider()

        # Display chat history
        self.render_chat_history()

    def render_chat_history(self):
        """Render the chat history"""
        st.subheader("📜 Conversation History")

        if st.session_state.chat_history:
            for i, entry in enumerate(reversed(st.session_state.chat_history)):
                with st.expander(f"Q: {entry['question'][:100]}..." if len(
                        entry[
                            'question']) > 100 else f"Q: {entry['question']}",
                                 expanded=i == 0):

                    # Question
                    st.markdown(f"**❓ Question:** {entry['question']}")

                    # Answer
                    st.markdown(f"**🤖 Answer:**")
                    st.markdown(entry['answer'])

                    # Metadata
                    col1, col2, col3 = st.columns([1, 1, 1])
                    with col1:
                        st.metric("Processing Time",
                                  f"{entry['processing_time']:.2f}s")
                    with col2:
                        st.metric("Sources Found", entry['total_results'])
                    with col3:
                        st.write(f"**Time:** {entry['timestamp']}")

                    # Sources
                    if entry['sources']:
                        st.markdown("**📚 Sources:**")
                        for j, source in enumerate(
                                entry['sources'][:5]):  # Show top 5 sources
                            with st.container():
                                st.markdown(
                                    f"**Source {j + 1}** (Score: {source['score']:.3f}, Type: {source['content_type']})")
                                st.markdown(
                                    f"```\n{source['content'][:300]}{'...' if len(source['content']) > 300 else ''}\n```")

                                if 'metadata' in source and source['metadata']:
                                    metadata_str = ", ".join(
                                        [f"{k}: {v}" for k, v in
                                         source['metadata'].items() if
                                         k not in ['llm_context']])
                                    st.caption(f"Metadata: {metadata_str}")
        else:
            st.info("No queries yet. Ask a question to start!")

        # Clear history button
        if st.session_state.chat_history and st.button("🗑️ Clear History"):
            st.session_state.chat_history = []
            st.rerun()

    def upload_and_process_pdf(self, uploaded_file):
        """Upload and process a PDF file"""
        with st.spinner("Uploading and processing PDF..."):
            try:
                # Prepare the file for upload
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(),
                                  "application/pdf")}

                # Upload to API
                response = requests.post(f"{API_BASE_URL}/upload", files=files)

                if response.status_code == 200:
                    result = response.json()

                    # Store document information
                    st.session_state.uploaded_documents[
                        result['document_id']] = {
                        'filename': result['filename'],
                        'document_id': result['document_id'],
                        'upload_time': datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"),
                        'processing_time': result['processing_time']
                    }

                    # Set as current document
                    st.session_state.current_document = result['document_id']

                    st.success(
                        f"✅ PDF uploaded successfully! Processing started in background.")
                    st.info(f"📄 Document ID: {result['document_id']}")

                    # Wait a moment and try to get stats
                    time.sleep(2)
                    self.get_document_stats(result['document_id'])

                else:
                    st.error(f"❌ Error uploading PDF: {response.text}")

            except requests.exceptions.RequestException as e:
                st.error(f"❌ Connection error: {e}")
            except Exception as e:
                st.error(f"❌ Unexpected error: {e}")

    def process_query(self, question: str, search_scope: str):
        """Process a user query"""
        with st.spinner("Processing your question..."):
            try:
                # Prepare query request
                query_data = {
                    "question": question,
                    "top_k": st.session_state.search_settings['top_k'],
                    "rerank": st.session_state.search_settings['use_reranking']
                }

                # Add document filter if searching specific document
                if search_scope == "Selected Document Only" and st.session_state.current_document:
                    query_data[
                        "document_id"] = st.session_state.current_document

                # Send query to API
                response = requests.post(f"{API_BASE_URL}/query",
                                         json=query_data)

                if response.status_code == 200:
                    result = response.json()

                    # Add to chat history
                    chat_entry = {
                        'question': question,
                        'answer': result['answer'],
                        'sources': result['sources'],
                        'total_results': result['total_results'],
                        'processing_time': result['processing_time'],
                        'timestamp': datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S")
                    }

                    st.session_state.chat_history.append(chat_entry)

                    st.success("✅ Query processed successfully!")
                    st.rerun()

                else:
                    st.error(f"❌ Error processing query: {response.text}")

            except requests.exceptions.RequestException as e:
                st.error(f"❌ Connection error: {e}")
            except Exception as e:
                st.error(f"❌ Unexpected error: {e}")

    def get_document_stats(self, document_id: str):
        """Get and display document statistics"""
        try:
            response = requests.get(
                f"{API_BASE_URL}/documents/{document_id}/stats")

            if response.status_code == 200:
                stats = response.json()

                # Update stored document info
                if document_id in st.session_state.uploaded_documents:
                    st.session_state.uploaded_documents[document_id][
                        'stats'] = stats

                # Display stats
                st.info("📊 Document Statistics Updated")

            else:
                st.warning("Could not retrieve document statistics")

        except Exception as e:
            st.warning(f"Error getting document stats: {e}")

    def delete_document(self, document_id: str):
        """Delete a document"""
        try:
            response = requests.delete(
                f"{API_BASE_URL}/documents/{document_id}")

            if response.status_code == 200:
                # Remove from session state
                if document_id in st.session_state.uploaded_documents:
                    del st.session_state.uploaded_documents[document_id]

                # Clear current selection if this was the selected document
                if st.session_state.current_document == document_id:
                    st.session_state.current_document = None

                st.success("✅ Document deleted successfully!")
                st.rerun()

            else:
                st.error(f"❌ Error deleting document: {response.text}")

        except Exception as e:
            st.error(f"❌ Error deleting document: {e}")

    def check_system_health(self):
        """Check system health"""
        try:
            response = requests.get(f"{API_BASE_URL}/health")
            if response.status_code == 200:
                return response.json()
            else:
                return None
        except Exception as e:
            st.error(f"Health check failed: {e}")
            return None


def main():
    """Main application entry point"""
    app = StreamlitApp()
    app.run()


if __name__ == "__main__":
    main()