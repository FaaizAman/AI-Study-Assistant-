import streamlit as st
import os
import sys
from pathlib import Path
import logging
import tempfile
from dotenv import load_dotenv
load_dotenv()

# Add utils to path
sys.path.append(str(Path(__file__).parent))

import warnings

warnings.filterwarnings('ignore', category=UserWarning)

from utils.document_loader import DocumentLoader
from utils.rag_pipeline import AdvancedRAGPipeline
from utils.config import Config

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="AI Study Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


class StudyAssistantApp:
    def __init__(self):
        self.config = Config()
        self.document_loader = DocumentLoader(chunk_size=800, chunk_overlap=150)
        self.rag_pipeline = None

        # Initialize only once
        if 'rag_pipeline' not in st.session_state:
            try:
                st.session_state.rag_pipeline = AdvancedRAGPipeline()
                st.session_state.pipeline_initialized = True
                logger.info("✅ Pipeline initialized in session state")
            except Exception as e:
                st.session_state.pipeline_initialized = False
                st.session_state.pipeline_error = str(e)
                logger.error(f"❌ Pipeline initialization failed: {e}")

        self.rag_pipeline = st.session_state.get('rag_pipeline')

    def setup_sidebar(self):
        """Setup the sidebar controls"""
        st.sidebar.title("⚙️ Configuration")

        st.sidebar.markdown("---")
        st.sidebar.subheader("📄 Document Upload")

        uploaded_files = st.sidebar.file_uploader(
            "Upload Study Materials",
            type=['pdf', 'txt', 'docx'],
            accept_multiple_files=True,
            help="Supported: PDF, TXT, DOCX files"
        )

        return uploaded_files

    def process_uploaded_files(self, uploaded_files):
        """Process uploaded files with progress feedback"""
        if not uploaded_files or not self.rag_pipeline:
            return [], 0

        all_documents = []
        successful_files = 0

        progress_bar = st.sidebar.progress(0)
        status_text = st.sidebar.empty()

        for i, uploaded_file in enumerate(uploaded_files):
            status_text.text(f"Processing {uploaded_file.name}...")
            progress_bar.progress((i) / len(uploaded_files))

            with tempfile.NamedTemporaryFile(delete=False, suffix=uploaded_file.name) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            try:
                file_ext = Path(uploaded_file.name).suffix.lower()
                docs = []

                if file_ext == '.pdf':
                    docs = self.document_loader.load_pdf(tmp_path)
                elif file_ext == '.txt':
                    docs = self.document_loader.load_txt(tmp_path)
                elif file_ext == '.docx':
                    docs = self.document_loader.load_docx(tmp_path)

                if docs:
                    all_documents.extend(docs)
                    successful_files += 1
                    st.sidebar.success(f"✅ {uploaded_file.name}")
                else:
                    st.sidebar.warning(f"⚠️ Empty: {uploaded_file.name}")

            except Exception as e:
                st.sidebar.error(f"❌ {uploaded_file.name}: {str(e)}")
            finally:
                try:
                    os.unlink(tmp_path)
                except:
                    pass

        progress_bar.progress(1.0)
        status_text.text("Processing complete!")

        return all_documents, successful_files

    def run(self):
        """Main application loop"""
        # Check initialization
        if not st.session_state.get('pipeline_initialized', False):
            st.error("❌ System initialization failed")
            if 'pipeline_error' in st.session_state:
                st.error(f"Error: {st.session_state.pipeline_error}")
            st.info("""
            **Please check:**
            - Internet connection for model download
            - Sufficient disk space
            - Try refreshing the page
            """)
            return

        # Setup sidebar
        uploaded_files = self.setup_sidebar()

        # Initialize chat
        if "messages" not in st.session_state:
            st.session_state.messages = [{
                "role": "assistant",
                "content": "👋 Hi! I'm your AI Study Assistant. Upload documents (PDF, TXT, DOCX) and ask me questions about them!"
            }]

        # Document processing
        if uploaded_files and len(uploaded_files) > 0:
            current_files = [f.name for f in uploaded_files]
            if 'processed_files' not in st.session_state or st.session_state.processed_files != current_files:
                st.session_state.processed_files = current_files

                # RESET LOGIC
                with st.spinner("Initializing a new session..."):
                    # 1. Destroy the old pipeline from memory
                    if 'rag_pipeline' in st.session_state:
                        del st.session_state.rag_pipeline

                    # 2. Create a brand new pipeline
                    self.rag_pipeline = AdvancedRAGPipeline()
                    st.session_state.rag_pipeline = self.rag_pipeline


                with st.spinner("📤 Processing your documents..."):
                    all_documents, successful_files = self.process_uploaded_files(uploaded_files)

                    if successful_files > 0:
                        chunks = self.document_loader.chunk_documents(all_documents)
                        if chunks:
                            # Use the new pipeline object to add documents
                            success = self.rag_pipeline.add_documents(chunks)
                            if success:
                                doc_count = self.rag_pipeline.get_document_count()
                                st.success(f"✅ Loaded {successful_files} files, {len(chunks)} chunks")
                                st.session_state.messages = [{
                                    "role": "assistant",
                                    "content": f"📚 Ready! I've loaded {doc_count} document chunks. Ask me anything!"
                                }]
                            else:
                                st.error("❌ Failed to process documents")


        # Main interface
        st.title("🤖 AI Study Assistant")
        st.caption("Upload your study materials and get AI-powered answers")

        # Status indicator
        if self.rag_pipeline:
            doc_count = self.rag_pipeline.get_document_count()
            col1, col2 = st.columns([1, 4])
            with col1:
                if doc_count > 0:
                    st.success(f"📊 {doc_count} chunks")
                else:
                    st.info("📝 Awaiting documents")
            with col2:
                if doc_count > 0:
                    st.success("✅ System ready")
                else:
                    st.info("⏳ Upload documents to begin")

        # Chat messages
        for i, message in enumerate(st.session_state.messages):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

                # Show sources for assistant messages
                if message["role"] == "assistant" and message.get("sources"):
                    with st.expander(f"📚 Source Documents ({len(message['sources'])})"):
                        for j, source in enumerate(message["sources"]):
                            source_name = Path(source.metadata.get('source', 'Unknown')).name
                            st.write(f"**Document {j + 1}:** `{source_name}`")
                            if source.metadata.get('page'):
                                st.write(f"**Page:** {source.metadata.get('page')}")
                            st.text_area(
                                f"Excerpt {j + 1}",
                                value=source.page_content[:500] + ("..." if len(source.page_content) > 500 else ""),
                                height=120,
                                key=f"source_{i}_{j}",
                                disabled=True
                            )

        # Chat input
        if prompt := st.chat_input("Ask a question about your documents..."):
            st.session_state.messages.append({"role": "user", "content": prompt})

            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                if self.rag_pipeline:
                    doc_count = self.rag_pipeline.get_document_count()

                    if doc_count > 0:
                        with st.spinner("🔍 Analyzing documents..."):
                            try:
                                answer, sources = self.rag_pipeline.ask_question(prompt)
                                st.markdown(answer)

                                st.session_state.messages.append({
                                    "role": "assistant",
                                    "content": answer,
                                    "sources": sources
                                })

                            except Exception as e:
                                error_msg = f"❌ Error processing request: {str(e)}"
                                st.error(error_msg)
                                st.session_state.messages.append({
                                    "role": "assistant",
                                    "content": error_msg
                                })
                    else:
                        msg = "📝 Please upload documents first using the sidebar!"
                        st.info(msg)
                        st.session_state.messages.append({"role": "assistant", "content": msg})

        # Footer
        st.sidebar.markdown("---")
        st.sidebar.subheader("🛠️ Controls")

        col1, col2 = st.sidebar.columns(2)
        with col1:
            if st.button("🔄 Clear Chat", use_container_width=True):
                st.session_state.messages = [{"role": "assistant", "content": "💬 Chat cleared!"}]
                st.rerun()
        with col2:
            if st.button("🗑️ Clear Data", use_container_width=True):
                if self.rag_pipeline:
                    self.rag_pipeline.clear_database()
                    st.session_state.messages = [
                        {"role": "assistant", "content": "🧹 Data cleared! Upload new documents."}]
                    if 'processed_files' in st.session_state:
                        del st.session_state.processed_files
                    st.rerun()


def main():
    # CSS
    st.markdown("""
    <style>
    .stChatMessage {
        padding: 16px;
        border-radius: 10px;
        margin-bottom: 12px;
        border-left: 4px solid #4CAF50;
    }
    </style>
    """, unsafe_allow_html=True)

    # Suppress torch warnings
    import warnings
    warnings.filterwarnings('ignore', message='.*torch.classes.*')

    app = StudyAssistantApp()
    app.run()


if __name__ == "__main__":
    main()