import os
from typing import List, Tuple, Any, Optional
import logging
# from langchain_community.vectorstores import Chroma
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_core.documents import Document
# from langchain_core.prompts import PromptTemplate
# from langchain_core.runnables import RunnablePassthrough
# from langchain_core.output_parsers import StrOutputParser
# from langchain_core.language_models import BaseLLM
# from langchain_core.callbacks import CallbackManagerForLLMRun
# from langchain_core.outputs import LLMResult, Generation

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.language_models import BaseLLM
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.outputs import LLMResult, Generation

# LLM imports
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq

from .config import Config

logger = logging.getLogger(__name__)


class MockLLM(BaseLLM):
    """A proper mock LLM that implements all required methods"""

    def _generate(
            self,
            prompts: List[str],
            stop: Optional[List[str]] = None,
            run_manager: Optional[CallbackManagerForLLMRun] = None,
            **kwargs: Any,
    ) -> LLMResult:
        """Generate mock responses"""
        generations = []
        for prompt in prompts:
            # Check if there's context in the prompt
            if "Context:" in prompt:
                text = "I can see you've uploaded documents! Please set up an API key (OpenAI or Groq) in the sidebar for full AI-powered responses."
            else:
                text = "🔧 Please upload documents and set up an API key for full functionality. You can get a free Groq API key from https://console.groq.com"

            generations.append([Generation(text=text)])

        return LLMResult(generations=generations)

    def _call(
            self,
            prompt: str,
            stop: Optional[List[str]] = None,
            run_manager: Optional[CallbackManagerForLLMRun] = None,
            **kwargs: Any,
    ) -> str:
        """Single prompt call"""
        result = self._generate([prompt], stop, run_manager, **kwargs)
        return result.generations[0][0].text

    @property
    def _llm_type(self) -> str:
        return "mock"

    @property
    def _identifying_params(self) -> dict:
        return {"model": "mock_llm"}


class AdvancedRAGPipeline:
    def __init__(self):
        self.config = Config()
        self.vector_store = None
        self.retriever = None
        self.llm = None
        self.rag_chain = None
        self.embeddings = None

        self._initialize_components()


    def _initialize_embeddings(self):
        """Initialize embedding model"""
        try:
            # Use the full model name that works reliably
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                encode_kwargs={'normalize_embeddings': True}
            )
            logger.info("✅ Embedding model initialized successfully")
        except Exception as e:
            logger.error(f"❌ Error initializing embeddings: {str(e)}")
            raise

    def _initialize_llm(self):
        """Initialize the LLM with proper error handling"""
        # Try OpenAI first
        if self.config.OPENAI_API_KEY:
            try:
                self.llm = ChatOpenAI(
                    api_key=self.config.OPENAI_API_KEY,
                    model_name="gpt-3.5-turbo",
                    temperature=0.1,
                    max_retries=2
                )
                logger.info("✅ OpenAI LLM initialized")
                return
            except Exception as e:
                logger.warning(f"OpenAI initialization failed: {e}")

        # Try Groq
        if self.config.GROQ_API_KEY:
            try:
                self.llm = ChatGroq(
                    groq_api_key=self.config.GROQ_API_KEY,
                    model_name="llama-3.1-8b-instant",
                    temperature=0.1
                )
                logger.info("✅ Groq LLM initialized")
                return
            except ImportError:
                logger.warning("Groq library not found. Please run 'pip install langchain-groq'")
            except Exception as e:
                logger.warning(f"Groq initialization failed: {e}")

        # Fallback to mock LLM
        self.llm = MockLLM()
        logger.info("⚠️ Using mock LLM (no API key was found or worked)")


    def _initialize_vector_store(self):
        """Initialize vector store"""
        try:
            # Try to load existing store
            self.vector_store = Chroma(
                persist_directory=self.config.VECTOR_DB_PATH,
                embedding_function=self.embeddings
            )
            logger.info("✅ Vector store loaded")
        except Exception as e:
            # Create new store
            logger.info("Creating new vector store")
            self.vector_store = Chroma(
                persist_directory=self.config.VECTOR_DB_PATH,
                embedding_function=self.embeddings
            )

    def _initialize_components(self):
        """Initialize all components with robust error handling"""
        logger.info("🔄 Initializing RAG pipeline components...")

        # Initialize embeddings
        self._initialize_embeddings()

        # Initialize vector store
        self._initialize_vector_store()

        # Initialize LLM
        self._initialize_llm()

        # Create retriever
        self.retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )

        # Create prompt template
        self.prompt_template = PromptTemplate(
            template="""You are a helpful study assistant. Answer the question based on the context below.

Context: {context}

Question: {question}

Answer based on the context:""",
            input_variables=["context", "question"]
        )

        # Create RAG chain
        self.rag_chain = (
                {
                    "context": self.retriever | self._format_docs,
                    "question": RunnablePassthrough()
                }
                | self.prompt_template
                | self.llm
                | StrOutputParser()
        )

        logger.info("✅ RAG pipeline initialized successfully")



    def _format_docs(self, docs: List[Document]) -> str:
        """Format documents for context"""
        from pathlib import Path
        if not docs:
            return "No relevant documents found."

        return "\n\n".join(
            [f"--- Source: {Path(doc.metadata.get('source', 'Unknown')).name} ---\n{doc.page_content}" for doc in docs]
        )


    def add_documents(self, documents: List[Document]) -> bool:
        """Add documents to the vector database"""
        if not documents:
            logger.warning("No documents to add")
            return False

        try:
            # Get current count
            current_count = self.get_document_count()

            if current_count > 0:
                # Add to existing
                self.vector_store.add_documents(documents)
                logger.info(f"➕ Added {len(documents)} to existing collection")
            else:
                # Create new
                self.vector_store = Chroma.from_documents(
                    documents=documents,
                    embedding=self.embeddings,
                    persist_directory=self.config.VECTOR_DB_PATH
                )
                logger.info(f"🆕 Created collection with {len(documents)} documents")

            return True

        except Exception as e:
            logger.error(f"❌ Error adding documents: {str(e)}")
            return False

    def ask_question(self, question: str) -> Tuple[str, List[Document]]:
        """Ask a question and return answer with sources"""
        try:
            # Check document count
            doc_count = self.get_document_count()
            if doc_count == 0:
                return "📝 Please upload documents first!", []

            # Search for relevant documents
            relevant_docs = self.retriever.invoke(question)

            # Generate answer
            answer = self.rag_chain.invoke(question)

            return answer, relevant_docs

        except Exception as e:
            logger.error(f"❌ Error answering question: {str(e)}")
            return f"❌ Error: {str(e)}", []

    def get_document_count(self) -> int:
        """Get number of documents in the vector database"""
        try:
            return self.vector_store._collection.count()
        except:
            return 0

    def clear_database(self):
        """Clear the vector database"""
        self.vector_store = None
        self.retriever = None
        try:
            # Chroma's delete_collection is the primary way to clear.
            # We need to get the client and collection name to do this cleanly.
            # This is a bit complex, so a simpler and effective way for a local DB
            # is to just remove the persistence directory.
            import shutil
            import os

            db_path = self.config.VECTOR_DB_PATH
            if os.path.exists(db_path):
                shutil.rmtree(db_path)
                logger.info(f"✅ Cleared database by removing directory: {db_path}")

            # After clearing, re-initialize the components to start fresh
            self._initialize_vector_store()
            self.retriever = self.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 5}  # Make sure this k matches your other retriever
            )
            logger.info("✅ Database re-initialized successfully.")

        except Exception as e:
            logger.error(f"Error clearing database: {str(e)}")
            # Attempt to re-initialize anyway
            self._initialize_components()

