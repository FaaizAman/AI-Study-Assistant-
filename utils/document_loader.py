import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import logging

logger = logging.getLogger(__name__)


class DocumentLoader:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""]
        )

    def load_pdf(self, file_path: str) -> List[Document]:
        """Load and extract text from PDF file"""
        try:
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            logger.info(f"Loaded {len(documents)} pages from PDF: {file_path}")
            return documents
        except Exception as e:
            logger.error(f"Error loading PDF {file_path}: {str(e)}")
            return []

    def load_txt(self, file_path: str) -> List[Document]:
        """Load text file"""
        try:
            loader = TextLoader(file_path, encoding='utf-8')
            documents = loader.load()
            logger.info(f"Loaded text file: {file_path}")
            return documents
        except Exception as e:
            logger.error(f"Error loading text file {file_path}: {str(e)}")
            return []

    def load_docx(self, file_path: str) -> List[Document]:
        """Load Word document"""
        try:
            loader = UnstructuredWordDocumentLoader(file_path)
            documents = loader.load()
            logger.info(f"Loaded Word document: {file_path}")
            return documents
        except Exception as e:
            logger.error(f"Error loading DOCX {file_path}: {str(e)}")
            return []

    def load_directory(self, directory_path: str) -> List[Document]:
        """Load all supported documents from a directory"""
        all_documents = []
        supported_extensions = {'.pdf', '.txt', '.docx'}

        if not os.path.exists(directory_path):
            logger.error(f"Directory not found: {directory_path}")
            return []

        for filename in os.listdir(directory_path):
            file_path = os.path.join(directory_path, filename)
            file_ext = os.path.splitext(filename)[1].lower()

            try:
                if file_ext == '.pdf':
                    all_documents.extend(self.load_pdf(file_path))
                elif file_ext == '.txt':
                    all_documents.extend(self.load_txt(file_path))
                elif file_ext == '.docx':
                    all_documents.extend(self.load_docx(file_path))
            except Exception as e:
                logger.error(f"Error processing {filename}: {str(e)}")
                continue

        logger.info(f"Loaded {len(all_documents)} documents from {directory_path}")
        return all_documents

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks"""
        if not documents:
            return []

        chunks = self.text_splitter.split_documents(documents)
        logger.info(f"Split {len(documents)} documents into {len(chunks)} chunks")
        return chunks