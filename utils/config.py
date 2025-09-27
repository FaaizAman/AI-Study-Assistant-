import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # API Keys
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', '')
    GROQ_API_KEY = os.getenv('GROQ_API_KEY', '')

    # Model Settings
    EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"

    # LLM Configuration
    LLM_PROVIDER = "groq"  # groq, openai

    # Groq models (free and fast)
    GROQ_MODEL = "llama3-8b-8192"

    # OpenAI models
    OPENAI_MODEL = "gpt-3.5-turbo"

    # Vector Database
    VECTOR_DB_PATH = "./vector_db"

    # Document Processing
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200