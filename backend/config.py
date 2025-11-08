
from pathlib import Path
from typing import Optional, List
import os

from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv


# Load environment variables from .env file
load_dotenv()


class Settings(BaseSettings):
    """
    Configuration settings for the RAG application.
    """

    # API Configuration
    APP_NAME: str = "RAG API"
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # CORS Settings
    ALLOWED_ORIGINS: List[str] = ["*"]  # Allows all origins - configure in production!

    # API Keys
    GROQ_API_KEY: Optional[str] = os.getenv("GROQ_API_KEY", "")
    HF_TOKEN: Optional[str] = os.getenv("HF_TOKEN", "")


    # Model Configuration
    LLM_MODEL: str = "llama-3.3-70b-versatile"  # Default LLM model
    TEMPERATURE: float = 0.7
    MAX_TOKENS: int = 2048
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"  # Default embedding model
    # Ollama Configuration
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    # RAG Configuration
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    TOP_K_RETRIEVAL: int = 5

    # File Storage
    TEMP_DIR: Path = Path("temp_files")
    VECTORS_DIR: Path = Path("vectors")
    MAX_FILE_SIZE_MB: int = 20
    ALLOWED_FILE_TYPES: List[str] = [".pdf", ".txt", ".md"]

    model_config = SettingsConfigDict(dotenv_path=".env", case_sensitive=True)


# Create the temporary directory if it doesn't exist
settings = Settings()
settings.TEMP_DIR.mkdir(parents=True, exist_ok=True)
settings.VECTORS_DIR.mkdir(parents=True, exist_ok=True)

# Global settings instance for easy import
# settings = Settings()
