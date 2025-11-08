
import os
import uuid
import logging
from typing import Dict, List, Tuple, Optional

from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import OllamaEmbeddings

from backend.config import settings

# Initialize logging
logger = logging.getLogger(__name__)


class VectorStoreService:
    def __init__(self):
        self.embeddings = OllamaEmbeddings(
            model=settings.EMBEDDING_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
        )
        self.vectorstore_cache: Dict[str, FAISS] = {}
        self.session_metadata: Dict[str, Dict] = {}
        logger.info("VectorStoreService initialized")

    async def process_pdf(self, session_id: str, file_path: str) -> Tuple[int, int]:
        """
        Processes a PDF file, splits it into chunks, embeds the chunks, and stores them in a FAISS vectorstore.
        """
        logger.info(f"Processing PDF for session: {session_id}, file: {file_path}")

        if not session_id:
            raise ValueError("Session ID cannot be empty.")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        try:
            # Load PDF
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            num_pages = len(documents)

            # Split text
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP,
            )
            chunks = text_splitter.split_documents(documents)
            num_chunks = len(chunks)

            # Embed and store
            vectorstore = await FAISS.from_documents(chunks, self.embeddings)

            # Save vectorstore
            vectorstore_path = os.path.join(settings.VECTORS_DIR, f"{session_id}.faiss")
            vectorstore.save_local(vectorstore_path)
            logger.info(f"Vectorstore saved to: {vectorstore_path}")

            # Cache vectorstore
            self.vectorstore_cache[session_id] = vectorstore

            # Store metadata
            self.session_metadata[session_id] = {"pages": num_pages, "chunks": num_chunks}

            logger.info(f"PDF processed and stored successfully for session: {session_id}")
            return num_pages, num_chunks

        except Exception as e:
            logger.error(f"Error processing PDF for session {session_id}: {e}", exc_info=True)
            raise RuntimeError(f"Failed to process PDF for session {session_id}: {e}")

    def get_vectorstore(self, session_id: str) -> FAISS:
        """
        Retrieves the vectorstore for a given session ID from the cache or disk.
        """
        logger.info(f"Retrieving vectorstore for session: {session_id}")

        if session_id in self.vectorstore_cache:
            logger.info(f"Vectorstore found in cache for session: {session_id}")
            return self.vectorstore_cache[session_id]

        vectorstore_path = os.path.join(settings.VECTORS_DIR, f"{session_id}.faiss")
        if os.path.exists(vectorstore_path):
            try:
                vectorstore = FAISS.load_local(vectorstore_path, self.embeddings)
                self.vectorstore_cache[session_id] = vectorstore
                logger.info(f"Vectorstore loaded from disk for session: {session_id}")
                return vectorstore
            except Exception as e:
                logger.error(f"Error loading vectorstore from disk for session {session_id}: {e}", exc_info=True)
                raise RuntimeError(f"Failed to load vectorstore from disk for session {session_id}: {e}")
        else:
            logger.warning(f"No vectorstore found for session: {session_id}")
            raise ValueError(f"No vectorstore found for session: {session_id}. Please process a PDF first.")

    def has_vectorstore(self, session_id: str) -> bool:
        """
        Checks if a vectorstore exists in the cache or on disk.
        """
        logger.info(f"Checking if vectorstore exists for session: {session_id}")
        if session_id in self.vectorstore_cache:
            logger.info(f"Vectorstore found in cache for session: {session_id}")
            return True

        vectorstore_path = os.path.join(settings.VECTORS_DIR, f"{session_id}.faiss")
        exists = os.path.exists(vectorstore_path)
        logger.info(f"Vectorstore found on disk for session: {session_id}: {exists}")
        return exists

    def delete_vectorstore(self, session_id: str):
        """
        Removes a session's vectorstore from the cache and disk.
        """
        logger.info(f"Deleting vectorstore for session: {session_id}")

        # Remove from cache
        if session_id in self.vectorstore_cache:
            del self.vectorstore_cache[session_id]
            logger.info(f"Vectorstore removed from cache for session: {session_id}")

        # Remove from disk
        vectorstore_path = os.path.join(settings.VECTORS_DIR, f"{session_id}.faiss")
        if os.path.exists(vectorstore_path):
            try:
                os.remove(vectorstore_path)
                logger.info(f"Vectorstore removed from disk for session: {session_id}")
            except Exception as e:
                logger.error(f"Error deleting vectorstore from disk for session {session_id}: {e}", exc_info=True)
                raise RuntimeError(f"Failed to delete vectorstore from disk for session {session_id}: {e}")

    def get_metadata(self, session_id: str) -> dict:
        """
        Returns session metadata like page/chunk counts.
        """
        logger.info(f"Getting metadata for session: {session_id}")
        if session_id in self.session_metadata:
            logger.info(f"Metadata found for session: {session_id}")
            return self.session_metadata[session_id]
        else:
            logger.warning(f"No metadata found for session: {session_id}")
            return {}

    def get_active_sessions(self) -> int:
        """
        Returns the number of active loaded sessions.
        """
        num_sessions = len(self.vectorstore_cache)
        logger.info(f"Number of active sessions: {num_sessions}")
        return num_sessions

    def get_pdf_info(self, session_id: str) -> Optional[str]:
        """
        Returns PDF information like filename, pages, chunks, etc.
        """
        logger.info(f"Getting PDF info for session: {session_id}")
        if session_id in self.session_metadata:
            metadata = self.session_metadata[session_id]
            pages = metadata.get("pages", "N/A")
            chunks = metadata.get("chunks", "N/A")

            return f"Pages: {pages}, Chunks: {chunks}"
        else:
            logger.warning(f"No PDF info found for session: {session_id}")
            return None


# Global instance
vector_service = VectorStoreService()
