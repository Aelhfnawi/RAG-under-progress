
import os
import uuid
import logging

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from typing import List

from backend.models.schemas import ChatRequest, ChatResponse, UploadResponse, SessionInfo, HealthResponse
from backend.services import chat_service, vector_service
from backend.config import settings

# Initialize logger
logger = logging.getLogger(__name__)

# Initialize router
router = APIRouter(prefix="/api", tags=["RAG Chatbot"])


# 1. Health Check Endpoint
@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Confirms the API and Ollama connection are working.
    """
    try:
        # Assuming chat_service.is_ollama_running() checks the connection
        ollama_status = "running" if chat_service.is_ollama_running() else "not running"
        return HealthResponse(ollama_status=ollama_status,
                              embedding_model=settings.embedding_model_name,
                              llm_model=settings.llm_model_name)
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail="Health check failed")


# 2. PDF Upload Endpoint
@router.post("/upload", response_model=UploadResponse)
async def upload_pdf(session_id: str = Form(...), file: UploadFile = File(...)):
    """
    Accepts session_id and PDF file, saves the file, processes it, and returns a success message.
    """
    if not session_id:
        raise HTTPException(status_code=400, detail="Session ID is required.")
    try:
        uuid.UUID(session_id)  # Validate session_id is a valid UUID
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid session ID format. Must be a UUID.")

    # Save the uploaded file temporarily
    file_path = os.path.join("temp_files", file.filename)
    try:
        os.makedirs("temp_files", exist_ok=True)  # Ensure temp_files directory exists
        with open(file_path, "wb") as f:
            f.write(await file.read())

        # Process the PDF
        pages, chunks = await vector_service.process_pdf(session_id, file_path)

        # Delete the temp file
        os.remove(file_path)

        return UploadResponse(message="File uploaded successfully.",
                              filename=file.filename,
                              pages=pages,
                              chunks=chunks,
                              sessionID=session_id)

    except Exception as e:
        logger.error(f"PDF processing failed: {e}")
        # Clean up the temp file if it exists
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=f"PDF processing failed: {e}")


# 3. Chat Endpoint
@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Accepts a ChatRequest with session_id and query, calls chat_service.chat, and returns the response.
    """
    session_id = request.session_id
    query = request.query

    if not vector_service.vectorstore_exists(session_id):
        raise HTTPException(status_code=404, detail="Vectorstore not found for this session. Please upload a PDF first.")

    try:
        answer, sources = await chat_service.chat(session_id, query)
        return ChatResponse(session_id=session_id, answer=answer, sources=sources)
    except Exception as e:
        logger.error(f"Chat failed: {e}")
        raise HTTPException(status_code=500, detail=f"Chat failed: {e}")


# 4. Session Info Endpoint
@router.get("/sessions/{session_id}/info", response_model=SessionInfo)
async def get_session_info(session_id: str):
    """
    Returns metadata about the session.
    """
    try:
        # Gather info from chat_service and vector_service
        pdf_info = vector_service.get_pdf_info(session_id)  # Assuming this function exists
        message_count = chat_service.get_message_count(session_id)  # Assuming this function exists
        has_vectorstore = vector_service.vectorstore_exists(session_id)

        return SessionInfo(session_id=session_id,
                           pdf_info=pdf_info,
                           message_count=message_count,
                           has_vectorstore=has_vectorstore)
    except Exception as e:
        logger.error(f"Failed to retrieve session info: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve session info.")


# 5. Delete Session Endpoint
@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """
    Deletes all session data (chat history + vectorstore).
    """
    try:
        chat_service.delete_chat_history(session_id)
        vector_service.delete_vectorstore(session_id)
        return {"message": f"Session {session_id} deleted successfully."}
    except Exception as e:
        logger.error(f"Failed to delete session: {e}")
        raise HTTPException(status_code=500, detail="Failed to delete session.")


# 6. Clear Chat History Endpoint
@router.post("/sessions/{session_id}/clear-history")
async def clear_chat_history(session_id: str):
    """
    Clears only the chat history, keeps the PDF embeddings.
    """
    try:
        chat_service.clear_chat_history(session_id)
        return {"message": f"Chat history for session {session_id} cleared successfully."}
    except Exception as e:
        logger.error(f"Failed to clear chat history: {e}")
        raise HTTPException(status_code=500, detail="Failed to clear chat history.")


# 7. List Sessions Endpoint
@router.get("/sessions")
async def list_sessions():
    """
    Returns a list of all currently active session IDs with basic info.
    """
    try:
        sessions = chat_service.list_sessions()  # Assuming this function exists
        return sessions
    except Exception as e:
        logger.error(f"Failed to list sessions: {e}")
        raise HTTPException(status_code=500, detail="Failed to list sessions.")
