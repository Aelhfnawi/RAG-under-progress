from pydantic import BaseModel, Field, validator, ValidationError
from typing import Optional, List
import uuid


# Request Models
class ChatRequest(BaseModel):
    session_id: Optional[str] = Field(
        default=None,
        description="Unique session ID (UUID or custom string).",
        example=str(uuid.uuid4()),
    )
    query: str = Field(
        ...,
        description="User query for the chatbot.",
        example="What is the capital of France?",
        min_length=1,
    )
    top_k: int = Field(
        5,
        description="Number of retrieved documents.",
        example=3,
        gt=0,
    )
    prompt: Optional[str] = Field(
        default=None,
        description="Custom prompt for the chatbot.",
        example="Answer in French.",
    )

    @validator("query")
    def query_must_not_be_blank(cls, query: str) -> str:
        if not query or query.strip() == "":
            raise ValueError("Query cannot be blank or whitespace only.")
        return query.strip()

    @validator("session_id")
    def validate_session_id(cls, session_id: Optional[str]) -> Optional[str]:
        if session_id:
            try:
                uuid.UUID(session_id)
            except ValueError:
                if not session_id.isalnum():
                    raise ValueError("session_id must be a valid UUID or alphanumeric string.")
        return session_id


# Response Models
class ChatResponse(BaseModel):
    session_id: str = Field(..., description="Session ID.", example=str(uuid.uuid4()))
    answer: str = Field(..., description="Chatbot's answer to the query.", example="Paris.")
    sources: Optional[List[str]] = Field(
        default=None,
        description="List of source documents used to generate the answer.",
        example=["document1.pdf", "document2.txt"],
    )


class UploadResponse(BaseModel):
    message: str = Field(..., description="Upload message.", example="File uploaded successfully.")
    filename: str = Field(..., description="Uploaded file name.", example="document.pdf")
    pages: int = Field(..., description="Number of pages in the document.", example=10)
    chunks: int = Field(..., description="Number of created chunks.", example=10)
    sessionID: str = Field(..., description="Session ID.", example=str(uuid.uuid4()))


class SessionInfo(BaseModel):
    session_id: str = Field(..., description="Session ID.", example=str(uuid.uuid4()))
    pdf_info: Optional[str] = Field(default=None, description="PDF information.", example="PDF metadata")
    message_count: int = Field(..., description="Number of messages in the session.", example=5)
    has_vectorstore: bool = Field(..., description="Whether the session has a vectorstore.", example=True)


class HealthResponse(BaseModel):
    ollama_status: str = Field(..., description="Ollama status.", example="running")
    embedding_model: str = Field(..., description="Embedding model name.", example="sentence-transformers/all-MiniLM-L6-v2")
    llm_model: str = Field(..., description="LLM model name.", example="llama-3.3-70b-versatile")


class ErrorResponse(BaseModel):
    error_type: str = Field(..., description="Error type.", example="InvalidInput")
    detail: str = Field(..., description="Error details.", example="Invalid input.")


if __name__ == "__main__":
    # Testing
    try:
        ChatRequest(query="  ", top_k=-1, session_id="invalid-uuid")
    except ValidationError as e:
        print(e)

    try:
        ChatRequest(query="Valid Query", top_k=5, session_id="1234")
    except ValidationError as e:
        print(e)

    print("Tests finished")