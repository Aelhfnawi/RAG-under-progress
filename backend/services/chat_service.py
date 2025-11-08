
import logging
from typing import Dict, List, Optional

from langchain.chains import create_history_aware_retriever
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq

from backend.config import settings
from backend.services import vector_service


logger = logging.getLogger(__name__)


class ChatService:
    def __init__(self):
        self.histories = {}
        self.llm = ChatGroq(            
            api_key=settings.GROQ_API_KEY,
            model=settings.LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.LLM_MAX_TOKENS,
        )

    def get_session_history(self, session_id: str) -> BaseChatMessageHistory:
        if session_id not in self.histories:
            self.histories[session_id] = ChatMessageHistory()
        return self.histories[session_id]

    async def chat(self, session_id: str, query: str) -> Dict:
        logger.info(f"Chat request received for session: {session_id}")
        if not vector_service.vectorstore_exists(session_id):
            raise ValueError(f"No vectorstore found for session ID: {session_id}")

        vectorstore = vector_service.get_vectorstore(session_id)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

        history_aware_retriever = create_history_aware_retriever(self.llm, retriever)

        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant that answers based on provided documents. Be concise, structured, and cite page numbers when relevant."),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}")
        ])

        question_answer_chain = create_stuff_documents_chain(self.llm, qa_prompt)
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

        from langchain.chains import RunnableWithMessageHistory
        conversational_chain = RunnableWithMessageHistory(
            rag_chain,
            get_session_history=self.get_session_history
        )

        result = conversational_chain.invoke(
            {"input": query},
            config={"configurable": {"session_id": session_id}}
        )

        answer = result["answer"]
        sources = [doc.metadata.get("source", "Unknown") for doc in result["context"]]

        logger.info(f"Chat response generated for session: {session_id}")
        return {
            "session_id": session_id,
            "answer": answer,
            "sources": sources
        }

    def clear_history(self, session_id: str):
        logger.info(f"Clearing history for session: {session_id}")
        if session_id in self.histories:
            self.histories[session_id].clear()

    def delete_session(self, session_id: str):
        logger.info(f"Deleting session: {session_id}")
        self.histories.pop(session_id, None)

    def get_message_count(self, session_id: str) -> int:
        history = self.histories.get(session_id, None)
        if history is None:
            return 0
        return len(history.messages)

    def session_exists(self, session_id: str) -> bool:
        return session_id in self.histories


chat_service = ChatService()
