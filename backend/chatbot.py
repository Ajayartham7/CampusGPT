
import os
from pathlib import Path

from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory


# --------------------------------------------------
# 1. ENVIRONMENT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR.parent / ".env")

VECTOR_DB_DIR = str(BASE_DIR / "vector_db_dir")


# --------------------------------------------------
# 2. CONVERSATION HISTORY STORAGE
# --------------------------------------------------

store = {}


def get_session_history(session_id: str):

    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()

    return store[session_id]


# --------------------------------------------------
# 3. INITIALIZE CHROMA VECTOR DATABASE
# --------------------------------------------------

def setup_vectorstore():

    embeddings = HuggingFaceEmbeddings()

    vectorstore = Chroma(
        persist_directory=VECTOR_DB_DIR,
        embedding_function=embeddings,
    )

    return vectorstore


# --------------------------------------------------
# 4. FORMAT RETRIEVED DOCUMENTS
# --------------------------------------------------

def format_docs(docs):

    return "\n\n".join(
        doc.page_content for doc in docs
    )


# --------------------------------------------------
# 5. CREATE RAG CONVERSATION CHAIN
# --------------------------------------------------

def create_chain():

    vectorstore = setup_vectorstore()

    # Initialize Groq LLM
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
    )

    # Initialize retriever
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    # --------------------------------------------------
    # 6. CONVERSATION-AWARE QUESTION REWRITING
    # --------------------------------------------------

    contextualize_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Given the conversation history and latest user question, "
            "rewrite the question as a standalone question. "
            "Do not answer the question."
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    contextualize_chain = (
        contextualize_prompt
        | llm
        | StrOutputParser()
    )

    # --------------------------------------------------
    # 7. RAG ANSWER PROMPT
    # --------------------------------------------------

    answer_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an AI College Knowledge Assistant.

Answer the user's question using the provided college document context.

Instructions:
- Give accurate and relevant answers.
- Use the retrieved context as your primary source.
- If the answer is not available in the context, clearly say
  that the available college documents do not contain this information.
- Do not invent college information.
- Maintain conversational continuity.
- Provide clear and easy-to-understand explanations.

College Document Context:
{context}
"""
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    answer_chain = (
        answer_prompt
        | llm
        | StrOutputParser()
    )

    # --------------------------------------------------
    # 8. RETRIEVE RELEVANT DOCUMENTS
    # --------------------------------------------------

    def retrieve_documents(inputs):

        question = inputs["question"]
        chat_history = inputs.get("chat_history", [])

        # Rewrite follow-up questions using conversation history
        if chat_history:

            standalone_question = contextualize_chain.invoke({
                "question": question,
                "chat_history": chat_history,
            })

        else:
            standalone_question = question

        # Retrieve top 3 relevant chunks
        docs = retriever.invoke(standalone_question)

        context = format_docs(docs)

        return {
            "question": question,
            "chat_history": chat_history,
            "context": context,
            "source_documents": docs,
        }

    # --------------------------------------------------
    # 9. GENERATE ANSWER
    # --------------------------------------------------

    def generate_answer(inputs):

        answer = answer_chain.invoke({
            "question": inputs["question"],
            "chat_history": inputs["chat_history"],
            "context": inputs["context"],
        })

        return {
            "answer": answer,
            "source_documents": inputs["source_documents"],
        }

    # --------------------------------------------------
    # 10. BUILD LCEL PIPELINE
    # --------------------------------------------------

    rag_chain = (
        RunnableLambda(retrieve_documents)
        | RunnableLambda(generate_answer)
    )

    # Add conversation history management
    conversational_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )

    return conversational_chain
