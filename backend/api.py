
import logging
import traceback
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from chatbot import create_chain

logging.basicConfig(level=logging.INFO)

chain = None


# ----------------------------------------
# Initialize chatbot during application startup
# ----------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global chain

    logging.info("Initializing CVR College Chatbot...")

    try:
        chain = create_chain()
        logging.info("Chatbot initialized successfully!")

    except Exception:
        logging.exception("Chatbot initialization failed")
        raise

    yield

    logging.info("Shutting down chatbot...")


app = FastAPI(
    title="CVR College Chatbot API",
    lifespan=lifespan
)


# ----------------------------------------
# CORS Configuration
# ----------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://localhost:5175",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------------------
# Request and Response Models
# ----------------------------------------

class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


class ChatResponse(BaseModel):
    answer: str


# ----------------------------------------
# Chat Endpoint
# ----------------------------------------

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):

    if chain is None:
        raise HTTPException(
            status_code=503,
            detail="Chatbot not ready yet"
        )

    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )

    try:

        response = chain.invoke(
            {"question": request.message},
            config={
                "configurable": {
                    "session_id": request.session_id
                }
            }
        )

        return ChatResponse(
            answer=response["answer"]
        )

    except Exception as e:

        logging.exception("Chat processing failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to process your question. Please try again."
        )


# ----------------------------------------
# Health Check
# ----------------------------------------

@app.get("/health")
async def health():

    return {
        "status": "ok",
        "chain_ready": chain is not None
    }
