from fastapi import FastAPI, Body
import os
from rag import RAG_Ingest, get_embedder, get_llm, load_store
from agent import agent_router

app = FastAPI(title="AI-RAG (CPU llama.cpp)", version="0.1.0")


@app.on_event("startup")
def startup_event():
    get_embedder()
    get_llm()
    load_store()


@app.post("/ingest")
def ingest():
    return RAG_Ingest()

@app.post("/ask")
def ask(payload: dict = Body(...)):
    q = payload.get("question", "").strip()
    top_k = int(payload.get("top_k", 5))
    if not q:
        return {"ok": False, "msg": "question 不可為空"}
    return agent_router(q, top_k=top_k)
