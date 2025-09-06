from rag import retrieve, generate_answer

def agent_router(question: str, top_k: int = 5):
    ctxs = retrieve(question, top_k=top_k)
    if not ctxs:
        return {"ok": True, "answer": "沒有相關的資料，可以提供更多資訊嗎？", "context": []}
    answer, llmoutput = generate_answer(ctxs, question)
    return {"ok": True, "answer": answer, "context": ctxs, "llm_output": llmoutput}