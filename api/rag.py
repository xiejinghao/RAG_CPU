import os, glob, pickle, re
from typing import List
import jieba
import faiss
from sentence_transformers import SentenceTransformer
from llama_cpp import Llama


DATA_DIR = "./data"
STORE_DIR = "./store"
INDEX_PATH = os.path.join(STORE_DIR, "index.faiss")
CHUNKS_PATH = os.path.join(STORE_DIR, "chunks.pkl")

MODEL_PATH = os.getenv("MODEL_PATH", "./models/llama-3-8b-instruct-q4.gguf")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

os.makedirs(STORE_DIR, exist_ok=True)

_embedder: SentenceTransformer = None
_index = None
_chunks: List[dict] = []
_llm: Llama = None
score_threshold = 0.3  # 相似度閾值

def RAG_Ingest():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.txt")))
    if not files:
        return {"ok": False, "msg": f"沒有找到 .txt，請放到 {DATA_DIR}/"}
    chunks_meta = []
    for fp in files:
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        chunks = split_text(text, max_len=350)
        for c in chunks:
            chunks_meta.append({"text": c, "source": os.path.basename(fp)})
    index, _ = build_index([c["text"] for c in chunks_meta])
    save_index(index, chunks_meta)
    load_store()
    return {"ok": True, "files": [os.path.basename(x) for x in files], "chunks": len(chunks_meta)}

def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder

def get_llm():
    global _llm
    if _llm is None:
        _llm = Llama(model_path=MODEL_PATH, n_ctx=4096, n_threads=6)
    return _llm

def split_text(text: str, max_len=350):
    paras = re.split(r"\n\s*\n|[\r\n]{2,}", text.strip())
    chunks = []
    for p in paras:
        words = list(jieba.cut(p.strip()))
        buf, cur_len = [], 0
        for w in words:
            buf.append(w)
            cur_len += len(w)
            if cur_len >= max_len:
                chunks.append("".join(buf).strip())
                buf, cur_len = [], 0
        if buf:
            chunks.append("".join(buf).strip())
    return [c for c in chunks if c]

def build_index(chunks: List[str]):
    emb = get_embedder()
    vecs = emb.encode(chunks, normalize_embeddings=True)
    d = vecs.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(vecs.astype("float32"))
    return index, vecs

def save_index(index, chunks_meta):
    faiss.write_index(index, INDEX_PATH)
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks_meta, f)

def load_store():
    global _index, _chunks
    if os.path.exists(INDEX_PATH) and os.path.exists(CHUNKS_PATH):
        _index = faiss.read_index(INDEX_PATH)
        with open(CHUNKS_PATH, "rb") as f:
            _chunks = pickle.load(f)
        return True
    return False

def retrieve(query: str, top_k: int = 5):
    if _index is None or not _chunks:
        if not load_store():
            return []
    emb = get_embedder().encode([query], normalize_embeddings=True).astype("float32")
    D, I = _index.search(emb, top_k)
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx == -1: continue
        if score < score_threshold: continue  # 加這行
        item = dict(_chunks[idx])
        item["score"] = float(score)
        results.append(item)
    return results

def generate_answer(context: List[dict], question: str) -> str:
    llm = get_llm()
    ctx_text = "\n\n".join([f"[{i+1}] {c['text']}" for i,c in enumerate(context)])
    prompt = f"""你是專業且親切的中文客服助理，請根據下列資訊用自然、口語化的方式「只用中文」回答客戶問題，不要翻譯成英文，也不要補充多餘說明。若無相關資訊請誠懇說明無法回答。
已知資訊：
{ctx_text}
客戶問題：{question}
請用簡潔中文回答："""
    output = llm(prompt, max_tokens=512, stop=["問題：","回答："])
    return clean_answer(output["choices"][0]["text"].strip()),output

def clean_answer(ans: str) -> str:
    # 移除英文翻譯段落
    ans = re.sub(r"Translation:.*", "", ans, flags=re.DOTALL)
    # 移除 emoji
    ans = re.sub(r"[^\u4e00-\u9fff，。！？：；「」『』、…\s]", "", ans)
    # 移除括號內說明
    ans = re.sub(r"（.*?）|\(.*?\)", "", ans)
    # 移除「請注意」等開頭的句子
    ans = re.sub(r"^請注意.*?[\n。]", "", ans, flags=re.MULTILINE)
    # 移除英文提示
    ans = re.sub(r"[a-zA-Z]{2,}.*", "", ans)
    # 只保留第一個換行前的內容
    ans = ans.split("\n")[0]
    # 移除多餘空白
    return ans.strip()