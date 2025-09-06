# RAG_CPU

本專案是一個基於 Retrieval-Augmented Generation (RAG) 架構的 API 服務，支援本地大語言模型推理，適合在 CPU 環境下運行。

## 專案結構

```
RAG_CPU/
├── api/
│   ├── agent.py
│   ├── app.py
│   ├── rag.py
│   ├── Dockerfile
│   └── requirements.txt
├── data/
│   └── data.txt
├── models/
├── store/
│   ├── chunks.pkl
│   └── index.faiss
└── docker-compose.yml
```

## 快速開始

1. **安裝依賴**

   進入 `api` 目錄並安裝 Python 依賴：

   ```powershell
   cd api
   pip install -r requirements.txt
   ```

2. **下載模型**

   範例 Llama 模型使用 `llama-3-8b-instruct-q4.gguf`，請自行下載該模型檔案，並放置於 `models` 資料夾下。

   - [Meta Llama 3 官方說明](https://ai.meta.com/resources/models-and-libraries/llama-downloads/)
   - 檔案名稱需為：`llama-3-8b-instruct-q4.gguf`

3. **啟動 API 服務**

   ```powershell
   cd api
   python app.py
   ```

   或使用 Docker Compose：

   ```powershell
   docker-compose up --build
   ```

4. **API 使用說明**

   啟動後，API 服務會在預設的 8000 port 提供存取。

## 資料與索引

- `data/data.txt`：知識庫原始資料。
- `store/chunks.pkl`、`store/index.faiss`：分割後的文本與向量索引。

## 注意事項

- 請確保 `models` 資料夾下已有正確的模型檔案，否則推理將無法進行。
- 本專案設計於 CPU 環境下運行，效能依硬體而異。

## 聯絡方式

如有問題，請於本專案頁面提出 issue。
