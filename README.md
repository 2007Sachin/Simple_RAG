# Simple RAG

The baseline in a four-part RAG series: upload a PDF, ask questions, get answers grounded in that document.

```mermaid
flowchart LR
    P[PDF upload] --> S[Split into chunks] --> E[MiniLM embeddings] --> V[(FAISS index)]
    Q[Question] --> R[Top-4 similarity search]
    V --> R --> L[Groq LLM] --> A[Answer]
```

## How it works

1. The PDF is loaded and split with LangChain's `PyPDFLoader`.
2. Chunks are embedded with `all-MiniLM-L6-v2` and indexed in FAISS.
3. Each question retrieves the 4 most similar chunks, which are passed with the question to a Groq-hosted Llama 3 model.

Best for direct factual questions where the first retrieval is good enough. The other repos in the series change one thing each:

| Repo | What changes |
| --- | --- |
| **Simple RAG** | Baseline: one retriever, one pass |
| [Self-RAG](https://github.com/2007Sachin/Self-RAG) | Prompt asks the model to judge context relevance before answering |
| [Fusion-RAG](https://github.com/2007Sachin/Fusion-RAG) | Keyword (BM25) and vector retrieval combined |
| [Corrective-RAG](https://github.com/2007Sachin/Corrective-RAG) | Relevance check, query rewrite and re-retrieval loop |

## Tech stack

Streamlit · LangChain · FAISS · sentence-transformers · Groq

## Run locally

```bash
pip install -r requirements.txt
echo "GROQ_API_KEY=your_key" > .env   # read by config.py
streamlit run app.py
```

`config.py` also sets `MODEL_NAME` (Groq model, currently `llama3-8b-8192`) and `EMBEDDING_MODEL_NAME` (`sentence-transformers/all-MiniLM-L6-v2`). The key is read from the environment, so it never needs to be written into the code.
