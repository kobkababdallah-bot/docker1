# NovaTel Multi-Agent AI Web App (LangGraph + Local HF + Git LFS)

A 100% local, zero-API-key multi-agent web application built with **LangGraph**, **Hugging Face (`Qwen2.5-0.5B-Instruct` + `all-MiniLM-L6-v2`)**, **FAISS**, **DuckDuckGo (`ddgs`)**, and **Flask**, with model weights persisted once via **Git LFS**.

## Architecture
- **Orchestrator Agent:** Routes queries dynamically across `rag`, `search`, and `writer` with max-iteration protection and small-model fallback parsing.
- **Telecom RAG Agent:** Queries NovaTel internal `.txt`/`.pdf` docs via local FAISS + HuggingFace embeddings.
- **Web Search Agent:** Fetches up-to-date external info using keyless `ddgs`.
- **Writer Agent:** Synthesizes findings into a clean answer with clear source attribution.

## Quickstart (Local / Codespaces)
1. `python3 -m venv .venv && source .venv/bin/activate`
2. `pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu`
3. `pip install --no-cache-dir -r requirements.txt`
4. `cp .env.example .env`
5. `python scripts/download_models.py`
6. `python -m app.rag.vectorstore`
7. `python -m app.main`
