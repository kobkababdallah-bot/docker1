"""
Local RAG pipeline: ingests .txt and .pdf documents from data/, chunks them,
embeds them offline via local Sentence-Transformers weights, and persists a
FAISS index under models/faiss_index/.

Run directly to pre-build the FAISS index before committing with Git LFS:
    python -m app.rag.vectorstore
"""

import logging
import threading
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import settings

logger = logging.getLogger(__name__)

_vs_lock = threading.Lock()
_embeddings: HuggingFaceEmbeddings | None = None
_vectorstore: FAISS | None = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """Loads local HuggingFaceEmbeddings once using local_files_only=True."""
    global _embeddings
    if _embeddings is not None:
        return _embeddings

    if not (settings.EMBEDDING_MODEL_DIR / "config.json").exists():
        raise FileNotFoundError(
            f"Local embedding weights not found at '{settings.EMBEDDING_MODEL_DIR}'. "
            "Run 'python scripts/download_models.py' first."
        )

    logger.info(
        "Loading local embeddings from %s on device=%s ...",
        settings.EMBEDDING_MODEL_DIR,
        settings.DEVICE,
    )
    _embeddings = HuggingFaceEmbeddings(
        model_name=str(settings.EMBEDDING_MODEL_DIR),
        model_kwargs={
            "device": settings.DEVICE,
            "local_files_only": True,
        },
        encode_kwargs={"normalize_embeddings": True},
    )
    return _embeddings


def load_telecom_documents(data_dir: Path) -> list[Document]:
    """Loads all .txt and .pdf files from the telecom knowledge base directory."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Telecom data directory not found: {data_dir}")

    documents: list[Document] = []

    for txt_file in sorted(data_dir.glob("*.txt")):
        text = txt_file.read_text(encoding="utf-8").strip()
        if text:
            documents.append(
                Document(page_content=text, metadata={"source": txt_file.name})
            )

    for pdf_file in sorted(data_dir.glob("*.pdf")):
        reader = PdfReader(str(pdf_file))
        for page_idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": f"{pdf_file.name} (p.{page_idx})"},
                    )
                )

    if not documents:
        raise ValueError(f"No readable .txt or .pdf files found in '{data_dir}'.")

    return documents


def build_and_save_vectorstore(force_rebuild: bool = False) -> FAISS:
    """Builds a FAISS index from data/ and saves it to models/faiss_index/."""
    index_file = settings.FAISS_INDEX_DIR / "index.faiss"
    embeddings = get_embeddings()

    if index_file.exists() and not force_rebuild:
        logger.info("Loading existing FAISS index from %s", settings.FAISS_INDEX_DIR)
        return FAISS.load_local(
            str(settings.FAISS_INDEX_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )

    logger.info("Building new FAISS index from %s ...", settings.DATA_DIR)
    raw_docs = load_telecom_documents(settings.DATA_DIR)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=420,
        chunk_overlap=60,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)

    store = FAISS.from_documents(chunks, embeddings)
    settings.FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    store.save_local(str(settings.FAISS_INDEX_DIR))
    logger.info(
        "Built and saved FAISS index (%d docs -> %d chunks) to %s",
        len(raw_docs),
        len(chunks),
        settings.FAISS_INDEX_DIR,
    )
    return store


def get_vectorstore() -> FAISS:
    """Returns the singleton FAISS vector store (loads from disk or builds once)."""
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore

    with _vs_lock:
        if _vectorstore is None:
            _vectorstore = build_and_save_vectorstore(force_rebuild=False)
    return _vectorstore


def retrieve_telecom_docs(query: str, k: int | None = None) -> list[Document]:
    """Retrieves top-k relevant telecom knowledge base chunks for a query."""
    store = get_vectorstore()
    top_k = k or settings.RAG_TOP_K
    return store.similarity_search(query, k=top_k)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    vs = build_and_save_vectorstore(force_rebuild=True)
    sample = vs.similarity_search("FiberMax 1000 price", k=2)
    print(f"\nVerification search returned {len(sample)} chunks:")
    for doc in sample:
        print(f"  - [{doc.metadata.get('source')}] {doc.page_content[:90]}...")
